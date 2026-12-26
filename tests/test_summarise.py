import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from summarise import ask_llm, check, pick_varied  # noqa: E402


class FakeLLM:
    """Returns the given answers in order, in the shape of the OpenAI client."""

    def __init__(self, *answers, finish_reason="stop"):
        self.answers, self.finish_reason, self.calls = list(answers), finish_reason, 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **_):
        self.calls += 1
        message = SimpleNamespace(content=self.answers.pop(0))
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason=self.finish_reason)],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=10))


def answer(*reviews):
    return json.dumps({"overview": "o", "findings": [{"text": "t", "reviews": list(reviews)}]})


def test_valid_answer_is_returned():
    result, tokens_in, _ = ask_llm("prompt", 3, FakeLLM(answer(1, 3)))
    assert result["findings"][0]["reviews"] == [1, 3] and tokens_in == 100


@pytest.mark.parametrize("bad", [answer(4), answer(0), answer(), "not json", "{}", None])
def test_bad_answer_is_retried_once(bad):
    llm = FakeLLM(bad, answer(1))
    _, tokens_in, _ = ask_llm("prompt", 3, llm)
    assert llm.calls == 2 and tokens_in == 200


def test_two_bad_answers_fail():
    with pytest.raises(ValueError):
        ask_llm("prompt", 3, FakeLLM(answer(9), answer(9)))


def test_cut_off_answer_fails():
    with pytest.raises(ValueError):
        ask_llm("prompt", 3, FakeLLM(answer(1), answer(1), finish_reason="length"))


def test_pick_varied_takes_one_per_group():
    vectors = np.array([[1, 0], [0.99, 0.01], [0.98, 0.02], [0, 1], [0.01, 0.99]])
    chosen = pick_varied(["a", "b", "c", "d", "e"], vectors, 2)
    assert chosen[0] in "abc" and chosen[1] in "de"


@pytest.mark.parametrize("text, allowed", [
    ("87% of users hate it", False), ("Around 40 percent mention it", False),
    ("All 4,000 reviews agree", False), ("12 angry users say so", False),
    ("The 2-step code arrives late", True), ("Logs out after 8 hours, says one reviewer", True),
    ("Some users like version 10", True),
])
def test_statistics_from_the_llm_are_rejected(text, allowed):
    found = {"overview": "o", "findings": [{"text": text, "reviews": [1]}]}
    if allowed:
        check(found, 1)
    else:
        with pytest.raises(ValueError, match="statistic"):
            check(found, 1)
