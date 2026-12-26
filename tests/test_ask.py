"""The chat: planning, search, checks and what the LLM is given."""
import json
from datetime import date

import pytest
from test_summarise import FakeLLM, answer

import ask as chat
from load import connect

PERIOD = (date(2024, 1, 1), date(2024, 3, 31))


class Recorder(FakeLLM):
    """A fake LLM that keeps the messages it was sent."""

    def __init__(self, *answers):
        super().__init__(*answers)
        self.sent = []

    def create(self, messages, **options):
        self.sent.append(messages)
        return super().create(**options)


def plan(**changes):
    return json.dumps({"on_topic": True, "themes": ["login_access"], "search": "logged out", "rating": "any",
                       "start": "", "end": "", **changes})


def reply(text="People get logged out.", *findings):
    return json.dumps({"answer": text, "findings": [{"text": t, "reviews": r} for t, r in findings]})


@pytest.fixture(autouse=True)
def fake_embedding(monkeypatch):
    monkeypatch.setattr(chat, "embed_query", lambda text: [1.0] + [0.0] * 383)


def test_answer_cites_real_reviews_and_figures_come_from_sql(labelled):
    llm = Recorder(plan(), reply("People get logged out.", ("It happens daily", [1, 2])))
    with connect() as conn:
        result = chat.ask(conn, "Workday", "What about login?", *PERIOD, client=llm)
        cited = result.findings[0][1]
        assert conn.execute("SELECT count(*) FROM feedback WHERE feedback_id = ANY(%s)", (cited,)).fetchone()[0] == 2
    assert result.figures[0] == {"Theme": "Login and access", "Reviews": 40, "Share of all": 0.5,
                                 "Share of 1–2 star reviews": 1.0, "Average rating": 1.0}
    prompt = llm.sent[1][1]["content"]
    assert '"Login and access"' in prompt and '"Share of all": 0.5' in prompt  # classifier and SQL reach the LLM


def test_open_search_finds_reviews_the_classifier_missed(labelled):
    with connect() as conn:
        conn.execute("DELETE FROM feedback_themes")
        found, _, _ = chat.search(conn, "Workday", chat.Plan(["login_access"], "logs me out", "any", *PERIOD))
    assert len(found) == chat.MAX_REVIEWS and any("logs me out" in r["text"] for r in found)


def test_rating_filter_and_period_are_applied(labelled):
    with connect() as conn:
        found, _, _ = chat.search(conn, "Workday", chat.Plan([], "easy", "high", date(2024, 2, 1), date(2024, 2, 29)))
    assert found and {r["stars"] for r in found} == {5} and {r["date"][:7] for r in found} == {"2024-02"}


def test_search_works_without_the_embedding_model(labelled, monkeypatch):
    monkeypatch.setattr(chat, "embed_query", lambda text: 1 / 0)
    with connect() as conn:
        found, _, by_meaning = chat.search(conn, "Workday", chat.Plan([], "logs me out", "any", *PERIOD))
        assert not by_meaning and found and all("logs me out" in r["text"] for r in found)
        assert chat.search(conn, "Workday", chat.Plan([], "zebra", "any", *PERIOD))[0] == []


def test_off_topic_question_is_not_searched(labelled):
    llm = Recorder(plan(on_topic=False, themes=[]))
    with connect() as conn:
        result = chat.ask(conn, "Workday", "Write me a poem", *PERIOD, client=llm)
    assert "only answer from reviews" in result.answer and llm.calls == 1


@pytest.mark.parametrize("bad", [reply("87% hate it"), reply("Fine", ("t", [99])), reply("")])
def test_bad_answer_is_sent_back_with_the_reason(labelled, bad):
    llm = Recorder(plan(), bad, reply())
    with connect() as conn:
        assert chat.ask(conn, "Workday", "Login?", *PERIOD, client=llm).answer == "People get logged out."
    assert "was rejected" in llm.sent[2][-1]["content"]


@pytest.mark.parametrize("bad", [plan(themes=["navigation"]), plan(start="2024-03-01", end="2024-01-01"),
                                 plan(start="March")])
def test_bad_plan_is_retried(bad):
    result = chat.make_plan("Workday", "Login?", *PERIOD, [], Recorder(bad, plan()))
    assert result.themes == ["login_access"] and (result.start, result.end) == PERIOD


def test_follow_up_sees_the_earlier_question():
    llm = Recorder(plan())
    earlier = chat.Reply("What about payslips?", "They are easy to find.", None)
    chat.make_plan("Workday", "And why is that?", *PERIOD, [earlier], llm)
    assert "What about payslips?" in llm.sent[0][1]["content"]


def test_summary_prompt_includes_classifier_themes(labelled):
    from summarise import summarise

    llm = Recorder(answer(1))
    with connect() as conn:
        summarise(conn, "Workday", "login_access", *PERIOD, llm)
    assert '"Login and access"' in llm.sent[0][1]["content"]
