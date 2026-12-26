"""The one place that talks to the LLM, plus the checks every answer must pass."""
import json
import os
import re

from dotenv import load_dotenv

load_dotenv()
# Any service with an OpenAI-style API works: set LLM_BASE_URL, SUMMARY_MODEL and NVIDIA_API_KEY.
BASE_URL = os.environ.get("LLM_BASE_URL", "https://integrate.api.nvidia.com/v1")
LLM = os.environ.get("SUMMARY_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b")

# Statistics such as "87%" or "4,000 reviews". The LLM sees only a few examples, so it must leave
# figures to the database. Other numbers, such as "2-step" or "8 hours", are fine.
STATISTIC = re.compile(r"\d\s*%|\d\s*per ?cent|\d\s+(?:\w+\s+)?(?:reviews|reviewers|users|people|employees|dashers)\b",
                       re.IGNORECASE)

FINDINGS = {"type": "array", "items": {
    "type": "object", "additionalProperties": False, "required": ["text", "reviews"],
    "properties": {
        "text": {"type": "string", "description": "One sentence"},
        "reviews": {"type": "array", "items": {"type": "integer"},
                    "description": "Numbers of the reviews that support it"}}}}


def make_client():
    from openai import OpenAI

    return OpenAI(base_url=BASE_URL, api_key=os.environ["NVIDIA_API_KEY"], timeout=180)


def check_findings(findings: list[dict], evidence_count: int) -> None:
    """Every finding must cite at least one review, and only reviews the LLM was given."""
    for finding in findings:
        if not finding["reviews"] or not set(finding["reviews"]) <= set(range(1, evidence_count + 1)):
            raise ValueError(f"Finding with missing or unknown review numbers: {finding}")


def check_no_statistics(*texts: str) -> None:
    for text in texts:
        if STATISTIC.search(text):
            raise ValueError(f"The LLM gave a statistic of its own: {text}")


def complete(system: str, prompt: str, schema: dict, check, client=None) -> tuple[dict, int, int]:
    """Return the checked answer and the tokens used. `check` raises ValueError on a bad answer.

    A bad answer is retried once, telling the LLM what was wrong.
    """
    client = client or make_client()
    # Nemotron reasons before answering unless told not to. Other models may reject this setting.
    extra = {"chat_template_kwargs": {"enable_thinking": False}} if "nemotron" in LLM else None
    response_format = {"type": "json_schema",
                       "json_schema": {"name": "answer", "strict": True, "schema": schema}}
    messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
    tokens_in = tokens_out = 0
    for attempt in (1, 2):
        reply = client.chat.completions.create(
            model=LLM, max_tokens=4000, temperature=0.2, response_format=response_format,
            extra_body=extra, messages=messages)
        tokens_in += reply.usage.prompt_tokens
        tokens_out += reply.usage.completion_tokens
        choice = reply.choices[0]
        try:
            if choice.finish_reason != "stop":
                raise ValueError(f"The LLM stopped early: {choice.finish_reason}")
            answer = json.loads(choice.message.content or "")
            check(answer)
            return answer, tokens_in, tokens_out
        except (ValueError, KeyError, TypeError) as error:  # invalid JSON, or not the format asked for
            if attempt == 2:
                raise
            messages = [*messages, {"role": "assistant", "content": choice.message.content or "(empty)"},
                        {"role": "user", "content": f"That answer was rejected: {error!r}. Answer again."}]
