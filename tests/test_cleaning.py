import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from adapters import ADAPTERS  # noqa: E402
from cleaning import clean, clean_text  # noqa: E402

GOOD = {"app": "Workday", "review_date": "2024-05-01", "rating": "4",
        "helpful_count": "0", "review_text": "Easy to check my payslip and book time off"}


def run(*changes):
    frame = pd.DataFrame([{**GOOD, **c} for c in changes])
    return clean(frame, ADAPTERS["google_play"], today=date(2025, 1, 1))


def test_good_row_is_kept():
    valid, rejected = run({})
    assert len(valid) == 1 and not rejected
    assert valid[0]["rating"] == 4 and not valid[0]["is_low_detail"]


@pytest.mark.parametrize("change, reason", [
    ({"app": " "}, "missing_product"),
    ({"review_date": "01/05/2024"}, "invalid_date"),
    ({"review_date": "2030-01-01"}, "future_date"),
    ({"rating": "9"}, "invalid_rating"),
    ({"rating": "five"}, "invalid_rating"),
    ({"rating": "", "review_text": " "}, "no_rating_or_text"),
])
def test_bad_rows_are_quarantined(change, reason):
    valid, rejected = run(change)
    assert not valid and rejected[0]["reasons"] == [reason]


def test_every_reason_is_recorded():
    _, rejected = run({"rating": "9", "review_date": "bad"})
    assert rejected[0]["reasons"] == ["invalid_date", "invalid_rating"]


def test_rating_only_is_kept():
    valid, _ = run({"review_text": ""})
    assert valid[0]["body"] is None and valid[0]["is_low_detail"]


def test_identical_reviews_get_different_ids():
    valid, _ = run({}, {})
    assert valid[0]["feedback_id"] != valid[1]["feedback_id"]


def test_id_survives_a_helpful_count_change():
    before, _ = run({})
    after, _ = run({"helpful_count": "12"})
    assert before[0]["feedback_id"] == after[0]["feedback_id"]


def test_personal_details_are_masked():
    assert clean_text("Mail  a.b@x.com or 555-123-4567") == "Mail [email] or [phone]"


def test_text_at_the_length_limit_is_flagged():
    valid, _ = run({"review_text": "a" * 500}, {"review_text": "a" * 400})
    assert [v["possibly_truncated"] for v in valid] == [True, False]


def test_missing_column_stops_the_load():
    with pytest.raises(ValueError, match="rating"):
        clean(pd.DataFrame([GOOD]).drop(columns="rating"), ADAPTERS["google_play"])
