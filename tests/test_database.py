"""Loading, labelling and summarising against a real PostgreSQL."""
import json
from datetime import date

import pytest
from conftest import write_reviews
from test_summarise import FakeLLM, answer

from load import connect, load
from summarise import summarise

SCOPE = ("Workday", "login_access", date(2024, 1, 1), date(2024, 3, 31))


def test_loading_twice_adds_nothing(database, tmp_path):
    bad = {"app": "Workday", "review_date": "bad", "rating": 9, "helpful_count": 0, "review_text": "x"}
    path = write_reviews(tmp_path / "reviews.csv", [bad])
    assert load(path, "google_play") == {"read": 81, "inserted": 80, "already_loaded": 0, "quarantined": 1}
    assert load(path, "google_play") == {"read": 81, "inserted": 0, "already_loaded": 80, "quarantined": 1}
    with connect() as conn:
        assert conn.execute("SELECT count(*) FROM quarantine").fetchone()[0] == 1


def test_summary_is_cited_and_cached(labelled):
    llm = FakeLLM(answer(1, 2))
    with connect() as conn:
        body, from_cache = summarise(conn, *SCOPE, llm)
        assert not from_cache and "40 of 80 reviews (50%)" in body
        assert summarise(conn, *SCOPE, llm) == (body, True) and llm.calls == 1
        assert conn.execute(
            """SELECT count(*) FROM summaries, unnest(cited_ids) AS id
               JOIN feedback ON feedback_id = id WHERE feedback.body LIKE '%logs me out%'""").fetchone()[0] == 2


def test_new_reviews_make_a_summary_out_of_date(labelled):
    with connect() as conn:
        summarise(conn, *SCOPE, FakeLLM(answer(1)))
        conn.execute("""DELETE FROM feedback_themes WHERE feedback_id =
                        (SELECT min(feedback_id) FROM feedback_themes)""")
        assert summarise(conn, *SCOPE, FakeLLM(answer(2)))[1] is False


def test_rejected_summary_is_not_saved(labelled):
    made_up = json.dumps({"overview": "87% of users hate it", "findings": [{"text": "t", "reviews": [1]}]})
    with connect() as conn:
        with pytest.raises(ValueError, match="statistic"):
            summarise(conn, *SCOPE, FakeLLM(made_up, made_up))
        assert conn.execute("SELECT count(*) FROM summaries").fetchone()[0] == 0
