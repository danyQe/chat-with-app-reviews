"""Database tests use their own database, feedback_test, which is recreated on every run.

They are skipped when no PostgreSQL server answers, unless REQUIRE_DB is set (as in CI).
"""
import os
import sys
from pathlib import Path

import pandas as pd
import psycopg
import pytest
from psycopg.conninfo import make_conninfo

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from load import DEFAULT_URL, connect, load  # noqa: E402

LOGIN, OTHER = "It logs me out every day, number {}", "Really easy to use and quick, number {}"


def write_reviews(path: Path, extra: list[dict] = ()) -> Path:
    """Write invented reviews: 40 low-rated about login and 40 high-rated, over three months."""
    rows = [{"app": "Workday", "review_date": f"2024-0{i % 3 + 1}-{i % 28 + 1:02}", "helpful_count": 0,
             "rating": rating, "review_text": text.format(i)}
            for i in range(40) for rating, text in ((1, LOGIN), (5, OTHER))]
    pd.DataFrame([*rows, *extra]).to_csv(path, index=False)
    return path


@pytest.fixture
def database(monkeypatch):
    server = os.environ.get("DATABASE_URL", DEFAULT_URL)
    try:
        admin = psycopg.connect(server, autocommit=True, connect_timeout=3)
    except psycopg.OperationalError:
        if os.environ.get("REQUIRE_DB"):
            raise
        pytest.skip("no PostgreSQL server")
    with admin:
        admin.execute("DROP DATABASE IF EXISTS feedback_test WITH (FORCE)")
        admin.execute("CREATE DATABASE feedback_test")
    monkeypatch.setenv("DATABASE_URL", make_conninfo(server, dbname="feedback_test"))


@pytest.fixture
def labelled(database, tmp_path):
    """Load the invented reviews, then store rule labels and stand-in embeddings."""
    from classify import EMBEDDING_NAME, RULES_VERSION, save_labels
    from themes import match_themes

    load(write_reviews(tmp_path / "reviews.csv"), "google_play")
    with connect() as conn:
        reviews = pd.DataFrame(conn.execute("SELECT feedback_id, body FROM feedback").fetchall(),
                               columns=["feedback_id", "body"])
        save_labels(conn, reviews, [(r.feedback_id, theme, RULES_VERSION, 1.0) for r in reviews.itertuples()
                                    for theme, hit in match_themes(r.body).items() if hit])
        with conn.cursor() as cur:
            cur.executemany("INSERT INTO feedback_embeddings VALUES (%s, %s, %s)",
                            [(id_, EMBEDDING_NAME, str([1.0, i / 100] + [0.0] * 382))
                             for i, id_ in enumerate(reviews.feedback_id)])
