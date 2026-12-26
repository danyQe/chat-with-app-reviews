"""Load one file into PostgreSQL. Running it again on the same file adds nothing.

Usage: python src/load.py data/reviews.csv --source google_play
"""
import argparse
import os
from pathlib import Path

import pandas as pd
import psycopg
from psycopg.types.json import Jsonb

from adapters import ADAPTERS
from cleaning import clean

DEFAULT_URL = "postgresql://feedback:feedback@localhost:5432/feedback"
SCHEMA = Path(__file__).parent.parent / "sql" / "schema.sql"


def connect() -> psycopg.Connection:
    return psycopg.connect(os.environ.get("DATABASE_URL", DEFAULT_URL))


def load(path: Path, source: str) -> dict:
    adapter = ADAPTERS[source]
    # Read everything as text so bad values reach the checks instead of being changed.
    raw = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    valid, rejected = clean(raw, adapter)

    # One transaction: if anything fails, nothing is saved.
    with connect() as conn, conn.cursor() as cur:
        cur.execute(SCHEMA.read_text(encoding="utf-8"))
        source_id = cur.execute(
            """INSERT INTO sources (name, url, licence) VALUES (%s, %s, %s)
               ON CONFLICT (name) DO UPDATE SET url = EXCLUDED.url, licence = EXCLUDED.licence
               RETURNING source_id""",
            (adapter.name, adapter.url, adapter.licence),
        ).fetchone()[0]
        run_id = cur.execute(
            """INSERT INTO load_runs (source_id, file_name, rows_read, rows_quarantined)
               VALUES (%s, %s, %s, %s) RETURNING run_id""",
            (source_id, path.name, len(raw), len(rejected)),
        ).fetchone()[0]
        cur.executemany(
            "INSERT INTO products (name) VALUES (%s) ON CONFLICT DO NOTHING",
            [(p,) for p in sorted({r["product"] for r in valid})],
        )

        cur.execute(
            """CREATE TEMP TABLE staging (
                   feedback_id text, product text, created_on date, rating numeric, body text,
                   word_count integer, is_low_detail boolean, possibly_truncated boolean,
                   metadata jsonb) ON COMMIT DROP"""
        )
        with cur.copy("COPY staging FROM STDIN") as copy:
            for r in valid:
                copy.write_row([*list(r.values())[:-1], Jsonb(r["metadata"])])

        # New rows are inserted; known rows only get fresh metadata (e.g. helpful_count).
        inserted = cur.execute(
            """WITH written AS (
                   INSERT INTO feedback (feedback_id, source_id, product_id, run_id, created_on,
                       rating, rating_min, rating_max, body, language, word_count,
                       is_low_detail, possibly_truncated, metadata)
                   SELECT s.feedback_id, %s, p.product_id, %s, s.created_on, s.rating, %s, %s,
                          s.body, %s, s.word_count, s.is_low_detail, s.possibly_truncated,
                          s.metadata
                   FROM staging s JOIN products p ON p.name = s.product
                   ON CONFLICT (feedback_id) DO UPDATE SET metadata = EXCLUDED.metadata
                   RETURNING (xmax = 0) AS is_new)
               SELECT count(*) FILTER (WHERE is_new) FROM written""",
            (source_id, run_id, adapter.rating_min, adapter.rating_max, adapter.language),
        ).fetchone()[0]
        cur.executemany(
            """INSERT INTO quarantine (run_id, source_id, row_number, reasons, raw, raw_hash)
               VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING""",
            [(run_id, source_id, r["row_number"], r["reasons"], Jsonb(r["raw"]), r["raw_hash"])
             for r in rejected],
        )
        cur.execute(
            "UPDATE load_runs SET rows_inserted = %s, rows_existing = %s WHERE run_id = %s",
            (inserted, len(valid) - inserted, run_id),
        )
    return {"read": len(raw), "inserted": inserted, "already_loaded": len(valid) - inserted,
            "quarantined": len(rejected)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--source", choices=ADAPTERS, required=True)
    args = parser.parse_args()
    for name, value in load(args.path, args.source).items():
        print(f"{name:>15}: {value:,}")
