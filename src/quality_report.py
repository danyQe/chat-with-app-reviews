"""Write a Markdown data quality report from the database.

Usage: python src/quality_report.py
"""
from pathlib import Path

from load import connect

OUTPUT = Path(__file__).parent.parent / "reports" / "data_quality.md"

QUERIES = [
    ("Load history", """
        SELECT run_id, file_name, rows_read, rows_inserted, rows_existing, rows_quarantined
        FROM load_runs ORDER BY run_id DESC LIMIT 10"""),
    ("Quarantined rows by reason", """
        SELECT reason, count(*) AS rows
        FROM quarantine, unnest(reasons) AS reason
        GROUP BY reason ORDER BY rows DESC"""),
    ("Products", """
        SELECT p.name AS product, count(*) AS reviews, round(avg(rating), 2) AS avg_rating,
               round(100.0 * avg((rating = rating_min)::int), 1) AS lowest_rating_pct,
               percentile_cont(0.5) WITHIN GROUP (ORDER BY word_count) AS median_words,
               min(created_on) AS first_day, max(created_on) AS last_day
        FROM feedback JOIN products p USING (product_id)
        GROUP BY p.name ORDER BY reviews DESC"""),
    ("Text quality", """
        SELECT p.name AS product,
               round(100.0 * avg(is_low_detail::int), 1) AS low_detail_pct,
               round(100.0 * avg(possibly_truncated::int), 1) AS possibly_truncated_pct,
               count(*) FILTER (WHERE body IS NULL) AS rating_only,
               count(*) FILTER (WHERE body LIKE '%[email]%' OR body LIKE '%[phone]%') AS masked
        FROM feedback JOIN products p USING (product_id)
        GROUP BY p.name ORDER BY p.name"""),
    ("Sampling warnings: volume at least double the previous 6-month median", """
        SELECT m.product, m.month, m.reviews, prev.median_reviews, m.avg_rating, m.median_words
        FROM monthly_ratings m
        CROSS JOIN LATERAL (
            SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY h.reviews) AS median_reviews,
                   count(*) AS months
            FROM monthly_ratings h
            WHERE h.product = m.product AND h.source = m.source AND h.is_complete_month
              AND h.month < m.month AND h.month >= m.month - interval '6 months') prev
        WHERE m.is_complete_month AND prev.months = 6
          AND m.reviews >= 2 * prev.median_reviews
        ORDER BY m.product, m.month"""),
    ("Incomplete months (leave out of trends)", """
        SELECT product, month, reviews FROM monthly_ratings
        WHERE NOT is_complete_month ORDER BY product, month"""),
]


def table(cur) -> str:
    rows = cur.fetchall()
    if not rows:
        return "None.\n"
    header = [c.name for c in cur.description]
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(str(v) for v in line) + " |" for line in lines) + "\n"


def main() -> None:
    with connect() as conn, conn.cursor() as cur:
        sections = [f"## {title}\n\n{table(cur.execute(sql))}" for title, sql in QUERIES]
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text("# Data quality report\n\n" + "\n".join(sections), encoding="utf-8")
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
