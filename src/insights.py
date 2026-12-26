"""Write reports/insights.md: how common each theme is, how it is rated, and whether it changed.

Usage: python src/insights.py   (after classify.py; no LLM and no review text)

Covers Workday from August 2023 to November 2024, the months with steady review volume.
"""
from load import connect
from quality_report import OUTPUT, table

SCOPE = """
    WITH scope AS (
        SELECT f.feedback_id, f.rating, f.created_on,
               f.created_on >= '2024-04-01' AS is_later,
               array_remove(array_agg(t.name), NULL) AS themes
        FROM feedback f JOIN products p USING (product_id)
        LEFT JOIN feedback_themes USING (feedback_id) LEFT JOIN themes t USING (theme_id)
        WHERE p.name = 'Workday' AND f.body IS NOT NULL
          AND f.created_on BETWEEN '2023-08-01' AND '2024-11-30'
        GROUP BY f.feedback_id)"""

QUERIES = [
    ("Overview", "", SCOPE + """
        SELECT count(*) AS reviews, round(avg(rating), 2) AS avg_rating,
               round(100 * avg((rating <= 2)::int)) AS low_rated_pct FROM scope"""),
    ("Themes", "Low-rated means 1 or 2 stars. Themes overlap. external_issues is unreliable "
     "(F1 0.17 to 0.32 for this model) and job_applications misses most cases.", SCOPE + """
        SELECT theme, count(*) AS reviews,
               round(100.0 * count(*) / (SELECT count(*) FROM scope), 1) AS pct_of_all,
               round(100.0 * count(*) FILTER (WHERE rating <= 2)
                     / (SELECT count(*) FROM scope WHERE rating <= 2), 1) AS pct_of_low_rated,
               round(100.0 * count(*) FILTER (WHERE rating >= 4)
                     / (SELECT count(*) FROM scope WHERE rating >= 4), 1) AS pct_of_high_rated,
               round(avg(rating), 2) AS avg_rating
        FROM scope, unnest(themes) AS theme GROUP BY theme ORDER BY reviews DESC"""),
    ("Everyday tasks, with and without a login mention", "", SCOPE + """
        SELECT theme, count(*) FILTER (WHERE NOT login) AS without_login,
               round(avg(rating) FILTER (WHERE NOT login), 2) AS rating_without,
               count(*) FILTER (WHERE login) AS with_login,
               round(avg(rating) FILTER (WHERE login), 2) AS rating_with
        FROM (SELECT rating, themes, 'login_access' = ANY(themes) AS login FROM scope) s,
             unnest(themes) AS theme
        WHERE theme IN ('pay_tax', 'time_schedule', 'time_off') GROUP BY theme ORDER BY theme"""),
    ("Change: August 2023 to March 2024 against April to November 2024",
     "Share of reviews in percent. A change smaller than its margin (95%) may be chance.", SCOPE + """
        , halves AS (
            SELECT theme, avg((theme = ANY(themes))::int) FILTER (WHERE NOT is_later) AS a,
                   avg((theme = ANY(themes))::int) FILTER (WHERE is_later) AS b,
                   count(*) FILTER (WHERE NOT is_later) AS n_a, count(*) FILTER (WHERE is_later) AS n_b
            FROM scope, (SELECT DISTINCT unnest(themes) AS theme FROM scope) t GROUP BY theme)
        SELECT theme, round(100 * a, 1) AS earlier, round(100 * b, 1) AS later,
               round(100 * (b - a), 1) AS change,
               round(196 * sqrt(a * (1 - a) / n_a + b * (1 - b) / n_b), 1) AS margin
        FROM halves ORDER BY earlier DESC, theme"""),
]


def main() -> None:
    with connect() as conn, conn.cursor() as cur:
        sections = [f"## {title}\n\n{note + chr(10) * 2 if note else ''}{table(cur.execute(sql))}"
                    for title, note, sql in QUERIES]
    path = OUTPUT.with_name("insights.md")
    path.write_text("# Workday insights, August 2023 to November 2024\n\nLabels come from the "
                    "models in classify.py, so shares are estimates.\n\n" + "\n".join(sections),
                    encoding="utf-8")
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
