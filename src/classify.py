"""Label reviews and store the themes and embeddings in PostgreSQL.

Usage: python src/classify.py [--product Workday] [--skip-embeddings] [--model NAME_OR_FOLDER]

Does every app in products.py unless --product names one. General labels come from the TF-IDF
model tested in evaluate.py, trained the same way. App-specific themes come from keyword rules. Running it again replaces the labels and only
embeds reviews that have no embedding yet.
"""
import argparse

import pandas as pd
from sklearn.model_selection import GroupKFold, cross_val_predict

from evaluate import LABELS, best_cutoffs, load_data, tfidf
from load import SCHEMA, connect
from products import PRODUCTS
from themes import PRODUCT_RULES, match_themes, normalise

TFIDF_C = 3  # chosen by cross-validation in evaluate.py
MODEL_VERSION, RULES_VERSION = "tfidf-v1", "rules-v1"
EMBEDDING_NAME = "all-MiniLM-L6-v2"
THEME_NAMES = {label: label.lower().replace("&", "and").replace(" ", "_") for label in LABELS}


def train_model():
    train = load_data()[0]
    truth = train[LABELS].to_numpy()
    probabilities = cross_val_predict(tfidf(TFIDF_C), train.text, truth, groups=train.app_name,
                                      cv=GroupKFold(5), method="predict_proba")
    return tfidf(TFIDF_C).fit(train.text, truth), best_cutoffs(truth, probabilities)


def label_reviews(reviews: pd.DataFrame, trained, rules: dict) -> list[tuple]:
    """Return (feedback_id, theme, version, confidence) for every label that applies."""
    model, cutoffs = trained
    probabilities = model.predict_proba(reviews.body.map(normalise))
    rows = [(reviews.feedback_id[i], THEME_NAMES[LABELS[j]], MODEL_VERSION, float(p[j]))
            for i, p in enumerate(probabilities) for j in range(len(LABELS)) if p[j] >= cutoffs[j]]
    # A rule either matches or not, so its confidence is always 1.
    return rows + [(review.feedback_id, theme, RULES_VERSION, 1.0) for review in reviews.itertuples()
                   for theme, hit in match_themes(review.body, rules).items() if hit]


def save_labels(conn, reviews: pd.DataFrame, rows: list[tuple]) -> None:
    with conn.cursor() as cur:
        cur.executemany("INSERT INTO themes (name) VALUES (%s) ON CONFLICT DO NOTHING",
                        [(name,) for name in dict.fromkeys(
                            [*THEME_NAMES.values(), *(t for rules in PRODUCT_RULES.values() for t in rules)])])
        theme_ids = dict(cur.execute("SELECT name, theme_id FROM themes").fetchall())
        cur.execute("DELETE FROM feedback_themes WHERE feedback_id = ANY(%s) AND model_version = ANY(%s)",
                    (list(reviews.feedback_id), [MODEL_VERSION, RULES_VERSION]))
        with cur.copy("COPY feedback_themes (feedback_id, theme_id, model_version, confidence)"
                      " FROM STDIN") as copy:
            for feedback_id, theme, version, confidence in rows:
                copy.write_row((feedback_id, theme_ids[theme], version, confidence))


def save_embeddings(conn, reviews: pd.DataFrame, model_name: str) -> int:
    """Embed the original text of new reviews. Returns how many were added."""
    done = {row[0] for row in conn.execute(
        "SELECT feedback_id FROM feedback_embeddings WHERE model_name = %s", (EMBEDDING_NAME,))}
    new = reviews[~reviews.feedback_id.isin(done)]
    if new.empty:
        return 0
    from sentence_transformers import SentenceTransformer  # slow import, so only when needed

    vectors = SentenceTransformer(model_name).encode(
        list(new.body), batch_size=64, normalize_embeddings=True, show_progress_bar=True)
    with conn.cursor() as cur, cur.copy(
            "COPY feedback_embeddings (feedback_id, model_name, embedding) FROM STDIN") as copy:
        for feedback_id, vector in zip(new.feedback_id, vectors):
            copy.write_row((feedback_id, EMBEDDING_NAME, str(vector.tolist())))
    return len(new)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--product", choices=PRODUCTS, help="default: every app")
    parser.add_argument("--skip-embeddings", action="store_true")
    parser.add_argument("--model", default=f"sentence-transformers/{EMBEDDING_NAME}")
    args = parser.parse_args()

    trained = train_model()
    for product in [args.product] if args.product else PRODUCTS:
        with connect() as conn:  # one transaction per app: if anything fails, nothing is saved for it
            conn.execute(SCHEMA.read_text(encoding="utf-8"))
            reviews = pd.DataFrame(conn.execute(
                """SELECT feedback_id, body FROM feedback JOIN products p USING (product_id)
                   WHERE p.name = %s AND body IS NOT NULL ORDER BY feedback_id""",
                (product,)).fetchall(), columns=["feedback_id", "body"])
            if reviews.empty:
                print(f"{product}: no reviews. Run load.py first.")
                continue
            rows = label_reviews(reviews, trained, PRODUCT_RULES[product])
            save_labels(conn, reviews, rows)
            embedded = 0 if args.skip_embeddings else save_embeddings(conn, reviews, args.model)
        print(f"{product}: {len(reviews):,} reviews, {len(rows):,} labels stored, {embedded:,} new embeddings")


if __name__ == "__main__":
    main()
