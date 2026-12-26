"""Compare TF-IDF with sentence embeddings, and score the keyword rules.

Usage: python src/evaluate.py [--skip-embeddings] [--model NAME_OR_FOLDER]

Both models train on the corpus without Workday and Dasher. Every setting is chosen on that
training data, so the test labels are used only for the final scores.
Writes reports/evaluation.md and reports/theme_quality.json (shown in the dashboard). Neither
contains review text. With --skip-embeddings the report goes to its own file, so a quick run never
replaces the full comparison.
"""
import argparse
import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_curve, precision_score, recall_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline

from themes import RULES, match_themes, normalise

# scikit-learn 1.10 renames C to alpha, which older supported versions don't have.
warnings.filterwarnings("ignore", message="'C' was deprecated", category=FutureWarning)

ROOT = Path(__file__).parent.parent
DATA = ROOT / "data"
HELD_OUT = ["Workday", "DoorDash - Dasher"]
LABELS = ["usability", "performance", "user interface", "stability & reliability",
          "Enhancement Requests", "External Issues", "not related ux"]
SHARED = {"performance": "performance", "user_interface": "user interface",
          "enhancement_requests": "Enhancement Requests", "external_issues": "External Issues"}
C_VALUES = [0.1, 0.3, 1, 3, 10, 30]
BOOTSTRAPS = 2000


def load_data():
    """Return training rows, corpus Workday and Dasher rows, and the 200 hand-labelled reviews."""
    corpus = pd.read_excel(DATA / "UX_App_Reviews_Annotated_Corpus.xlsx")
    corpus["text"] = corpus["review_text"].astype(str).map(normalise)
    train = corpus[~corpus.app_name.isin(HELD_OUT)].reset_index(drop=True)
    workday, dasher = (corpus[corpus.app_name == app].reset_index(drop=True) for app in HELD_OUT)

    own = pd.read_excel(DATA / "labels" / "workday_labels_v1.xlsx", sheet_name="Labels")
    groups = pd.read_csv(DATA / "labels" / "workday_label_sample_groups.csv")
    own = own.merge(groups, on="feedback_id", how="left", validate="one_to_one")
    if own.sample_group.isna().any() or not (own.done == 1).all():
        raise ValueError("Some labelled reviews are unfinished or have no sample group")
    names = [*RULES, *SHARED]
    own[names] = own[names].fillna(0).astype(int)
    own["review_text"] = own["review_text"].astype(str)
    own["text"] = own["review_text"].map(normalise)

    leaked = set(train.text) & (set(workday.text) | set(dasher.text) | set(own.text))
    if leaked:
        raise ValueError(f"{len(leaked)} test reviews are also in the training data")
    return train, workday, dasher, own


def embed(texts: list[str], model_name: str) -> np.ndarray:
    """Embed on this computer. Results are cached in data/cache, which Git ignores."""
    key = hashlib.sha256("\n".join([model_name, *texts]).encode()).hexdigest()[:16]
    path = DATA / "cache" / f"embeddings-{key}.npy"
    if path.exists():
        return np.load(path)
    from sentence_transformers import SentenceTransformer  # slow import, so only when needed

    vectors = SentenceTransformer(model_name).encode(
        texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True)
    path.parent.mkdir(exist_ok=True)
    np.save(path, vectors)
    return vectors


def classifier(c: float) -> OneVsRestClassifier:
    return OneVsRestClassifier(LogisticRegression(C=c, max_iter=5000, class_weight="balanced"))


def tfidf(c: float):
    return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True),
                         classifier(c))


def macro(truth, predicted) -> float:
    return f1_score(truth, predicted, average="macro", zero_division=0)


def best_cutoffs(truth: np.ndarray, probabilities: np.ndarray) -> np.ndarray:
    """Return the probability cut-off with the highest F1 for each label."""
    cutoffs = []
    for j in range(truth.shape[1]):
        precision, recall, values = precision_recall_curve(truth[:, j], probabilities[:, j])
        f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
        cutoffs.append(values[f1[:-1].argmax()])
    return np.array(cutoffs)


def choose_settings(build, x, train: pd.DataFrame) -> tuple[float, np.ndarray, float, float]:
    """Pick C and the cut-offs on training apps the model has not seen in that fold.

    Returns C, the cut-offs, and macro F1 with a 0.5 cut-off and with the chosen ones.
    """
    truth, results = train[LABELS].to_numpy(), []
    for c in C_VALUES:
        probabilities = cross_val_predict(build(c), x, truth, groups=train.app_name,
                                          cv=GroupKFold(5), method="predict_proba")
        cutoffs = best_cutoffs(truth, probabilities)
        results.append((c, cutoffs, macro(truth, probabilities >= 0.5),
                        macro(truth, probabilities >= cutoffs)))
        print(f"  C={c}: macro F1 {results[-1][3]:.3f}")
    return max(results, key=lambda result: result[3])


def comparison(truth, chosen: dict, at_half: dict) -> str:
    lines = ["With a fixed 0.5 cut-off, macro F1: "
             + ", ".join(f"{m} {macro(truth, p):.2f}" for m, p in at_half.items()) + "."]
    if len(chosen) == 2:
        lines.insert(0, "Embeddings minus TF-IDF, macro F1: "
                     + difference(truth, *chosen.values()) + ".")
    return "\n\n".join(lines)


def difference(truth, a, b) -> str:
    """Macro F1 of b minus a, with a 95% interval from resampling the test reviews."""
    truth, rng = np.asarray(truth), np.random.default_rng(0)
    samples = (rng.integers(0, len(truth), len(truth)) for _ in range(BOOTSTRAPS))
    low, high = np.percentile([macro(truth[i], b[i]) - macro(truth[i], a[i]) for i in samples],
                              [2.5, 97.5])
    return f"{macro(truth, b) - macro(truth, a):+.2f} (95% interval {low:+.2f} to {high:+.2f})"


def f1_table(truth: pd.DataFrame, predictions: dict[str, np.ndarray]) -> str:
    lines = ["| Label | Examples | " + " | ".join(f"{m} F1" for m in predictions) + " |",
             "| --- |" + " ---: |" * (len(predictions) + 1)]
    scores = {m: f1_score(truth, p, average=None, zero_division=0) for m, p in predictions.items()}
    for i, label in enumerate(truth.columns):
        cells = " | ".join(f"{s[i]:.2f}" for s in scores.values())
        lines.append(f"| {label} | {truth[label].sum()} | {cells} |")
    lines.append("| Macro average | | " + " | ".join(f"{s.mean():.2f}" for s in scores.values()) + " |")
    return "\n".join(lines)


def rules_table(truth: pd.DataFrame, predicted: pd.DataFrame) -> str:
    lines = ["| Theme | Examples | Precision | Recall | F1 |", "| --- | ---: | ---: | ---: | ---: |"]
    scores = [f(truth, predicted, average=None, zero_division=0)
              for f in (precision_score, recall_score, f1_score)]
    for i, theme in enumerate(truth.columns):
        cells = " | ".join(f"{s[i]:.2f}" for s in scores)
        lines.append(f"| {theme} | {truth[theme].sum()} | {cells} |")
    lines.append(f"| Macro average | | | | {scores[2].mean():.2f} |")
    return "\n".join(lines)


def theme_quality(truth: pd.DataFrame, predicted, test_set: str) -> dict[str, dict]:
    """Return precision, recall and the number of examples per theme, for the dashboard."""
    precision, recall = (f(truth, predicted, average=None, zero_division=0)
                         for f in (precision_score, recall_score))
    return {theme.lower().replace("&", "and").replace(" ", "_"): {
                "precision": round(float(precision[i]), 3), "recall": round(float(recall[i]), 3),
                "examples": int(truth[theme].sum()), "tested_on": test_set}
            for i, theme in enumerate(truth.columns)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--skip-embeddings", action="store_true", help="run TF-IDF and rules only")
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    args = parser.parse_args()

    train, workday, dasher, own = load_data()
    print(f"train {len(train):,} reviews from {train.app_name.nunique()} apps, "
          f"test {len(workday)} corpus + {len(own)} own")

    # name -> (model factory, features of the training, Workday, own and Dasher reviews)
    setups = {"TF-IDF": (tfidf, *(d.text for d in (train, workday, own, dasher)))}
    if not args.skip_embeddings:
        vectors = embed([*train.text, *workday.text, *own.text], args.model)
        setups["Embeddings"] = (
            classifier, *np.split(vectors, [len(train), len(train) + len(workday)]),
            embed([*dasher.text], args.model))

    on_dasher, dasher_at_half = {}, {}
    settings, on_corpus, corpus_at_half, on_own, own_at_half = [], {}, {}, {}, {}
    shared_columns = [LABELS.index(label) for label in SHARED.values()]
    for name, (build, x_train, x_corpus, x_own, x_dasher) in setups.items():
        print(name)
        c, cutoffs, half_score, score = choose_settings(build, x_train, train)
        model = build(c).fit(x_train, train[LABELS].to_numpy())
        settings.append(f"| {name} | {c} | {', '.join(f'{v:.2f}' for v in cutoffs)} "
                        f"| {half_score:.2f} | {score:.2f} |")
        corpus_p, own_p = model.predict_proba(x_corpus), model.predict_proba(x_own)
        on_corpus[name], corpus_at_half[name] = corpus_p >= cutoffs, corpus_p >= 0.5
        dasher_p = model.predict_proba(x_dasher)
        on_dasher[name], dasher_at_half[name] = dasher_p >= cutoffs, dasher_p >= 0.5
        on_own[name] = (own_p >= cutoffs)[:, shared_columns]
        own_at_half[name] = (own_p >= 0.5)[:, shared_columns]

    report = [
        "# Classifier evaluation",
        f"Trained on {len(train):,} corpus reviews from {train.app_name.nunique()} apps, without "
        "Workday and Dasher. F1 runs from 0 to 1. Labels with few examples have unreliable scores.",
        "## Settings chosen on the training data",
        "| Model | C | Cut-offs, in label order | Macro F1 with 0.5 cut-off | Macro F1 with these |\n"
        "| --- | ---: | --- | ---: | ---: |\n" + "\n".join(settings),
        "Both F1 columns are for training apps left out of each fold.",
        f"## General labels: {len(workday)} Workday reviews from the corpus",
        f1_table(workday[LABELS], on_corpus),
        comparison(workday[LABELS], on_corpus, corpus_at_half),
        f"## General labels: {len(dasher)} DoorDash Dasher reviews from the corpus",
        f1_table(dasher[LABELS], on_dasher),
        comparison(dasher[LABELS], on_dasher, dasher_at_half),
    ]

    is_random = (own.sample_group == "random").to_numpy()
    subsets = [("random", is_random), ("targeted", ~is_random)]
    for title, mask in subsets:
        truth = own.loc[mask, list(SHARED)]
        chosen, at_half = ({m: p[mask] for m, p in d.items()} for d in (on_own, own_at_half))
        report += [f"## Shared labels: {mask.sum()} own {title} reviews",
                   f1_table(truth, chosen), comparison(truth, chosen, at_half)]

    matched = pd.DataFrame([match_themes(text) for text in own.review_text])
    for title, mask in subsets:
        report += [f"## Workday themes, keyword rules: {mask.sum()} own {title} reviews",
                   rules_table(own.loc[mask, list(RULES)], matched.loc[mask, list(RULES)])]
    report.append("Targeted reviews were found by keyword, so rules look better on them than they are.")
    report.append("The rules for Dasher and Okta Verify, and every label on Okta Verify, are untested: "
                  "no hand-labelled reviews exist for them.")

    # What classify.py uses: TF-IDF for general labels, rules for Workday themes. Own random reviews
    # replace the corpus scores where both exist, because they show how common a theme really is.
    own_set = f"{is_random.sum()} random Workday reviews labelled by hand"
    quality = {"DoorDash - Dasher": theme_quality(
        dasher[LABELS], on_dasher["TF-IDF"], f"{len(dasher)} labelled Dasher reviews")}
    quality["Workday"] = {
        **theme_quality(workday[LABELS], on_corpus["TF-IDF"], f"{len(workday)} labelled Workday reviews"),
        **theme_quality(own.loc[is_random, list(SHARED)], on_own["TF-IDF"][is_random], own_set),
        **theme_quality(own.loc[is_random, list(RULES)], matched.loc[is_random, list(RULES)], own_set)}
    (ROOT / "reports" / "theme_quality.json").write_text(json.dumps(quality, indent=2) + "\n", encoding="utf-8")

    text = "\n\n".join(report) + "\n"
    name = "evaluation_tfidf_only.md" if args.skip_embeddings else "evaluation.md"
    (ROOT / "reports" / name).write_text(text, encoding="utf-8")
    print("\n" + text)


if __name__ == "__main__":
    main()
