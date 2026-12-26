"""TF-IDF baseline: train on 33 other apps, test on the corpus's Workday reviews.

Usage: python src/baseline.py
"""
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline

DATA = Path(__file__).parent.parent / "data"
LABELS = ["usability", "performance", "user interface", "stability & reliability",
          "Enhancement Requests", "External Issues", "not related ux"]

corpus = pd.read_excel(DATA / "UX_App_Reviews_Annotated_Corpus.xlsx")
corpus["review_text"] = corpus["review_text"].astype(str)
# Workday is the test app and Dasher is used later, so neither may be in training.
train = corpus[~corpus.app_name.isin(["Workday", "DoorDash - Dasher"])]
test = corpus[corpus.app_name == "Workday"]
model = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True),
    OneVsRestClassifier(LogisticRegression(max_iter=2000, class_weight="balanced")),
).fit(train.review_text, train[LABELS])
scores = f1_score(test[LABELS], model.predict(test.review_text), average=None)
print(f"train {len(train):,}  test {len(test):,}")
for label, score in zip(LABELS, scores):
    print(f"{label:<25} n={test[label].sum():>3}  F1={score:.2f}")
print(f"{'macro average':<25}        F1={scores.mean():.2f}")
