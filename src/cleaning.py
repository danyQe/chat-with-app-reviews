"""Cleaning and validation. No database code, so it is easy to test."""
import hashlib
import json
import re
from datetime import date

import pandas as pd

from adapters import Adapter

LOW_DETAIL_WORDS = 5
TRUNCATION_MARGIN = 10

EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE = re.compile(r"(?<!\d)(?:\+?\d{1,2}[ .-]?)?\(?\d{3}\)?[ .-]\d{3}[ .-]\d{4}(?!\d)")


def clean_text(value: str) -> str | None:
    """Collapse whitespace and mask emails and phone numbers. Names are not detected."""
    text = re.sub(r"\s+", " ", value.replace("\x00", "")).strip()
    text = PHONE.sub("[phone]", EMAIL.sub("[email]", text))
    return text or None


def digest(*parts: object) -> str:
    return hashlib.sha256(json.dumps(parts, default=str).encode()).hexdigest()


def clean(raw: pd.DataFrame, adapter: Adapter, today: date | None = None):
    """Return (valid rows, quarantined rows). Every input row lands in exactly one."""
    missing = [c for c in adapter.required if c not in raw.columns]
    if missing:
        raise ValueError(f"File is missing columns for '{adapter.name}': {missing}")

    today = today or date.today()
    raw = raw.reset_index(drop=True)
    shared = adapter.read(raw)
    dates = pd.to_datetime(shared["created_on"], format="%Y-%m-%d", errors="coerce")
    ratings = pd.to_numeric(shared["rating"], errors="coerce")

    valid, rejected, seen = [], [], {}
    for i, row in enumerate(shared.itertuples(index=False)):
        product, body = row.product.strip(), clean_text(row.body)
        created, rating = dates.iloc[i], ratings.iloc[i]
        has_rating = row.rating.strip() != ""

        reasons = []
        if not product:
            reasons.append("missing_product")
        if pd.isna(created):
            reasons.append("invalid_date")
        elif created.date() > today:
            reasons.append("future_date")
        if has_rating and not (adapter.rating_min <= rating <= adapter.rating_max):
            reasons.append("invalid_rating")  # also true when rating is not a number
        if not has_rating and body is None:
            reasons.append("no_rating_or_text")

        if reasons:
            original = raw.iloc[i].to_dict()
            rejected.append(
                {"row_number": i + 1, "reasons": reasons, "raw": original,
                 "raw_hash": digest(original)}
            )
            continue

        # The source has no ID, so build one from the fields that never change.
        # helpful_count is left out because it grows. Identical reviews from different
        # people ("good", same day, same stars) are told apart by a counter.
        key = digest(adapter.name, product, created.date(), row.rating.strip(), body)
        seen[key] = seen.get(key, 0) + 1
        feedback_id = f"{adapter.name}-{digest(key, seen[key])[:16]}"

        words = len(body.split()) if body else 0
        limit = adapter.length_limit
        valid.append(
            {
                "feedback_id": feedback_id,
                "product": product,
                "created_on": created.date(),
                "rating": float(rating) if has_rating else None,
                "body": body,
                "word_count": words,
                "is_low_detail": words <= LOW_DETAIL_WORDS,
                "possibly_truncated": bool(
                    limit and body and limit - TRUNCATION_MARGIN <= len(row.body) <= limit
                ),
                "metadata": row.metadata,
            }
        )
    return valid, rejected
