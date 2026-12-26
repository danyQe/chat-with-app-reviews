"""One adapter per source. Each turns its file into the shared columns below.

To add a source, write a function returning these columns and register it in ADAPTERS.
Adapters only rename and convert; all checking happens in cleaning.py.
"""
from dataclasses import dataclass
from typing import Callable

import pandas as pd

SHARED_COLUMNS = ["product", "created_on", "rating", "body", "metadata"]


@dataclass(frozen=True)
class Adapter:
    name: str
    url: str
    licence: str
    language: str
    rating_min: float
    rating_max: float
    length_limit: int | None  # texts ending near this length may be cut off
    read: Callable[[pd.DataFrame], pd.DataFrame]
    required: tuple[str, ...]


def _google_play(raw: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "product": raw["app"],
            "created_on": raw["review_date"],
            "rating": raw["rating"],
            "body": raw["review_text"],
            "metadata": [{"helpful_count": h} for h in raw["helpful_count"]],
        }
    )


ADAPTERS = {
    "google_play": Adapter(
        name="google_play",
        url="https://www.kaggle.com/datasets/dmytrobuhai/play-market-2025-1m-reviews-500-titles",
        licence="MIT; author states not intended for commercial use",
        language="en",
        rating_min=1,
        rating_max=5,
        length_limit=500,
        read=_google_play,
        required=("app", "review_date", "rating", "helpful_count", "review_text"),
    ),
}
