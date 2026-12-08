"""Unit tests for Phase 4: Retrieval."""

import pandas as pd
import pytest
from src.retrieval import resolve_restaurant


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "restaurant_id": "rest_00001",
                "name": "Mane Thindi",
                "name_normalized": "mane thindi",
                "location": "Jayanagar",
                "usable_review_count": 20,
                "votes": 100,
            },
            {
                "restaurant_id": "rest_00002",
                "name": "Bengaluru Coffee House",
                "name_normalized": "bengaluru coffee house",
                "location": "Basavanagudi",
                "usable_review_count": 15,
                "votes": 80,
            },
        ]
    )


def test_resolve_restaurant_case_and_whitespace() -> None:
    res = resolve_restaurant("  MANE   THINDI ", restaurants_df=_sample_df())
    assert res["restaurant_id"] == "rest_00001"


def test_resolve_restaurant_missing_raises() -> None:
    with pytest.raises(ValueError, match="not found"):
        resolve_restaurant("NonExistentCafe", restaurants_df=_sample_df())


def test_resolve_restaurant_wrong_location_raises() -> None:
    with pytest.raises(ValueError, match="Available locations"):
        resolve_restaurant("Mane Thindi", location="Indiranagar", restaurants_df=_sample_df())
