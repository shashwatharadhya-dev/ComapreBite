"""Unit tests for Phase 2: Review Chunking (One-Review-Per-Chunk)."""

import pandas as pd
from src.preprocessing import build_review_chunks, clean_review_text, split_long_review


def test_clean_review_text() -> None:
    assert clean_review_text("Great\x00  dosa!\n") == "Great dosa!"
    assert clean_review_text(None) == ""


def test_split_long_review_keeps_short_intact() -> None:
    short = "Crispy masala dosa and strong filter coffee."
    assert split_long_review(short) == [short]


def test_split_long_review_splits_over_limit() -> None:
    long_text = "A" * 1500
    parts = split_long_review(long_text, max_chars=1000, chunk_size=800, overlap=100)
    assert len(parts) == 2
    assert len(parts[0]) == 800


def test_build_review_chunks_preserves_metadata_and_drops_empty() -> None:
    df = pd.DataFrame(
        [
            {
                "review_id": "rest_00001_rev_001",
                "restaurant_id": "rest_00001",
                "restaurant_name": "Mane Thindi",
                "name_normalized": "mane thindi",
                "location": "Jayanagar",
                "review_rating": 4.5,
                "review_text": "Great breakfast spot!",
            },
            {
                "review_id": "rest_00001_rev_002",
                "restaurant_id": "rest_00001",
                "restaurant_name": "Mane Thindi",
                "name_normalized": "mane thindi",
                "location": "Jayanagar",
                "review_rating": 4.0,
                "review_text": None,
            },
        ]
    )
    chunks = build_review_chunks(df)
    assert len(chunks) == 1
    assert chunks.iloc[0]["chunk_id"] == "rest_00001_rev_001_chunk_0"
    assert chunks.iloc[0]["restaurant_id"] == "rest_00001"
    assert chunks.iloc[0]["review_rating"] == 4.5
