"""Phase 2: Review Chunking (One-Review-Per-Chunk) for CompareBite."""

import re
from pathlib import Path
from typing import Any, Dict, List
import pandas as pd


REVIEWS_CSV_PATH = Path("data/processed/reviews_cleaned.csv")
CHUNKS_PARQUET_PATH = Path("data/processed/review_chunks.parquet")
MAX_REVIEW_CHARS = 1000
FALLBACK_CHUNK_SIZE = 800
FALLBACK_OVERLAP = 100


def clean_review_text(text: Any) -> str:
    """Clean control characters and normalize whitespace in review text."""
    if not isinstance(text, str):
        return ""
    # Remove ASCII control chars and collapse whitespace
    cleaned = re.sub(r"[\x00-\x1f\x7f]+", " ", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def split_long_review(
    text: str,
    max_chars: int = MAX_REVIEW_CHARS,
    chunk_size: int = FALLBACK_CHUNK_SIZE,
    overlap: int = FALLBACK_OVERLAP,
) -> List[str]:
    """Keep reviews <= max_chars as a single chunk; split longer reviews with overlap."""
    if len(text) <= max_chars:
        return [text]
    chunks: List[str] = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = end - overlap
    return [c for c in chunks if c]


def build_review_chunks(reviews_df: pd.DataFrame) -> pd.DataFrame:
    """Convert cleaned reviews into traceable chunks using one-review-per-chunk."""
    records: List[Dict[str, Any]] = []
    for row in reviews_df.itertuples(index=False):
        text = clean_review_text(row.review_text)
        if not text:
            continue
        pieces = split_long_review(text)
        for idx, piece in enumerate(pieces):
            records.append(
                {
                    "chunk_id": f"{row.review_id}_chunk_{idx}",
                    "review_id": row.review_id,
                    "restaurant_id": row.restaurant_id,
                    "restaurant_name": row.restaurant_name,
                    "name_normalized": row.name_normalized,
                    "location": "" if pd.isna(row.location) else str(row.location),
                    "review_rating": None if pd.isna(row.review_rating) else float(row.review_rating),
                    "chunk_index": idx,
                    "chunk_text": piece,
                }
            )
    return pd.DataFrame(records)


def main() -> None:
    if not REVIEWS_CSV_PATH.exists():
        raise FileNotFoundError(f"Missing {REVIEWS_CSV_PATH}. Run Phase 1 (`python -m src.data_loader`) first.")
    reviews_df = pd.read_csv(REVIEWS_CSV_PATH, low_memory=False)
    chunks_df = build_review_chunks(reviews_df)
    CHUNKS_PARQUET_PATH.parent.mkdir(parents=True, exist_ok=True)
    chunks_df.to_parquet(CHUNKS_PARQUET_PATH, index=False)
    print(f"Saved {len(chunks_df)} chunks from {len(reviews_df)} reviews to {CHUNKS_PARQUET_PATH}")
    print(f"Unique restaurants in chunks: {chunks_df['restaurant_id'].nunique()}")


if __name__ == "__main__":
    main()
