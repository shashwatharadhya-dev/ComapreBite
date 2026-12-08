"""Phase 1: Data Loading, Inspection, and Cleaning for CompareBite."""

import ast
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd


RAW_CSV_PATH = Path("data/raw/zomato.csv")
RAW_PARQUET_PATH = Path("data/zomato_raw.parquet")
PROCESSED_DIR = Path("data/processed")
RESTAURANTS_CSV = PROCESSED_DIR / "restaurants_cleaned.csv"
REVIEWS_CSV = PROCESSED_DIR / "reviews_cleaned.csv"
SUMMARY_JSON = PROCESSED_DIR / "dataset_summary.json"
REPORT_TXT = PROCESSED_DIR / "cleaning_report.txt"


def normalize_name(name: Any) -> str:
    """Normalize a restaurant name for consistent matching."""
    if not isinstance(name, str):
        return ""
    return re.sub(r"\s+", " ", name.strip()).lower()


def clean_rate(rate_val: Any) -> Optional[float]:
    """Parse rating string like '4.1/5' into a float in [0.0, 5.0], or None."""
    if rate_val is None or pd.isna(rate_val):
        return None
    s = str(rate_val).strip()
    if s in ("", "NEW", "-", "nan", "None"):
        return None
    match = re.search(r"(\d+(?:\.\d+)?)\s*/\s*5", s)
    if match:
        val = float(match.group(1))
        if 0.0 <= val <= 5.0:
            return val
    return None


def clean_cost(cost_val: Any) -> Optional[int]:
    """Parse approx_cost(for two people) like '1,200' into an integer, or None."""
    if cost_val is None or pd.isna(cost_val):
        return None
    s = str(cost_val).replace(",", "").strip()
    if not s or s in ("nan", "None"):
        return None
    try:
        val = int(float(s))
        return val if val >= 0 else None
    except ValueError:
        return None


def parse_reviews_list(reviews_str: Any) -> List[Tuple[Optional[float], str]]:
    """Safely parse stringified reviews_list into (rating, clean_text) tuples."""
    if reviews_str is None or pd.isna(reviews_str):
        return []
    s = str(reviews_str).strip()
    if not s or s == "[]":
        return []
    try:
        parsed = ast.literal_eval(s)
    except (ValueError, SyntaxError):
        return []
    if not isinstance(parsed, list):
        return []

    results: List[Tuple[Optional[float], str]] = []
    seen_texts = set()
    for item in parsed:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        rating_raw, text_raw = item[0], item[1]
        if not isinstance(text_raw, str):
            continue
        # Strip Zomato 'RATED\n  ' boilerplate
        text = re.sub(r"^RATED\s*", "", text_raw).strip()
        text = re.sub(r"\s+", " ", text)
        if not text:
            continue
        if text in seen_texts:
            continue
        seen_texts.add(text)

        rev_rating: Optional[float] = None
        if isinstance(rating_raw, str):
            m = re.search(r"(\d+(?:\.\d+)?)", rating_raw)
            if m:
                val = float(m.group(1))
                if 0.0 <= val <= 5.0:
                    rev_rating = val
        results.append((rev_rating, text))
    return results


def ensure_raw_csv(raw_csv: Path = RAW_CSV_PATH) -> Path:
    """Ensure data/raw/zomato.csv exists, reusing local parquet or downloading from HF."""
    if raw_csv.exists():
        return raw_csv
    raw_csv.parent.mkdir(parents=True, exist_ok=True)
    if RAW_PARQUET_PATH.exists():
        df = pd.read_parquet(RAW_PARQUET_PATH)
        df.to_csv(raw_csv, index=False, encoding="utf-8")
        return raw_csv
    from datasets import load_dataset

    ds = load_dataset("ManikaSaini/zomato-restaurant-recommendation", split="train")
    df = ds.to_pandas()
    df.to_csv(raw_csv, index=False, encoding="utf-8")
    return raw_csv


def clean_dataset(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Clean restaurant records and extract genuine customer reviews."""
    total_rows_before = len(df)
    exact_dups_before = int(df.duplicated().sum())
    missing_names_before = int(df["name"].isna().sum() + (df["name"].astype(str).str.strip() == "").sum())

    # 1. Drop exact duplicate rows
    df = df.drop_duplicates().copy()

    # 2. Clean restaurant names and drop missing names
    df["name"] = df["name"].fillna("").astype(str).apply(lambda x: re.sub(r"\s+", " ", x.strip()))
    df = df[df["name"] != ""].copy()
    df["name_normalized"] = df["name"].apply(normalize_name)

    # 3. Clean numeric & categorical fields
    df["rating"] = df["rate"].apply(clean_rate)
    df["cost_for_two"] = df["approx_cost(for two people)"].apply(clean_cost)
    df["votes"] = pd.to_numeric(df["votes"], errors="coerce").fillna(0).astype(int)

    for col in ("location", "rest_type", "cuisines", "dish_liked", "address"):
        df[col] = df[col].fillna("").astype(str).str.strip()

    # 4. Deduplicate by (name_normalized, location) keeping richest reviews_list & highest votes
    df["_reviews_len"] = df["reviews_list"].fillna("").astype(str).str.len()
    df = df.sort_values(by=["_reviews_len", "votes"], ascending=[False, False])
    df = df.drop_duplicates(subset=["name_normalized", "location"], keep="first")
    df = df.drop(columns=["_reviews_len"]).reset_index(drop=True)

    # 5. Assign deterministic restaurant_id
    df.insert(0, "restaurant_id", [f"rest_{i + 1:05d}" for i in range(len(df))])

    # 6. Extract genuine customer reviews
    review_rows: List[Dict[str, Any]] = []
    usable_counts: List[int] = []
    for _, row in df.iterrows():
        parsed_revs = parse_reviews_list(row["reviews_list"])
        usable_counts.append(len(parsed_revs))
        for idx, (rev_rating, rev_text) in enumerate(parsed_revs, start=1):
            review_rows.append(
                {
                    "review_id": f"{row['restaurant_id']}_rev_{idx:03d}",
                    "restaurant_id": row["restaurant_id"],
                    "restaurant_name": row["name"],
                    "name_normalized": row["name_normalized"],
                    "location": row["location"],
                    "review_rating": rev_rating,
                    "review_text": rev_text,
                }
            )

    df["usable_review_count"] = usable_counts

    keep_cols = [
        "restaurant_id",
        "name",
        "name_normalized",
        "location",
        "address",
        "cuisines",
        "rest_type",
        "rating",
        "votes",
        "cost_for_two",
        "dish_liked",
        "online_order",
        "book_table",
        "usable_review_count",
    ]
    restaurants_df = df[keep_cols].copy()
    reviews_df = pd.DataFrame(review_rows)

    summary = {
        "dataset_source": "https://huggingface.co/datasets/ManikaSaini/zomato-restaurant-recommendation",
        "original_filename": "zomato.csv",
        "total_rows_before": total_rows_before,
        "total_columns_before": 17,
        "exact_duplicates_before": exact_dups_before,
        "missing_names_before": missing_names_before,
        "total_rows_after": len(restaurants_df),
        "unique_restaurant_names": int(restaurants_df["name_normalized"].nunique()),
        "restaurants_with_reviews": int((restaurants_df["usable_review_count"] > 0).sum()),
        "restaurants_with_at_least_5_reviews": int((restaurants_df["usable_review_count"] >= 5).sum()),
        "total_usable_reviews": len(reviews_df),
    }
    return restaurants_df, reviews_df, summary


def main() -> None:
    raw_path = ensure_raw_csv()
    print(f"Loading raw dataset from {raw_path}...")
    raw_df = pd.read_csv(raw_path, low_memory=False)
    print(f"Raw shape: {raw_df.shape[0]} rows x {raw_df.shape[1]} columns")

    restaurants_df, reviews_df, summary = clean_dataset(raw_df)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    restaurants_df.to_csv(RESTAURANTS_CSV, index=False, encoding="utf-8")
    if len(reviews_df) > 0:
        reviews_df.to_csv(REVIEWS_CSV, index=False, encoding="utf-8")

    with open(SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    report_lines = [
        "CompareBite Phase 1 Cleaning Report",
        "===================================",
        f"Source: {summary['dataset_source']}",
        f"Rows before cleaning: {summary['total_rows_before']}",
        f"Exact duplicate rows before cleaning: {summary['exact_duplicates_before']}",
        f"Missing restaurant names before cleaning: {summary['missing_names_before']}",
        f"Unique restaurant-location records after cleaning: {summary['total_rows_after']}",
        f"Unique restaurant names: {summary['unique_restaurant_names']}",
        f"Restaurants with >= 1 usable review: {summary['restaurants_with_reviews']}",
        f"Restaurants with >= 5 usable reviews: {summary['restaurants_with_at_least_5_reviews']}",
        f"Total usable customer reviews extracted: {summary['total_usable_reviews']}",
    ]
    REPORT_TXT.write_text("\n".join(report_lines), encoding="utf-8")

    print("\n".join(report_lines))


if __name__ == "__main__":
    main()
