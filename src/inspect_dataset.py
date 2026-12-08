"""Phase 1: Inspect the Zomato Restaurant Recommendation Dataset structure."""

from pathlib import Path
import pandas as pd
from datasets import load_dataset


def main() -> None:
    print("Loading ManikaSaini/zomato-restaurant-recommendation from HuggingFace...")
    ds = load_dataset("ManikaSaini/zomato-restaurant-recommendation", split="train")
    df = ds.to_pandas()

    raw_path = Path("data/zomato_raw.parquet")
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(raw_path, index=False)
    print(f"Saved raw dataset to {raw_path} ({len(df)} rows, {len(df.columns)} columns)\n")

    print("=== COLUMNS & DTYPES ===")
    for col in df.columns:
        nulls = int(df[col].isna().sum())
        print(f"  {col!r:35s} | dtype={str(df[col].dtype):10s} | nulls={nulls}")

    print("\n=== SAMPLE ROW (first non-null reviews_list) ===")
    non_empty = df[df["reviews_list"].notna() & (df["reviews_list"].astype(str) != "[]")]
    sample = non_empty.iloc[0] if len(non_empty) > 0 else df.iloc[0]
    for col in df.columns:
        val = str(sample[col])
        if len(val) > 200:
            val = val[:200] + "..."
        print(f"  {col}: {val}")


if __name__ == "__main__":
    main()
