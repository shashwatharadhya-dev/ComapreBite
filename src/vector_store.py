"""Phase 3: Persistent ChromaDB Vector Store for CompareBite."""

from pathlib import Path
from typing import Any, Dict, List, Optional
import pandas as pd

from src.embeddings import EmbeddingGenerator


CHROMA_DIR = Path("data/Chroma")
COLLECTION_NAME = "comparebite_reviews"
CHUNKS_PARQUET_PATH = Path("data/processed/review_chunks.parquet")


def get_chroma_collection(
    persist_dir: Path = CHROMA_DIR,
    collection_name: str = COLLECTION_NAME,
):
    """Initialize persistent ChromaDB client and return the cosine-similarity collection."""
    import chromadb

    persist_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(persist_dir))
    return client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )


def ingest_chunks_to_chroma(
    chunks_path: Path = CHUNKS_PARQUET_PATH,
    persist_dir: Path = CHROMA_DIR,
    collection_name: str = COLLECTION_NAME,
    batch_size: int = 256,
    limit: Optional[int] = None,
) -> int:
    """Embed review chunks in batches and upsert into persistent ChromaDB."""
    if not chunks_path.exists():
        raise FileNotFoundError(
            f"Missing {chunks_path}. Run Phase 2 (`python -m src.preprocessing`) first."
        )

    df = pd.read_parquet(chunks_path)
    if limit is not None:
        df = df.head(limit)

    embedder = EmbeddingGenerator()
    collection = get_chroma_collection(persist_dir=persist_dir, collection_name=collection_name)

    total_upserted = 0
    for start in range(0, len(df), batch_size):
        batch = df.iloc[start : start + batch_size]
        texts = batch["chunk_text"].astype(str).tolist()
        embeddings = embedder.embed_texts(texts, batch_size=batch_size)

        ids: List[str] = batch["chunk_id"].astype(str).tolist()
        metadatas: List[Dict[str, Any]] = []
        for row in batch.itertuples(index=False):
            metadatas.append(
                {
                    "restaurant_id": str(row.restaurant_id),
                    "restaurant_name": str(row.restaurant_name),
                    "name_normalized": str(row.name_normalized),
                    "location": "" if pd.isna(row.location) else str(row.location),
                    "review_id": str(row.review_id),
                    "review_rating": -1.0 if pd.isna(row.review_rating) else float(row.review_rating),
                    "chunk_index": int(row.chunk_index),
                }
            )

        collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        total_upserted += len(ids)
        print(f"Upserted {total_upserted}/{len(df)} chunks...")

    return total_upserted


if __name__ == "__main__":
    count = ingest_chunks_to_chroma()
    print(f"Phase 3 ingestion complete: {count} chunks stored in {CHROMA_DIR}/{COLLECTION_NAME}")
