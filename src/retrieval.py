"""Phase 4: Metadata-Filtered Aspect-Based Retrieval for CompareBite."""

from pathlib import Path
from typing import Any, Dict, List, Optional
import pandas as pd

from src.data_loader import normalize_name
from src.embeddings import EmbeddingGenerator
from src.vector_store import CHROMA_DIR, COLLECTION_NAME


RESTAURANTS_CSV = Path("data/processed/restaurants_cleaned.csv")

ASPECT_QUERIES: Dict[str, str] = {
    "food_quality": "Taste, flavour, freshness, food quality, preparation, and popular dishes.",
    "service": "Staff behaviour, customer service, friendliness, waiting time, and order handling.",
    "ambience": "Restaurant atmosphere, cleanliness, seating, lighting, and surroundings.",
    "value_for_money": "Pricing, portion sizes, affordability, and overall value for money.",
}


def get_existing_collection(
    persist_dir: Path = CHROMA_DIR,
    collection_name: str = COLLECTION_NAME,
):
    """Open the existing persistent ChromaDB collection without recreating it."""
    import chromadb

    if not persist_dir.exists():
        raise FileNotFoundError(
            f"ChromaDB directory not found at {persist_dir}. Run Phase 3 ingestion first."
        )
    client = chromadb.PersistentClient(path=str(persist_dir))
    return client.get_collection(name=collection_name)


def load_restaurants_table(path: Path = RESTAURANTS_CSV) -> pd.DataFrame:
    """Load cleaned restaurant metadata."""
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run Phase 1 (`python -m src.data_loader`) first.")
    return pd.read_csv(path, low_memory=False)


def resolve_restaurant(
    name: str,
    location: Optional[str] = None,
    restaurants_df: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Resolve a restaurant name (and optional location) to its dataset record."""
    df = restaurants_df if restaurants_df is not None else load_restaurants_table()
    norm = normalize_name(name)
    if not norm:
        raise ValueError("Restaurant name cannot be empty.")

    matches = df[df["name_normalized"] == norm]
    if len(matches) == 0:
        raise ValueError(f"Restaurant '{name}' was not found in the Zomato dataset.")

    if location:
        loc_norm = location.strip().lower()
        loc_matches = matches[matches["location"].fillna("").str.lower() == loc_norm]
        if len(loc_matches) == 0:
            available = ", ".join(matches["location"].dropna().unique().tolist())
            raise ValueError(
                f"Restaurant '{name}' was not found in '{location}'. Available locations: {available}"
            )
        matches = loc_matches

    # Pick the branch with the most usable reviews if multiple locations exist and none specified
    best = matches.sort_values(by=["usable_review_count", "votes"], ascending=[False, False]).iloc[0]
    return best.to_dict()


def search_restaurant_reviews(
    restaurant_id: str,
    query_text: str,
    top_k: int = 4,
    embedder: Optional[EmbeddingGenerator] = None,
    collection: Any = None,
) -> List[Dict[str, Any]]:
    """Perform metadata-filtered semantic search for a single restaurant."""
    emb = embedder or EmbeddingGenerator()
    col = collection or get_existing_collection()
    query_vec = emb.embed_query(query_text)
    if query_vec is None:
        return []

    results = col.query(
        query_embeddings=[query_vec],
        n_results=top_k,
        where={"restaurant_id": restaurant_id},
        include=["documents", "metadatas", "distances"],
    )

    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    dists = results.get("distances", [[]])[0]

    hits: List[Dict[str, Any]] = []
    seen_reviews = set()
    for doc, meta, dist in zip(docs, metas, dists):
        rev_id = meta.get("review_id", "")
        if rev_id in seen_reviews:
            continue
        seen_reviews.add(rev_id)
        hits.append(
            {
                "review_id": rev_id,
                "restaurant_id": meta.get("restaurant_id", ""),
                "review_rating": meta.get("review_rating"),
                "review_text": doc,
                "distance": float(dist) if dist is not None else None,
            }
        )
    return hits


def retrieve_aspect_evidence(
    restaurant_id: str,
    user_context: str = "",
    top_k_per_aspect: int = 4,
    embedder: Optional[EmbeddingGenerator] = None,
    collection: Any = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """Retrieve aspect-specific review evidence for Food, Service, Ambience, and Value."""
    emb = embedder or EmbeddingGenerator()
    col = collection or get_existing_collection()
    evidence: Dict[str, List[Dict[str, Any]]] = {}

    for aspect, base_query in ASPECT_QUERIES.items():
        query = f"{user_context.strip()} {base_query}".strip() if user_context else base_query
        evidence[aspect] = search_restaurant_reviews(
            restaurant_id=restaurant_id,
            query_text=query,
            top_k=top_k_per_aspect,
            embedder=emb,
            collection=col,
        )
    return evidence


def retrieve_comparison_evidence(
    rest_a_name: str,
    rest_b_name: str,
    user_context: str = "",
    loc_a: Optional[str] = None,
    loc_b: Optional[str] = None,
    top_k_per_aspect: int = 4,
) -> Dict[str, Any]:
    """Resolve both restaurants and retrieve independent aspect-wise evidence."""
    df = load_restaurants_table()
    meta_a = resolve_restaurant(rest_a_name, location=loc_a, restaurants_df=df)
    meta_b = resolve_restaurant(rest_b_name, location=loc_b, restaurants_df=df)

    if meta_a["restaurant_id"] == meta_b["restaurant_id"]:
        raise ValueError("Please select two different restaurants to compare.")

    embedder = EmbeddingGenerator()
    collection = get_existing_collection()

    return {
        "restaurant_a": {
            "metadata": meta_a,
            "evidence": retrieve_aspect_evidence(
                meta_a["restaurant_id"], user_context, top_k_per_aspect, embedder, collection
            ),
        },
        "restaurant_b": {
            "metadata": meta_b,
            "evidence": retrieve_aspect_evidence(
                meta_b["restaurant_id"], user_context, top_k_per_aspect, embedder, collection
            ),
        },
    }
