"""Phase 3: Embedding Generation using FastEmbed (BAAI/bge-small-en-v1.5 ONNX) for CompareBite."""

from typing import Iterable, List, Optional


MODEL_NAME = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIM = 384


class EmbeddingGenerator:
    """Lazy-loaded, reusable FastEmbed ONNX CPU embedding generator."""

    def __init__(self, model_name: str = MODEL_NAME) -> None:
        self.model_name = model_name
        self._model = None

    def _get_model(self):
        if self._model is None:
            try:
                from fastembed import TextEmbedding

                self._model = TextEmbedding(model_name=self.model_name)
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to initialize FastEmbed model '{self.model_name}': {exc}"
                ) from exc
        return self._model

    def embed_texts(self, texts: Iterable[str], batch_size: int = 256) -> List[List[float]]:
        """Generate validated 384-dim embeddings for a sequence of non-empty strings."""
        cleaned = [str(t).strip() for t in texts if isinstance(t, str) and t.strip()]
        if not cleaned:
            return []

        model = self._get_model()
        vectors: List[List[float]] = []
        try:
            for vec in model.embed(cleaned, batch_size=batch_size):
                arr = vec.tolist() if hasattr(vec, "tolist") else list(vec)
                if len(arr) != EMBEDDING_DIM:
                    raise ValueError(
                        f"Expected {EMBEDDING_DIM}-dim embedding, got {len(arr)}"
                    )
                vectors.append(arr)
        except Exception as exc:
            raise RuntimeError(f"Embedding generation failed: {exc}") from exc

        if len(vectors) != len(cleaned):
            raise RuntimeError(
                f"Embedding count mismatch: expected {len(cleaned)}, got {len(vectors)}"
            )
        return vectors

    def embed_query(self, query: str) -> Optional[List[float]]:
        """Embed a single query string."""
        res = self.embed_texts([query], batch_size=1)
        return res[0] if res else None
