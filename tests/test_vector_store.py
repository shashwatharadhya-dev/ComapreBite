"""Unit tests for Phase 3: Embeddings and Vector Store."""

from src.embeddings import EMBEDDING_DIM, EmbeddingGenerator


def test_embed_texts_ignores_empty_inputs() -> None:
    gen = EmbeddingGenerator()
    assert gen.embed_texts(["", "   "]) == []


def test_embedding_dim_constant() -> None:
    assert EMBEDDING_DIM == 384
