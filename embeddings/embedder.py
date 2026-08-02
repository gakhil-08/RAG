"""Embedding model wrapper (BAAI/bge-small-en-v1.5)."""

from __future__ import annotations

from typing import List, Sequence, Union

import numpy as np
from sentence_transformers import SentenceTransformer

import config

_embedder: SentenceTransformer | None = None


def get_embedder() -> SentenceTransformer:
    """Lazy-load the sentence-transformer model."""
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(config.EMBEDDING_MODEL)
    return _embedder


def embed_documents(texts: Sequence[str]) -> np.ndarray:
    """Embed document/chunk texts (no query prefix)."""
    if not texts:
        return np.empty((0, config.EMBEDDING_DIM), dtype=np.float32)
    model = get_embedder()
    vectors = model.encode(
        list(texts),
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return np.asarray(vectors, dtype=np.float32)


def embed_query(query: str) -> np.ndarray:
    """Embed a user query with the BGE retrieval prefix."""
    prefixed = f"{config.BGE_QUERY_PREFIX}{query}"
    model = get_embedder()
    vector = model.encode(
        prefixed,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return np.asarray(vector, dtype=np.float32)


def embed_queries(queries: Sequence[str]) -> np.ndarray:
    """Embed multiple queries."""
    prefixed = [f"{config.BGE_QUERY_PREFIX}{q}" for q in queries]
    model = get_embedder()
    vectors = model.encode(
        prefixed,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return np.asarray(vectors, dtype=np.float32)
