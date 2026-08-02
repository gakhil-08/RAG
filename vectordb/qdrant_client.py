"""In-memory Qdrant vector store for the RAG Explainer Bot."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from uuid import uuid4

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

import config

_client: QdrantClient | None = None


def get_client() -> QdrantClient:
    """Return a singleton in-memory Qdrant client."""
    global _client
    if _client is None:
        _client = QdrantClient(location=":memory:")
    return _client


def init_collection(recreate: bool = False) -> None:
    """Create the rag_explainer collection if it does not exist."""
    client = get_client()
    collections = {c.name for c in client.get_collections().collections}

    if config.QDRANT_COLLECTION in collections:
        if recreate:
            client.delete_collection(config.QDRANT_COLLECTION)
        else:
            return

    client.create_collection(
        collection_name=config.QDRANT_COLLECTION,
        vectors_config=VectorParams(
            size=config.EMBEDDING_DIM,
            distance=Distance.COSINE,
        ),
    )


def upsert_chunks(chunks: List[Dict[str, Any]], vectors: np.ndarray) -> List[str]:
    """
    Store chunked passages with embeddings.

    Each chunk dict must have 'text' and 'metadata' keys.
    Returns the list of point IDs assigned.
    """
    if len(chunks) != len(vectors):
        raise ValueError("chunks and vectors must have the same length")

    client = get_client()
    init_collection()

    point_ids: List[str] = []
    points: List[PointStruct] = []

    for chunk, vector in zip(chunks, vectors):
        point_id = str(uuid4())
        point_ids.append(point_id)
        points.append(
            PointStruct(
                id=point_id,
                vector=vector.tolist(),
                payload={
                    "text": chunk["text"],
                    **chunk.get("metadata", {}),
                },
            )
        )

    client.upsert(collection_name=config.QDRANT_COLLECTION, points=points)
    return point_ids


def vector_search(
    query_vector: np.ndarray,
    top_k: int = config.VECTOR_TOP_K,
) -> List[Dict[str, Any]]:
    """Cosine similarity search; returns hits with score and payload."""
    client = get_client()
    init_collection()

    response = client.query_points(
        collection_name=config.QDRANT_COLLECTION,
        query=query_vector.tolist(),
        limit=top_k,
        with_payload=True,
    )

    results: List[Dict[str, Any]] = []
    for hit in response.points:
        payload = hit.payload or {}
        results.append(
            {
                "id": str(hit.id),
                "text": payload.get("text", ""),
                "metadata": {
                    k: v
                    for k, v in payload.items()
                    if k != "text"
                },
                "vector_score": float(hit.score),
            }
        )
    return results


def collection_count() -> int:
    """Return number of points in the collection."""
    client = get_client()
    init_collection()
    info = client.get_collection(config.QDRANT_COLLECTION)
    return info.points_count
