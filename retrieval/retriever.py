"""Hybrid retrieval: BM25 + vector search, RRF fusion, cross-encoder re-ranking."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

import config
from chunking.splitter import build_section_map, get_neighboring_sections
from embeddings.embedder import embed_documents, embed_query
from retrieval.query_understanding import prepare_query
from vectordb.qdrant_client import init_collection, upsert_chunks, vector_search


class HybridRetriever:
    """
    Two-stage retriever for the RAG Explainer demo.

    Stage 1: BM25 + dense vector search → Reciprocal Rank Fusion (top-15).
    Stage 2: Cross-encoder re-rank → top-4 for the LLM.
    """

    def __init__(self) -> None:
        self._bm25: BM25Okapi | None = None
        self._chunk_ids: List[str] = []
        self._chunks_by_id: Dict[str, Dict[str, Any]] = {}
        self._cross_encoder: CrossEncoder | None = None
        self._section_map: List[Dict[str, Any]] = []
        self._indexed = False

    @property
    def is_indexed(self) -> bool:
        return self._indexed

    def _get_cross_encoder(self) -> CrossEncoder:
        if self._cross_encoder is None:
            self._cross_encoder = CrossEncoder(config.CROSS_ENCODER_MODEL)
        return self._cross_encoder

    def index(self, chunks: List[Dict[str, Any]], recreate: bool = True) -> int:
        """Embed chunks, store in Qdrant, and build the BM25 index."""
        if not chunks:
            raise ValueError("Cannot index an empty chunk list")

        texts = [c["text"] for c in chunks]
        vectors = embed_documents(texts)

        init_collection(recreate=recreate)
        point_ids = upsert_chunks(chunks, vectors)

        tokenized = [text.lower().split() for text in texts]
        self._bm25 = BM25Okapi(tokenized)
        self._chunk_ids = point_ids
        self._chunks_by_id = {
            point_id: {"text": chunk["text"], "metadata": chunk.get("metadata", {})}
            for point_id, chunk in zip(point_ids, chunks)
        }
        self._section_map = build_section_map(chunks)
        self._indexed = True
        return len(chunks)

    def get_section_map(self) -> List[Dict[str, Any]]:
        """Return the cached ordered section map."""
        return list(self._section_map)

    def get_neighboring_sections(
        self,
        section_number: str,
        section_title: str,
        n: int,
    ) -> List[Dict[str, Any]]:
        """Delegate section-neighbor lookup to the chunking helper."""
        return get_neighboring_sections(self._section_map, section_number, section_title, n)

    def _bm25_search(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        if self._bm25 is None:
            raise RuntimeError("Retriever is not indexed. Call index() first.")

        tokens = query.lower().split()
        scores = self._bm25.get_scores(tokens)
        ranked_indices = np.argsort(scores)[::-1][:top_k]

        results: List[Dict[str, Any]] = []
        for rank, idx in enumerate(ranked_indices, start=1):
            chunk_id = self._chunk_ids[idx]
            chunk = self._chunks_by_id[chunk_id]
            results.append(
                {
                    "id": chunk_id,
                    "text": chunk["text"],
                    "metadata": chunk["metadata"],
                    "bm25_score": float(scores[idx]),
                    "bm25_rank": rank,
                }
            )
        return results

    @staticmethod
    def _reciprocal_rank_fusion(
        ranked_lists: List[List[Dict[str, Any]]],
        id_key: str = "id",
        k: int = config.RRF_K,
    ) -> List[Dict[str, Any]]:
        """Merge ranked lists with RRF; preserve per-source scores on each hit."""
        fused_scores: Dict[str, float] = {}
        hits_by_id: Dict[str, Dict[str, Any]] = {}

        for ranked in ranked_lists:
            for rank, hit in enumerate(ranked, start=1):
                hit_id = hit[id_key]
                fused_scores[hit_id] = fused_scores.get(hit_id, 0.0) + 1.0 / (k + rank)
                if hit_id not in hits_by_id:
                    hits_by_id[hit_id] = {
                        "id": hit_id,
                        "text": hit["text"],
                        "metadata": hit.get("metadata", {}),
                        "bm25_score": None,
                        "vector_score": None,
                    }
                if "bm25_score" in hit and hit["bm25_score"] is not None:
                    hits_by_id[hit_id]["bm25_score"] = hit["bm25_score"]
                if "vector_score" in hit and hit["vector_score"] is not None:
                    hits_by_id[hit_id]["vector_score"] = hit["vector_score"]

        sorted_ids = sorted(fused_scores, key=lambda i: fused_scores[i], reverse=True)
        return [
            {**hits_by_id[hit_id], "rrf_score": fused_scores[hit_id]}
            for hit_id in sorted_ids
        ]

    def retrieve(
        self,
        user_query: str,
        fusion_top_k: int = config.FUSION_TOP_K,
        rerank_top_k: int = config.RERANK_TOP_K,
        mode: str = "hybrid",
    ) -> Dict[str, Any]:
        """
        Run the hybrid or naive retrieval pipeline.

        Returns a dict with chunks and per-stage timings.
        """
        if not self._indexed:
            raise RuntimeError("Retriever is not indexed. Call index() first.")

        if mode not in {"hybrid", "naive"}:
            raise ValueError("mode must be 'hybrid' or 'naive'")

        timings = {
            "embed_seconds": 0.0,
            "bm25_seconds": 0.0,
            "vector_seconds": 0.0,
            "rerank_seconds": 0.0,
        }
        overall_start = time.perf_counter()

        if mode == "naive":
            embed_start = time.perf_counter()
            query_vector = embed_query(user_query)
            timings["embed_seconds"] = time.perf_counter() - embed_start

            vector_start = time.perf_counter()
            vector_hits = vector_search(query_vector, top_k=config.NAIVE_TOP_K)
            timings["vector_seconds"] = time.perf_counter() - vector_start

            chunks: List[Dict[str, Any]] = []
            for hit in vector_hits:
                chunks.append(
                    {
                        **hit,
                        "bm25_score": None,
                        "rrf_score": None,
                        "rerank_score": None,
                    }
                )

            return {
                "chunks": chunks,
                "timings": {
                    **timings,
                    "total_seconds": time.perf_counter() - overall_start,
                },
            }

        query = prepare_query(user_query)

        embed_start = time.perf_counter()
        query_vector = embed_query(query)
        timings["embed_seconds"] = time.perf_counter() - embed_start

        bm25_start = time.perf_counter()
        bm25_hits = self._bm25_search(query, top_k=config.BM25_TOP_K)
        timings["bm25_seconds"] = time.perf_counter() - bm25_start

        vector_start = time.perf_counter()
        vector_hits = vector_search(query_vector, top_k=config.VECTOR_TOP_K)
        timings["vector_seconds"] = time.perf_counter() - vector_start

        fused = self._reciprocal_rank_fusion([bm25_hits, vector_hits])
        candidates = fused[:fusion_top_k]
        if not candidates:
            return {
                "chunks": [],
                "timings": {
                    **timings,
                    "total_seconds": time.perf_counter() - overall_start,
                },
            }

        rerank_start = time.perf_counter()
        pairs = [(query, hit["text"]) for hit in candidates]
        rerank_scores = self._get_cross_encoder().predict(pairs)
        timings["rerank_seconds"] = time.perf_counter() - rerank_start

        for hit, score in zip(candidates, rerank_scores):
            hit["rerank_score"] = float(score)

        candidates.sort(key=lambda h: h["rerank_score"], reverse=True)
        return {
            "chunks": candidates[:rerank_top_k],
            "timings": {
                **timings,
                "total_seconds": time.perf_counter() - overall_start,
            },
        }


# Module-level singleton used by app.py / streamlit
_retriever = HybridRetriever()


def get_retriever() -> HybridRetriever:
    return _retriever
