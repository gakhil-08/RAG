"""CLI entry point for the RAG Explainer Bot."""

from __future__ import annotations

import argparse
from typing import Any, Dict, List

import config
from chunking.splitter import chunk_document
from generation.llm import answer_question
from ingestion.loaders import load_knowledge_base
from followups import get_followup_questions
from retrieval.retriever import get_retriever
from vectordb.qdrant_client import collection_count


def _load_and_chunk_documents() -> List[Dict[str, Any]]:
    documents = load_knowledge_base(config.KNOWLEDGE_BASE_PATH)
    chunks: List[Dict[str, Any]] = []
    for document in documents:
        chunks.extend(chunk_document(document))
    return chunks


def _ensure_indexed() -> int:
    retriever = get_retriever()
    if retriever.is_indexed and collection_count() > 0:
        return 0

    chunks = _load_and_chunk_documents()
    indexed_count = retriever.index(chunks)
    print(
        f"Indexed {indexed_count} chunks into {config.QDRANT_COLLECTION} "
        f"(fusion_top_k={config.FUSION_TOP_K}, rerank_top_k={config.RERANK_TOP_K}, "
        f"bm25_top_k={config.BM25_TOP_K}, vector_top_k={config.VECTOR_TOP_K})."
    )
    return indexed_count


def ingest_command() -> None:
    chunks = _load_and_chunk_documents()
    indexed_count = get_retriever().index(chunks)
    print(
        f"Generated {len(chunks)} chunks and indexed {indexed_count} chunks "
        f"in {config.QDRANT_COLLECTION}."
    )


def _format_section_label(metadata: Dict[str, Any]) -> str:
    number = metadata.get("section_number", "")
    title = metadata.get("section_title", "Unknown section")
    if number:
        return f"§{number} {title}"
    return title


def query_command(user_query: str, mode: str = "hybrid") -> None:
    _ensure_indexed()
    retriever = get_retriever()
    retrieval_result = retriever.retrieve(user_query, mode=mode)
    retrieved_chunks = retrieval_result["chunks"]
    retrieval_timings = retrieval_result["timings"]
    answer, generation_seconds = answer_question(user_query, retrieved_chunks)
    followups = get_followup_questions(
        retrieved_chunks=retrieved_chunks,
        section_map=retriever.get_section_map(),
        user_question=user_query,
        assistant_answer=answer,
    )

    print("\nAnswer:\n")
    print(answer)
    print("\nTimings:\n")
    for key, value in retrieval_timings.items():
        print(f"{key}: {value:.4f}s")
    print(f"generation_seconds: {generation_seconds:.4f}s")
    print("\nRetrieved chunks:\n")
    for idx, chunk in enumerate(retrieved_chunks, start=1):
        label = _format_section_label(chunk.get("metadata", {}))
        print(
            f"{idx}. {label} | "
            f"bm25={chunk.get('bm25_score')} | "
            f"vector={chunk.get('vector_score')} | "
            f"rrf={chunk.get('rrf_score')} | "
            f"rerank={chunk.get('rerank_score')}"
        )
    print("\nSuggested follow-ups:\n")
    for idx, followup in enumerate(followups, start=1):
        print(f"{idx}. {followup}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="RAG Explainer Bot CLI")
    parser.add_argument("--ingest", action="store_true", help="Load, chunk, and index the knowledge base")
    parser.add_argument("--query", type=str, help="Ask a question against the indexed knowledge base")
    parser.add_argument("--mode", choices=("hybrid", "naive"), default="hybrid", help="Retrieval mode for --query")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.ingest:
        ingest_command()
        return

    if args.query:
        query_command(args.query, mode=args.mode)
        return

    parser.print_help()


if __name__ == "__main__":
    main()