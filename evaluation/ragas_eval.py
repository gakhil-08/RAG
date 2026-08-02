"""Ragas-based evaluation for the RAG Explainer Bot."""

from __future__ import annotations

from typing import Any, Dict, List

import config
from chunking.splitter import chunk_document
from generation.llm import answer_question
from ingestion.loaders import load_knowledge_base
from retrieval.retriever import get_retriever
from vectordb.qdrant_client import collection_count


EVAL_SET: List[Dict[str, str]] = [
    {
        "question": "What is hybrid search?",
        "ground_truth": "Hybrid search combines BM25 keyword matching and vector similarity so the retriever can find both exact terms and semantically related passages.",
    },
    {
        "question": "Why does naive RAG fail?",
        "ground_truth": "Naive RAG fails because a single retrieval method can miss relevant passages, return weak context, or rank the wrong chunks highly before generation.",
    },
    {
        "question": "What is re-ranking?",
        "ground_truth": "Re-ranking is the second retrieval stage that scores fused candidates with a cross-encoder to reorder them by query relevance before generation.",
    },
    {
        "question": "What is HyDE?",
        "ground_truth": "HyDE stands for Hypothetical Document Embeddings and uses a generated hypothetical answer or document to improve retrieval.",
    },
    {
        "question": "What is Agentic RAG?",
        "ground_truth": "Agentic RAG uses an agent to decide how to retrieve, reason, and act across one or more steps instead of doing a single fixed retrieval pass.",
    },
    {
        "question": "What is GraphRAG?",
        "ground_truth": "GraphRAG is a retrieval approach that organizes knowledge as a graph so the system can retrieve and reason over connected entities and relationships.",
    },
    {
        "question": "What's the best vector database pricing?",
        "ground_truth": "That's not covered in my source material.",
    },
    {
        "question": "What is the cheapest hosted inference API?",
        "ground_truth": "That's not covered in my source material.",
    },
    {
        "question": "Which cloud provider offers the fastest GPUs?",
        "ground_truth": "That's not covered in my source material.",
    },
]


def _load_and_chunk_documents() -> List[Dict[str, Any]]:
    documents = load_knowledge_base(config.KNOWLEDGE_BASE_PATH)
    chunks: List[Dict[str, Any]] = []
    for document in documents:
        chunks.extend(chunk_document(document))
    return chunks


def _ensure_indexed() -> None:
    retriever = get_retriever()
    if retriever.is_indexed and collection_count() > 0:
        return

    chunks = _load_and_chunk_documents()
    retriever.index(chunks)


def _build_contexts(retrieved_chunks: List[Dict[str, Any]]) -> List[str]:
    return [chunk.get("text", "") for chunk in retrieved_chunks]


def _run_samples() -> List[Dict[str, Any]]:
    _ensure_indexed()
    retriever = get_retriever()

    rows: List[Dict[str, Any]] = []
    for item in EVAL_SET:
        question = item["question"]
        retrieved_chunks = retriever.retrieve(question)
        answer = answer_question(question, retrieved_chunks)
        rows.append(
            {
                "user_input": question,
                "response": answer,
                "retrieved_contexts": _build_contexts(retrieved_chunks),
                "reference": item["ground_truth"],
                "retrieved_chunks": retrieved_chunks,
                "ground_truth": item["ground_truth"],
            }
        )
    return rows


def _print_table(rows: List[Dict[str, Any]], columns: List[str]) -> None:
    widths = {column: len(column) for column in columns}
    for row in rows:
        for column in columns:
            widths[column] = max(widths[column], len(str(row.get(column, ""))))

    header = " | ".join(column.ljust(widths[column]) for column in columns)
    separator = "-+-".join("-" * widths[column] for column in columns)
    print(header)
    print(separator)
    for row in rows:
        print(" | ".join(str(row.get(column, "")).ljust(widths[column]) for column in columns))


def main() -> None:
    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness
    except ImportError as exc:
        raise RuntimeError(
            "ragas evaluation dependencies are not available in this environment. "
            "Install the project requirements, including a compatible langchain-community package, then rerun."
        ) from exc

    rows = _run_samples()
    dataset = Dataset.from_list(
        [
            {
                "user_input": row["user_input"],
                "response": row["response"],
                "retrieved_contexts": row["retrieved_contexts"],
                "reference": row["reference"],
            }
            for row in rows
        ]
    )

    metrics = [Faithfulness(), AnswerRelevancy(), ContextPrecision(), ContextRecall()]
    result = evaluate(dataset, metrics=metrics, show_progress=True, raise_exceptions=False)

    print("\nOverall scores:\n")
    print(result)

    print("\nPer-sample results:\n")
    table_rows = []
    for row, score_row in zip(rows, result.scores):
        table_rows.append(
            {
                "question": row["user_input"],
                "faithfulness": f"{score_row.get('faithfulness', ''):.4f}" if score_row.get("faithfulness") is not None else "",
                "answer_relevancy": f"{score_row.get('answer_relevancy', ''):.4f}" if score_row.get("answer_relevancy") is not None else "",
                "context_precision": f"{score_row.get('context_precision', ''):.4f}" if score_row.get("context_precision") is not None else "",
                "context_recall": f"{score_row.get('context_recall', ''):.4f}" if score_row.get("context_recall") is not None else "",
            }
        )

    _print_table(
        table_rows,
        ["question", "faithfulness", "answer_relevancy", "context_precision", "context_recall"],
    )

    print("\nRetrieved context preview:\n")
    context_rows = []
    for row in rows:
        first_chunk = row["retrieved_chunks"][0] if row["retrieved_chunks"] else {}
        metadata = first_chunk.get("metadata", {})
        section_title = metadata.get("section_title", "")
        section_number = metadata.get("section_number", "")
        label = f"§{section_number} {section_title}".strip() if section_number else section_title
        context_rows.append(
            {
                "question": row["user_input"],
                "top_section": label,
                "top_rrf": f"{first_chunk.get('rrf_score', ''):.4f}" if first_chunk.get("rrf_score") is not None else "",
                "top_rerank": f"{first_chunk.get('rerank_score', ''):.4f}" if first_chunk.get("rerank_score") is not None else "",
            }
        )

    _print_table(context_rows, ["question", "top_section", "top_rrf", "top_rerank"])


if __name__ == "__main__":
    main()