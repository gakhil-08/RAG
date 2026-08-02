"""Streamlit demo UI for the RAG Explainer Bot."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

import config
from chunking.splitter import chunk_document
from followups import get_followup_questions
from generation.llm import answer_question
from ingestion.loaders import load_knowledge_base
from retrieval.retriever import get_retriever
from vectordb.qdrant_client import collection_count


MODE_LABEL_TO_VALUE = {
    "Hybrid + Re-rank": "hybrid",
    "Naive (vector-only)": "naive",
    "Compare both": "compare",
}


st.set_page_config(page_title="RAG That Explains RAG ", page_icon="🤖", layout="wide")


def _format_section_label(metadata: Dict[str, Any]) -> str:
    number = metadata.get("section_number", "")
    title = metadata.get("section_title", "Unknown section")
    if number:
        return f"§{number} {title}"
    return title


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


def _grounding_threshold(mode: str) -> float:
    if mode == "naive":
        return config.VECTOR_GROUNDING_THRESHOLD
    return config.RERANK_GROUNDING_THRESHOLD


def _top_score_key(mode: str) -> str:
    return "vector_score" if mode == "naive" else "rerank_score"


def _top_score(chunks: List[Dict[str, Any]], mode: str) -> float | None:
    score_key = _top_score_key(mode)
    for chunk in chunks:
        score = chunk.get(score_key)
        if score is not None:
            return float(score)
    return None


def _grounding_badge(chunks: List[Dict[str, Any]], mode: str) -> str:
    score = _top_score(chunks, mode)
    threshold = _grounding_threshold(mode)
    grounded = score is not None and score >= threshold
    if grounded:
        return '<span style="background:#d1fae5;color:#065f46;padding:0.35rem 0.7rem;border-radius:999px;font-size:0.85rem;font-weight:600;display:inline-block;">✓ Well grounded</span>'
    return '<span style="background:#fef3c7;color:#92400e;padding:0.35rem 0.7rem;border-radius:999px;font-size:0.85rem;font-weight:600;display:inline-block;">⚠ Weak match — verify</span>'


def _load_and_run(question: str, mode: str) -> Dict[str, Any]:
    _ensure_indexed()
    retriever = get_retriever()
    retrieval_result = retriever.retrieve(question, mode=mode)
    answer, generation_seconds = answer_question(question, retrieval_result["chunks"])
    followups = get_followup_questions(
        retrieved_chunks=retrieval_result["chunks"],
        section_map=retriever.get_section_map(),
        user_question=question,
        assistant_answer=answer,
    )
    return {
        "answer": answer,
        "chunks": retrieval_result["chunks"],
        "timings": retrieval_result["timings"],
        "generation_seconds": generation_seconds,
        "followups": followups,
    }


def _load_compare(question: str) -> Dict[str, Any]:
    return {
        "naive": _load_and_run(question, "naive"),
        "hybrid": _load_and_run(question, "hybrid"),
    }


def _append_message(message: Dict[str, Any]) -> None:
    st.session_state.messages.append(message)


def _handle_query(question: str, mode: str) -> None:
    with st.spinner("Searching the guide and generating an answer..."):
        try:
            if mode == "compare":
                compare = _load_compare(question)
                message = {"question": question, "mode": mode, "compare": compare}
            else:
                result = _load_and_run(question, mode)
                message = {"question": question, "mode": mode, "result": result}
        except Exception as exc:  # noqa: BLE001
            st.error(str(exc))
            return

    _append_message(message)
    st.rerun()


def _timing_caption(timings: Dict[str, float], generation_seconds: float) -> str:
    return (
        f"embed: {timings.get('embed_seconds', 0.0):.2f}s | "
        f"bm25: {timings.get('bm25_seconds', 0.0):.2f}s | "
        f"vector: {timings.get('vector_seconds', 0.0):.2f}s | "
        f"rerank: {timings.get('rerank_seconds', 0.0):.2f}s | "
        f"generation: {generation_seconds:.2f}s"
    )


def _render_followup_buttons(
    followups: List[str],
    query_mode: str,
    key_prefix: str,
) -> None:
    if not followups:
        return

    st.markdown("**Suggested follow-ups**")
    columns = st.columns(len(followups))
    for idx, (column, followup) in enumerate(zip(columns, followups), start=1):
        with column:
            if st.button(followup, key=f"{key_prefix}-followup-{idx}", use_container_width=True):
                _handle_query(followup, query_mode)


def _render_chunk_card(chunk: Dict[str, Any], index: int) -> None:
    metadata = chunk.get("metadata", {})
    with st.container(border=True):
        st.markdown(f"**{index}. {_format_section_label(metadata)}**")
        st.caption(
            f"bm25_score={chunk.get('bm25_score')} | "
            f"vector_score={chunk.get('vector_score')} | "
            f"rrf_score={chunk.get('rrf_score')} | "
            f"rerank_score={chunk.get('rerank_score')}"
        )
        st.write(chunk.get("text", ""))


def _render_result_panel(title: str, mode: str, result: Dict[str, Any], query_mode: str, key_prefix: str) -> None:
    st.markdown(f"### {title}")
    st.markdown(_grounding_badge(result.get("chunks", []), mode), unsafe_allow_html=True)
    st.markdown(result.get("answer", ""))
    st.caption(_timing_caption(result.get("timings", {}), result.get("generation_seconds", 0.0)))
    _render_followup_buttons(result.get("followups", []), query_mode, key_prefix)

    with st.expander("Retrieved chunks", expanded=False):
        chunks = result.get("chunks", [])
        if not chunks:
            st.write("No chunks retrieved.")
            return
        for idx, chunk in enumerate(chunks, start=1):
            _render_chunk_card(chunk, idx)


def _render_single_message(message: Dict[str, Any], message_index: int) -> None:
    result = message.get("result", {})
    mode = message.get("mode", "hybrid")
    title = "Hybrid + Re-rank" if mode == "hybrid" else "Naive (vector-only)"
    with st.chat_message("assistant"):
        _render_result_panel(title, mode, result, st.session_state.response_mode, f"single-{message_index}")


def _render_compare_message(message: Dict[str, Any], message_index: int) -> None:
    compare = message.get("compare", {})
    with st.chat_message("assistant"):
        left, right = st.columns(2)
        with left:
            _render_result_panel(
                "Naive (vector-only)",
                "naive",
                compare.get("naive", {}),
                st.session_state.response_mode,
                f"compare-naive-{message_index}",
            )
        with right:
            _render_result_panel(
                "Hybrid + Re-rank",
                "hybrid",
                compare.get("hybrid", {}),
                st.session_state.response_mode,
                f"compare-hybrid-{message_index}",
            )


def _render_history() -> None:
    for index, message in enumerate(st.session_state.messages):
        with st.chat_message("user"):
            st.markdown(message["question"])

        if message.get("mode") == "compare":
            _render_compare_message(message, index)
        else:
            _render_single_message(message, index)


def main() -> None:
    st.session_state.setdefault("messages", [])

    st.title("RAG That Explains RAG ")

    st.write(
        "Explore how Hybrid RAG outperforms vector-only retrieval through interactive examples and side-by-side comparisons."
    )
    st.divider()

    if not get_retriever().is_indexed or collection_count() == 0:
        with st.spinner("Loading and indexing the knowledge base..."):
            _ensure_indexed()

    st.sidebar.header("Response mode")
    selected_label = st.sidebar.radio(
        "Response mode",
        options=list(MODE_LABEL_TO_VALUE.keys()),
        index=0,
    )
    selected_mode = MODE_LABEL_TO_VALUE[selected_label]
    st.session_state.response_mode = selected_mode

    st.subheader("Example questions")
    example_columns = st.columns(3)
    examples = [
        "What is hybrid search?",
        "Why does naive RAG fail?",
        "What is re-ranking?",
    ]
    for column, example in zip(example_columns, examples):
        with column:
            if st.button(example, use_container_width=True):
                _handle_query(example, selected_mode)

    _render_history()

    if prompt := st.chat_input("Ask a question regarding RAG"):
        _handle_query(prompt, selected_mode)


if __name__ == "__main__":
    main()
