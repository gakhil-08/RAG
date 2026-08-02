"""Prompt construction for the RAG Explainer Bot."""

from __future__ import annotations

from typing import Any, Dict, List

SYSTEM_PROMPT = """You are a friendly RAG tutor helping a beginner understand Retrieval-Augmented Generation (RAG).

Rules:
1. Answer ONLY using the retrieved context below. Do not use outside knowledge.
2. Explain concepts in plain, beginner-friendly language with short examples when helpful.
3. Cite the section(s) you used at the end of your answer, e.g. "Sources: §4.1 Hybrid search, §5.1 Re-ranking".
4. If the retrieved context does not contain enough information to answer the question, respond exactly with:
   "That's not covered in my source material."
   Do not guess or invent details.
5. Keep answers concise (2–5 short paragraphs unless the user asks for more detail).
"""


def _format_section_label(metadata: Dict[str, Any]) -> str:
    number = metadata.get("section_number", "")
    title = metadata.get("section_title", "Unknown section")
    if number:
        return f"§{number} {title}"
    return title


def format_context_chunks(chunks: List[Dict[str, Any]]) -> str:
    """Format retrieved chunks with section labels for the LLM."""
    if not chunks:
        return "(No relevant context retrieved.)"

    blocks: List[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        label = _format_section_label(chunk.get("metadata", {}))
        blocks.append(f"[Context {idx} — {label}]\n{chunk['text']}")
    return "\n\n---\n\n".join(blocks)


def build_messages(user_query: str, retrieved_chunks: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    """Build chat messages for the Groq LLM."""
    context_block = format_context_chunks(retrieved_chunks)
    user_content = (
        f"Retrieved context:\n\n{context_block}\n\n"
        f"Question: {user_query}\n\n"
        "Answer the question using only the retrieved context. Cite the section(s) used."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
