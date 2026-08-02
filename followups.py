"""Follow-up question generation for the RAG Explainer Bot."""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List

import config
from chunking.splitter import get_neighboring_sections
from generation.llm import get_client

logger = logging.getLogger(__name__)


def _clean_section_title(section_title: str) -> str:
    title = re.sub(r"\s+", " ", str(section_title or "")).strip()
    title = re.sub(r"^#+\s*", "", title)
    return title


def _question_from_section_title(section_title: str) -> str | None:
    title = _clean_section_title(section_title)
    if not title:
        return None

    lower_title = title.lower()
    if "chunk" in lower_title:
        return "How does chunking work?"
    if "embedding" in lower_title:
        return "How do embeddings work?"
    if "retrieval" in lower_title or "search" in lower_title:
        return "What is vector search?"
    if "rerank" in lower_title or "re-ranking" in lower_title:
        return "When should I use re-ranking?"
    if "hyde" in lower_title:
        return "What is HyDE?"
    if "agentic" in lower_title:
        return "What is Agentic RAG?"
    if "graphrag" in lower_title or "graph rag" in lower_title or lower_title == "graphrag":
        return "What is GraphRAG?"
    if lower_title.startswith("why "):
        return f"{title.rstrip('?')}?"
    if lower_title.startswith("what is "):
        return f"{title.rstrip('?')}?"
    return f"What is {title.rstrip('?')}?"


def _unique_preserve_order(items: List[str]) -> List[str]:
    seen: set[str] = set()
    unique_items: List[str] = []
    for item in items:
        normalized = re.sub(r"\s+", " ", item).strip()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        unique_items.append(normalized)
    return unique_items


def _current_sections_from_chunks(chunks: List[Dict[str, Any]], limit: int = 2) -> List[Dict[str, str]]:
    sections: List[Dict[str, str]] = []
    seen: set[tuple[str, str]] = set()

    for chunk in chunks:
        metadata = chunk.get("metadata", {})
        section_number = str(metadata.get("section_number", "") or "")
        section_title = str(metadata.get("section_title", "") or "")
        key = (section_number, section_title)
        if key in seen:
            continue
        seen.add(key)
        sections.append(
            {
                "section_number": section_number,
                "section_title": section_title,
            }
        )
        if len(sections) >= limit:
            break

    return sections


def generate_structural_followups(
    current_section: Dict[str, Any] | None,
    knowledge_base: List[Dict[str, Any]],
) -> List[str]:
    """Generate deterministic follow-ups from neighboring sections."""
    if not knowledge_base:
        return []

    current_section = current_section or {}
    section_number = str(current_section.get("section_number", "") or "")
    section_title = str(current_section.get("section_title", "") or "")

    # Ask for a slightly wider neighborhood so we can still return 2-3 items
    # after deduping and filtering low-quality titles.
    neighboring_sections = get_neighboring_sections(
        knowledge_base,
        section_number=section_number,
        section_title=section_title,
        n=max(config.SUGGESTED_QUESTIONS_COUNT * 2, config.SUGGESTED_QUESTIONS_COUNT),
    )

    suggestions: List[str] = []
    for section in neighboring_sections:
        question = _question_from_section_title(section.get("section_title", ""))
        if question:
            suggestions.append(question)

    if not suggestions and section_title:
        fallback_question = _question_from_section_title(section_title)
        if fallback_question:
            suggestions.append(fallback_question)

    return _unique_preserve_order(suggestions)[: config.SUGGESTED_QUESTIONS_COUNT]


# CamelCase alias kept for compatibility with the user-facing requirement.
generateStructuralFollowUps = generate_structural_followups


def _extract_json_object(raw_text: str) -> Dict[str, Any] | None:
    text = raw_text.strip()
    if not text:
        return None

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return None

    try:
        parsed = json.loads(match.group(0))
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        return None

    return None


def generate_dynamic_followups(
    user_question: str,
    assistant_answer: str,
) -> List[str]:
    """Generate follow-up questions from the LLM, returning [] on parse failure."""
    prompt = (
        "You are generating follow-up questions.\n\n"
        "Based ONLY on the user's question and the assistant's answer, generate exactly 3 natural follow-up questions.\n\n"
        "Rules:\n"
        "- Return ONLY valid JSON.\n"
        "- No markdown.\n"
        "- No numbering.\n"
        "- Maximum 12 words per question.\n\n"
        "Return:\n\n"
        "{\n"
        '  "followUps": [\n'
        '     "...",\n'
        '     "...",\n'
        '     "..."\n'
        "  ]\n"
        "}\n\n"
        f"Current user question:\n{user_question}\n\n"
        f"Assistant answer:\n{assistant_answer}"
    )

    try:
        client = get_client()
        response = client.chat.completions.create(
            model=config.LLM_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": "You generate follow-up questions. Return only valid JSON.",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            max_tokens=256,
        )
    except Exception:
        logger.exception("Groq follow-up generation failed")
        return []

    raw_content = (response.choices[0].message.content or "").strip()
    parsed = _extract_json_object(raw_content)
    if not parsed:
        logger.warning("Could not parse dynamic follow-up JSON: %s", raw_content)
        return []

    follow_ups = parsed.get("followUps", [])
    if not isinstance(follow_ups, list):
        return []

    cleaned_followups: List[str] = []
    for item in follow_ups:
        if not isinstance(item, str):
            continue
        question = re.sub(r"\s+", " ", item).strip()
        if question:
            cleaned_followups.append(question[:120])

    return _unique_preserve_order(cleaned_followups)[: config.SUGGESTED_QUESTIONS_COUNT]


def get_followup_questions(
    retrieved_chunks: List[Dict[str, Any]],
    section_map: List[Dict[str, Any]],
    user_question: str,
    assistant_answer: str,
) -> List[str]:
    """Return dynamic follow-ups when enabled, otherwise structural fallbacks."""
    structural_followups = []
    current_sections = _current_sections_from_chunks(retrieved_chunks)

    for current_section in current_sections:
        structural_followups.extend(
            generate_structural_followups(current_section, section_map)
        )

    structural_followups = _unique_preserve_order(structural_followups)
    structural_followups = structural_followups[: config.SUGGESTED_QUESTIONS_COUNT]

    if not config.ENABLE_DYNAMIC_FOLLOWUPS:
        return structural_followups

    dynamic_followups = generate_dynamic_followups(user_question, assistant_answer)
    if dynamic_followups:
        return dynamic_followups

    return structural_followups


# Compatibility alias for callers that prefer a more explicit name.
getFollowupQuestions = get_followup_questions
