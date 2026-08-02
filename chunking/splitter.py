"""Heading-aware chunking for the RAG guide."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List

# ~400 tokens target, 15% overlap (middle of 300–500 range from spec)
TARGET_TOKENS = 400
OVERLAP_RATIO = 0.15


@dataclass
class Section:
    level: int  # 2 = ##, 3 = ###
    number: str  # e.g. "3.1"
    title: str  # e.g. "Chunking strategies"
    content: str


HEADING_RE = re.compile(r"^(#{2,3})\s+(?:(\d+(?:\.\d+)*)\.\s+)?(.+)$", re.MULTILINE)


def _estimate_tokens(text: str) -> int:
    """Rough token estimate (~4 chars per token for English prose)."""
    return max(1, len(text) // 4)


def _split_with_overlap(text: str, target_tokens: int, overlap_ratio: float) -> List[str]:
    """Sub-split long sections while preserving overlap."""
    words = text.split()
    if not words:
        return []

    target_words = max(1, int(target_tokens * 0.75))  # ~0.75 words/token
    overlap_words = max(1, int(target_words * overlap_ratio))
    step = max(1, target_words - overlap_words)

    chunks: List[str] = []
    start = 0
    while start < len(words):
        end = min(len(words), start + target_words)
        chunk = " ".join(words[start:end]).strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(words):
            break
        start += step
    return chunks


def _parse_sections(markdown: str) -> List[Section]:
    """Split markdown on ## and ### headings."""
    matches = list(HEADING_RE.finditer(markdown))
    if not matches:
        return [Section(level=2, number="", title="Document", content=markdown.strip())]

    sections: List[Section] = []
    for idx, match in enumerate(matches):
        level = len(match.group(1))
        number = match.group(2) or ""
        title = match.group(3).strip()
        body_start = match.end()
        body_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(markdown)
        body = markdown[body_start:body_end].strip()
        sections.append(Section(level=level, number=number, title=title, content=body))
    return sections


def chunk_document(document: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Chunk a loaded document on ## / ### headings.

    Each chunk carries metadata: section_title, section_number, source.
    Sections longer than TARGET_TOKENS are sub-split with overlap.
    """
    markdown = document["content"]
    source = document.get("source", "")
    sections = _parse_sections(markdown)

    chunks: List[Dict[str, Any]] = []
    for section in sections:
        section_label = f"{section.number} {section.title}".strip() if section.number else section.title
        full_text = f"## {section_label}\n\n{section.content}".strip()

        if _estimate_tokens(full_text) <= TARGET_TOKENS:
            parts = [full_text]
        else:
            parts = _split_with_overlap(section.content, TARGET_TOKENS, OVERLAP_RATIO)
            parts = [f"## {section_label}\n\n{part}" for part in parts]

        for part_idx, text in enumerate(parts):
            chunks.append(
                {
                    "text": text,
                    "metadata": {
                        "section_title": section.title,
                        "section_number": section.number,
                        "section_level": section.level,
                        "source": source,
                        "part_index": part_idx,
                    },
                }
            )
    return chunks


def build_section_map(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Build an ordered, de-duplicated section map from chunk metadata."""
    section_map: List[Dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    for chunk in chunks:
        metadata = chunk.get("metadata", {})
        section_number = metadata.get("section_number", "") or ""
        section_title = metadata.get("section_title", "Unknown section") or "Unknown section"
        key = (section_number, section_title)
        if key in seen:
            continue
        seen.add(key)
        section_map.append(
            {
                "section_number": section_number,
                "section_title": section_title,
            }
        )

    return section_map


def get_neighboring_sections(
    section_map: List[Dict[str, Any]],
    section_number: str,
    section_title: str,
    n: int,
) -> List[Dict[str, Any]]:
    """Return nearby sections, preferring following sections before preceding ones."""
    if not section_map or n <= 0:
        return []

    target_index = None
    if section_number:
        for idx, section in enumerate(section_map):
            if section.get("section_number", "") == section_number:
                target_index = idx
                break

    if target_index is None and section_title:
        for idx, section in enumerate(section_map):
            if section.get("section_title", "") == section_title:
                target_index = idx
                break

    if target_index is None:
        return section_map[:n]

    neighbors: List[Dict[str, Any]] = []
    used_indices: set[int] = {target_index}

    for idx in range(target_index + 1, len(section_map)):
        if len(neighbors) >= n:
            break
        neighbors.append(section_map[idx])
        used_indices.add(idx)

    if len(neighbors) < n:
        for idx in range(target_index - 1, -1, -1):
            if len(neighbors) >= n:
                break
            if idx in used_indices:
                continue
            neighbors.append(section_map[idx])
            used_indices.add(idx)

    return neighbors[:n]
