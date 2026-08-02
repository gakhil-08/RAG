"""Query preparation for the single-document RAG Explainer Bot."""

from __future__ import annotations


def prepare_query(user_query: str) -> str:
    """
    Return the query as-is for retrieval.

    Metadata filtering / self-query is intentionally bypassed — the corpus is
    a single markdown guide with no department or date filters.
    """
    return user_query.strip()
