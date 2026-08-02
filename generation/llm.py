"""LLM generation via Groq (llama-3.3-70b-versatile)."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from groq import Groq

import config

_client: Groq | None = None


class GenerationResult(str):
    def __new__(cls, answer: str, generation_seconds: float):
        obj = str.__new__(cls, answer)
        obj.generation_seconds = generation_seconds
        return obj

    def __iter__(self):
        yield str(self)
        yield self.generation_seconds


def get_client() -> Groq:
    """Lazy-init Groq client."""
    global _client
    if _client is None:
        if not config.GROQ_API_KEY:
            raise ValueError(
                "GROQ_API_KEY is not set. Add it to your .env file."
            )
        _client = Groq(api_key=config.GROQ_API_KEY)
    return _client


def generate_answer(
    messages: List[Dict[str, str]],
    model: str = config.LLM_MODEL,
    temperature: float = config.LLM_TEMPERATURE,
    max_tokens: int = config.LLM_MAX_TOKENS,
) -> GenerationResult:
    """Generate a completion from chat messages and return timing."""
    client = get_client()
    start = time.perf_counter()
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return GenerationResult(
        response.choices[0].message.content.strip(),
        time.perf_counter() - start,
    )


def answer_question(
    user_query: str,
    retrieved_chunks: List[Dict[str, Any]],
) -> GenerationResult:
    """Build prompts, generate an answer, and return timing."""
    from prompting.prompt_builder import build_messages

    messages = build_messages(user_query, retrieved_chunks)
    return generate_answer(messages)
