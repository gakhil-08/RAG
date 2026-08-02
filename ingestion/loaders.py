"""Single-document loader for the RAG Explainer Bot knowledge base."""

from pathlib import Path
from typing import Any, Dict, List

# Only knowledge source for PS-4
KNOWLEDGE_BASE_PATH = Path("data/rag_guide/Advanced_RAG_in_AI.md")


def load_knowledge_base(base_path: Path | None = None) -> List[Dict[str, Any]]:
    """Load the RAG guide markdown file as a single document."""
    file_path = base_path or KNOWLEDGE_BASE_PATH
    if not file_path.exists():
        raise FileNotFoundError(
            f"Knowledge base not found at {file_path}. "
            "Expected data/rag_guide/Advanced_RAG_in_AI.md"
        )

    content = file_path.read_text(encoding="utf-8")
    return [
        {
            "page_number": 1,
            "content": content,
            "source": str(file_path),
        }
    ]
