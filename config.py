"""Central configuration for the RAG Explainer Bot (PS-4)."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# ── Paths ──────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent
KNOWLEDGE_BASE_PATH = PROJECT_ROOT / "data" / "rag_guide" / "Advanced_RAG_in_AI.md"

# ── Embeddings ─────────────────────────────────────────────────────────────
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIM = 384
# BGE query prefix (documents are embedded without a prefix)
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# ── Vector store ───────────────────────────────────────────────────────────
QDRANT_COLLECTION = "rag_explainer"

# ── Retrieval ────────────────────────────────────────────────────────────────
FUSION_TOP_K = 15          # candidates after BM25 + vector RRF fusion
RERANK_TOP_K = 4           # chunks sent to the LLM after cross-encoder re-rank
NAIVE_TOP_K = 4            # vector-only baseline depth for apples-to-apples comparison
SUGGESTED_QUESTIONS_COUNT = 3
RRF_K = 60                 # standard RRF constant
BM25_TOP_K = 15            # per-retriever depth before fusion
VECTOR_TOP_K = 15

# Grounding thresholds for the demo badge
# Cross-encoder scores are unbounded relevance logits, so 0.0 is a practical
# neutral cutoff: positive scores indicate the reranker prefers the chunk.
RERANK_GROUNDING_THRESHOLD = 0.0
# Cosine similarities are normalized in [0, 1] here; 0.35 keeps the naive
# baseline from being labeled well grounded on weakly related matches.
VECTOR_GROUNDING_THRESHOLD = 0.35

# ── Re-ranker ────────────────────────────────────────────────────────────────
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# ── LLM (Groq) ───────────────────────────────────────────────────────────────
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
ENABLE_DYNAMIC_FOLLOWUPS = os.getenv("ENABLE_DYNAMIC_FOLLOWUPS", "true").lower() in {
	"1",
	"true",
	"yes",
	"on",
}
LLM_MODEL = "llama-3.3-70b-versatile"
LLM_TEMPERATURE = 0.2
LLM_MAX_TOKENS = 1024
