# RAG Explainer Bot

## Problem Statement

This repository demonstrates a retrieval-augmented generation (RAG) explainer bot for a single RAG guide. The goal is to ingest the guide, chunk it into semantically useful sections, retrieve relevant context with hybrid search, re-rank the best candidates, and generate a grounded answer with citations or a refusal when the source material is insufficient.

## Tech Stack

- Python 3.11
- Qdrant (in-memory vector store)
- SentenceTransformers for embeddings and cross-encoder re-ranking
- rank-bm25 for lexical retrieval
- Groq for answer generation
- Streamlit for the demo UI
- ragas for evaluation

## Architecture

Ingest -> Chunk -> Embed -> Hybrid Retrieve -> Re-rank -> Generate

- Ingest: `ingestion/loaders.py` loads the guide from `data/rag_guide/Advanced_RAG_in_AI.md`.
- Chunk: `chunking/splitter.py` splits the guide by headings and preserves metadata.
- Embed: `embeddings/embedder.py` creates dense embeddings for each chunk and query.
- Hybrid Retrieve: `retrieval/retriever.py` combines BM25 and vector search with RRF fusion.
- Re-rank: the retriever applies the cross-encoder to the fused candidates.
- Generate: `generation/llm.py` sends the selected chunks to Groq with citation and refusal prompting.

## Run Instructions

Ingest and index the knowledge base:

```bash
python app.py --ingest
```

Ask a question from the CLI:

```bash
python app.py --query "What is hybrid search?"
```

Run evaluation:

```bash
python evaluation/ragas_eval.py
```

Launch the Streamlit demo:

```bash
streamlit run ui/streamlit_app.py
```
