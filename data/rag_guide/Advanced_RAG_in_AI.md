# Advanced RAG in AI

A reference guide to Retrieval-Augmented Generation (RAG) — from the basic pipeline to the advanced techniques that make it reliable in practice. Written as study material and as a knowledge base you can build a RAG system on.

---

## 1. What RAG Is

**Retrieval-Augmented Generation (RAG)** connects a large language model (LLM) to an external knowledge source. Instead of answering only from what it memorised during training, the model first **retrieves** relevant documents and then **generates** an answer grounded in them.

This solves three big problems with plain LLMs:
- **Stale knowledge** — the model can use up-to-date or private documents it was never trained on.
- **Hallucination** — grounding answers in retrieved text makes them verifiable.
- **No sources** — retrieved chunks can be cited, so users can check the answer.

---

## 2. The Naive RAG Pipeline

The starting point almost everyone builds first:

1. **Load** documents (PDFs, text, web pages).
2. **Chunk** them into smaller passages.
3. **Embed** each chunk into a vector using an embedding model.
4. **Store** the vectors in a vector database.
5. **Retrieve** — embed the user's question, find the most similar chunks.
6. **Generate** — feed the question + retrieved chunks to the LLM to write the answer.

```
Question → [embed] → vector search → top-k chunks → LLM (question + chunks) → Answer
```

### Why naive RAG fails
- Semantic search misses exact terms (names, IDs, codes).
- Bad chunking splits ideas or bloats context.
- The wrong chunks get retrieved, so the answer is wrong or made up.
- The model answers even when nothing relevant was found.

Advanced RAG is the set of techniques that fix these failures. They fall into three stages: **pre-retrieval**, **retrieval**, and **post-retrieval**.

---

## 3. Pre-Retrieval: Better Data and Better Queries

### 3.1 Chunking strategies
How you split documents matters more than almost anything else.
- **Fixed-size chunking** — split every N tokens with some overlap. Simple, decent baseline.
- **Recursive/structural chunking** — split on natural boundaries (paragraphs, headings, sentences) so ideas stay whole.
- **Semantic chunking** — group sentences by meaning, starting a new chunk when the topic shifts.
- **Overlap** — a small overlap (e.g. 10–20%) between chunks avoids cutting an answer in half.

*Rule of thumb: chunks should be big enough to carry a complete idea, small enough to stay focused. Test a few sizes.*

### 3.2 Query transformation
The user's raw question is often not the best search query. Rewrite it before retrieving.
- **Query rewriting** — clean up a messy or conversational question into a clear search query.
- **Multi-query** — generate several rephrasings of the question, retrieve for each, and merge results. Improves recall.
- **Query decomposition** — break a complex question into sub-questions, retrieve for each, then combine.
- **Step-back prompting** — ask a more general "step-back" question first to pull in broader context.
- **HyDE (Hypothetical Document Embeddings)** — have the LLM draft a hypothetical answer, embed *that*, and search with it. The fake answer is often closer in vector space to the real passages than the raw question is.

---

## 4. Retrieval: Finding the Right Chunks

### 4.1 Hybrid search
Pure vector (semantic) search struggles with exact matches. Combine it with **keyword search (BM25)** and fuse the two ranked lists — commonly with **Reciprocal Rank Fusion (RRF)**. Hybrid search is one of the highest-impact upgrades over naive RAG.

### 4.2 Metadata filtering / self-query
Attach metadata to chunks (date, author, category, source) and filter on it. A **self-query** retriever lets the LLM translate "papers on X after 2022" into a filter (`year > 2022`) **plus** a semantic search — so you narrow the candidate set before ranking.

### 4.3 Better embeddings
The embedding model sets the ceiling on retrieval quality. Pick one suited to your domain and language (use a multilingual model for non-English or Indian-language content). Domain-tuned embeddings beat generic ones on specialised corpora.

---

## 5. Post-Retrieval: Refining What You Found

### 5.1 Re-ranking
Retrieve a larger set (say top-25), then use a **cross-encoder re-ranker** to score each chunk against the query and keep only the best few. Cross-encoders are slower but far more accurate than the initial vector search, so this two-stage "retrieve then re-rank" is a standard high-quality pattern.

### 5.2 Context compression / selection
Trim retrieved chunks to only the sentences that matter before sending them to the LLM. This cuts noise, saves tokens, and reduces the chance the model latches onto an irrelevant passage.

### 5.3 Ordering
LLMs pay more attention to the start and end of the context ("lost in the middle"). Placing the most relevant chunks at the edges can improve answers.

---

## 6. Advanced Architectures

### 6.1 Query routing
An LLM router decides *where* each query should go: a specific index, a database, a web search, or a direct answer with no retrieval. Routing avoids wasting retrieval on questions that don't need it and sends each query to the right source.

### 6.2 Agentic RAG
The LLM acts as an **agent** that can plan, call tools, retrieve multiple times, and reason over intermediate results. It can do **multi-hop** retrieval — answer one sub-question, use the result to form the next query, and so on — which naive RAG cannot.

### 6.3 Self-correcting RAG
- **Self-RAG** — the model reflects on whether retrieval is needed and whether retrieved passages actually support its answer, retrieving again if not.
- **Corrective RAG (CRAG)** — a lightweight evaluator grades retrieved documents; if they look irrelevant, the system falls back to another source (e.g. web search) before answering.

### 6.4 GraphRAG
Instead of (or alongside) a flat vector store, build a **knowledge graph** of entities and relationships. Retrieval can then traverse connections, which helps with questions that require joining facts across many documents ("how are A and C related?").

---

## 7. Evaluating RAG

You can't improve what you don't measure. RAG evaluation splits into **retrieval** quality and **generation** quality. A widely used metric set (e.g. the RAGAS framework):

- **Faithfulness** — is the answer actually supported by the retrieved context? (Catches hallucination.)
- **Answer relevance** — does the answer address the question?
- **Context precision** — are the retrieved chunks relevant, and ranked well?
- **Context recall** — did retrieval fetch all the information needed to answer?

Practical approach: build a small test set of question–answer pairs, run the pipeline, and score it. **LLM-as-a-judge** (using a strong model to grade answers) is a common, cheap way to automate this. Compare two configurations side by side to see if a change actually helped.

---

## 8. Common Failure Modes (and Fixes)

| Symptom | Likely cause | Fix |
|---|---|---|
| Confidently wrong answers | Retrieval missed the right chunk | Hybrid search + re-ranking |
| Answers ideas cut in half | Bad chunking | Structural/semantic chunking + overlap |
| Misses exact names/IDs | Pure semantic search | Add BM25 (hybrid) |
| Answers when it shouldn't | No "I don't know" behaviour | Instruct the model to refuse when context is weak |
| Ignores relevant retrieved text | Too much noisy context | Re-rank + compress; fewer, better chunks |
| Slow and expensive | Retrieving/sending too much | Retrieve less, re-rank, compress |

---

## 9. Practical Tips

- **Always add a refusal path.** Tell the model to say "I don't know / not in the sources" when retrieval is weak. This single instruction prevents most hallucinations.
- **Start simple, then measure.** Build naive RAG first, create a small eval set, then add one advanced technique at a time and check whether the score improves.
- **Cite sources.** Return which chunk each claim came from — it builds trust and makes debugging easy.
- **Tune chunk size early.** It's the cheapest lever with the biggest effect.
- **The two-stage pattern is a reliable default:** hybrid retrieve (top-k large) → cross-encoder re-rank → generate with refusal.

---

## 10. Quick Glossary

- **Embedding** — a numeric vector representing the meaning of text.
- **Vector database** — stores embeddings and finds nearest neighbours fast (e.g. FAISS, Chroma).
- **BM25** — a classic keyword-based ranking function.
- **RRF (Reciprocal Rank Fusion)** — merges multiple ranked lists into one.
- **Cross-encoder** — a model that scores a (query, passage) pair together; accurate re-ranker.
- **HyDE** — search using an LLM-generated hypothetical answer instead of the raw question.
- **Faithfulness** — the degree to which an answer is grounded in its retrieved context.
- **Agentic RAG** — RAG where the model plans and retrieves iteratively using tools.

---

*Prepared as reference and knowledge-base material for a RAG hackathon.*
