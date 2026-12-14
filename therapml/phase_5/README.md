# Phase 5 — Advanced RAG & Context Engineering

## Run tasks

Run from the repository root. Task 2 uses ChromaDB, and the command sets the numerical library thread counts to one for the latency benchmark.

On Linux x86-64 with SQLite older than 3.35.0, run `uv add pysqlite3-binary` once before the benchmark.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
PHASE5_CROSS_ENCODER=Qwen/Qwen3-Reranker-0.6B \
PHASE5_EMBEDDING_MODELS=sentence-transformers/all-MiniLM-L6-v2,BAAI/bge-large-en-v1.5 \
pytest tests/phase_5/ -v -s
```

## Part 1: Foundations — Embeddings & Storage (Week 6, Days 4–5)

### Tasks

1. **Embedding Model Selection & Benchmarking:**

   * Select 2 embedding models of different size/quality from the MTEB leaderboard:
     * Small: `all-MiniLM-L6-v2` (22M params)
     * Large: `text-embedding-3-large` (API) or `bge-large-en-v1.5` (335M params)
   * For each model, measure:
     * Embedding latency (ms per document)
     * Embedding dimension
     * Retrieval quality on a held-out subset of NarrativeQA (Recall@5, Recall@10)
   * Produce a comparison table. Select the best model for your pipeline and justify.
2. **Vector Database Integration:**

   * Set up a vector database (choose one: **Qdrant**, **ChromaDB**, or **Weaviate**).
   * Implement CRUD operations: insert, search (nearest neighbor), delete, update.
   * Implement **metadata filtering** (e.g., filter by document source, date range).
   * Benchmark search latency vs. brute-force cosine similarity at different collection sizes (1K, 10K, 100K documents).
3. **Chunking Strategy Comparison:**

   * Filter the **NarrativeQA** dataset and select the top 10 documents based on the number of questions.
   * Implement and compare three chunking strategies on these documents:
     * **Fixed-Size Chunking** (e.g., 512 tokens with 50-token overlap)
     * **Recursive Character Splitting** (respects paragraph/sentence boundaries)
     * **Parent-Document Retriever** (retrieve small chunks, return the parent document)
   * For each, measure: Retrieval Recall@5, average chunk size, number of chunks per document.
   * Produce a comparison table.

## Part 2: Advanced Retrieval & Context Engineering (Week 7)

### Tasks

4. **Hybrid Search — BM25 \+ Dense \+ Reciprocal Rank Fusion (RRF):**

   * Implement **BM25** scoring from scratch (or use `rank_bm25`).
   * Implement **Dense Retrieval** using your chosen embedding model \+ vector DB.
   * Implement **Reciprocal Rank Fusion (RRF):** combine rankings from BM25 and dense retrieval using RRF(d) \= sum\_r (1 / (k \+ rank\_r(d))) where $k=60$.
   * Compare retrieval quality: BM25 only vs. Dense only vs. Hybrid (RRF).
5. **Re-ranking:**

   * Implement a re-ranking stage using a cross-encoder model (e.g., `cross-encoder/ms-marco-MiniLM-L-12-v2`).
   * Pipeline: Retrieve top-20 via hybrid search → Re-rank → Return top-5.
   * Measure improvement in Retrieval Precision@5 after re-ranking.
6. **Query Transformation:**

   * Implement **HyDE (Hypothetical Document Embeddings):** Use an LLM to generate a hypothetical answer to the query, then embed the hypothetical answer and search for similar real documents.
   * Implement **Query Decomposition:** For complex multi-hop questions, break the query into sub-queries using an LLM, retrieve for each sub-query, and merge results.
   * Compare retrieval quality: original query vs. HyDE vs. decomposed queries.
7. **Context Window Engineering:**

   * Implement and test different context construction strategies:
     * **Naive stuffing:** Concatenate all retrieved chunks into the prompt.
     * **Relevance-ordered:** Place most relevant chunks first (or last — test both, referencing the "Lost in the Middle" paper).
   * Measure Answer Faithfulness for each strategy.
   * Implement a **context budget manager:** Given a model's context window size, automatically select and truncate chunks to fit within the budget while maximizing relevance.
8. **Failure Mode Analysis:**

   * Deliberately construct queries designed to break your RAG pipeline:
     * Queries requiring multi-hop reasoning across documents.
     * Queries with no relevant documents in the corpus.
     * Adversarial queries (questions that resemble corpus content but ask something different).
   * Document each failure mode and, where possible, implement a mitigation.
9. **RAG Evaluation:**

   * Use the **Ragas** or **DeepEval** framework to evaluate your full pipeline on:
     * **Context Precision** — Are the retrieved documents relevant?
     * **Context Recall** — Did we retrieve all relevant documents?
     * **Answer Faithfulness** — Is the answer grounded in the retrieved context?
     * **Answer Relevancy** — Does the answer address the question?
   * Report scores for your best pipeline configuration.

## File reference

* **Embedding Benchmark:** Table comparing embedding models on latency, dimension, and retrieval quality. [embeddings.py](embeddings.py), [embeddings.txt](artifacts/embeddings.txt), [test_embeddings.py](../../tests/phase_5/part_1/test_embeddings.py)
* **Chunking Benchmark:** NarrativeQA Recall@5, average chunk size, and chunk counts for each strategy. [chunking.py](chunking.py), [chunking_benchmark.py](chunking_benchmark.py), [results](artifacts/chunking.txt), [test_chunking.py](../../tests/phase_5/part_1/test_chunking.py)
* **Retrieval Benchmark:** Table comparing BM25, dense retrieval, hybrid search, and hybrid search with re-ranking. [retrieval_benchmark.py](retrieval_benchmark.py), [results](artifacts/retrieval_benchmark.txt), [test_hybrid_search.py](../../tests/phase_5/part_2/test_hybrid_search.py)
* **Query Transformation Benchmark:** Comparison of original queries, HyDE, and query decomposition on HotpotQA. [query_transformation.py](query_transformation.py), [benchmark](query_transformation_benchmark.py), [results](artifacts/query_transformation.txt)
* **Context Engineering Benchmark:** Answer faithfulness by context order. [context_engineering.py](context_engineering.py), [benchmark](context_engineering_benchmark.py), [results](artifacts/context_engineering.txt), [tests](../../tests/phase_5/part_2/test_context_engineering.py)
* **RAG Evaluation Report:** Ragas scores for the full pipeline. [report](artifacts/rag_evaluation.txt), [benchmark](rag_evaluation_benchmark.py), [test_rag_evaluation.py](../../tests/phase_5/part_2/test_rag_evaluation.py)
* `rag_pipeline.py`: Complete pipeline with hybrid search, re-ranking, query transformation, and context budget management. [test_rag_pipeline.py](../../tests/phase_5/part_2/test_rag_pipeline.py)
* **Failure Mode Report:** Documented failure cases with analysis and mitigations. [test_rag_pipeline.py](../../tests/phase_5/part_2/test_rag_pipeline.py)
