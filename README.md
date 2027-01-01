# Insurance Document RAG with Citations

A grounded Retrieval-Augmented Generation (RAG) pipeline for answering insurance policy and claims questions from PDFs with verifiable source spans (`doc_id`, `page`, `section_or_clause`, `chunk_id`), structured Pydantic JSON output, and clean abstention (`insufficient_evidence`) when evidence is missing.

## Architecture & Milestones

* **M1 — Ingestion & Structure (`src/models.py`, `src/ingest.py`)**
  * Parses policy PDFs using `pdfplumber` while preserving page numbers and clause/section headings.
  * Stores chunks as OOP `DocumentChunk` dataclasses tagged with `source_file`, `page`, `section_or_clause`, `chunk_id`, `effective_date`, and `sha256_hash`.
  * Extracts tables into Markdown separately from narrative prose and lists so deductibles, sub-limits, and co-pays stay aligned.
* **M2 — Retrieval & Grounding (`src/retriever.py`, `src/schemas.py`, `src/pipeline.py`)**
  * Hybrid retrieval combining dense embeddings (`all-MiniLM-L6-v2` + FAISS cosine similarity) and BM25 (`rank-bm25`) merged via Reciprocal Rank Fusion (RRF).
  * Supports `doc_id` filtering and `latest_only` effective-date filtering for conflicting policy drafts.
  * Enforces structured output via Pydantic (`Claim`, `Citation`, `RAGResponse`) with a post-check validator (`validate_citations_against`) that catches unretrieved or tampered chunk IDs.
  * Abstains with `"insufficient_evidence"` when top retrieval scores fall below configured thresholds, and filters common prompt-injection patterns.
* **M3 — Evaluation Harness & Demo UI (`eval/run_eval.py`, `ui/app.py`)**
  * CLI evaluation harness running a 16-case JSONL benchmark (`eval/test_cases.jsonl`) covering `R-01` through `R-08` (direct lookup, exclusions vs. endorsements, multi-hop synthesis, OOS abstention, version conflicts, citation tamper checks, table fidelity, and prompt injection).
  * Minimal Streamlit UI displaying structured JSON responses alongside highlighted source snippets and SHA-256 provenance.

## Repository Structure

```text
insurance-doc-rag/
├── data/
│   ├── raw/                  # Sample policy PDFs (apex_policy_v1.pdf, apex_policy_v2.pdf)
│   └── processed/            # Parsed JSONL chunk files
├── eval/
│   ├── test_cases.jsonl      # 16 evaluation test cases (R-01 to R-08)
│   ├── run_eval.py           # Evaluation CLI harness
│   └── eval_report.json      # Latest benchmark summary & per-case logs
├── src/
│   ├── models.py             # DocumentChunk OOP dataclass
│   ├── ingest.py             # Layout-aware PDF parser & SHA-256 hashing
│   ├── retriever.py          # Hybrid BM25 + FAISS retriever with RRF
│   ├── schemas.py            # Pydantic Claim, Citation, RAGResponse models
│   └── pipeline.py           # Grounding, abstention & sanitization pipeline
├── tests/
│   ├── test_m1_sample.py     # M1 ingestion sample test
│   └── test_m2_retrieval.py  # M2 retrieval, abstention & tamper checks
├── ui/
│   └── app.py                # Streamlit citation demo UI
└── requirements.txt
```

## Setup & Usage
```bash
# 1. Create virtual environment and install dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Run M1 ingestion test & M2 retrieval verification
PYTHONPATH=. python3 tests/test_m1_sample.py
PYTHONPATH=. python3 tests/test_m2_retrieval.py

# 3. Run M3 evaluation harness
PYTHONPATH=. python3 eval/run_eval.py --top-k 3

# 4. Launch Streamlit UI
PYTHONPATH=. streamlit run ui/app.py
```

## Evaluation Metrics (eval/eval_report.json)

| Metric | Value | Description |
| :--- | :---: | :---|
| total_cases| 16 | Test cases spanning R-01 through R-08 |
| top_k | 3 | Retrieved chunks per query |
| recall_at_k | 0.7857 | Fraction of expected chunk_ids retrieved in top-k |
| citation_precision | 1.0 | Fraction of cited chunk_ids present in retrieved context |
| faithfulness | 1.0 | Fraction of answered queries containing all required facts |
| abstention_accuracy | 0.875 | Accuracy on answered vs. insufficient_evidence |
| p95_latency_ms | 44.63 | 95th-percentile query latency (ms) |


