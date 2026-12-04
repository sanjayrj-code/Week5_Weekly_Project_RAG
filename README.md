# Week 5 - Weekly Project: Enterprise RAG

## Project Overview
An Enterprise Retrieval-Augmented Generation (RAG) application that combines multi-source document ingestion, SQL function calling, BM25 retrieval, vector search, and hybrid search.

## Technology Stack
- Python 3.12
- LangChain
- ChromaDB
- BM25 (`rank_bm25`)
- HuggingFace Embeddings
- SQLite
- PyPDF

## Project Tasks

### Task 1 - Multi-Source Data Ingestion
- Ingested 3 PDF policy documents.
- Processed 2 CSV files.
- Added metadata to document chunks.
- Implemented incremental ingestion using file hashing.
- Generated an ingestion summary.

### Task 2 - SQL Function Calling and RAG Routing
- Created SQLite tables for employees, leaves, and payslips.
- Implemented three SQL functions:
  - `get_leave_balance`
  - `get_payslip`
  - `count_employees`
- Implemented RAG, SQL, and BOTH routing.
- Evaluated 8 questions.
- Routing checks: 8/8 passed.
- Answer correctness checks: 8/8 passed.

### Task 3 - BM25 and Vector Search
- Implemented BM25 keyword retrieval.
- Implemented vector similarity retrieval.
- Evaluated 10 questions.
- Compared exact keyword retrieval with semantic retrieval.
- Identified questions requiring improved document coverage.

### Task 4 - Hybrid Search
- Implemented weighted Reciprocal Rank Fusion (RRF).
- Tested BM25 weights from 0.0 to 1.0 in increments of 0.1.
- Best observed hit rate: 7/10 (70%).
- All tested weights produced the same hit rate.

## Project Structure

```text
Week5_Weekly_Project_RAG/
├── src/
│   ├── common.py
│   ├── task1.py
│   ├── task2.py
│   ├── task3.py
│   └── task4.py
├── data/
│   ├── pdfs/
│   ├── csv/
│   └── database/
├── results/
│   ├── task1_ingestion_summary.json
│   ├── task2_routing_results.json
│   ├── task3_baseline_results.json
│   └── task4_weight_sweep.json
├── requirements.txt
├── run_all.py
└── README.md
```

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run individual tasks:

```bash
python -m src.task1
python -m src.task2
python -m src.task3
python -m src.task4
```

Run all tasks:

```bash
python run_all.py
```

## Evaluation Summary

| Task | Result |
|---|---|
| Task 1 | 3 PDFs and 2 CSVs processed |
| Task 2 | 8/8 routing and answer checks passed |
| Task 3 | 10 retrieval questions evaluated |
| Task 4 | 70% best observed hit rate |

## Conclusion

The project demonstrates enterprise-style document ingestion, metadata handling, incremental processing, SQL function calling, query routing, keyword retrieval, vector retrieval, and hybrid search using Reciprocal Rank Fusion.