# Week 5 - Weekly Project: Enterprise RAG

## Project Overview

An Enterprise Retrieval-Augmented Generation (RAG) application that processes multiple data sources, answers questions using SQL function calling and document retrieval, and evaluates retrieval and answer quality.

The project demonstrates an end-to-end enterprise RAG workflow, including incremental ingestion, hybrid retrieval, reranking, configurable retrieval, golden dataset validation, and RAGAS evaluation.

## Technology Stack

- Python 3.12
- LangChain
- ChromaDB
- BM25 (`rank_bm25`)
- HuggingFace Sentence Transformers
- Cross-Encoder Reranking
- SQLite
- PyPDF
- Pandas
- PyYAML
- RAGAS
- OpenRouter API
- Pytest

## Project Tasks

### Task 1 - Multi-Source Data Ingestion

- Ingested three PDF policy documents.
- Processed two CSV files.
- Added metadata to document chunks.
- Implemented incremental ingestion using SHA-256 file hashing.
- Configured chunk size and chunk overlap.
- Generated an ingestion summary.

### Task 2 - SQL Function Calling and RAG Routing

- Created SQLite tables for employees, leaves, and payslips.
- Implemented three SQL functions:
  - `get_leave_balance`
  - `get_payslip`
  - `count_employees`
- Implemented RAG, SQL, and BOTH question routing.
- Evaluated eight questions.
- Routing checks: 8/8 passed.
- Answer correctness checks: 8/8 passed.

### Task 3 - BM25 and Vector Search

- Implemented BM25 keyword retrieval.
- Implemented vector similarity retrieval.
- Evaluated ten questions.
- Compared keyword retrieval with semantic retrieval.
- Recorded retrieval performance.

### Task 4 - Hybrid Search and Weight Optimization

- Implemented weighted Reciprocal Rank Fusion (RRF).
- Combined BM25 and vector retrieval.
- Tested BM25 weights from 0.0 to 1.0 in increments of 0.1.
- Best observed hit rate: 7/10 (70%).

### Task 5 - Cross-Encoder Reranking

- Implemented cross-encoder reranking.
- Compared document rankings before and after reranking.
- Evaluated seven questions.
- Correct source chunks appeared in the final top five for 7/7 questions.
- Recorded additional reranking latency.

### Task 6 - Configurable Retrieval Evaluation

- Added YAML-based retrieval configuration.
- Supported enabling and disabling BM25, vector search, and reranking.
- Compared retrieval configurations.
- Evaluated five PDF questions.
- Both configurations achieved 5/5 source hits.
- Measured retrieval latency with and without reranking.

### Task 7 - Golden Dataset Validation

- Created a 30-question golden dataset.
- Included PDF, CSV, SQL, and unanswerable questions.
- Validated required fields and unique questions.
- Verified expected question distribution:
  - PDF and unanswerable: 15
  - CSV: 8
  - SQL: 7
  - Unanswerable questions: 5
- Dataset validation passed.

### Task 8 - End-to-End RAGAS Evaluation

- Implemented end-to-end RAG answer generation and evaluation.
- Evaluated all 30 golden dataset questions.
- Used RAGAS metrics:
  - Faithfulness
  - Answer Relevancy
  - Context Precision
  - Context Recall
- Saved evaluation results as CSV and JSON files.

#### RAGAS Evaluation Results

| Metric | Average Score |
|---|---:|
| Faithfulness | 0.8833 |
| Answer Relevancy | 0.6993 |
| Context Precision | 0.8333 |
| Context Recall | 0.7833 |

All 30 questions received valid scores for all four metrics.

## Automated Testing

The project includes a pytest suite covering core functionality across the tasks.

Run the test suite:

```bash
python -m pytest tests/test_project.py -v
```

Latest test results:

- Total tests: 23
- Passed: 23
- Failed: 0

## Project Structure

```text
Week5_Weekly_Project_RAG/
|
|-- src/
|   |-- common.py
|   |-- task1.py
|   |-- task2.py
|   |-- task3.py
|   |-- task4.py
|   |-- task5.py
|   |-- task6.py
|   |-- task7.py
|   |-- task8.py
|   |-- recalculate_task8_metrics.py
|   |-- diagnose_task8_metrics.py
|
|-- data/
|   |-- pdfs/
|   |-- csv/
|   |-- database/
|   |-- golden_30.jsonl
|
|-- results/
|   |-- Task 1 to Task 8 evaluation outputs
|
|-- tests/
|   |-- test_project.py
|
|-- config.yaml
|-- requirements.txt
|-- run_all.py
|-- README.md
```

## Setup Instructions

### 1. Create and activate the virtual environment

```powershell
py -3.12 -m venv .venv312
.\.venv312\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### 3. Configure API credentials

Create a `.env` file in the project root:

```text
OPENROUTER_API_KEY=your_api_key
```

Keep `.env` out of version control.

## Running the Tasks

Run individual tasks:

```powershell
python -m src.task1
python -m src.task2
python -m src.task3
python -m src.task4
python -m src.task5
python -m src.task6
python -m src.task7
python -m src.task8 --all
```

Run automated tests:

```powershell
python -m pytest tests/test_project.py -v
```

## Evaluation Summary

| Task | Evaluation Result |
|---|---|
| Task 1 | Three PDFs and two CSVs processed |
| Task 2 | 8/8 routing and answer checks passed |
| Task 3 | Ten retrieval questions evaluated |
| Task 4 | 70% best observed hit rate |
| Task 5 | 7/7 correct sources in final top five |
| Task 6 | 5/5 source hits in both configurations |
| Task 7 | 30-question golden dataset validated |
| Task 8 | 30 questions evaluated using four RAGAS metrics |
| Pytest | 23/23 tests passed |

## Conclusion

This project demonstrates an end-to-end enterprise RAG application with multi-source ingestion, incremental file processing, SQL function calling, intelligent question routing, BM25 and vector retrieval, hybrid search, cross-encoder reranking, configurable retrieval, golden dataset validation, and RAGAS-based evaluation.

The evaluation results provide measurable insight into retrieval quality, answer faithfulness, answer relevancy, context precision, and context recall.
