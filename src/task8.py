"""Task 8: End-to-end RAG evaluation using RAGAS."""

import argparse
import csv
import json
import os
import sqlite3
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI, OpenAI
from ragas import EvaluationDataset, evaluate
from ragas.llms import llm_factory
from langchain_community.embeddings import HuggingFaceEmbeddings
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)

from src.common import ROOT, RESULTS, save_json
from src.task3 import build_indexes, source_name
from src.task4 import hybrid_search
from src.task5 import load_reranker, rerank_documents


load_dotenv(ROOT / ".env")

MODEL_NAME = "openai/gpt-4o-mini"
DATABASE = ROOT / "data" / "database" / "enterprise.db"
GOLDEN_DATASET = ROOT / "data" / "golden_30.jsonl"
CSV_DIR = ROOT / "data" / "csv"

api_key = os.getenv("OPENROUTER_API_KEY")
if not api_key:
    raise ValueError("OPENROUTER_API_KEY is missing from .env")

# Route RAGAS internal OpenAI clients through OpenRouter.
os.environ["OPENAI_API_KEY"] = api_key
os.environ["OPENAI_BASE_URL"] = "https://openrouter.ai/api/v1"

answer_client = OpenAI(
    api_key=api_key,
    base_url="https://openrouter.ai/api/v1",
)

async_client = AsyncOpenAI(
    api_key=api_key,
    base_url="https://openrouter.ai/api/v1",
)

evaluator_llm = llm_factory(
    MODEL_NAME,
    client=async_client,
)

evaluator_embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


def load_golden_dataset():
    records = []

    with GOLDEN_DATASET.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                records.append(json.loads(line))

    return records


def load_csv_context(source):
    path = CSV_DIR / source

    if not path.exists():
        return []

    with path.open("r", encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))

    if not rows:
        return []

    return [
        "CSV source: " + source + "\n"
        + json.dumps(rows, indent=2, ensure_ascii=False)
    ]


def load_sql_context(source):
    table = source.split(":", 1)[1]

    allowed_tables = {"employees", "leaves", "payslips"}
    if table not in allowed_tables:
        raise ValueError(f"Unsupported SQL table: {table}")

    # Open the existing database in read-only mode.
    connection = sqlite3.connect(
        f"file:{DATABASE.as_posix()}?mode=ro",
        uri=True,
    )

    try:
        columns = connection.execute(
            f"PRAGMA table_info({table})"
        ).fetchall()

        rows = connection.execute(
            f"SELECT * FROM {table}"
        ).fetchall()

        return [
            f"SQL table: {table}\n"
            f"Columns: {columns}\n"
            f"Rows: {rows}"
        ]
    finally:
        connection.close()


def retrieve_pdf_context(question, docs, bm25, vector, reranker):
    ranked_docs = hybrid_search(
        question,
        docs,
        bm25,
        vector,
        k=20,
        weight=0.5,
    )

    reranked_docs, _, _ = rerank_documents(
        question,
        ranked_docs,
        reranker,
    )

    return [
        doc.page_content
        for doc in reranked_docs[:5]
        if doc.page_content.strip()
    ]


def retrieve_context(record, docs, bm25, vector, reranker):
    source = record["source"]
    question = record["question"]

    if source.startswith("enterprise.db:"):
        return load_sql_context(source)

    if source.endswith(".csv"):
        return load_csv_context(source)

    # PDF questions and unanswerable questions use document retrieval.
    return retrieve_pdf_context(
        question,
        docs,
        bm25,
        vector,
        reranker,
    )


def generate_answer(question, contexts):
    context_text = "\n\n".join(contexts)

    if not context_text.strip():
        context_text = "No relevant information was retrieved."

    prompt = f"""
You are an enterprise HR and IT support assistant.

Answer the user's question using ONLY the supplied context.

Rules:
1. Do not invent facts or use outside knowledge.
2. If the context does not contain the requested information,
   answer exactly: I don't know
3. Keep the answer concise and factual.
4. Preserve exact names, dates, amounts, and numbers from the context.
5. Do not claim that information is available when it is absent.

CONTEXT:
{context_text}

QUESTION:
{question}

ANSWER:
"""

    response = answer_client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": "You are a careful, evidence-grounded assistant.",
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
        temperature=0,
        max_tokens=1024,
    )

    return response.choices[0].message.content.strip()


def create_evaluation_record(record, docs, bm25, vector, reranker):
    question = record["question"]

    contexts = retrieve_context(
        record,
        docs,
        bm25,
        vector,
        reranker,
    )

    answer = generate_answer(question, contexts)

    print("\nQuestion:", question)
    print("Source:", record["source"])
    print("Answer:", answer)
    print("Retrieved contexts:", len(contexts))

    return {
        "user_input": question,
        "retrieved_contexts": contexts,
        "response": answer,
        "reference": record["ground_truth"],
        "source": record["source"],
    }


def run_evaluation(limit=None):
    records = load_golden_dataset()

    if limit is not None:
        records = records[:limit]

    print("=" * 65)
    print("TASK 8: END-TO-END RAGAS EVALUATION")
    print("=" * 65)
    print("Questions to evaluate:", len(records))
    print("Evaluator model:", MODEL_NAME)

    print("\nBuilding retrieval indexes...")
    docs, bm25, vector = build_indexes(
        chunk_size=700,
        chunk_overlap=100,
    )

    print("Documents indexed:", len(docs))
    print("\nLoading cross-encoder reranker...")
    reranker = load_reranker()

    evaluation_records = []

    for index, record in enumerate(records, start=1):
        print(f"\n{'=' * 65}")
        print(f"Evaluating question {index}/{len(records)}")

        result = create_evaluation_record(
            record,
            docs,
            bm25,
            vector,
            reranker,
        )
        evaluation_records.append(result)

    # Save generated answers and contexts before metric evaluation.
    output_name = (
        "task8_first5_answers.json"
        if limit is not None
        else "task8_all30_answers.json"
    )
    save_json(output_name, evaluation_records)
    print(f"\nSaved generated answers: results/{output_name}")

    ragas_records = [
        {
            "user_input": item["user_input"],
            "retrieved_contexts": item["retrieved_contexts"],
            "response": item["response"],
            "reference": item["reference"],
        }
        for item in evaluation_records
    ]

    dataset = EvaluationDataset.from_list(ragas_records)

    metrics = [
        faithfulness,
        answer_relevancy,
        context_precision,
        context_recall,
    ]

    # Use the configured OpenRouter evaluator and local embeddings.
    for metric in metrics:
        metric.llm = evaluator_llm

    answer_relevancy.embeddings = evaluator_embeddings

    print("\nRunning RAGAS metrics...")
    result = evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=evaluator_llm,
        embeddings=evaluator_embeddings,
        raise_exceptions=False,
        show_progress=True,
    )

    result_df = result.to_pandas()
    result_csv = (
        RESULTS / (
            "task8_first5_metrics.csv"
            if limit is not None
            else "task8_all30_metrics.csv"
        )
    )
    result_df.to_csv(result_csv, index=False)

    summary = {
        "questions_evaluated": len(records),
        "metrics": {},
        "answers_file": output_name,
        "metrics_file": result_csv.name,
    }

    for metric in [
        "faithfulness",
        "answer_relevancy",
        "context_precision_with_reference",
        "context_recall",
    ]:
        if metric in result_df.columns:
            values = result_df[metric].dropna()
            summary["metrics"][metric] = (
                float(values.mean()) if not values.empty else None
            )

    summary_name = (
        "task8_first5_summary.json"
        if limit is not None
        else "task8_all30_summary.json"
    )
    save_json(summary_name, summary)

    print("\n" + "=" * 65)
    print("RAGAS EVALUATION SUMMARY")
    print("=" * 65)
    print(json.dumps(summary, indent=2))
    print("\nEvaluation completed successfully.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Number of golden questions to evaluate. Default: 5.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Evaluate the complete golden dataset.",
    )

    args = parser.parse_args()

    run_evaluation(limit=None if args.all else args.limit)
