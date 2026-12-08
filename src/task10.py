
"""Task 10: Targeted failure analysis and improvement experiment."""

import csv
import json
import time

import pandas as pd
from dotenv import load_dotenv
from ragas import EvaluationDataset, evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)

from src.common import ROOT, RESULTS, save_json
from src.task3 import build_indexes
from src.task4 import hybrid_search
from src.task5 import load_reranker, rerank_documents
from src.task8 import (
    MODEL_NAME,
    answer_client,
    evaluator_llm,
    evaluator_embeddings,
)

load_dotenv(ROOT / ".env")

PART5_DIR = RESULTS / "part5"
OUTPUT_DIR = PART5_DIR / "task2"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ORIGINAL_ANSWERS = PART5_DIR / "variant_C_answers.json"

TARGET_QUESTIONS = [
    "What is the exact maximum number of annual leave days that can be carried forward?",
    "What is the name of employee 101?",
    "Does the policy specify the exact number of annual leave days for every employee?",
    "How many employees belong to the HR department in the enterprise database?",
    "How many months of parental leave are granted to every employee?",
    "Which leave type is recorded for employee 102?",
    "Can unused annual leave be carried forward?",
    "Who reviews parental leave eligibility?",
]


def load_original_records():
    with ORIGINAL_ANSWERS.open("r", encoding="utf-8") as file:
        records = json.load(file)

    selected = [
        item for item in records
        if item.get("user_input") in TARGET_QUESTIONS
    ]

    if len(selected) != 8:
        raise ValueError(
            f"Expected 8 original records, found {len(selected)}"
        )

    return selected


def build_indexes_safely():
    hash_file = ROOT / "data" / "file_hashes.json"
    original = hash_file.read_bytes() if hash_file.exists() else None

    try:
        return build_indexes(
            chunk_size=700,
            chunk_overlap=100,
        )
    finally:
        if original is not None:
            hash_file.write_bytes(original)


def retrieve_baseline(question, docs, bm25, vector, reranker):
    candidates = hybrid_search(
        question, docs, bm25, vector, k=20, weight=0.5
    )

    ranked, _, _ = rerank_documents(
        question, candidates, reranker
    )

    return [
        doc.page_content for doc in ranked[:5]
        if doc.page_content.strip()
    ]


def retrieve_improved(question, docs, bm25, vector, reranker):
    candidates = hybrid_search(
        question, docs, bm25, vector, k=20, weight=0.5
    )

    ranked, _, _ = rerank_documents(
        question, candidates, reranker
    )

    policy_question = any(
        term in question.lower()
        for term in (
            "annual leave",
            "parental leave",
            "carry forward",
            "carried forward",
            "leave requests",
            "leave eligibility",
        )
    )

    if policy_question:
        policy_docs = [
            doc for doc in ranked
            if any(
                term in doc.page_content.lower()
                for term in (
                    "hr-204",
                    "hr-310",
                    "annual leave policy",
                    "parental leave policy",
                )
            )
        ]

        ranked = policy_docs + [
            doc for doc in ranked
            if doc not in policy_docs
        ]

    return [
        doc.page_content for doc in ranked[:5]
        if doc.page_content.strip()
    ]


def improve_answer(question, contexts):
    context_text = "\n\n".join(contexts)

    prompt = f"""
You are an enterprise HR and IT support assistant.

Answer using ONLY the supplied context.

Rules:
1. Never invent facts or use outside knowledge.
2. If requested information is absent, answer exactly:
   I don't know
3. For employee questions, include the employee identifier
   and requested fact when available.
4. For count questions, give the number and a short explanation.
5. For policy questions, state the relevant condition or limitation.
6. Keep answers concise, complete, and factual.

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
                "content": "Answer accurately using only the evidence.",
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0,
    )

    return response.choices[0].message.content.strip()


def run_metrics(records, filename):
    dataset = EvaluationDataset.from_list([
        {
            "user_input": item["user_input"],
            "retrieved_contexts": item["retrieved_contexts"],
            "response": item["response"],
            "reference": item["reference"],
        }
        for item in records
    ])

    metrics = [
        faithfulness,
        answer_relevancy,
        context_precision,
        context_recall,
    ]

    for metric in metrics:
        metric.llm = evaluator_llm

    answer_relevancy.embeddings = evaluator_embeddings

    result = evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=evaluator_llm,
        embeddings=evaluator_embeddings,
        raise_exceptions=False,
        show_progress=True,
    )

    frame = result.to_pandas()
    frame.to_csv(OUTPUT_DIR / filename, index=False)

    return frame


def summarize_metrics(frame):
    summary = {}

    for name in (
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
    ):
        if name in frame.columns:
            values = pd.to_numeric(
                frame[name], errors="coerce"
            ).dropna()

            summary[name] = (
                round(float(values.mean()), 4)
                if not values.empty else None
            )

    return summary


def main():
    print("=" * 65)
    print("PART 5 - TASK 2: FAILURE ANALYSIS")
    print("=" * 65)

    original_records = load_original_records()

    records_by_question = {
        item["user_input"]: item
        for item in original_records
    }

    print("Selected questions:", len(original_records))

    print("\nBuilding retrieval indexes...")
    docs, bm25, vector = build_indexes_safely()

    print("Loading cross-encoder...")
    reranker = load_reranker()

    baseline_records = []
    improved_records = []
    comparison = []

    for index, question in enumerate(TARGET_QUESTIONS, start=1):
        print(f"\n[{index}/8] {question}")

        original = records_by_question[question]

        is_structured = (
            original.get("source", "").endswith(".csv")
            or original.get("source", "").startswith("enterprise.db:")
        )

        if is_structured:
            baseline_contexts = original["retrieved_contexts"]
            improved_contexts = original["retrieved_contexts"]
            retrieval_change = "Structured retrieval unchanged"
        else:
            baseline_contexts = retrieve_baseline(
                question, docs, bm25, vector, reranker
            )
            improved_contexts = retrieve_improved(
                question, docs, bm25, vector, reranker
            )
            retrieval_change = "Policy-aware reranking filter"

        baseline = {
            **original,
            "retrieved_contexts": baseline_contexts,
        }

        start = time.perf_counter()

        improved_answer = improve_answer(
            question, improved_contexts
        )

        latency = time.perf_counter() - start

        improved = {
            **original,
            "retrieved_contexts": improved_contexts,
            "response": improved_answer,
        }

        baseline_records.append(baseline)
        improved_records.append(improved)

        comparison.append({
            "question": question,
            "original_answer": original["response"],
            "improved_answer": improved_answer,
            "reference": original["reference"],
            "original_context_count": len(baseline_contexts),
            "improved_context_count": len(improved_contexts),
            "retrieval_change": retrieval_change,
            "generation_latency_seconds": round(latency, 3),
        })

        print("Original:", original["response"])
        print("Improved:", improved_answer)
        print("Retrieval change:", retrieval_change)

    save_json("task2_baseline_records.json", baseline_records)
    save_json("task2_improved_records.json", improved_records)
    save_json("task2_answer_comparison.json", comparison)

    print("\nEvaluating baseline...")
    baseline_metrics = run_metrics(
        baseline_records,
        "task2_baseline_metrics.csv",
    )

    print("\nEvaluating improved results...")
    improved_metrics = run_metrics(
        improved_records,
        "task2_improved_metrics.csv",
    )

    summary = {
        "questions": 8,
        "model": MODEL_NAME,
        "baseline_metrics": summarize_metrics(baseline_metrics),
        "improved_metrics": summarize_metrics(improved_metrics),
        "remaining_limitations": [
            "Seven original Variant C questions had no RAGAS scores.",
            "SQL and CSV retrieval was kept unchanged.",
            "The policy filter is a targeted experiment, not a universal rule.",
            "RAGAS scores require manual verification against references.",
        ],
    }

    save_json("task2_summary.json", summary)

    csv_path = OUTPUT_DIR / "task2_answer_comparison.csv"

    with csv_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(comparison[0].keys()),
        )
        writer.writeheader()
        writer.writerows(comparison)

    print("\n" + "=" * 65)
    print("TASK 2 SUMMARY")
    print("=" * 65)
    print(json.dumps(summary, indent=2))
    print("\nResults saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
