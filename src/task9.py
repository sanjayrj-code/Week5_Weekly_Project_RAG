
"""Task 9: Part 5 - Three controlled RAG configuration experiments."""

import csv
import json
import math
import time
from datetime import datetime, timezone
from importlib.metadata import version, PackageNotFoundError

import matplotlib.pyplot as plt
import pandas as pd
from ragas import EvaluationDataset, evaluate

from src.common import ROOT
from src.task1 import HASH_FILE
from src.task3 import build_indexes, vector_search
from src.task4 import hybrid_search
from src.task5 import load_reranker, rerank_documents
from src import task8


OUTPUT_DIR = ROOT / "results" / "part5"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FINAL_TOP_K = 5
RETRIEVAL_TOP_K = 20

VARIANTS = [
    {
        "name": "A",
        "description": "Vector search without reranking",
        "chunk_size": 256,
        "chunk_overlap": 50,
        "retrieval": "vector",
        "bm25_weight": None,
        "reranker": False,
    },
    {
        "name": "B",
        "description": "Hybrid search without reranking",
        "chunk_size": 512,
        "chunk_overlap": 75,
        "retrieval": "hybrid",
        "bm25_weight": 0.5,
        "reranker": False,
    },
    {
        "name": "C",
        "description": "Hybrid search with cross-encoder reranking",
        "chunk_size": 700,
        "chunk_overlap": 100,
        "retrieval": "hybrid",
        "bm25_weight": 0.5,
        "reranker": True,
    },
]


def package_version(package_name):
    try:
        return version(package_name)
    except PackageNotFoundError:
        return "not installed"


def build_indexes_safely(chunk_size, chunk_overlap):
    """Build indexes while preserving the existing ingestion hash file."""

    existed = HASH_FILE.exists()
    original_content = HASH_FILE.read_bytes() if existed else None

    try:
        return build_indexes(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    finally:
        if existed:
            HASH_FILE.write_bytes(original_content)
        elif HASH_FILE.exists():
            HASH_FILE.unlink()


def generate_answer_with_usage(question, contexts):
    """Generate an answer and capture API usage when returned by the provider."""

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

    response = task8.answer_client.chat.completions.create(
        model=task8.MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": "You are a precise enterprise support assistant.",
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0,
    )

    answer = response.choices[0].message.content or ""
    usage = getattr(response, "usage", None)

    usage_data = {}
    if usage is not None:
        if hasattr(usage, "model_dump"):
            usage_data = usage.model_dump()
        elif isinstance(usage, dict):
            usage_data = usage

    return answer.strip(), {
        "prompt_tokens": usage_data.get("prompt_tokens", 0) or 0,
        "completion_tokens": usage_data.get("completion_tokens", 0) or 0,
        "total_tokens": usage_data.get("total_tokens", 0) or 0,
        "cost_usd": usage_data.get("cost"),
    }


def retrieve_variant_context(
    record,
    docs,
    bm25,
    vector,
    reranker,
    variant,
):
    """Use the same CSV and SQL routing as Task 8."""

    source = record["source"]
    question = record["question"]

    if source.startswith("enterprise.db:"):
        return task8.load_sql_context(source)

    if source.endswith(".csv"):
        return task8.load_csv_context(source)

    if variant["retrieval"] == "vector":
        retrieved = vector_search(
            question,
            vector,
            k=RETRIEVAL_TOP_K,
        )

    else:
        retrieved = hybrid_search(
            question,
            docs,
            bm25,
            vector,
            k=RETRIEVAL_TOP_K,
            weight=variant["bm25_weight"],
        )

    if variant["reranker"]:
        retrieved, _, _ = rerank_documents(
            question,
            retrieved,
            reranker,
        )

    return [
        doc.page_content
        for doc in retrieved[:FINAL_TOP_K]
    ]


def run_variant(variant, records):
    """Run one configuration against the complete golden dataset."""

    name = variant["name"]

    print("\n" + "=" * 70)
    print(f"EXPERIMENT VARIANT {name}")
    print(variant["description"])
    print("=" * 70)

    print("Building indexes...")
    docs, bm25, vector = build_indexes_safely(
        variant["chunk_size"],
        variant["chunk_overlap"],
    )

    print("Indexed documents:", len(docs))

    reranker = None
    if variant["reranker"]:
        print("Loading cross-encoder reranker...")
        reranker = load_reranker()

    evaluation_records = []
    question_timings = []
    total_prompt_tokens = 0
    total_completion_tokens = 0
    reported_costs = []

    for index, record in enumerate(records, start=1):
        question = record["question"]
        start = time.perf_counter()

        contexts = retrieve_variant_context(
            record,
            docs,
            bm25,
            vector,
            reranker,
            variant,
        )

        answer, usage = generate_answer_with_usage(
            question,
            contexts,
        )

        elapsed = time.perf_counter() - start

        total_prompt_tokens += usage["prompt_tokens"]
        total_completion_tokens += usage["completion_tokens"]

        if usage["cost_usd"] is not None:
            reported_costs.append(float(usage["cost_usd"]))

        evaluation_records.append({
            "user_input": question,
            "retrieved_contexts": contexts,
            "response": answer,
            "reference": record["ground_truth"],
            "source": record["source"],
        })

        question_timings.append({
            "question": question,
            "elapsed_seconds": round(elapsed, 4),
            "retrieved_context_count": len(contexts),
            "prompt_tokens": usage["prompt_tokens"],
            "completion_tokens": usage["completion_tokens"],
            "total_tokens": usage["total_tokens"],
        })

        print(
            f"[{index}/{len(records)}] "
            f"{elapsed:.2f}s | "
            f"contexts={len(contexts)} | "
            f"{question[:65]}"
        )

    # Save generated answers and timings before RAGAS evaluation.
    answers_path = OUTPUT_DIR / f"variant_{name}_answers.json"
    answers_path.write_text(
        json.dumps(evaluation_records, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    timing_path = OUTPUT_DIR / f"variant_{name}_timings.json"
    timing_path.write_text(
        json.dumps(question_timings, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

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
        task8.faithfulness,
        task8.answer_relevancy,
        task8.context_precision,
        task8.context_recall,
    ]

    for metric in metrics:
        metric.llm = task8.evaluator_llm

    task8.answer_relevancy.embeddings = task8.evaluator_embeddings

    print("\nRunning RAGAS evaluation for variant", name)

    evaluation_start = time.perf_counter()

    result = evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=task8.evaluator_llm,
        embeddings=task8.evaluator_embeddings,
        raise_exceptions=False,
        show_progress=True,
    )

    evaluation_seconds = time.perf_counter() - evaluation_start
    result_df = result.to_pandas()

    metrics_path = OUTPUT_DIR / f"variant_{name}_metrics.csv"
    result_df.to_csv(metrics_path, index=False)

    # Support the column names used by the installed RAGAS version.
    column_candidates = {
        "faithfulness": ["faithfulness"],
        "answer_relevancy": ["answer_relevancy"],
        "context_precision_with_reference": [
            "context_precision_with_reference",
            "context_precision",
        ],
        "context_recall": ["context_recall"],
    }

    metric_summary = {}

    for metric_name, candidates in column_candidates.items():
        matching_column = next(
            (column for column in candidates if column in result_df.columns),
            None,
        )

        if matching_column is None:
            metric_summary[metric_name] = None
            continue

        values = pd.to_numeric(
            result_df[matching_column],
            errors="coerce",
        ).dropna()

        metric_summary[metric_name] = (
            float(values.mean()) if not values.empty else None
        )

    summary = {
        **variant,
        "questions_evaluated": len(records),
        "metrics": metric_summary,
        "average_question_seconds": (
            sum(item["elapsed_seconds"] for item in question_timings)
            / len(question_timings)
            if question_timings else 0
        ),
        "total_generation_seconds": sum(
            item["elapsed_seconds"] for item in question_timings
        ),
        "ragas_evaluation_seconds": evaluation_seconds,
        "generation_prompt_tokens": total_prompt_tokens,
        "generation_completion_tokens": total_completion_tokens,
        "generation_total_tokens": (
            total_prompt_tokens + total_completion_tokens
        ),
        "generation_api_cost_usd": (
            sum(reported_costs) if reported_costs else None
        ),
        "answers_file": answers_path.name,
        "timings_file": timing_path.name,
        "metrics_file": metrics_path.name,
    }

    summary_path = OUTPUT_DIR / f"variant_{name}_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\nVariant", name, "summary:")
    print(json.dumps(summary, indent=2))

    return summary


def create_comparison_outputs(summaries):
    """Create the experiment comparison CSV and four-metric bar chart."""

    comparison_path = OUTPUT_DIR / "variant_comparison.csv"

    metric_names = [
        "faithfulness",
        "answer_relevancy",
        "context_precision_with_reference",
        "context_recall",
    ]

    with comparison_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.writer(file)

        writer.writerow([
            "Variant",
            "Description",
            "Chunk size",
            "Chunk overlap",
            "Retrieval",
            "BM25 weight",
            "Reranker",
            "Faithfulness",
            "Answer relevancy",
            "Context precision",
            "Context recall",
            "Average question seconds",
            "Generation prompt tokens",
            "Generation completion tokens",
            "Generation API cost USD",
        ])

        for summary in summaries:
            metrics = summary["metrics"]

            writer.writerow([
                summary["name"],
                summary["description"],
                summary["chunk_size"],
                summary["chunk_overlap"],
                summary["retrieval"],
                summary["bm25_weight"],
                summary["reranker"],
                metrics["faithfulness"],
                metrics["answer_relevancy"],
                metrics["context_precision_with_reference"],
                metrics["context_recall"],
                summary["average_question_seconds"],
                summary["generation_prompt_tokens"],
                summary["generation_completion_tokens"],
                summary["generation_api_cost_usd"],
            ])

    # Four-metric comparison chart.
    labels = [
        "Faithfulness",
        "Answer relevancy",
        "Context precision",
        "Context recall",
    ]

    values = [
        [
            summary["metrics"][metric]
            if summary["metrics"][metric] is not None
            else float("nan")
            for metric in metric_names
        ]
        for summary in summaries
    ]

    x = list(range(len(labels)))
    width = 0.24

    plt.figure(figsize=(11, 6))

    for index, summary in enumerate(summaries):
        positions = [
            position + (index - 1) * width
            for position in x
        ]

        plt.bar(
            positions,
            values[index],
            width,
            label=f"Variant {summary['name']}",
        )

    plt.xticks(x, labels, rotation=10)
    plt.ylabel("RAGAS score")
    plt.title("Part 5: RAG Configuration Comparison")
    plt.ylim(0, 1.05)
    plt.legend()
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()

    chart_path = OUTPUT_DIR / "variant_comparison.png"
    plt.savefig(chart_path, dpi=160)
    plt.close()

    return comparison_path, chart_path


def main():
    print("=" * 70)
    print("PART 5 - TASK 1: THREE RAG CONFIGURATION EXPERIMENTS")
    print("=" * 70)

    records = task8.load_golden_dataset()

    if len(records) != 30:
        raise ValueError(
            f"Expected exactly 30 golden questions, found {len(records)}."
        )

    print("Golden questions:", len(records))
    print("Answer model:", task8.MODEL_NAME)
    print("Embedding model: sentence-transformers/all-MiniLM-L6-v2")
    print("Reranker: cross-encoder/ms-marco-MiniLM-L-6-v2")

    summaries = []

    for variant in VARIANTS:
        summaries.append(run_variant(variant, records))

    comparison_path, chart_path = create_comparison_outputs(summaries)

    final_summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "golden_questions": len(records),
        "answer_model": task8.MODEL_NAME,
        "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
        "reranker_model": "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "python_packages": {
            package: package_version(package)
            for package in [
                "ragas",
                "langchain-community",
                "langchain-chroma",
                "langchain-huggingface",
                "sentence-transformers",
                "rank-bm25",
                "openai",
                "pandas",
                "matplotlib",
            ]
        },
        "variants": summaries,
        "comparison_csv": comparison_path.name,
        "comparison_chart": chart_path.name,
        "cost_note": (
            "Generation API cost is recorded only when returned by the "
            "provider. RAGAS evaluator API costs are not included. "
            "A missing cost value means the provider did not return one."
        ),
    }

    summary_path = OUTPUT_DIR / "all_variants_summary.json"
    summary_path.write_text(
        json.dumps(final_summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n" + "=" * 70)
    print("ALL THREE EXPERIMENTS COMPLETED")
    print("=" * 70)
    print("Comparison:", comparison_path)
    print("Chart:", chart_path)
    print("Summary:", summary_path)

    for summary in summaries:
        print(
            f"\nVariant {summary['name']}: "
            f"{summary['metrics']}"
        )


if __name__ == "__main__":
    main()
