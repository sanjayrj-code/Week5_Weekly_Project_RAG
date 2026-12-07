
"""Task 5: Hybrid retrieval with cross-encoder reranking."""

import csv
import time

from sentence_transformers import CrossEncoder

from .task3 import (
    QUESTIONS,
    EXPECTED_SOURCES,
    build_indexes,
    source_name,
)
from .task4 import hybrid_search
from .common import RESULTS, save_json


MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

RETRIEVAL_TOP_K = 20
FINAL_TOP_K = 5

# Cache reranked results for repeated questions.
RERANK_CACHE = {}


def load_reranker():
    """Load the cross-encoder model."""
    print(f"Loading cross-encoder: {MODEL_NAME}")
    return CrossEncoder(MODEL_NAME)


def rerank_documents(question, documents, reranker):
    """Rerank retrieved documents using the cross-encoder."""

    if not documents:
        return [], 0.0, False

    # Reuse cached results for repeated queries.
    cache_key = (
        question,
        tuple(doc.page_content for doc in documents)
    )

    if cache_key in RERANK_CACHE:
        return RERANK_CACHE[cache_key], 0.0, True

    pairs = [
        (question, doc.page_content)
        for doc in documents
    ]

    start_time = time.perf_counter()

    scores = reranker.predict(
        pairs,
        show_progress_bar=False
    )

    elapsed = time.perf_counter() - start_time

    ranked = sorted(
        zip(documents, scores),
        key=lambda item: float(item[1]),
        reverse=True
    )

    reranked_documents = [
        doc for doc, score in ranked
    ]

    RERANK_CACHE[cache_key] = reranked_documents

    return reranked_documents, elapsed, False


def find_correct_rank(documents, expected_source):
    """Find the first position containing the expected source."""

    if expected_source is None:
        return None

    for rank, doc in enumerate(documents, start=1):
        if source_name(doc) == expected_source:
            return rank

    return None


def evaluate_question(
    question,
    expected_source,
    docs,
    bm25,
    vector,
    reranker
):
    """Retrieve, rerank and evaluate one question."""

    # Retrieve top 20 using existing hybrid search.
    before_results = hybrid_search(
        question,
        docs,
        bm25,
        vector,
        k=RETRIEVAL_TOP_K,
        weight=0.5
    )

    before_rank = find_correct_rank(
        before_results,
        expected_source
    )

    # Cross-encoder reranking.
    reranked_results, latency, cache_used = rerank_documents(
        question,
        before_results,
        reranker
    )

    # Keep only the final top 5.
    final_results = reranked_results[:FINAL_TOP_K]

    after_rank = find_correct_rank(
        final_results,
        expected_source
    )

    return {
        "question": question,
        "expected_source": expected_source or "Not available",
        "rank_before": before_rank,
        "rank_after": after_rank,
        "found_before": before_rank is not None,
        "found_after": after_rank is not None,
        "reranking_latency_ms": round(latency * 1000, 2),
        "cache_used": cache_used,
        "before_sources": [
            source_name(doc) for doc in before_results
        ],
        "after_sources": [
            source_name(doc) for doc in final_results
        ]
    }


def main():

    RESULTS.mkdir(parents=True, exist_ok=True)

    print("\nPART 3 - CROSS-ENCODER RERANKER")
    print("=" * 75)

    # Reuse the existing Part 1 and Part 2 indexing pipeline.
    docs, bm25, vector = build_indexes()

    reranker = load_reranker()

    evaluation_rows = []

    for question in QUESTIONS:

        expected = EXPECTED_SOURCES[question]

        print(f"\nEvaluating: {question}")

        result = evaluate_question(
            question,
            expected,
            docs,
            bm25,
            vector,
            reranker
        )

        evaluation_rows.append(result)

        print(f"Rank before: {result['rank_before']}")
        print(f"Rank after:  {result['rank_after']}")
        print(
            f"Reranking latency: "
            f"{result['reranking_latency_ms']} ms"
        )

    # Evaluate supported questions only.
    supported = [
        row for row in evaluation_rows
        if row["expected_source"] != "Not available"
    ]

    before_ranks = [
        row["rank_before"]
        for row in supported
        if row["rank_before"] is not None
    ]

    after_ranks = [
        row["rank_after"]
        for row in supported
        if row["rank_after"] is not None
    ]

    latencies = [
        row["reranking_latency_ms"]
        for row in evaluation_rows
        if not row["cache_used"]
    ]

    summary = {
        "model": MODEL_NAME,
        "retrieval_top_k": RETRIEVAL_TOP_K,
        "final_top_k": FINAL_TOP_K,
        "total_questions": len(evaluation_rows),
        "supported_questions": len(supported),
        "before_average_rank": (
            round(sum(before_ranks) / len(before_ranks), 2)
            if before_ranks else None
        ),
        "after_average_rank": (
            round(sum(after_ranks) / len(after_ranks), 2)
            if after_ranks else None
        ),
        "before_top5_hits": sum(
            row["found_before"] for row in supported
        ),
        "after_top5_hits": sum(
            row["found_after"] for row in supported
        ),
        "average_reranking_latency_ms": (
            round(sum(latencies) / len(latencies), 2)
            if latencies else 0
        ),
        "evaluation": evaluation_rows
    }

    save_json("task5_reranker_results.json", summary)

    # Create submission-ready CSV.
    csv_path = RESULTS / "task5_reranker_comparison.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as file:

        writer = csv.writer(file)

        writer.writerow([
            "Question",
            "Expected Source",
            "Rank Before",
            "Rank After",
            "Latency (ms)",
            "Cache Used"
        ])

        for row in evaluation_rows:
            writer.writerow([
                row["question"],
                row["expected_source"],
                row["rank_before"] or "Not found",
                row["rank_after"] or "Not found",
                row["reranking_latency_ms"],
                row["cache_used"]
            ])

    # Display final results.
    print("\n" + "=" * 75)
    print("RERANKING EVALUATION SUMMARY")
    print("=" * 75)

    print(
        "Average correct rank before:",
        summary["before_average_rank"]
    )

    print(
        "Average correct rank after:",
        summary["after_average_rank"]
    )

    print(
        "Correct chunks in final top 5:",
        f"{summary['after_top5_hits']}/{len(supported)}"
    )

    print(
        "Average additional reranking latency:",
        f"{summary['average_reranking_latency_ms']} ms"
    )

    print("\nBI-ENCODER VS CROSS-ENCODER")
    print("1. A bi-encoder independently converts queries and documents into embeddings.")
    print("2. Vector search compares these embeddings to find semantically similar chunks.")
    print("3. A cross-encoder jointly evaluates a query and document to produce a relevance score.")

    print("\nSaved:")
    print(" - results/task5_reranker_results.json")
    print(" - results/task5_reranker_comparison.csv")


if __name__ == "__main__":
    main()
