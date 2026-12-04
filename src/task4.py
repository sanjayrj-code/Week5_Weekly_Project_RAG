
"""Task 4: Weighted Reciprocal Rank Fusion and hybrid evaluation."""

from .task3 import (
    QUESTIONS,
    EXPECTED_SOURCES,
    build_indexes,
    bm25_search,
    vector_search,
    evaluate_hit,
    source_name,
)
from .common import RESULTS, save_json

import csv
import matplotlib.pyplot as plt


def document_key(doc):
    """Identify a retrieved chunk using its content and source metadata."""
    return (
        doc.page_content,
        doc.metadata.get("file_name", ""),
        doc.metadata.get("page", None),
        doc.metadata.get("row", None),
    )


def hybrid_search(query, docs, bm25, vector, k=3, weight=0.5):
    """
    Combine BM25 and vector rankings using weighted RRF.

    weight controls BM25 contribution.
    1 - weight controls vector contribution.
    """

    if not 0 <= weight <= 1:
        raise ValueError("weight must be between 0 and 1")

    # Get both ranked result lists.
    bm25_results = bm25_search(query, docs, bm25, k=k)
    vector_results = vector_search(query, vector, k=k)

    # Map original documents to their indexes.
    index_by_key = {
        document_key(doc): index
        for index, doc in enumerate(docs)
    }

    fused_scores = {}

    # BM25 contribution.
    for rank, doc in enumerate(bm25_results, start=1):
        idx = index_by_key[document_key(doc)]
        fused_scores[idx] = (
            fused_scores.get(idx, 0)
            + weight / (60 + rank)
        )

    # Vector contribution.
    for rank, doc in enumerate(vector_results, start=1):
        idx = index_by_key.get(document_key(doc))

        if idx is not None:
            fused_scores[idx] = (
                fused_scores.get(idx, 0)
                + (1 - weight) / (60 + rank)
            )

    ranked_indexes = sorted(
        fused_scores,
        key=lambda idx: fused_scores[idx],
        reverse=True
    )

    return [docs[idx] for idx in ranked_indexes[:k]]


def calculate_metrics(rows, method):
    """Calculate top-3 hit rate for supported questions only."""

    supported = [
        row for row in rows
        if row["expected_source"] != "Not available"
    ]

    hits = sum(row[method] is True for row in supported)
    total = len(supported)

    return {
        "hits": hits,
        "total": total,
        "hit_rate": hits / total if total else 0
    }


def main():
    docs, bm25, vector = build_indexes()

    # Evaluate BM25 and vector baselines once.
    baseline_rows = []

    for question in QUESTIONS:
        expected = EXPECTED_SOURCES[question]

        b_results = bm25_search(question, docs, bm25, k=3)
        v_results = vector_search(question, vector, k=3)

        baseline_rows.append({
            "question": question,
            "expected_source": expected or "Not available",
            "bm25_hit": evaluate_hit(b_results, expected),
            "vector_hit": evaluate_hit(v_results, expected),
        })

    bm25_metrics = calculate_metrics(baseline_rows, "bm25_hit")
    vector_metrics = calculate_metrics(baseline_rows, "vector_hit")

    # Evaluate all requested BM25 weights.
    sweep_results = {}
    best_rate = -1
    best_weights = []

    for step in range(11):
        weight = round(step / 10, 1)
        hybrid_rows = []

        for question in QUESTIONS:
            expected = EXPECTED_SOURCES[question]

            retrieved = hybrid_search(
                question,
                docs,
                bm25,
                vector,
                k=3,
                weight=weight
            )

            hybrid_rows.append({
                "question": question,
                "expected_source": expected or "Not available",
                "hybrid_hit": evaluate_hit(retrieved, expected),
                "hybrid_sources": [
                    source_name(doc) for doc in retrieved
                ]
            })

        metrics = calculate_metrics(hybrid_rows, "hybrid_hit")

        sweep_results[str(weight)] = {
            **metrics,
            "evaluation": hybrid_rows
        }

        if metrics["hit_rate"] > best_rate:
            best_rate = metrics["hit_rate"]
            best_weights = [weight]
        elif metrics["hit_rate"] == best_rate:
            best_weights.append(weight)

    # Choose the first weight among tied best weights for the comparison table.
    # All tied weights are reported below.
    best_weight = best_weights[0]
    best_hybrid_rows = sweep_results[str(best_weight)]["evaluation"]

    # Build submission comparison table.
    comparison_rows = []

    for base, hybrid in zip(baseline_rows, best_hybrid_rows):
        comparison_rows.append({
            "question": base["question"],
            "expected_source": base["expected_source"],
            "bm25_hit": base["bm25_hit"],
            "vector_hit": base["vector_hit"],
            "hybrid_hit": hybrid["hybrid_hit"],
        })

    hybrid_metrics = calculate_metrics(
        comparison_rows,
        "hybrid_hit"
    )

    summary = {
        "supported_questions": bm25_metrics["total"],
        "unsupported_questions": len(QUESTIONS) - bm25_metrics["total"],
        "bm25": bm25_metrics,
        "vector": vector_metrics,
        "hybrid_at_selected_weight": {
            "weight": best_weight,
            **hybrid_metrics
        },
        "best_weights": best_weights,
        "weight_sweep": sweep_results,
        "comparison": comparison_rows
    }

    save_json("task4_weight_sweep.json", summary)

    # Write the comparison CSV.
    csv_path = RESULTS / "task4_hybrid_comparison.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        writer.writerow([
            "Question",
            "Expected source",
            "BM25 hit (Y/N/N/A)",
            "Vector hit (Y/N/N/A)",
            "Hybrid hit (Y/N/N/A)"
        ])

        for row in comparison_rows:
            def display(value):
                if value is None:
                    return "N/A"
                return "Y" if value else "N"

            writer.writerow([
                row["question"],
                row["expected_source"],
                display(row["bm25_hit"]),
                display(row["vector_hit"]),
                display(row["hybrid_hit"])
            ])

    # Create the bonus weight-sweep graph.
    weights = [round(i / 10, 1) for i in range(11)]
    hit_rates = [
        sweep_results[str(w)]["hit_rate"] * 100
        for w in weights
    ]

    plt.figure(figsize=(9, 5))
    plt.plot(weights, hit_rates, marker="o")
    plt.xlabel("BM25 weight")
    plt.ylabel("Top-3 hit rate (%)")
    plt.title("Hybrid Search: Hit Rate vs BM25 Weight")
    plt.xticks(weights)
    plt.ylim(0, 105)
    plt.grid(True)
    plt.tight_layout()

    graph_path = RESULTS / "task4_weight_sweep.png"
    plt.savefig(graph_path, dpi=150)
    plt.close()

    # Display results.
    print("\nTASK 4 - HYBRID SEARCH COMPARISON")
    print("-" * 90)
    print(f"Supported questions: {bm25_metrics['total']}")
    print(
        f"BM25:   {bm25_metrics['hits']}/{bm25_metrics['total']} "
        f"({bm25_metrics['hit_rate']:.1%})"
    )
    print(
        f"Vector: {vector_metrics['hits']}/{vector_metrics['total']} "
        f"({vector_metrics['hit_rate']:.1%})"
    )
    print(
        f"Hybrid: {hybrid_metrics['hits']}/{hybrid_metrics['total']} "
        f"({hybrid_metrics['hit_rate']:.1%})"
    )

    print("\nWEIGHT SWEEP")
    print("-" * 50)

    for weight in weights:
        result = sweep_results[str(weight)]
        print(
            f"BM25 weight={weight:.1f}: "
            f"{result['hits']}/{result['total']} "
            f"({result['hit_rate']:.1%})"
        )

    print("\nBest tested BM25 weight(s):", best_weights)

    if len(best_weights) > 1:
        print("Several weights tied for the highest observed hit rate.")
    else:
        print("This weight achieved the highest observed hit rate.")

    print("\nRRF formula:")
    print("Score = BM25_weight / (60 + BM25_rank)")
    print("      + (1 - BM25_weight) / (60 + Vector_rank)")

    print("\nSaved files:")
    print(" - results/task4_weight_sweep.json")
    print(" - results/task4_hybrid_comparison.csv")
    print(" - results/task4_weight_sweep.png")


if __name__ == "__main__":
    main()
