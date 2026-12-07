
"""Task 6: Configurable retrieval and reranker ON/OFF comparison."""

import csv
import time
import yaml

from .common import RESULTS, save_json
from .task3 import (
    QUESTIONS,
    EXPECTED_SOURCES,
    build_indexes,
    bm25_search,
    vector_search,
    source_name,
)
from .task4 import hybrid_search
from .task5 import load_reranker, rerank_documents


CONFIG_PATH = "config.yaml"

# Five PDF questions for a comparable retrieval evaluation.
TEST_QUESTIONS = [
    "What is the annual leave entitlement?",
    "HR-204 carry forward policy",
    "Who is eligible for parental leave?",
    "What does policy IT-110 say about passwords?",
    "Can unused annual leave be carried forward?"
]


def load_config():
    """Read retrieval settings from YAML."""

    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    settings = config["retrieval"]

    if not settings["use_bm25"] and not settings["use_vector"]:
        raise ValueError("At least one retrieval method must be enabled.")

    return config


def retrieve_documents(
    question,
    docs,
    bm25,
    vector,
    settings
):
    """Retrieve using the configured search methods."""

    k = settings["top_k"]
    weight = settings["bm25_weight"]

    use_bm25 = settings["use_bm25"]
    use_vector = settings["use_vector"]

    if use_bm25 and use_vector:
        return hybrid_search(
            question,
            docs,
            bm25,
            vector,
            k=k,
            weight=weight
        )

    if use_bm25:
        return bm25_search(question, docs, bm25, k=k)

    return vector_search(question, vector, k=k)


def evaluate_configuration(
    questions,
    docs,
    bm25,
    vector,
    reranker,
    config,
    use_reranker
):
    """Run retrieval with reranker enabled or disabled."""

    settings = config["retrieval"]
    rows = []

    for question in questions:

        started = time.perf_counter()

        retrieved = retrieve_documents(
            question,
            docs,
            bm25,
            vector,
            settings
        )

        rerank_latency = 0.0

        if use_reranker:
            ranked, elapsed, cache_used = rerank_documents(
                question,
                retrieved,
                reranker
            )
            rerank_latency = elapsed * 1000
        else:
            ranked = retrieved
            cache_used = False

        final_docs = ranked[:settings["final_top_k"]]

        expected = EXPECTED_SOURCES[question]

        sources = list(dict.fromkeys(
            source_name(doc) for doc in final_docs
        ))

        correct_source = (
            expected is not None and expected in sources
        )

        contexts = [
            doc.page_content for doc in final_docs
        ]

        rows.append({
            "question": question,
            "expected_source": expected or "Not available",
            "reranker_enabled": use_reranker,
            "retrieved_sources": sources,
            "correct_source_found": correct_source,
            "contexts": contexts,
            "answer_quality": "Pending manual review",
            "retrieval_latency_ms": round(
                (time.perf_counter() - started) * 1000, 2
            ),
            "reranking_latency_ms": round(rerank_latency, 2),
            "cache_used": cache_used
        })

    return rows


def main():

    RESULTS.mkdir(parents=True, exist_ok=True)

    config = load_config()
    settings = config["retrieval"]

    print("\nPART 3 - CONFIGURABLE RETRIEVAL PIPELINE")
    print("=" * 75)

    print("Configuration:")
    print(yaml.safe_dump(config, sort_keys=False))

    # Build indexes using YAML chunk settings.
    docs, bm25, vector = build_indexes(
        chunk_size=settings["chunk_size"],
        chunk_overlap=settings["chunk_overlap"]
    )

    # Load cross-encoder only when enabled in the YAML.
    reranker = None

    if settings["use_reranker"]:
        reranker = load_reranker()

    # Run both configurations on the same five questions.
    print("\nRunning reranker OFF...")
    off_rows = evaluate_configuration(
        TEST_QUESTIONS,
        docs,
        bm25,
        vector,
        reranker,
        config,
        use_reranker=False
    )

    print("\nRunning reranker ON...")
    on_rows = evaluate_configuration(
        TEST_QUESTIONS,
        docs,
        bm25,
        vector,
        reranker,
        config,
        use_reranker=True
    ) if settings["use_reranker"] else []

    comparison = []

    for off, on in zip(off_rows, on_rows):

        comparison.append({
            "question": off["question"],
            "expected_source": off["expected_source"],
            "without_reranker": {
                "sources": off["retrieved_sources"],
                "source_found": off["correct_source_found"],
                "answer_quality": off["answer_quality"]
            },
            "with_reranker": {
                "sources": on["retrieved_sources"],
                "source_found": on["correct_source_found"],
                "answer_quality": on["answer_quality"]
            }
        })

    summary = {
        "configuration": config,
        "questions_tested": len(TEST_QUESTIONS),
        "reranker_off": off_rows,
        "reranker_on": on_rows,
        "comparison": comparison,
        "manual_review_note": (
            "Review retrieved contexts against each question. "
            "Assign Correct, Partly Correct or Wrong manually."
        )
    }

    save_json("task6_retrieval_comparison.json", summary)

    csv_path = RESULTS / "task6_retrieval_comparison.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as file:

        writer = csv.writer(file)

        writer.writerow([
            "Question",
            "Expected Source",
            "Reranker OFF Sources",
            "Reranker OFF Source Found",
            "Reranker ON Sources",
            "Reranker ON Source Found",
            "Quality OFF",
            "Quality ON"
        ])

        for item in comparison:

            writer.writerow([
                item["question"],
                item["expected_source"],
                "; ".join(
                    item["without_reranker"]["sources"]
                ),
                item["without_reranker"]["source_found"],
                "; ".join(
                    item["with_reranker"]["sources"]
                ),
                item["with_reranker"]["source_found"],
                item["without_reranker"]["answer_quality"],
                item["with_reranker"]["answer_quality"]
            ])

    print("\nCOMPARISON SUMMARY")
    print("-" * 75)

    print(f"Questions tested: {len(TEST_QUESTIONS)}")

    print(
        "Reranker OFF source hits:",
        sum(row["correct_source_found"] for row in off_rows),
        "/",
        len(off_rows)
    )

    if on_rows:
        print(
            "Reranker ON source hits:",
            sum(row["correct_source_found"] for row in on_rows),
            "/",
            len(on_rows)
        )

    print("\nManual answer-quality review is required.")
    print("\nSaved:")
    print(" - results/task6_retrieval_comparison.json")
    print(" - results/task6_retrieval_comparison.csv")


if __name__ == "__main__":
    main()
