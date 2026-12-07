
"""Task 3: BM25 and vector-search baselines with source-based top-3 evaluation."""

from .common import RESULTS, save_json
from .task1 import ingest, HASH_FILE
from rank_bm25 import BM25Okapi
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import re
import csv


QUESTIONS = [
    "What is the annual leave entitlement?",
    "HR-204 carry forward policy",
    "Who is eligible for parental leave?",
    "What is the notice period?",
    "Engineering department employee count",
    "employee 101 leave balance",
    "How is overtime approved?",
    "What does policy IT-110 say about passwords?",
    "When are payslips published?",
    "Can unused annual leave be carried forward?"
]

# Ground truth is based on the actual files in data/pdfs and data/csv.
# None means the information is not available in the supplied documents.
EXPECTED_SOURCES = {
    QUESTIONS[0]: "HR-204_Leave_Policy.pdf",
    QUESTIONS[1]: "HR-204_Leave_Policy.pdf",
    QUESTIONS[2]: "HR-310_Parental_Leave.pdf",
    QUESTIONS[3]: None,
    QUESTIONS[4]: "employees.csv",
    QUESTIONS[5]: "leaves.csv",
    QUESTIONS[6]: None,
    QUESTIONS[7]: "IT-110_Access_Security.pdf",
    QUESTIONS[8]: None,
    QUESTIONS[9]: "HR-204_Leave_Policy.pdf",
}


def tokenize(text):
    """Return correctly tokenized lowercase words."""
    return re.findall(r"\w+", text.lower())


def build_indexes(chunk_size=700, chunk_overlap=100):
    """Load all current files and build BM25 and vector indexes."""

    HASH_FILE.parent.mkdir(parents=True, exist_ok=True)

    # Rebuild all documents for retrieval evaluation.
    HASH_FILE.write_text("{}", encoding="utf-8")

    docs = ingest(
    chunk_size=chunk_size,
    chunk_overlap=chunk_overlap
)

    if not docs:
        raise RuntimeError("No documents found. Check data/pdfs and data/csv.")

    tokenized_docs = [tokenize(doc.page_content) for doc in docs]

    bm25 = BM25Okapi(tokenized_docs)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vector = Chroma.from_documents(
        docs,
        embeddings,
        collection_name="enterprise_rag"
    )

    return docs, bm25, vector


def source_name(doc):
    return doc.metadata.get("file_name", "unknown")


def bm25_search(query, docs, bm25, k=3):
    scores = bm25.get_scores(tokenize(query))
    indexes = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )[:k]

    return [docs[i] for i in indexes]


def vector_search(query, vector, k=3):
    return vector.similarity_search(query, k=k)


def evaluate_hit(retrieved_docs, expected_source):
    if expected_source is None:
        return None

    return any(
        source_name(doc) == expected_source
        for doc in retrieved_docs
    )


def main():
    docs, bm25, vector = build_indexes()

    rows = []

    for question in QUESTIONS:
        expected = EXPECTED_SOURCES[question]

        bm25_results = bm25_search(question, docs, bm25, k=3)
        vector_results = vector_search(question, vector, k=3)

        bm25_hit = evaluate_hit(bm25_results, expected)
        vector_hit = evaluate_hit(vector_results, expected)

        rows.append({
            "question": question,
            "expected_source": expected or "Not available",
            "bm25_hit": bm25_hit,
            "vector_hit": vector_hit,
            "bm25_sources": [
                source_name(doc) for doc in bm25_results
            ],
            "vector_sources": [
                source_name(doc) for doc in vector_results
            ]
        })

    supported_rows = [
        row for row in rows
        if row["expected_source"] != "Not available"
    ]

    total = len(supported_rows)

    bm25_hits = sum(row["bm25_hit"] for row in supported_rows)
    vector_hits = sum(row["vector_hit"] for row in supported_rows)

    summary = {
        "total_questions": len(rows),
        "supported_questions": total,
        "unsupported_questions": len(rows) - total,
        "bm25_hits": bm25_hits,
        "bm25_hit_rate": round(bm25_hits / total, 4) if total else 0,
        "vector_hits": vector_hits,
        "vector_hit_rate": round(vector_hits / total, 4) if total else 0,
        "evaluation": rows
    }

    save_json("task3_baseline_results.json", summary)

    # Create a submission-ready CSV table.
    csv_path = RESULTS / "task3_baseline_comparison.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        writer.writerow([
            "Question",
            "Expected source",
            "BM25 hit (Y/N/N/A)",
            "Vector hit (Y/N/N/A)"
        ])

        for row in rows:
            writer.writerow([
                row["question"],
                row["expected_source"],
                "N/A" if row["bm25_hit"] is None
                else ("Y" if row["bm25_hit"] else "N"),
                "N/A" if row["vector_hit"] is None
                else ("Y" if row["vector_hit"] else "N")
            ])

    print("\nTASK 3 - BM25 VS VECTOR SEARCH")
    print("-" * 90)

    print(
        f"{'Question':48} {'BM25':10} {'Vector':10}"
    )
    print("-" * 90)

    for row in rows:
        b = "N/A" if row["bm25_hit"] is None else (
            "Y" if row["bm25_hit"] else "N"
        )
        v = "N/A" if row["vector_hit"] is None else (
            "Y" if row["vector_hit"] else "N"
        )

        print(f"{row['question'][:47]:48} {b:10} {v:10}")

    print("-" * 90)
    print(f"Supported questions: {total}/{len(rows)}")
    print(f"BM25: {bm25_hits}/{total} ({bm25_hits / total:.1%})")
    print(f"Vector: {vector_hits}/{total} ({vector_hits / total:.1%})")

    print("\nFOUR-LINE COMPARISON")
    print("1. BM25 uses keyword matching and can perform well with exact policy IDs.")
    print("2. Vector search uses semantic similarity and can find meaning-based matches.")
    print("3. BM25 may miss relevant content when the query uses different wording.")
    print("4. Vector search may overlook exact codes or identifiers.")

    print("\nSaved:")
    print(" - results/task3_baseline_results.json")
    print(" - results/task3_baseline_comparison.csv")


if __name__ == "__main__":
    main()
