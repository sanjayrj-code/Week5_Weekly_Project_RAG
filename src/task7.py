
"""Task 7: Golden dataset validation."""

import json
from pathlib import Path

DATASET = Path("data/golden_30.jsonl")

REQUIRED_FIELDS = {
    "question",
    "ground_truth",
    "source",
    "page"
}


def validate_dataset():
    records = []
    errors = []

    with DATASET.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                errors.append(f"Blank line: {line_number}")
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                errors.append(
                    f"Invalid JSON on line {line_number}: {error}"
                )
                continue

            missing = REQUIRED_FIELDS - set(record.keys())

            if missing:
                errors.append(
                    f"Missing fields on line {line_number}: {missing}"
                )

            records.append(record)

    questions = [r["question"] for r in records]

    if len(questions) != len(set(questions)):
        errors.append("Duplicate questions found.")

    pdf_count = sum(
        r["source"].endswith(".pdf") or r["source"] == "unanswerable"
        for r in records
    )

    csv_count = sum(
        r["source"].endswith(".csv")
        for r in records
    )

    sql_count = sum(
        r["source"].startswith("enterprise.db")
        for r in records
    )

    unknown_count = sum(
        r["ground_truth"] == "I don't know"
        for r in records
    )

    print("\nGOLDEN DATASET VALIDATION")
    print("=" * 50)
    print("Total records:", len(records))
    print("PDF questions:", pdf_count)
    print("CSV questions:", csv_count)
    print("SQL questions:", sql_count)
    print("Unanswerable questions:", unknown_count)

    if len(records) != 30:
        errors.append("Expected exactly 30 records.")

    if (pdf_count, csv_count, sql_count) != (15, 8, 7):
        errors.append("Question category counts do not match requirements.")

    if unknown_count != 5:
        errors.append("Expected exactly 5 unanswerable questions.")

    if errors:
        print("\nVALIDATION FAILED")
        for error in errors:
            print("-", error)
        raise SystemExit(1)

    print("\nVALIDATION PASSED")

    return records


if __name__ == "__main__":
    validate_dataset()
