
"""Task 11: Part 5 - Repeat Variant C evaluation."""

import copy
import csv
import json
from datetime import datetime, timezone

from src.common import ROOT
from src import task8
from src import task9


OUTPUT_DIR = ROOT / "results" / "part5" / "task3"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def generate_answer_with_limit(question, contexts):
    """Use the original Task 9 prompt with a smaller output-token limit."""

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
        max_tokens=512,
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


def main():
    print("=" * 70)
    print("PART 5 - TASK 3: REPEATED EVALUATION")
    print("=" * 70)

    records = task8.load_golden_dataset()

    if len(records) != 30:
        raise ValueError(
            f"Expected 30 golden questions, found {len(records)}."
        )

    variant_c = next(
        copy.deepcopy(variant)
        for variant in task9.VARIANTS
        if variant["name"] == "C"
    )

    original_output_dir = task9.OUTPUT_DIR
    original_generator = task9.generate_answer_with_usage
    summaries = []

    try:
        # Use the smaller token limit for the remaining repeat run.
        task9.generate_answer_with_usage = generate_answer_with_limit

        for run_number in (1, 2):
            run_dir = OUTPUT_DIR / f"run_{run_number}"
            run_dir.mkdir(parents=True, exist_ok=True)

            summary_path = run_dir / "variant_C_summary.json"

            # Preserve and reuse Run 1 instead of paying to repeat it.
            if summary_path.exists():
                print(f"\nRun {run_number} already has a saved summary.")
                summary = json.loads(
                    summary_path.read_text(encoding="utf-8")
                )
                summaries.append(summary)

                if run_number == 1:
                    print("Preserving completed Run 1.")
                    continue

            else:
                print("\n" + "=" * 70)
                print(f"REPEAT RUN {run_number} OF 2")
                print("=" * 70)

                task9.OUTPUT_DIR = run_dir

                summary = task9.run_variant(
                    copy.deepcopy(variant_c),
                    records,
                )

                summary["run_number"] = run_number
                summary_path.write_text(
                    json.dumps(summary, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )

                summaries.append(summary)

    finally:
        task9.OUTPUT_DIR = original_output_dir
        task9.generate_answer_with_usage = original_generator

    metric_names = [
        "faithfulness",
        "answer_relevancy",
        "context_precision_with_reference",
        "context_recall",
    ]

    comparison = []

    for metric in metric_names:
        run1 = summaries[0]["metrics"].get(metric)
        run2 = summaries[1]["metrics"].get(metric)

        difference = (
            run2 - run1
            if run1 is not None and run2 is not None
            else None
        )

        comparison.append({
            "metric": metric,
            "run_1": run1,
            "run_2": run2,
            "difference_run2_minus_run1": difference,
            "absolute_difference": (
                abs(difference) if difference is not None else None
            ),
        })

    comparison_path = OUTPUT_DIR / "task3_score_variation.csv"

    with comparison_path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(comparison[0].keys()),
        )
        writer.writeheader()
        writer.writerows(comparison)

    final_summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": "Repeated Variant C evaluation",
        "golden_questions": len(records),
        "model": task8.MODEL_NAME,
        "configuration": variant_c,
        "runs": summaries,
        "score_variation": comparison,
        "run_2_generation_max_tokens": 512,
        "interpretation_note": (
            "Run 2 uses the same prompt and retrieval configuration as "
            "Run 1, with a 512-token output ceiling to reduce API credit "
            "requirements. Null values indicate unavailable RAGAS scores, "
            "not zero performance."
        ),
    }

    summary_path = OUTPUT_DIR / "task3_repeat_summary.json"
    summary_path.write_text(
        json.dumps(final_summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n" + "=" * 70)
    print("REPEATED EVALUATION SUMMARY")
    print("=" * 70)

    for item in comparison:
        print(
            f"{item['metric']}: "
            f"Run 1={item['run_1']}, "
            f"Run 2={item['run_2']}, "
            f"Difference={item['difference_run2_minus_run1']}"
        )

    print("\nComparison:", comparison_path)
    print("Summary:", summary_path)


if __name__ == "__main__":
    main()
