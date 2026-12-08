# Task 3 – Repeat Evaluation and Score Variation

## Objective
Repeat the preferred Variant C evaluation to observe variation in RAGAS scores across two runs using the 30-question golden dataset.

## Configuration
- Retrieval: Hybrid search
- BM25 weight: 0.5
- Chunk size: 700
- Chunk overlap: 100
- Reranker: cross-encoder/ms-marco-MiniLM-L-6-v2
- Answer model: openai/gpt-4o-mini
- Questions: 30
- Metrics: Faithfulness, Answer Relevancy, Context Precision, Context Recall

## Results

| Metric | Run 1 | Run 2 | Difference |
|---|---:|---:|---:|
| Faithfulness | 1.0000 | 1.0000 | 0.0000 |
| Answer Relevancy | 0.6511 | 0.7896 | +0.1385 |
| Context Precision | 0.7857 | 1.0000 | +0.2143 |
| Context Recall | 0.7917 | 0.8000 | +0.0083 |

## Interpretation
Faithfulness remained stable at 1.0 across both runs. Answer relevancy and context precision increased in Run 2, while context recall remained nearly unchanged.

The results demonstrate that aggregate RAGAS scores can vary between evaluation runs. They should be interpreted alongside question-level results and manual reference-based checks.

## Experimental Limitation
Run 1 used the API default maximum output-token allowance. Run 2 used a 512-token maximum because the API returned an insufficient-credit error during the initial attempt.

The retrieval configuration, prompt, model, dataset, and RAGAS metrics remained the same, but the output-token limit differed. Therefore, this is not a perfectly controlled repeat, and the score differences cannot be attributed solely to run-to-run randomness.

## Decision
Retain Variant C as the preferred configuration based on the original three-variant comparison. Treat the repeat results as evidence of evaluation variability, not proof that Run 2 is a universally better configuration.

## Output Files
- run_1/variant_C_answers.json
- run_1/variant_C_timings.json
- run_1/variant_C_metrics.csv
- run_1/variant_C_summary.json
- run_2/variant_C_answers.json
- run_2/variant_C_timings.json
- run_2/variant_C_metrics.csv
- run_2/variant_C_summary.json
- task3_score_variation.csv
- task3_repeat_summary.json
