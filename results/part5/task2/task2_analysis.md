# Task 2 – Analysis of the Eight Worst-Scoring Questions

## Objective
Investigate eight low-scoring questions from Variant C, classify potential retrieval and generation issues, apply targeted improvements, and compare the results.

## Experiment
- Model: openai/gpt-4o-mini
- Questions: 8
- Baseline: Variant C
- Retrieval experiment: policy-aware reranking filter
- Generation experiment: stricter answer instructions
- Structured CSV and SQL retrieval: unchanged

## Aggregate Results

| Metric | Baseline | Improved |
|---|---:|---:|
| Faithfulness | 0.6429 | Not available |
| Answer relevancy | 0.2593 | 0.4619 |
| Context precision | 0.7143 | 0.5000 |
| Context recall | 0.4167 | 0.2500 |

## Manual Answer Review
All eight improved answers were factually consistent with their references.

- Three unanswerable questions correctly returned "I don't know".
- Employee 101 was correctly identified as Asha.
- The HR department count was correctly reported as one employee.
- Employee 102's leave type was correctly identified as Annual.
- The annual leave carry-forward answer correctly included manager approval and company limits.
- The parental leave eligibility answer correctly identified HR, but omitted the detail about confirming approved leave dates.

## Issue Classification

### Retrieval
The policy-aware filter did not improve aggregate context precision or context recall. It is a targeted experiment and should not be used as a universal retrieval rule.

### Generation
The stricter prompt improved answer relevancy numerically, but did not consistently improve answer completeness. One answer omitted a useful detail.

### Evaluation
The improved faithfulness score was unavailable. Seven original Variant C questions had no RAGAS scores. RAGAS results therefore require manual verification and should not be interpreted as definitive correctness judgments.

## Decision
Retain Variant C as the preferred configuration. Do not adopt the policy-aware filter as the default. Preserve the improved prompt as an experimental result rather than claiming it is a proven improvement.

## Learning
A higher answer-relevancy score does not necessarily mean better retrieval or more complete answers. Retrieval metrics, generation metrics, and manual reference-based review should be considered together.
