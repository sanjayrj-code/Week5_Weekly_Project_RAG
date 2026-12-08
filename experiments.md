# Enterprise RAG – Experiment Log

**Project:** Week 5 Weekly Project – Enterprise RAG
**Date:** 2026-12-08
**Python:** 3.12.10
**Answer model:** `openai/gpt-4o-mini`
**Embedding model:** `sentence-transformers/all-MiniLM-L6-v2`
**Reranker:** `cross-encoder/ms-marco-MiniLM-L-6-v2`

---

## Experiment 1 – Retrieval Configuration Comparison (Part 5, Task 1)

**Objective:** Compare three RAG configurations using the same 30-question golden dataset.

### Configurations

| Setting | Variant A | Variant B | Variant C |
|---|---|---|---|
| Chunk size | 256 | 512 | 700 |
| Chunk overlap | 50 | 75 | 100 |
| Retrieval | Vector | Hybrid | Hybrid |
| BM25 weight | N/A | 0.5 | 0.5 |
| Cross-encoder reranker | No | No | Yes |

### Results

| Metric | Variant A | Variant B | Variant C |
|---|---:|---:|---:|
| Faithfulness | 0.7500 | 0.7692 | 0.9615 |
| Answer relevancy | 0.8100 | 0.6142 | 0.7544 |
| Context precision | 0.9286 | 0.5833 | 0.9333 |
| Context recall | 0.8438 | 0.6875 | 0.7500 |

All three configurations were evaluated against 30 golden questions.

### Performance and generation cost

| Measurement | A | B | C |
|---|---:|---:|---:|
| Average generation time/question | 1.1173 sec | 1.0907 sec | 1.2304 sec |
| Total generation time | 33.5188 sec | 32.7220 sec | 36.9129 sec |
| Generation tokens | 7,713 | 7,557 | 8,171 |
| Recorded generation API cost | $0.0012951 | $0.0012474 | $0.0013638 |

Generation API cost per 1,000 questions, estimated by scaling the 30-question run:

- Variant A: approximately $0.04317
- Variant B: approximately $0.04158
- Variant C: approximately $0.04546

These are generation-only estimates. They exclude RAGAS evaluator API costs and assume similar usage per question.

### Decision

Select Variant C as the recommended configuration because it achieved the strongest faithfulness and context precision. Variant A performed better in answer relevancy and context recall, so Variant C is not the best on every metric.

**Learning:** Hybrid retrieval combined with cross-encoder reranking can improve the relevance and faithfulness of retrieved context. The additional reranking step also increases generation time slightly.

**Artifacts:**
- `results/part5/variant_comparison.csv`
- `results/part5/variant_comparison.png`
- `results/part5/all_variants_summary.json`
- Variant-specific answer, timing, and metric files.

---

## Experiment 2 – Policy-Aware Answer Improvement (Part 5, Task 2)

**Objective:** Compare original and policy-aware answer generation on eight selected questions.

**Model:** `openai/gpt-4o-mini`

### Results

| Metric | Baseline | Improved |
|---|---:|---:|
| Faithfulness | 0.6429 | Not available |
| Answer relevancy | 0.2593 | 0.4619 |
| Context precision | 0.7143 | 0.5000 |
| Context recall | 0.4167 | 0.2500 |

The improved faithfulness score was unavailable and is not treated as zero.

### Observations

- Answer relevancy increased.
- Context precision and context recall decreased.
- The three unanswerable questions continued to receive an abstention response.
- The improved approach did not consistently outperform the baseline.
- SQL and CSV retrieval were unchanged.
- The targeted policy filter should not be treated as a universal retrieval rule.

### Decision

Do not replace the recommended Variant C configuration with the policy-aware experiment. Retain the experiment as a targeted improvement with mixed results.

**Learning:** A more restrictive retrieval or answer policy can improve some answer characteristics while reducing the amount of useful supporting context. Improvements must be checked against multiple metrics and the reference answers.

**Artifacts:**
- `results/part5/task2/task2_answer_comparison.csv`
- `results/part5/task2/task2_baseline_metrics.csv`
- `results/part5/task2/task2_improved_metrics.csv`
- `results/part5/task2/task2_analysis.md`

---

## Experiment 3 – Repeat Evaluation and Score Variation (Part 5, Task 3)

**Objective:** Repeat the selected Variant C evaluation to observe score variation.

**Shared configuration:** Hybrid retrieval, BM25 weight 0.5, chunk size 700, overlap 100, cross-encoder reranking, 30 golden questions, and the same answer model.

### Results

| Metric | Run 1 | Run 2 |
|---|---:|---:|
| Faithfulness | 1.0000 | 1.0000 |
| Answer relevancy | 0.6511 | 0.7896 |
| Context precision | 0.7857 | 1.0000 |
| Context recall | 0.7917 | 0.8000 |

### Observations

- Faithfulness remained stable.
- Answer relevancy and context precision increased in Run 2.
- Context recall changed only slightly.
- Evaluation scores can vary between runs and should be interpreted alongside answer-level review.

### Important limitation

The two runs were not perfectly controlled. Run 1 used the original output-token allowance. Run 2 used a 512-token maximum after an API insufficient-credit error. The retrieval configuration, prompt, model, dataset, and evaluation metrics remained the same, but the output-token ceiling differed.

Therefore, the score differences cannot be attributed solely to model randomness.

### Decision

Retain Variant C as the recommended configuration. Do not interpret Run 2 as proof that the configuration became universally better.

**Artifacts:**
- `results/part5/task3/task3_score_variation.csv`
- `results/part5/task3/task3_repeat_summary.json`
- `results/part5/task3/task3_analysis.md`

---

## Software Versions

The following versions were recorded in the experiment summary:

| Package | Version |
|---|---|
| Python | 3.12.10 |
| ragas | 0.4.4 |
| langchain-community | 0.4.2 |
| langchain-chroma | 1.2.0 |
| langchain-huggingface | 1.3.0 |
| sentence-transformers | 6.3.0 |
| rank-bm25 | 0.2.2 |
| openai | 3.65.0 |
| pandas | 3.1.2 |
| matplotlib | 3.11.2 |

**Answer model:** `openai/gpt-4o-mini`
**Embedding model:** `sentence-transformers/all-MiniLM-L6-v2`
**Reranker model:** `cross-encoder/ms-marco-MiniLM-L-6-v2`

---

## Existing Git Commit History

Branch: `feature/enterprise-rag`

| Commit | Message |
|---|---|
| `498db44` | Complete Week 5 Enterprise RAG weekly project |
| `ab94a6f` | Complete Week 5 Enterprise RAG weekly project |

These commits existed before the current Part 6 documentation work.

---

## Overall Conclusion

Variant C is the recommended configuration when faithfulness and context precision are the primary priorities. Variant A remains a useful alternative when answer relevancy and context recall are more important.

The policy-aware experiment showed mixed results and should remain targeted. Repeated evaluation demonstrated that RAGAS scores can vary, and that experimental conditions must be controlled before attributing score changes to a particular modification.

All metrics should be interpreted with manual answer verification. Missing evaluation scores are unavailable measurements, not zero scores.
