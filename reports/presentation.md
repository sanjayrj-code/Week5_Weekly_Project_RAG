# Enterprise RAG – Five-Minute Presentation

**Project:** Week 5 Weekly Project
**Date:** 8 December 2026
**Presentation duration:** Approximately 5 minutes

---

## Slide 1 – Project Overview (40 seconds)

### Enterprise RAG Assistant

**Objective:** Build an AI assistant that answers enterprise questions using company documents and structured business data.

Key capabilities:
- Retrieve information from enterprise knowledge sources.
- Generate answers using retrieved context.
- Evaluate answer quality using a golden dataset.
- Reduce unsupported answers through evidence-based retrieval and abstention.

**Speaker notes:**

The goal was to build a reliable enterprise question-answering system. Instead of relying only on the language model's general knowledge, the assistant retrieves relevant company information and uses that information to formulate answers.

---

## Slide 2 – What We Tested (50 seconds)

### Three Retrieval Configurations

| Variant | Configuration |
|---|---|
| A | Vector search, smaller chunks, no reranker |
| B | Hybrid search, no reranker |
| C | Hybrid search with cross-encoder reranking |

Evaluation approach:
- 30 golden questions.
- Same answer model.
- Four RAGAS evaluation metrics.
- Generation timing and API cost tracking.

**Speaker notes:**

We compared three configurations using the same evaluation questions. This helped us understand how retrieval strategy, chunk size, and reranking affect answer quality.

---

## Slide 3 – Evaluation Results (60 seconds)

### Variant Comparison

| Metric | A | B | C |
|---|---:|---:|---:|
| Faithfulness | 75.00% | 76.92% | **96.15%** |
| Answer relevancy | **81.00%** | 61.42% | 75.44% |
| Context precision | 92.86% | 58.33% | **93.33%** |
| Context recall | **84.38%** | 68.75% | 75.00% |

**Main finding:** Variant C achieved the strongest faithfulness and context precision scores.

Chart: `results/part5/variant_comparison.png`

**Speaker notes:**

Variant C performed best in faithfulness and context precision. Variant A performed better in answer relevancy and context recall. This is an important trade-off: the best configuration depends on which quality measures matter most to the business.

---

## Slide 4 – Recommended Configuration (50 seconds)

### Variant C – Hybrid Retrieval + Reranking

- Chunk size: 700
- Chunk overlap: 100
- Hybrid retrieval with BM25 weight 0.5
- Cross-encoder reranking enabled
- Answer model: openai/gpt-4o-mini
- Embedding model: sentence-transformers/all-MiniLM-L6-v2

**Why recommend it?**

It achieved:
- 96.15% faithfulness.
- 93.33% context precision.

Average generation time was approximately 1.23 seconds per question.

**Speaker notes:**

We recommend Variant C for a controlled pilot because it produced the strongest measured faithfulness and context precision. It takes slightly longer than the other configurations due to reranking.

---

## Slide 5 – Can We Trust the Answers? (50 seconds)

### Trust Through Evidence and Evaluation

The system supports answer reliability through:
- Retrieval from enterprise information sources.
- Context-based answer generation.
- Source references where available.
- Golden dataset evaluation.
- Abstention when information cannot be found.
- Human verification for important decisions.

**Important:** Automated evaluation scores do not guarantee that every answer is correct.

**Speaker notes:**

We can build confidence by checking whether answers are supported by retrieved information and by testing against reviewed reference answers. However, no AI system should be treated as infallible. Important HR, financial, and policy decisions should have human oversight.

---

## Slide 6 – What If an Answer Is Wrong? (50 seconds)

### Continuous Improvement Process

1. User flags the incorrect answer.
2. Review the question, answer, and retrieved sources.
3. Identify whether the problem is retrieval, source quality, or generation.
4. Correct the source or system configuration.
5. Add the question to the golden dataset.
6. Run regression evaluation before deployment.

### Next Steps

- Expand the golden dataset.
- Conduct controlled repeat experiments.
- Monitor answer quality.
- Introduce user feedback and escalation.
- Validate production cost and performance.

**Speaker notes:**

Incorrect answers should be treated as improvement opportunities. We need an investigation process, human escalation, and regression testing to ensure that fixes improve the system without breaking existing behavior.

---

## Closing Statement (10 seconds)

Variant C is the recommended configuration for a controlled enterprise pilot. The evaluation demonstrates promising faithfulness and retrieval precision, while further testing, monitoring, and human oversight remain necessary before production deployment.
