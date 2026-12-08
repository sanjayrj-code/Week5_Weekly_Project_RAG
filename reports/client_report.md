# Enterprise RAG – Client Evaluation Report

**Report date:** 8 December 2026
**Project:** Week 5 Enterprise RAG
**Evaluation dataset:** 30 golden questions
**Answer model:** openai/gpt-4o-mini

---

## 1. Executive Summary

This project developed and evaluated an Enterprise Retrieval-Augmented Generation (RAG) solution designed to answer questions using company documents and structured business data.

Three retrieval configurations were tested against the same 30-question golden dataset.

The recommended configuration is **Variant C: Hybrid Retrieval with Cross-Encoder Reranking**.

It achieved:
- 96.15% faithfulness score.
- 93.33% context precision score.
- 75.44% answer relevancy score.
- 75.00% context recall score.

These results indicate that Variant C was particularly effective at generating answers supported by retrieved information and selecting relevant context.

Variant A performed better in answer relevancy and context recall. The final configuration should therefore be selected according to business priorities.

---

## 2. Evaluation Results

| Evaluation Metric | Variant A | Variant B | Variant C |
|---|---:|---:|---:|
| Faithfulness | 75.00% | 76.92% | **96.15%** |
| Answer relevancy | **81.00%** | 61.42% | 75.44% |
| Context precision | 92.86% | 58.33% | **93.33%** |
| Context recall | **84.38%** | 68.75% | 75.00% |

All variants were evaluated using the same 30 golden questions.

### Business interpretation

- **Faithfulness:** Variant C had the strongest measured alignment between generated answers and retrieved context.
- **Context precision:** Variant C retrieved highly relevant supporting information.
- **Answer relevancy:** Variant A produced the strongest measured relevance score.
- **Context recall:** Variant A captured more of the expected reference information.

No single configuration won every metric. Variant C is recommended when answer support and retrieval precision are the highest priorities.

### Performance

| Measurement | Variant A | Variant B | Variant C |
|---|---:|---:|---:|
| Average generation time/question | 1.12 sec | 1.09 sec | 1.23 sec |
| Total generation time | 33.52 sec | 32.72 sec | 36.91 sec |
| Generation API cost for 30 questions | $0.0012951 | $0.0012474 | $0.0013638 |

Variant C takes slightly longer because it includes an additional reranking stage.

The estimated generation-only cost for 1,000 questions is approximately **$0.04546** for Variant C, based on scaling the observed 30-question generation cost.

This estimate excludes RAGAS evaluation costs, infrastructure, hosting, embedding computation, and other operational expenses. Actual costs depend on usage and provider pricing.

---

## 3. Recommended Configuration

**Recommended: Variant C**

| Configuration | Setting |
|---|---|
| Retrieval method | Hybrid retrieval |
| BM25 weight | 0.5 |
| Chunk size | 700 |
| Chunk overlap | 100 |
| Reranking | Enabled |
| Reranker | cross-encoder/ms-marco-MiniLM-L-6-v2 |
| Answer model | openai/gpt-4o-mini |
| Embedding model | sentence-transformers/all-MiniLM-L6-v2 |

### Why this configuration?

Variant C achieved the highest faithfulness and context precision scores in the comparison. These are important qualities for an enterprise assistant because business users need answers grounded in company information.

Variant A remains a reasonable alternative for use cases where answer relevancy and context recall take priority over the other measured metrics.

### Performance chart

The experiment comparison chart is available at:

`results/part5/variant_comparison.png`

---

## 4. Answer Trust and Reliability

The system uses retrieved company information to support generated answers.

Trust should be established through:
- Checking whether retrieved context supports the answer.
- Providing source references where available.
- Testing against a reviewed golden question dataset.
- Monitoring faithfulness and retrieval quality.
- Abstaining when the required information cannot be found.

A high faithfulness score is encouraging, but it does not guarantee that every answer is correct.

RAGAS metrics are automated evaluation indicators. Important business answers should also be reviewed against their original source documents and records.

---

## 5. What Happens If an Answer Is Wrong?

The recommended operational approach is:

1. Allow users to flag incorrect or unsupported answers.
2. Preserve the question, generated answer, and retrieved source information for investigation.
3. Check whether the source document contains the correct information.
4. Determine whether the issue came from retrieval, document quality, or answer generation.
5. Correct the source or retrieval configuration where necessary.
6. Add the question to the golden evaluation dataset.
7. Run regression evaluation before deploying the change.

For sensitive HR, financial, or policy decisions, the assistant should support human review rather than act as the final authority.

---

## 6. Limitations

The evaluation has several limitations:

- The golden dataset contains 30 questions and may not represent every real-world business query.
- Some RAGAS questions did not receive metric scores. Missing scores must not be interpreted as zero.
- The policy-aware experiment produced mixed results: answer relevancy increased, while context precision and recall decreased.
- The repeat evaluation was not perfectly controlled because Run 2 used a 512-token output limit after an API credit limitation.
- Generation cost estimates exclude evaluator API costs and infrastructure.
- Automated evaluation cannot replace human review of critical business answers.

---

## 7. Recommended Next Steps

1. Expand the golden dataset with additional real-world business questions.
2. Include more difficult, ambiguous, and unanswerable questions.
3. Conduct controlled repeat experiments using identical generation settings.
4. Review low-scoring and unanswered questions manually.
5. Monitor retrieval quality and answer correctness after deployment.
6. Add user feedback and human escalation for important decisions.
7. Re-evaluate the system whenever source documents, prompts, or models change.

---

## 8. Final Recommendation

Proceed with Variant C as the preferred evaluation configuration for a controlled pilot.

Its strong faithfulness and context precision results make it a promising choice for an enterprise knowledge assistant.

Before production deployment, expand the evaluation dataset, perform human verification, establish monitoring and escalation procedures, and validate operational costs under realistic usage.

**Conclusion:** The project demonstrates a measurable approach to improving enterprise question answering, with clear evaluation evidence and a practical path toward a more reliable deployment.
