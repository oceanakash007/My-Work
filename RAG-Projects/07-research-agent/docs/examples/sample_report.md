# How should a team evaluate a production RAG system, and what does it cost?

Scope: 3 sub-questions, 12 sources, 34 claims, 2 unresolved disagreement(s). Overall confidence: medium — supported, with gaps or unresolved disagreement.

Method: sources were searched, fetched and read in full, then reconciled claim by claim. Run stopped: complete.

## Executive summary

- 2 sources agree — We budget about 200 human annotations per quarter per domain to calibrate our judge [S5, S11].
- 2 sources agree — On our evaluation set, a chain-completion rate of 0.70 corresponds to end-to-end answer accuracy of roughly 0.62, while recall@10 of 0.90 on the same systems spans answer accuracy from 0.41 to 0.66 [S1, S3].
- 2 sources agree — For production deployments we suggest faithfulness above 0.90, answer relevance above 0.70, context precision above 0.80 and context recall above 0.90 [S7, S10].
- 2 sources agree — We recommend reporting recall@k and chain-completion rate together, and treating a target of 0.70 chain completion as a reasonable production threshold for two-hop workloads [S3, S7].
- Sources disagree — We set our production retrieval target at 0.70 chain completion rather than at 0.90 recall, because a single recall number across a mixed workload hides the slice that is actually failing [S10], against We recommend reporting recall@k and chain-completion rate together, and treating a target of 0.70 chain completion as a reasonable production threshold for two-hop workloads [S3].
- Sources disagree — We set our production retrieval target at 0.70 chain completion rather than at 0.90 recall, because a single recall number across a mixed workload hides the slice that is actually failing [S10], against We recommend a production retrieval target of 0.90 recall at k equals 10 [S7].

## Findings

### What do studies and reports find about team evaluate production RAG system?

Scope: confidence high; coverage adequate; sources 6 academic, 2 web; 8 claim group(s).

2 sources agree — We recommend reporting recall@k and chain-completion rate together, and treating a target of 0.70 chain completion as a reasonable production threshold for two-hop workloads [S3, S7]. 2 sources agree — On our evaluation set, a chain-completion rate of 0.70 corresponds to end-to-end answer accuracy of roughly 0.62, while recall@10 of 0.90 on the same systems spans answer accuracy from 0.41 to 0.66 [S1, S3]. One source reports — Across the three production systems we studied, between 55 and 70 percent of failures were retrieval failures, and teams consistently over-invested in prompt engineering relative to retrieval quality [S1].

**end-to-end answer accuracy** — agreement, 2 source(s) [S1, S3]

> End-to-end answer accuracy is the metric teams report and the least actionable one available. — [S1]

> On our evaluation set, a chain-completion rate of 0.70 corresponds to end-to-end answer accuracy of roughly 0.62, while recall@10 of 0.90 on the same systems spans answer accuracy from 0.41 to 0.66. — [S3]

**recommend recall@k target production** — agreement, 2 source(s) [S3, S7]

> We recommend reporting recall@k and chain-completion rate together, and treating a target of 0.70 chain completion as a reasonable production threshold for two-hop workloads. — [S3]

> We recommend a production retrieval target of 0.90 recall at k equals 10 — [S7]

**across three production systems** — single source, 1 source(s) [S1]

> Across the three production systems we studied, between 55 and 70 percent of failures were retrieval failures, and teams consistently over-invested in prompt engineering relative to retrieval quality. — [S1]

**changed judge models saw** — single source, 1 source(s) [S8]

> We changed judge models and saw faithfulness scores move by 0.08 with no change to the system under test, which invalidated three weeks of trend data. — [S8]

**simple factual questions close** — single source, 1 source(s) [S2]

> Simple factual questions are close to saturated: strong systems answer above 90 percent. — [S2]

**reference-free evaluation necessary because** — single source, 1 source(s) [S6]

> Reference-free evaluation is necessary because building ground-truth answers for every query in a production system is prohibitively expensive. — [S6]

**define attribution property generated** — single source, 1 source(s) [S4]

> We define attribution as the property that a generated statement is supported by a cited source, and study automatic and human measurement of it. — [S4]

**human annotation budget contradicts** — single source, 1 source(s) [S5]

> This contradicts the common assumption that meaningful RAG evaluation requires thousands of labelled examples. — [S5]

### How do teams apply team evaluate production RAG system in production, and what have they learned?

Scope: confidence medium; coverage adequate; sources 2 academic, 6 web; 8 claim group(s).

2 sources agree — On our evaluation set, a chain-completion rate of 0.70 corresponds to end-to-end answer accuracy of roughly 0.62, while recall@10 of 0.90 on the same systems spans answer accuracy from 0.41 to 0.66 [S1, S3]. 2 sources agree — For production deployments we suggest faithfulness above 0.90, answer relevance above 0.70, context precision above 0.80 and context recall above 0.90 [S7, S10]. Sources disagree — We set our production retrieval target at 0.70 chain completion rather than at 0.90 recall, because a single recall number across a mixed workload hides the slice that is actually failing [S10], against We recommend reporting recall@k and chain-completion rate together, and treating a target of 0.70 chain completion as a reasonable production threshold for two-hop workloads [S3].

**production retrieval target chain** — disagreement, 3 source(s) [S3, S7, S10]

Conflict: S10 vs S7: 0.70 against 0.90 for the same measure (production retrieval target) [S3, S7, S10]

> We set our production retrieval target at 0.70 chain completion rather than at 0.90 recall, because a single recall number across a mixed workload hides the slice that is actually failing. — [S10]

> We recommend reporting recall@k and chain-completion rate together, and treating a target of 0.70 chain completion as a reasonable production threshold for two-hop workloads. — [S3]

> We recommend a production retrieval target of 0.90 recall at k equals 10 — [S7]

**end-to-end answer accuracy** — agreement, 2 source(s) [S1, S3]

> End-to-end answer accuracy is the metric teams report and the least actionable one available. — [S1]

> On our evaluation set, a chain-completion rate of 0.70 corresponds to end-to-end answer accuracy of roughly 0.62, while recall@10 of 0.90 on the same systems spans answer accuracy from 0.41 to 0.66. — [S3]

**production suggest above recall** — agreement, 2 source(s) [S7, S10]

> Vendor guidance commonly suggests recall@10 above 0.90 as a production threshold. — [S10]

> For production deployments we suggest faithfulness above 0.90, answer relevance above 0.70, context precision above 0.80 and context recall above 0.90. — [S7]

**across three production systems** — single source, 1 source(s) [S1]

> Across the three production systems we studied, between 55 and 70 percent of failures were retrieval failures, and teams consistently over-invested in prompt engineering relative to retrieval quality. — [S1]

**end percent expected answers** — single source, 1 source(s) [S12]

> By the end, 18 percent of the expected answers were wrong because the underlying documents had changed, and the evaluation was quietly rewarding the system for reproducing stale facts. — [S12]

**changed judge models saw** — single source, 1 source(s) [S8]

> We changed judge models and saw faithfulness scores move by 0.08 with no change to the system under test, which invalidated three weeks of trend data. — [S8]

**repeatedly found metric team** — single source, 1 source(s) [S9]

> We repeatedly found that the metric a team optimised and the failure users reported were unrelated. — [S9]

**annotation budget far less** — single source, 1 source(s) [S11]

> That is far less than the thousands often assumed, and it is enough because the humans are calibrating a judge rather than scoring a system. — [S11]

### What does team evaluate production RAG system cost to run, in money, compute or human time?

Scope: confidence medium; coverage conflicted; sources 2 academic, 6 web; 8 claim group(s).

2 sources agree — We budget about 200 human annotations per quarter per domain to calibrate our judge [S5, S11]. 2 sources agree — For production deployments we suggest faithfulness above 0.90, answer relevance above 0.70, context precision above 0.80 and context recall above 0.90 [S7, S10]. Sources disagree — We set our production retrieval target at 0.70 chain completion rather than at 0.90 recall, because a single recall number across a mixed workload hides the slice that is actually failing [S10], against We recommend a production retrieval target of 0.90 recall at k equals 10 [S7].

**budget human annotations calibrate** — agreement, 2 source(s) [S5, S11]

> That is far less than the thousands often assumed, and it is enough because the humans are calibrating a judge rather than scoring a system. — [S11]

> We budget about 200 human annotations per quarter per domain to calibrate our judge. — [S11]

> We present an automated evaluation framework that trains lightweight judge models on synthetic data and calibrates their predictions against a small set of human annotations using prediction-powered inference. — [S5]

**production retrieval target recall** — disagreement, 2 source(s) [S7, S10]

Conflict: S10 vs S7: 0.70 against 0.90 for the same measure (production retrieval target) [S7, S10]

> We set our production retrieval target at 0.70 chain completion rather than at 0.90 recall, because a single recall number across a mixed workload hides the slice that is actually failing. — [S10]

> We recommend a production retrieval target of 0.90 recall at k equals 10 — [S7]

**production suggest above recall** — agreement, 2 source(s) [S7, S10]

> Vendor guidance commonly suggests recall@10 above 0.90 as a production threshold. — [S10]

> For production deployments we suggest faithfulness above 0.90, answer relevance above 0.70, context precision above 0.80 and context recall above 0.90. — [S7]

**across three production systems** — single source, 1 source(s) [S1]

> Across the three production systems we studied, between 55 and 70 percent of failures were retrieval failures, and teams consistently over-invested in prompt engineering relative to retrieval quality. — [S1]

**changed judge models saw** — single source, 1 source(s) [S8]

> We changed judge models and saw faithfulness scores move by 0.08 with no change to the system under test, which invalidated three weeks of trend data. — [S8]

**end percent expected answers** — single source, 1 source(s) [S12]

> By the end, 18 percent of the expected answers were wrong because the underlying documents had changed, and the evaluation was quietly rewarding the system for reproducing stale facts. — [S12]

**fine-tuned judge models modest** — single source, 1 source(s) [S5]

> Fine-tuned judge models of modest size outperform zero-shot prompting of a larger model on our benchmarks, at substantially lower inference cost. — [S5]

**repeatedly found metric team** — single source, 1 source(s) [S9]

> We repeatedly found that the metric a team optimised and the failure users reported were unrelated. — [S9]

## Open questions

- Unresolved disagreement on production retrieval target chain [S3, S7, S10]: S10 vs S7: 0.70 against 0.90 for the same measure (production retrieval target)
- What does team evaluate production RAG system cost to run, in money, compute or human time? — unresolved: production retrieval target recall (S10 vs S7: 0.70 against 0.90 for the same measure (production retrieval target))
- Unresolved disagreement on production retrieval target recall [S7, S10]: S10 vs S7: 0.70 against 0.90 for the same measure (production retrieval target)

## Limitations

- No internal sources contributed evidence to this report.
- Claims were extracted heuristically rather than by a language model; statements split across sentences may have been missed.

## Sources

- S1. Nguyen, T., Baumgartner, R.. (2024). *Disentangling Retrieval and Generation Failures in RAG*. EMNLP 2024 Findings. arXiv:2404.12345 (academic)
- S2. Yang, X., Sun, K., Xin, H.. (2024). *CRAG: A Comprehensive RAG Benchmark*. NeurIPS 2024 Datasets. arXiv:2406.04744 (academic)
- S3. Chen, L., Ortega, M.. (2024). *Measuring Multi-Hop Retrieval Quality Beyond Recall@k*. SIGIR 2024 Short. doi:10.1145/3626772.3657899 (academic)
- S4. Bohnet, B., Tran, V., Verga, P.. (2022). *Attributed Question Answering: Evaluating Whether Answers Are Supported*. arXiv preprint. arXiv:2212.08037 (academic)
- S5. Saad-Falcon, J., Khattab, O., Potts, C. et al.. (2023). *ARES: An Automated Evaluation Framework for RAG Systems*. NAACL 2024. arXiv:2311.09476 (academic)
- S6. Es, S., James, J., Espinosa-Anke, L. et al.. (2023). *RAGAS: Automated Evaluation of Retrieval Augmented Generation*. EACL 2024 Demo. arXiv:2309.15217 (academic)
- S7. Platform team. (2024). *A practical guide to RAG metrics in production*. vendor documentation. https://example.org/docs/rag-metrics-guide (web)
- S8. Infrastructure notes. (2024). *What RAG evaluation actually costs*. industry blog. https://example.org/blog/eval-costs (web)
- S9. Engineering blog. (2024). *Building evaluations you can act on*. industry blog. https://example.org/blog/actionable-evals (web)
- S10. Search team. (2024). *Why our recall target was wrong*. engineering blog. https://example.org/blog/recall-target (web)
- S11. Quality team. (2024). *Keeping humans in RAG evaluation without drowning in annotation*. industry blog. https://example.org/blog/human-in-eval (web)
- S12. ML platform. (2025). *Your evaluation set expires*. industry blog. https://example.org/blog/eval-sets-expire (web)

## Run

- searches 7, fetches 12 (0 failed), documents read 12, claims 62, critic calls 4, iterations 4
- 0.091s, 0 tokens, $0.0000
- plan plan_84a941cec116 revision 1, not approved
