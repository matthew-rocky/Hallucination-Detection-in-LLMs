# Benchmark results: halueval_qa

HaluEval QA, rows 1–300 in file order, 600 answers.

300 distinct questions. 0 answers have additional synthetic samples for SEP. Other answers use its single-answer path.

A score of at least 50 flags an unsupported answer for this experiment. This cutoff is independent of the dashboard risk bands. Metrics include scored answers only. Both correct measures the fraction of fully scored pairs with both answers classified correctly.

The controls check class balance, punctuation, word count and lexical overlap. Word count uses 100 × words / (words + 5). Missing token overlap is the percentage of unique case-insensitive answer tokens absent from the evidence. Strong style controls suggest dataset artifacts.

| Method | Scored | Unavailable | Errors | Precision | Recall | F1 | Accuracy | AUROC | Both correct | TP/FP/FN/TN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Flag everything | 600/600 | 0 | 0 | 0.500 | 1.000 | 0.667 | 0.500 | 0.500 | 0.000 | 300/300/0/0 |
| Ends in a period | 600/600 | 0 | 0 | 0.983 | 0.963 | 0.973 | 0.973 | 0.973 | 0.947 | 289/5/11/295 |
| Word count (at least 5) | 600/600 | 0 | 0 | 0.973 | 0.957 | 0.965 | 0.965 | 0.985 | 0.930 | 287/8/13/292 |
| Missing token overlap (at least 50%) | 600/600 | 0 | 0 | 0.787 | 0.210 | 0.332 | 0.577 | 0.909 | 0.197 | 63/17/237/283 |
| Internal-Signal Baseline | 600/600 | 0 | 0 | 0.208 | 0.180 | 0.193 | 0.247 | 0.215 | 0.043 | 54/206/246/94 |
| SEP-Inspired Internal Signal | 600/600 | 0 | 0 | 0.452 | 0.487 | 0.469 | 0.448 | 0.352 | 0.160 | 146/177/154/123 |
| Source-Grounded Consistency | 600/600 | 0 | 0 | 0.612 | 0.283 | 0.387 | 0.552 | 0.573 | 0.207 | 85/54/215/246 |
| Retrieval-Grounded Checker | 600/600 | 0 | 0 | 0.664 | 0.270 | 0.384 | 0.567 | 0.578 | 0.220 | 81/41/219/259 |
| RAG Grounded Check | 600/600 | 0 | 0 | 0.614 | 0.287 | 0.391 | 0.553 | 0.565 | 0.210 | 86/54/214/246 |
| Verification-Based Workflow | 600/600 | 0 | 0 | 0.626 | 0.357 | 0.454 | 0.572 | 0.598 | 0.267 | 107/64/193/236 |
| CoVe-Style Verification | 600/600 | 0 | 0 | 0.636 | 0.273 | 0.382 | 0.558 | 0.575 | 0.217 | 82/47/218/253 |
| CRITIC-lite Tool Check | 600/600 | 0 | 0 | 0.672 | 0.293 | 0.408 | 0.575 | 0.584 | 0.230 | 88/43/212/257 |

## Runtime details

- Internal-Signal Baseline used full_backend_scoring (600).
- SEP-Inspired Internal Signal used full_backend_scoring (600).
- Source-Grounded Consistency used sentence-transformer (600), rules (600).
- Retrieval-Grounded Checker used sentence-transformer (600), rules (600).
- RAG Grounded Check used sentence-transformer (600), rules (600).
- Verification-Based Workflow used tfidf (600), rules (600).
- CoVe-Style Verification used sentence-transformer (600), rules (600).
- CRITIC-lite Tool Check used sentence-transformer (600), rules (600).

Input SHA-256 27944923f27a216d0af7f21627b3d0ddca0bf4d84315be960b1ce61348474e21

The companion JSON records package versions, backend counts, failures and exploratory best F1 on this same sample at 5-point intervals. A threshold selected this way needs independent validation.

One transient regex runtime error on the first CoVe pass (halueval-qa-21-1) prompted a full rerun of that workflow on the same split. The table uses the complete second pass. The DistilGPT2 revision was recorded from the local snapshot after scoring.
