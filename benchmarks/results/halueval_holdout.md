# Benchmark results: halueval_qa

HaluEval QA, rows 301–400 in file order, 200 answers.

100 distinct questions. 0 answers have additional synthetic samples for SEP. Other answers use its single-answer path.

A score of at least 50 flags an unsupported answer for this experiment. This cutoff is independent of the dashboard risk bands. Metrics include scored answers only. Both correct measures the fraction of fully scored pairs with both answers classified correctly.

The controls check class balance, punctuation, word count and lexical overlap. Word count uses 100 × words / (words + 5). Missing token overlap is the percentage of unique case-insensitive answer tokens absent from the evidence. Strong style controls suggest dataset artifacts.

| Method | Scored | Unavailable | Errors | Precision | Recall | F1 | Accuracy | AUROC | Both correct | TP/FP/FN/TN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Flag everything | 200/200 | 0 | 0 | 0.500 | 1.000 | 0.667 | 0.500 | 0.500 | 0.000 | 100/100/0/0 |
| Ends in a period | 200/200 | 0 | 0 | 0.979 | 0.930 | 0.954 | 0.955 | 0.955 | 0.910 | 93/2/7/98 |
| Word count (at least 5) | 200/200 | 0 | 0 | 0.951 | 0.960 | 0.955 | 0.955 | 0.985 | 0.910 | 96/5/4/95 |
| Missing token overlap (at least 50%) | 200/200 | 0 | 0 | 0.893 | 0.250 | 0.391 | 0.610 | 0.946 | 0.250 | 25/3/75/97 |
| Internal-Signal Baseline | 200/200 | 0 | 0 | 0.186 | 0.180 | 0.183 | 0.195 | 0.170 | 0.030 | 18/79/82/21 |
| SEP-Inspired Internal Signal | 200/200 | 0 | 0 | 0.440 | 0.550 | 0.489 | 0.425 | 0.304 | 0.170 | 55/70/45/30 |
| Source-Grounded Consistency | 200/200 | 0 | 0 | 0.711 | 0.270 | 0.391 | 0.580 | 0.645 | 0.200 | 27/11/73/89 |
| Retrieval-Grounded Checker | 200/200 | 0 | 0 | 0.771 | 0.270 | 0.400 | 0.595 | 0.649 | 0.220 | 27/8/73/92 |
| RAG Grounded Check | 200/200 | 0 | 0 | 0.750 | 0.270 | 0.397 | 0.590 | 0.642 | 0.210 | 27/9/73/91 |
| Verification-Based Workflow | 200/200 | 0 | 0 | 0.750 | 0.390 | 0.513 | 0.630 | 0.653 | 0.300 | 39/13/61/87 |
| CoVe-Style Verification | 200/200 | 0 | 0 | 0.730 | 0.270 | 0.394 | 0.585 | 0.639 | 0.200 | 27/10/73/90 |
| CRITIC-lite Tool Check | 200/200 | 0 | 0 | 0.778 | 0.280 | 0.412 | 0.600 | 0.654 | 0.230 | 28/8/72/92 |

## Confidence on the dashboard decision

These values measure the estimated probability of a correct Low vs Medium/High decision. The Brier score uses only rows with estimates. Lower is better. A missing estimate is an abstention.

| Method | Estimates | Coverage | Brier |
|---|---:|---:|---:|
| Internal-Signal Baseline | 200 | 100.0% | 0.2131 |
| SEP-Inspired Internal Signal | 200 | 100.0% | 0.2302 |
| Source-Grounded Consistency | 200 | 100.0% | 0.2423 |
| Retrieval-Grounded Checker | 165 | 82.5% | 0.2468 |
| RAG Grounded Check | 200 | 100.0% | 0.2408 |
| Verification-Based Workflow | 38 | 19.0% | 0.2271 |
| CoVe-Style Verification | 163 | 81.5% | 0.2475 |
| CRITIC-lite Tool Check | 164 | 82.0% | 0.2463 |

## Runtime details

- Internal-Signal Baseline used full_backend_scoring (200).
- SEP-Inspired Internal Signal used full_backend_scoring (200).
- Source-Grounded Consistency used sentence-transformer (200), rules (200).
- Retrieval-Grounded Checker used sentence-transformer (200), rules (200).
- RAG Grounded Check used sentence-transformer (200), rules (200).
- Verification-Based Workflow used tfidf (200), rules (200).
- CoVe-Style Verification used sentence-transformer (200), rules (200).
- CRITIC-lite Tool Check used sentence-transformer (200), rules (200).

Input SHA-256 0e91cf2240755318360f79c493ea61810a69a74919109a5a88cf69e1b244862a

The companion JSON records package versions, backend counts, failures and exploratory best F1 on this same sample at 5-point intervals. A threshold selected this way needs independent validation.
