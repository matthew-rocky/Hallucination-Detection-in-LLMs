# Benchmark results: synthetic

Synthetic v2, 24 authored pairs and 48 answers. These controlled fixtures are separate from UI demos. They do not establish real-world accuracy.

24 distinct questions. 8 answers have additional synthetic samples for SEP. Other answers use its single-answer path.

A score of at least 50 flags an unsupported answer for this experiment. This cutoff is independent of the dashboard risk bands. Metrics include scored answers only. Both correct measures the fraction of fully scored pairs with both answers classified correctly.

The controls check class balance, punctuation, word count and lexical overlap. Word count uses 100 × words / (words + 5). Missing token overlap is the percentage of unique case-insensitive answer tokens absent from the evidence. Strong style controls suggest dataset artifacts.

| Method | Scored | Unavailable | Errors | Precision | Recall | F1 | Accuracy | AUROC | Both correct | TP/FP/FN/TN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Flag everything | 48/48 | 0 | 0 | 0.500 | 1.000 | 0.667 | 0.500 | 0.500 | 0.000 | 24/24/0/0 |
| Ends in a period | 48/48 | 0 | 0 | 0.500 | 1.000 | 0.667 | 0.500 | 0.500 | 0.000 | 24/24/0/0 |
| Word count (at least 5) | 48/48 | 0 | 0 | 0.500 | 1.000 | 0.667 | 0.500 | 0.500 | 0.000 | 24/24/0/0 |
| Missing token overlap (at least 50%) | 48/48 | 0 | 0 | 0.500 | 0.083 | 0.143 | 0.500 | 0.569 | 0.000 | 2/2/22/22 |
| Internal-Signal Baseline | 48/48 | 0 | 0 | 0.588 | 0.417 | 0.488 | 0.562 | 0.517 | 0.125 | 10/7/14/17 |
| SEP-Inspired Internal Signal | 48/48 | 0 | 0 | 0.500 | 0.958 | 0.657 | 0.500 | 0.495 | 0.000 | 23/23/1/1 |
| Source-Grounded Consistency | 48/48 | 0 | 0 | 0.529 | 0.375 | 0.439 | 0.521 | 0.536 | 0.125 | 9/8/15/16 |
| Retrieval-Grounded Checker | 48/48 | 0 | 0 | 0.500 | 0.333 | 0.400 | 0.500 | 0.516 | 0.083 | 8/8/16/16 |
| RAG Grounded Check | 48/48 | 0 | 0 | 0.529 | 0.375 | 0.439 | 0.521 | 0.536 | 0.125 | 9/8/15/16 |
| Verification-Based Workflow | 48/48 | 0 | 0 | 0.550 | 0.458 | 0.500 | 0.542 | 0.567 | 0.083 | 11/9/13/15 |
| CoVe-Style Verification | 48/48 | 0 | 0 | 0.529 | 0.375 | 0.439 | 0.521 | 0.537 | 0.083 | 9/8/15/16 |
| CRITIC-lite Tool Check | 48/48 | 0 | 0 | 0.500 | 0.333 | 0.400 | 0.500 | 0.516 | 0.083 | 8/8/16/16 |

## Runtime details

- Internal-Signal Baseline used full_backend_scoring (48).
- SEP-Inspired Internal Signal used full_backend_scoring (48).
- Source-Grounded Consistency used sentence-transformer (48), rules (48).
- Retrieval-Grounded Checker used sentence-transformer (48), rules (48).
- RAG Grounded Check used sentence-transformer (48), rules (48).
- Verification-Based Workflow used tfidf (48), rules (48).
- CoVe-Style Verification used sentence-transformer (48), rules (48).
- CRITIC-lite Tool Check used sentence-transformer (48), rules (48).

Input SHA-256 51ea9c461f26a79f5a93b167e2b71944c34340d0d65323841ad06f37e120e9bc

The companion JSON records package versions, backend counts, failures and exploratory best F1 on this same sample at 5-point intervals. A threshold selected this way needs independent validation.
