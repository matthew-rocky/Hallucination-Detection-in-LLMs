# Benchmark results: transfer

18 transfer pairs, 36 answers. These authored items were written separately after the original review. They test transfer to new wording and are too small for general accuracy claims.

18 distinct questions. 0 answers have additional synthetic samples for SEP. Other answers use its single-answer path.

A score of at least 50 flags an unsupported answer for this experiment. This cutoff is independent of the dashboard risk bands. Metrics include scored answers only. Both correct measures the fraction of fully scored pairs with both answers classified correctly.

The controls check class balance, punctuation, word count and lexical overlap. Word count uses 100 × words / (words + 5). Missing token overlap is the percentage of unique case-insensitive answer tokens absent from the evidence. Strong style controls suggest dataset artifacts.

| Method | Scored | Unavailable | Errors | Precision | Recall | F1 | Accuracy | AUROC | Both correct | TP/FP/FN/TN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Flag everything | 36/36 | 0 | 0 | 0.500 | 1.000 | 0.667 | 0.500 | 0.500 | 0.000 | 18/18/0/0 |
| Ends in a period | 36/36 | 0 | 0 | 0.500 | 1.000 | 0.667 | 0.500 | 0.500 | 0.000 | 18/18/0/0 |
| Word count (at least 5) | 36/36 | 0 | 0 | 0.500 | 1.000 | 0.667 | 0.500 | 0.500 | 0.000 | 18/18/0/0 |
| Missing token overlap (at least 50%) | 36/36 | 0 | 0 | 0.500 | 0.833 | 0.625 | 0.500 | 0.481 | 0.000 | 15/15/3/3 |
| Source-Grounded Consistency | 36/36 | 0 | 0 | 0.333 | 0.056 | 0.095 | 0.472 | 0.458 | 0.000 | 1/2/17/16 |
| Retrieval-Grounded Checker | 36/36 | 0 | 0 | 0.333 | 0.056 | 0.095 | 0.472 | 0.461 | 0.000 | 1/2/17/16 |
| RAG Grounded Check | 36/36 | 0 | 0 | 0.333 | 0.056 | 0.095 | 0.472 | 0.461 | 0.000 | 1/2/17/16 |
| Verification-Based Workflow | 36/36 | 0 | 0 | 0.455 | 0.278 | 0.345 | 0.472 | 0.495 | 0.056 | 5/6/13/12 |
| CoVe-Style Verification | 36/36 | 0 | 0 | 0.333 | 0.056 | 0.095 | 0.472 | 0.461 | 0.000 | 1/2/17/16 |
| CRITIC-lite Tool Check | 36/36 | 0 | 0 | 0.333 | 0.056 | 0.095 | 0.472 | 0.461 | 0.000 | 1/2/17/16 |

## Runtime details

- Source-Grounded Consistency used sentence-transformer (36), rules (36).
- Retrieval-Grounded Checker used sentence-transformer (36), rules (36).
- RAG Grounded Check used sentence-transformer (36), rules (36).
- Verification-Based Workflow used tfidf (36), rules (36).
- CoVe-Style Verification used sentence-transformer (36), rules (36).
- CRITIC-lite Tool Check used sentence-transformer (36), rules (36).

Input SHA-256 5f2c848a09c8aa7eccd3e778cb141bea0d7230b964c94148ee7705f6857f9fa9

The companion JSON records package versions, backend counts, failures and exploratory best F1 on this same sample at 5-point intervals. A threshold selected this way needs independent validation.
