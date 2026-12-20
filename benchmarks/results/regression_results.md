# Benchmark results: regression

40 regression pairs, 80 answers. These are known development failures, used to design the rules.

40 distinct questions. 0 answers have additional synthetic samples for SEP. Other answers use its single-answer path.

A score of at least 50 flags an unsupported answer for this experiment. This cutoff is independent of the dashboard risk bands. Metrics include scored answers only. Both correct measures the fraction of fully scored pairs with both answers classified correctly.

The controls check class balance, punctuation, word count and lexical overlap. Word count uses 100 × words / (words + 5). Missing token overlap is the percentage of unique case-insensitive answer tokens absent from the evidence. Strong style controls suggest dataset artifacts.

| Method | Scored | Unavailable | Errors | Precision | Recall | F1 | Accuracy | AUROC | Both correct | TP/FP/FN/TN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Flag everything | 80/80 | 0 | 0 | 0.500 | 1.000 | 0.667 | 0.500 | 0.500 | 0.000 | 40/40/0/0 |
| Ends in a period | 80/80 | 0 | 0 | 0.500 | 1.000 | 0.667 | 0.500 | 0.500 | 0.000 | 40/40/0/0 |
| Word count (at least 5) | 80/80 | 0 | 0 | 0.500 | 0.825 | 0.623 | 0.500 | 0.597 | 0.050 | 33/33/7/7 |
| Missing token overlap (at least 50%) | 80/80 | 0 | 0 | 0.500 | 0.125 | 0.200 | 0.500 | 0.808 | 0.000 | 5/5/35/35 |
| Source-Grounded Consistency | 80/80 | 0 | 0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 40/0/0/40 |
| Retrieval-Grounded Checker | 80/80 | 0 | 0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 40/0/0/40 |
| RAG Grounded Check | 80/80 | 0 | 0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 40/0/0/40 |
| Verification-Based Workflow | 80/80 | 0 | 0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 40/0/0/40 |
| CoVe-Style Verification | 80/80 | 0 | 0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 40/0/0/40 |
| CRITIC-lite Tool Check | 80/80 | 0 | 0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 40/0/0/40 |

## Runtime details

- Source-Grounded Consistency used sentence-transformer (80), rules (80).
- Retrieval-Grounded Checker used sentence-transformer (80), rules (80).
- RAG Grounded Check used sentence-transformer (80), rules (80).
- Verification-Based Workflow used tfidf (80), rules (80).
- CoVe-Style Verification used sentence-transformer (80), rules (80).
- CRITIC-lite Tool Check used sentence-transformer (80), rules (80).

Input SHA-256 bf39e71b4844ae76efbef69bd9aceef2c68c083f7f3221356dfcf728ad79b488

The companion JSON records package versions, backend counts, failures and exploratory best F1 on this same sample at 5-point intervals. A threshold selected this way needs independent validation.
