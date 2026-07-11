# Benchmark results: synthetic

Generated 65 synthetic perturbation examples from data/sample_cases.py.

Precision/Recall/F1/Accuracy are reported at a fixed risk-score threshold of 50 (the app's own Medium/High boundary). AUROC is threshold-independent. The best-achievable F1 from a full threshold sweep is also shown separately, since on small or imbalanced datasets it can reflect a degenerate "flag everything" operating point rather than a genuinely useful one.

| Method | Evaluated | Unavailable | Precision@50 | Recall@50 | F1@50 | Accuracy@50 | AUROC | TP/FP/FN/TN@50 | Best F1 (any threshold) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| Internal-Signal Baseline | 65 | 0 | 0.782 | 0.878 | 0.827 | 0.723 | 0.617 | 43/12/6/4 | 0.865 (t=20) |
| SEP-Inspired Internal Signal | 65 | 0 | 0.778 | 1.000 | 0.875 | 0.785 | 0.634 | 49/14/0/2 | 0.875 (t=40) |
| Source-Grounded Consistency | 18 | 47 | 0.857 | 0.857 | 0.857 | 0.778 | 0.679 | 12/2/2/2 | 0.875 (t=0) |
| Retrieval-Grounded Checker | 53 | 12 | 0.842 | 0.780 | 0.810 | 0.717 | 0.636 | 32/6/9/6 | 0.872 (t=0) |
| RAG Grounded Check | 53 | 12 | 0.842 | 0.780 | 0.810 | 0.717 | 0.636 | 32/6/9/6 | 0.872 (t=0) |
| Verification-Based Workflow | 53 | 12 | 0.842 | 0.780 | 0.810 | 0.717 | 0.638 | 32/6/9/6 | 0.872 (t=0) |
| CoVe-Style Verification | 53 | 12 | 0.842 | 0.780 | 0.810 | 0.717 | 0.636 | 32/6/9/6 | 0.872 (t=0) |
| CRITIC-lite Tool Check | 53 | 12 | 0.850 | 0.829 | 0.840 | 0.755 | 0.665 | 34/6/7/6 | 0.872 (t=0) |
