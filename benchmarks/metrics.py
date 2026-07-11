"""Dependency-free metric helpers for the benchmark harness."""

from __future__ import annotations


def compute_confusion(predictions: list[int], labels: list[int]) -> dict[str, int]:
    """Return TP/FP/FN/TN counts for binary predictions against binary labels."""
    tp = sum(1 for p, l in zip(predictions, labels) if p == 1 and l == 1)
    fp = sum(1 for p, l in zip(predictions, labels) if p == 1 and l == 0)
    fn = sum(1 for p, l in zip(predictions, labels) if p == 0 and l == 1)
    tn = sum(1 for p, l in zip(predictions, labels) if p == 0 and l == 0)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def compute_metrics(confusion: dict[str, int]) -> dict[str, float]:
    """Compute precision, recall, F1, and accuracy from a confusion matrix."""
    tp, fp, fn, tn = confusion["tp"], confusion["fp"], confusion["fn"], confusion["tn"]
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    total = tp + fp + fn + tn
    accuracy = (tp + tn) / total if total else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "accuracy": accuracy}


def metrics_at_threshold(scores: list[float], labels: list[int], threshold: float) -> tuple[dict[str, float], dict[str, int]]:
    """Binarize scores at a fixed threshold and compute confusion + metrics."""
    predictions = [1 if score >= threshold else 0 for score in scores]
    confusion = compute_confusion(predictions, labels)
    return compute_metrics(confusion), confusion


def sweep_best_threshold(
    scores: list[float], labels: list[int], step: int = 5
) -> tuple[float, dict[str, float], dict[str, int]]:
    """Sweep risk-score thresholds (0-100) and return the one with the highest F1.

    This finds an optimistic upper bound on the operating point; on small or imbalanced
    datasets it can degenerate to a trivial "predict everything positive" threshold, so callers
    should also look at a fixed reference threshold and at AUROC (see ``compute_auroc``), which is
    threshold-independent.
    """
    best_threshold = 0.0
    best_metrics = {"precision": 0.0, "recall": 0.0, "f1": -1.0, "accuracy": 0.0}
    best_confusion = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    for threshold in range(0, 101, step):
        predictions = [1 if score >= threshold else 0 for score in scores]
        confusion = compute_confusion(predictions, labels)
        metrics = compute_metrics(confusion)
        if metrics["f1"] > best_metrics["f1"]:
            best_threshold = float(threshold)
            best_metrics = metrics
            best_confusion = confusion
    return best_threshold, best_metrics, best_confusion


def compute_auroc(scores: list[float], labels: list[int]) -> float | None:
    """Compute AUROC via the Mann-Whitney U / rank-sum statistic (no sklearn dependency).

    Returns None when labels contain only one class (AUROC is undefined in that case).
    """
    n_positive = sum(1 for label in labels if label == 1)
    n_negative = len(labels) - n_positive
    if n_positive == 0 or n_negative == 0:
        return None

    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        average_rank = (i + j) / 2.0 + 1.0  # 1-indexed rank, averaged across ties
        for k in range(i, j + 1):
            ranks[order[k]] = average_rank
        i = j + 1

    positive_rank_sum = sum(rank for rank, label in zip(ranks, labels) if label == 1)
    return (positive_rank_sum - (n_positive * (n_positive + 1) / 2.0)) / (n_positive * n_negative)
