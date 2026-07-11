"""CLI harness that evaluates detector methods against a labeled dataset.

Example usage:

    python -m benchmarks.run_benchmark --dataset synthetic
    python -m benchmarks.run_benchmark --dataset halueval_qa --limit 300
    python -m benchmarks.run_benchmark --dataset synthetic --methods "Internal-Signal Baseline,Source-Grounded Consistency"
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from backend.services.detector_service import METHOD_RUNNERS
from benchmarks.datasets import BenchmarkExample, load_dataset
from benchmarks.metrics import compute_auroc, metrics_at_threshold, sweep_best_threshold


RESULTS_DIR = Path(__file__).resolve().parent / "results"
ALL_METHODS = list(METHOD_RUNNERS)
FIXED_THRESHOLD = 50.0  # matches the app's own Medium/High risk boundary


def _run_method(method_name: str, example: BenchmarkExample) -> dict[str, Any] | None:
    runner = METHOD_RUNNERS[method_name]
    try:
        return runner(
            question=example.question,
            answer=example.answer,
            source_text=example.source_text,
            evidence_text=example.evidence_text,
        )
    except Exception as exc:  # noqa: BLE001 - a single bad example must not abort the benchmark
        return {"available": False, "error": f"{type(exc).__name__}: {exc}"}


def evaluate_method(method_name: str, examples: list[BenchmarkExample]) -> dict[str, Any]:
    """Score one detector method against a labeled example set."""
    scores: list[float] = []
    labels: list[int] = []
    unavailable = 0
    errors = 0

    for example in examples:
        result = _run_method(method_name, example)
        if result is None:
            errors += 1
            continue
        if result.get("error"):
            errors += 1
            continue
        if not result.get("available"):
            unavailable += 1
            continue
        risk_score = result.get("risk_score")
        if risk_score is None:
            unavailable += 1
            continue
        scores.append(float(risk_score))
        labels.append(example.label)

    summary: dict[str, Any] = {
        "method": method_name,
        "n_examples": len(examples),
        "n_evaluated": len(scores),
        "n_unavailable": unavailable,
        "n_errors": errors,
    }

    if len(scores) == 0 or len(set(labels)) < 2:
        summary["note"] = (
            "Not enough available examples with both classes present to compute precision/recall/F1/AUROC."
        )
        return summary

    fixed_metrics, fixed_confusion = metrics_at_threshold(scores, labels, FIXED_THRESHOLD)
    best_threshold, best_metrics, best_confusion = sweep_best_threshold(scores, labels)
    auroc = compute_auroc(scores, labels)
    summary.update(
        {
            "threshold": FIXED_THRESHOLD,
            "precision": round(fixed_metrics["precision"], 3),
            "recall": round(fixed_metrics["recall"], 3),
            "f1": round(fixed_metrics["f1"], 3),
            "accuracy": round(fixed_metrics["accuracy"], 3),
            "auroc": None if auroc is None else round(auroc, 3),
            "confusion_matrix": fixed_confusion,
            "best_f1_threshold": best_threshold,
            "best_f1": round(best_metrics["f1"], 3),
            "best_f1_precision": round(best_metrics["precision"], 3),
            "best_f1_recall": round(best_metrics["recall"], 3),
            "best_f1_confusion_matrix": best_confusion,
        }
    )
    return summary


def _format_markdown(dataset_name: str, dataset_message: str, results: list[dict[str, Any]]) -> str:
    lines = [
        f"# Benchmark results: {dataset_name}",
        "",
        dataset_message,
        "",
        f"Precision/Recall/F1/Accuracy are reported at a fixed risk-score threshold of {FIXED_THRESHOLD:.0f} "
        "(the app's own Medium/High boundary). AUROC is threshold-independent. The best-achievable F1 from a "
        "full threshold sweep is also shown separately, since on small or imbalanced datasets it can reflect a "
        "degenerate \"flag everything\" operating point rather than a genuinely useful one.",
        "",
        "| Method | Evaluated | Unavailable | Precision@50 | Recall@50 | F1@50 | Accuracy@50 | AUROC | TP/FP/FN/TN@50 | Best F1 (any threshold) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for row in results:
        if "note" in row:
            lines.append(
                f"| {row['method']} | {row['n_evaluated']} | {row['n_unavailable']} | - | - | - | - | - | - | {row['note']} |"
            )
            continue
        confusion = row["confusion_matrix"]
        confusion_text = f"{confusion['tp']}/{confusion['fp']}/{confusion['fn']}/{confusion['tn']}"
        auroc_text = "n/a" if row["auroc"] is None else f"{row['auroc']:.3f}"
        lines.append(
            f"| {row['method']} | {row['n_evaluated']} | {row['n_unavailable']} | "
            f"{row['precision']:.3f} | {row['recall']:.3f} | {row['f1']:.3f} | {row['accuracy']:.3f} | {auroc_text} | "
            f"{confusion_text} | {row['best_f1']:.3f} (t={row['best_f1_threshold']:.0f}) |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate detector methods against a labeled dataset.")
    parser.add_argument(
        "--dataset",
        choices=["synthetic", "halueval_qa"],
        default="synthetic",
        help="Which labeled dataset to evaluate against (default: synthetic).",
    )
    parser.add_argument(
        "--methods",
        default="all",
        help="Comma-separated detector method names to evaluate, or 'all' (default).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of source rows to load from the dataset (HaluEval: raw QA rows before "
        "expansion into faithful/hallucinated pairs; synthetic: total labeled examples).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Path to write the JSON results to (a sibling .md file is also written). "
        "Defaults to benchmarks/results/<dataset>_results.json.",
    )
    args = parser.parse_args(argv)

    if args.methods.strip().lower() == "all":
        method_names = ALL_METHODS
    else:
        method_names = [name.strip() for name in args.methods.split(",") if name.strip()]
        unknown = [name for name in method_names if name not in METHOD_RUNNERS]
        if unknown:
            print(f"Unknown method name(s): {unknown}. Available methods: {ALL_METHODS}", file=sys.stderr)
            return 2

    examples, dataset_message = load_dataset(args.dataset, args.limit)
    print(dataset_message)
    if not examples:
        print("No examples available to benchmark.", file=sys.stderr)
        return 1

    label_counts = {0: sum(1 for e in examples if e.label == 0), 1: sum(1 for e in examples if e.label == 1)}
    print(f"Dataset size: {len(examples)} examples (faithful={label_counts[0]}, hallucinated={label_counts[1]})")

    results = []
    for method_name in method_names:
        start = time.perf_counter()
        result = evaluate_method(method_name, examples)
        elapsed = time.perf_counter() - start
        result["runtime_seconds"] = round(elapsed, 2)
        results.append(result)
        if "note" in result:
            print(f"  {method_name}: {result['note']} (evaluated {result['n_evaluated']}/{result['n_examples']})")
        else:
            print(
                f"  {method_name}: precision={result['precision']:.3f} recall={result['recall']:.3f} "
                f"f1={result['f1']:.3f} accuracy={result['accuracy']:.3f} auroc={result['auroc']} "
                f"(evaluated {result['n_evaluated']}/{result['n_examples']}, {elapsed:.1f}s)"
            )

    output_path = Path(args.output) if args.output else RESULTS_DIR / f"{args.dataset}_results.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset": args.dataset,
        "dataset_message": dataset_message,
        "n_examples": len(examples),
        "label_counts": label_counts,
        "methods": results,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    markdown_path = output_path.with_suffix(".md")
    markdown_path.write_text(_format_markdown(args.dataset, dataset_message, results), encoding="utf-8")

    print(f"\nWrote {output_path} and {markdown_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
