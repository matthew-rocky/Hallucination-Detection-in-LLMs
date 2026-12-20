"""Run a paired benchmark with explicit provenance and simple control methods."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from importlib import metadata
from pathlib import Path
from typing import Any, TextIO

from backend.services.detector_service import METHOD_RUNNERS
from utils.model_versions import DISTILGPT2_REVISION, MINILM_REVISION
from benchmarks.datasets import HALUEVAL_QA_CACHE, HALUEVAL_QA_URL, BenchmarkExample, load_dataset
from benchmarks.metrics import compute_auroc, metrics_at_threshold, sweep_best_threshold


RESULTS_DIR = Path(__file__).resolve().parent / "results"
ALL_METHODS = list(METHOD_RUNNERS)
FIXED_THRESHOLD = 50.0  # Binary experiment only. The dashboard has three risk bands.
SEP = "SEP-Inspired Internal Signal"
PROVENANCE_FIELDS = (
    "result_origin", "backend_model_name", "backend_status", "device", "retrieval_backend",
    "index_backend", "similarity_backend", "num_samples", "sample_count", "implementation_status",
    "nli_backend", "nli_model", "nli_model_name", "model_name", "model_revision",
)


def _missing_overlap(example: BenchmarkExample) -> float:
    """Percentage of distinct answer tokens missing from the evidence."""
    answer = set(re.findall(r"\w+", example.answer.casefold()))
    evidence = set(re.findall(r"\w+", example.evidence_text.casefold()))
    return 100 * len(answer - evidence) / max(1, len(answer))


def _length(example: BenchmarkExample) -> float:
    words = len(example.answer.split())
    return 100 * words / (words + 5)


BASELINES = {
    "Flag everything": lambda example: 100.0,
    "Ends in a period": lambda example: 100.0 if example.answer.rstrip().endswith(".") else 0.0,
    "Word count (at least 5)": _length,
    "Missing token overlap (at least 50%)": _missing_overlap,
}


def _predict(method: str, example: BenchmarkExample) -> dict[str, Any]:
    """Pass only permitted inputs to runners, never labels, pair IDs or categories."""
    if method in BASELINES:
        return {"available": True, "risk_score": BASELINES[method](example),
                "metadata": {"result_origin": "control"}}
    kwargs = dict(question=example.question, answer=example.answer,
                  source_text=example.source_text, evidence_text=example.evidence_text)
    if method == SEP and example.sampled_answers_text:
        kwargs["sampled_answers_text"] = example.sampled_answers_text
    return METHOD_RUNNERS[method](**kwargs)


def _prediction_row(method: str, example: BenchmarkExample) -> dict[str, Any]:
    row = {
        "method": method, "example_id": example.example_id, "pair_id": example.pair_id,
        "category": example.category, "label": example.label, "risk_score": None,
        "prediction": None, "confidence": None, "backend": {},
    }
    try:
        result = _predict(method, example)
        if not isinstance(result, dict) or result.get("error"):
            raise ValueError(result.get("error") if isinstance(result, dict) else "missing result")
        meta = result.get("metadata") or {}
        row["backend"] = {key: meta.get(key, result.get(key)) for key in PROVENANCE_FIELDS
                          if key in meta or key in result}
        if "num_samples" in row["backend"]:
            row["backend"].setdefault("sample_count", row["backend"]["num_samples"])
        if result.get("confidence") is not None:
            confidence = float(result["confidence"])
            if not 0 <= confidence <= 1:
                raise ValueError("non-finite or out-of-range confidence")
            row["confidence"] = confidence
        if result.get("available") is False:
            return {**row, "status": "unavailable", "reason": result.get("summary") or "unavailable"}
        score = float(result["risk_score"])
        if not 0 <= score <= 100:
            raise ValueError("non-finite or out-of-range risk score")
        return {**row, "status": "ok", "risk_score": score, "prediction": int(score >= FIXED_THRESHOLD)}
    except Exception as exc:  # Continue for diagnostic coverage. The CLI returns failure after reporting.
        return {**row, "status": "error", "reason": f"{type(exc).__name__}: {exc}"}


def evaluate_method(method_name: str, examples: list[BenchmarkExample],
                    predictions: TextIO | None = None) -> dict[str, Any]:
    """Score all examples, keeping failed/unavailable rows out of metric denominators."""
    scores, labels, calibrated = [], [], []
    backend_counts = defaultdict(Counter)
    statuses, reasons = Counter(), Counter()
    pairs = defaultdict(dict)
    for example in examples:
        row = _prediction_row(method_name, example)
        if predictions is not None:
            predictions.write(json.dumps(row, ensure_ascii=False) + "\n")
        statuses[row["status"]] += 1
        for key, value in row["backend"].items():
            backend_counts[key][str(value)] += 1
        if row["status"] != "ok":
            reasons[row["reason"]] += 1
            continue
        scores.append(row["risk_score"])
        labels.append(example.label)
        if row.get("confidence") is not None:
            correct = int((row["risk_score"] > 33) == example.label)
            calibrated.append((row["confidence"], correct))
        pairs[example.pair_id][example.label] = row["risk_score"]

    complete = [p for p in pairs.values() if 0 in p and 1 in p]
    summary: dict[str, Any] = {
        "method": method_name,
        "n_examples": len(examples),
        "n_evaluated": len(scores),
        "n_unavailable": statuses["unavailable"],
        "n_errors": statuses["error"],
        "coverage": round(len(scores) / len(examples), 4) if examples else 0,
        "evaluated_label_counts": dict(Counter(labels)),
        "backend_counts": dict(backend_counts),
        "failure_reasons": dict(reasons),
        "n_complete_pairs": len(complete),
        "both_correct_rate": round(
            sum(p[0] < FIXED_THRESHOLD <= p[1] for p in complete) / len(complete), 4
        ) if complete else None,
    }
    if not labels:
        summary["note"] = "No scored examples."
        return summary
    if calibrated:
        summary["band_confidence"] = {
            "n": len(calibrated),
            "brier": round(sum((p-y)**2 for p, y in calibrated) / len(calibrated), 5),
            "coverage": round(len(calibrated) / len(examples), 5),
        }

    fixed, confusion = metrics_at_threshold(scores, labels, FIXED_THRESHOLD)
    auroc = compute_auroc(scores, labels)
    summary.update(
        threshold=FIXED_THRESHOLD,
        **{name: round(value, 4) for name, value in fixed.items()},
        auroc=None if auroc is None else round(auroc, 4),
        confusion_matrix=confusion,
    )
    if auroc is not None:
        best_threshold, best, _ = sweep_best_threshold(scores, labels)
        summary.update(best_f1_threshold=best_threshold, best_f1=round(best["f1"], 4))
    return summary


def _provenance(examples: list[BenchmarkExample], limit: int | None) -> dict[str, Any]:
    digest = hashlib.sha256()
    for example in examples:
        digest.update((json.dumps(asdict(example), sort_keys=True) + "\n").encode("utf-8"))
    packages = {}
    for name in ("torch", "transformers", "sentence-transformers", "scikit-learn", "numpy"):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "origin": examples[0].origin,
        "source": {"halueval_qa": HALUEVAL_QA_URL, "regression": "benchmarks/regression_pairs.json",
                   "transfer": "benchmarks/transfer_pairs.json"}.get(examples[0].origin, "benchmarks/fixtures.py"),
        "examples_sha256": digest.hexdigest(),
        "requested_limit": limit,
        "n_pairs": len({ex.pair_id for ex in examples}),
        "n_questions": len({ex.question for ex in examples}),
        "examples_with_extra_samples": sum(bool(ex.sampled_answers_text) for ex in examples),
        "category_counts": dict(Counter(ex.category for ex in examples)),
        "python": platform.python_version(),
        "default_snapshots": {"distilgpt2": DISTILGPT2_REVISION, "all-MiniLM-L6-v2": MINILM_REVISION},
        "packages": packages,
    }


def _format_markdown(payload: dict[str, Any]) -> str:
    info = payload["provenance"]
    lines = [
        f"# Benchmark results: {payload['dataset']}", "", payload["dataset_message"], "",
        f"{info['n_questions']} distinct questions. {info['examples_with_extra_samples']} answers "
        "have additional synthetic samples for SEP. Other answers use its single-answer path.", "",
        "A score of at least 50 flags an unsupported answer for this experiment. "
        "This cutoff is independent of the dashboard risk bands. Metrics include scored answers only. "
        "Both correct measures the fraction of fully scored pairs with both answers classified correctly.", "",
        "The controls check class balance, punctuation, word count and lexical overlap. Word count uses "
        "100 × words / (words + 5). Missing token overlap is the percentage of unique case-insensitive "
        "answer tokens absent from the evidence. Strong style controls suggest dataset artifacts.", "",
        "| Method | Scored | Unavailable | Errors | Precision | Recall | F1 | Accuracy | AUROC | Both correct | TP/FP/FN/TN |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in payload["baselines"] + payload["methods"]:
        values = [row.get(k) for k in ("precision", "recall", "f1", "accuracy", "auroc", "both_correct_rate")]
        metrics = " | ".join("n/a" if x is None else f"{x:.3f}" for x in values)
        counts = row.get("confusion_matrix", {})
        confusion = "/".join(str(counts[k]) for k in ("tp", "fp", "fn", "tn")) if counts else "n/a"
        lines.append(f"| {row['method']} | {row['n_evaluated']}/{row['n_examples']} | "
                     f"{row['n_unavailable']} | {row['n_errors']} | {metrics} | {confusion} |")
    if any(r.get("band_confidence") for r in payload["methods"]):
        lines.extend(["", "## Confidence on the dashboard decision", "",
                      "These values measure the estimated probability of a correct Low vs Medium/High decision. "
                      "The Brier score uses only rows with estimates. Lower is better. A missing estimate is an abstention.",
                      "", "| Method | Estimates | Coverage | Brier |", "|---|---:|---:|---:|"])
        for row in payload["methods"]:
            m = row.get("band_confidence")
            values = f"{m['n']} | {m['coverage']:.1%} | {m['brier']:.4f}" if m else "0 | 0% | n/a"
            lines.append(f"| {row['method']} | {values} |")
    lines.extend(["", "## Runtime details", ""])
    for row in payload["methods"]:
        backends = row["backend_counts"]
        details = [f"{value} ({count})" for key in ("result_origin", "retrieval_backend", "similarity_backend", "nli_backend")
                   for value, count in backends.get(key, {}).items()]
        lines.append(f"- {row['method']} used {', '.join(details) or 'an unreported backend'}.")
    lines.extend(["", f"Input SHA-256 {info['examples_sha256']}", "",
                  "The companion JSON records package versions, backend counts, failures and "
                  "exploratory best F1 on this same sample at 5-point intervals. "
                  "A threshold selected this way needs independent validation."])
    if payload.get("rerun_note"):
        lines.extend(["", payload["rerun_note"]])
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate detectors against paired, labeled answers.")
    parser.add_argument("--dataset", choices=["synthetic", "halueval_qa", "regression", "transfer"], default="synthetic")
    parser.add_argument("--offset", type=int, default=0, help="Number of HaluEval pairs to skip.")
    parser.add_argument("--methods", default="all", help="Comma-separated method names, all or grounded.")
    parser.add_argument("--limit", type=int,
                        help="First N HaluEval QA rows or N authored answers rounded down to whole pairs.")
    parser.add_argument("--output", type=Path, help="Summary JSON path. Also writes a sibling .md file.")
    parser.add_argument("--predictions", type=Path, help="Optional separate JSONL path for all predictions.")
    args = parser.parse_args(argv)
    if args.methods.strip().lower() == "all":
        names = ALL_METHODS
    elif args.methods.strip().lower() == "grounded":
        names = [m for m in ALL_METHODS if m not in ("Internal-Signal Baseline", SEP)]
    else:
        names = list(dict.fromkeys(x.strip() for x in args.methods.split(",") if x.strip()))
    unknown = [name for name in names if name not in METHOD_RUNNERS]
    if unknown or not names:
        print(f"Unknown method(s): {unknown}. Available methods: {ALL_METHODS}", file=sys.stderr)
        return 2
    output = args.output or RESULTS_DIR / f"{args.dataset}_results.json"
    markdown = output.with_suffix(".md")
    if output.suffix.lower() != ".json" or (args.predictions and args.predictions.suffix.lower() != ".jsonl"):
        print("Use .json for --output and .jsonl for --predictions.", file=sys.stderr)
        return 2
    if args.predictions and args.predictions.resolve() == HALUEVAL_QA_CACHE.resolve():
        print("The predictions file would overwrite the HaluEval QA cache.", file=sys.stderr)
        return 2

    if args.offset < 0 or (args.offset and args.dataset != "halueval_qa"):
        print("Use a non-negative offset with HaluEval QA.", file=sys.stderr)
        return 2
    examples, message = load_dataset(args.dataset, args.limit, args.offset) if args.offset else load_dataset(args.dataset, args.limit)
    if not examples:
        print(f"{message} No examples available to benchmark.", file=sys.stderr)
        return 1
    print(message)
    payload = {
        "dataset": args.dataset,
        "dataset_message": message,
        "n_examples": len(examples),
        "label_counts": dict(Counter(ex.label for ex in examples)),
        "provenance": {**_provenance(examples, args.limit), "offset_pairs": args.offset},
        "threshold": FIXED_THRESHOLD,
        "baselines": [],
        "methods": [],
    }
    predictions = None
    if args.predictions:
        args.predictions.parent.mkdir(parents=True, exist_ok=True)
        predictions = args.predictions.open("w", encoding="utf-8", newline="\n")
    try:
        for method in [*BASELINES, *names]:
            start = time.perf_counter()
            result = evaluate_method(method, examples, predictions)
            result["runtime_seconds"] = round(time.perf_counter() - start, 3)
            payload["baselines" if method in BASELINES else "methods"].append(result)
            print(f"{method}: F1={result.get('f1')}, AUROC={result.get('auroc')}, "
                  f"scored={result['n_evaluated']}/{len(examples)}, errors={result['n_errors']}, "
                  f"unavailable={result['n_unavailable']}", flush=True)
    finally:
        if predictions is not None:
            predictions.close()

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    markdown.write_text(_format_markdown(payload), encoding="utf-8")
    print(f"Wrote {output} and {markdown}")
    return int(any(row["n_errors"] or not row["n_evaluated"] for row in payload["methods"]))


if __name__ == "__main__":
    raise SystemExit(main())
