"""Measure how adding the same pinned verifier affects a fixed source checker."""
from __future__ import annotations

import argparse
import json
import os
import platform
from collections import Counter
from pathlib import Path
from statistics import median
import time

from benchmarks.datasets import load_dataset
from benchmarks.run_benchmark import _prediction_row, _provenance
from benchmarks.metrics import metrics_at_threshold
from detectors.entailment import backend_name

METHOD = "Source-Grounded Consistency"


def compare(dataset: str) -> dict:
    limit, offset = (100, 300) if dataset == "halueval_qa" else (None, 0)
    examples, note = load_dataset(dataset, limit, offset)
    if not examples:
        raise RuntimeError(note)
    payload = {"method": METHOD, "dataset": dataset, "description": note,
               "provenance": _provenance(examples, limit), "offset_pairs": offset,
               "threshold": 50, "cpu": platform.machine(), "runs": []}
    for mode in ("off", "required"):
        os.environ["HD_NLI_MODE"] = mode
        name = backend_name()
        # Skip model/context initialization when timing request latency.
        warm = _prediction_row(METHOD, examples[0])
        if warm["status"] != "ok":
            raise RuntimeError(warm.get("reason"))
        rows, latencies = [], []
        for example in examples:
            start = time.perf_counter()
            row = _prediction_row(METHOD, example)
            latencies.append((time.perf_counter() - start) * 1000)
            if row["status"] != "ok" or row["backend"].get("nli_backend") != name:
                raise RuntimeError(f"Incomplete run on {example.example_id}: {row}")
            rows.append(row)
        scores = [row["risk_score"] for row in rows]
        labels = [row["label"] for row in rows]
        metrics, counts = metrics_at_threshold(scores, labels, 50)
        by_type = {}
        for category in sorted({e.category for e in examples}):
            subset = [r for r in rows if r["category"] == category]
            _, by_type[category] = metrics_at_threshold(
                [r["risk_score"] for r in subset], [r["label"] for r in subset], 50)
        payload["runs"].append({
            "nli_backend": name, "similarity": dict(Counter(r["backend"].get("similarity_backend") for r in rows)),
            "n": len(rows), "median_ms": round(median(latencies), 2),
            "mean_ms": round(sum(latencies) / len(rows), 2),
            "metrics": metrics, "confusion": counts, "by_type": by_type,
            "scores_in_dataset_order": scores,
        })
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-external", action="store_true", help="Also run HaluEval QA pairs 301 through 400.")
    parser.add_argument("--output", type=Path, default=Path("artifacts/nli_comparison.json"))
    args = parser.parse_args()
    datasets = ["transfer", "synthetic"]
    if args.include_external:
        datasets.append("halueval_qa")
    results = []
    for name in datasets:
        result = compare(name)
        print("NLI_COMPARISON " + json.dumps(result, separators=(",", ":")), flush=True)
        results.append(result)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
