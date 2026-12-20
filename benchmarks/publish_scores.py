"""Publish compact, auditable scores without copying prompts, documents or machine paths."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from benchmarks.metrics import compute_auroc, metrics_at_threshold


def pack(summary: dict, rows: list[dict]) -> dict:
    methods = defaultdict(list)
    for row in rows:
        if row["status"] != "ok":
            raise ValueError("Publish the raw error report separately for incomplete runs")
        methods[row["method"]].append(row)
    reference = next(iter(methods.values()))
    ids = [r["example_id"] for r in reference]
    labels = [r["label"] for r in reference]
    if len(set(ids)) != len(ids) or len(ids) != summary["n_examples"]:
        raise ValueError("Missing or duplicate example IDs")
    scores, confidence = {}, {}
    for method, group in methods.items():
        if ids != [r["example_id"] for r in group] or labels != [r["label"] for r in group]:
            raise ValueError(f"Unaligned prediction rows for {method}")
        scores[method] = [r["risk_score"] for r in group]
        if any(r.get("confidence") is not None for r in group):
            confidence[method] = [r.get("confidence") for r in group]
    result = {"examples_sha256": summary["provenance"]["examples_sha256"],
              "example_ids": ids, "labels": labels, "scores": scores, "confidence": confidence}
    verify(summary, result)
    return result


def verify(summary: dict, result: dict) -> None:
    labels = result["labels"]
    if (summary["provenance"]["examples_sha256"] != result["examples_sha256"]
            or len(set(result["example_ids"])) != len(labels) or len(labels) != summary["n_examples"]):
        raise ValueError("Mismatched examples")
    for row in summary["baselines"] + summary["methods"]:
        method = row["method"]
        scores = result["scores"][method]
        if len(scores) != len(labels) or not all(0 <= s <= 100 for s in scores):
            raise ValueError(f"Invalid scores for {method}")
        metrics, counts = metrics_at_threshold(scores, labels, summary["threshold"])
        auc = compute_auroc(scores, labels)
        if counts != row["confusion_matrix"] or round(auc, 4) != row["auroc"] or any(
                round(value, 4) != row[k] for k, value in metrics.items()):
            raise ValueError(f"Summary mismatch for {method}")
        if row.get("band_confidence"):
            values = result["confidence"][method]
            errors = [(p - int((s > 33) == y)) ** 2 for p, s, y in zip(values, scores, labels, strict=True)
                      if p is not None]
            if (len(errors) != row["band_confidence"]["n"]
                    or round(sum(errors) / len(errors), 5) != row["band_confidence"]["brier"]):
                raise ValueError(f"Confidence mismatch for {method}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("predictions", type=Path)
    args = parser.parse_args()
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in args.predictions.read_text(encoding="utf-8").splitlines()]
    bundle = pack(summary, rows)
    path = args.summary.with_suffix(".scores.json")
    if path.resolve() in (args.summary.resolve(), args.predictions.resolve()):
        parser.error("The output must be separate from the inputs")
    path.write_text(json.dumps(bundle, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"Verified {len(rows)} predictions and wrote {path}")


if __name__ == "__main__":
    main()
