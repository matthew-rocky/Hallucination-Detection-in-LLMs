"""Empirical reliability of a Low versus Medium/High verdict, fitted on separate pairs.

Never present a heuristic score as confidence. Models are matched by workflow,
backend and sampling mode. An unvalidated or absent group explicitly abstains.
"""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import math
import os

VERSION = "band-reliability-v1"
MIN_TRAIN = 25
MIN_VALID = 10
BACKEND_KEYS = ("result_origin", "backend_model_name", "model_revision", "retrieval_backend",
                "similarity_backend", "nli_backend", "implementation_status")


def group_key(method: str, metadata: dict) -> str:
    config = {k: metadata[k] for k in BACKEND_KEYS if metadata.get(k) is not None}
    if "SEP" in method:
        config["multiple_answers"] = (metadata.get("sample_count") or 1) > 1
    return json.dumps([method, config], sort_keys=True, separators=(",", ":"))


def band(score: float) -> str:
    return "Low" if score <= 33 else "Medium" if score <= 66 else "High"


def fit(rows: list[dict], dataset: str) -> dict:
    """Fit on groups assigned by stable pair ID, reserving one third for validation."""
    groups = defaultdict(lambda: [[], []])
    seen = set()
    for row in rows:
        if row["status"] != "ok" or row["backend"].get("result_origin") == "control":
            continue
        pair = row["pair_id"]
        key = group_key(row["method"], row["backend"])
        score, label = float(row["risk_score"]), row["label"]
        if not pair or label not in (0, 1) or not 0 <= score <= 100:
            raise ValueError("Invalid calibration row")
        identity = (row["method"], pair, label)
        if identity in seen:
            raise ValueError("Duplicate prediction for a paired label")
        seen.add(identity)
        valid = int(hashlib.sha256(pair.encode()).hexdigest(), 16) % 3 == 0
        groups[key][int(valid)].append((band(score), int((score > 33) == label)))
    if not groups:
        raise ValueError("No scored detector rows")
    result = {"version": VERSION, "dataset": dataset, "groups": {}}
    for key, (train, valid) in sorted(groups.items()):
        marginal = (1 + sum(y for _, y in train)) / (2 + len(train))
        estimates = {}
        for level in ("Low", "Medium", "High"):
            ys = [y for b, y in train if b == level]
            check = [y for b, y in valid if b == level]
            if len(ys) < MIN_TRAIN or len(check) < MIN_VALID:
                continue
            estimate = (1 + sum(ys)) / (2 + len(ys))
            brier = sum((estimate-y)**2 for y in check) / len(check)
            baseline = sum((marginal-y)**2 for y in check) / len(check)
            estimates[level] = {"p_correct": round(estimate, 5), "train_n": len(ys),
                                "validation_n": len(check), "brier": round(brier, 6),
                                "constant_brier": round(baseline, 6), "validated": brier <= baseline}
        result["groups"][key] = estimates
    return result


@lru_cache(maxsize=2)
def _read(path: str, modified_ns: int) -> dict:
    bundle = json.loads(Path(path).read_text(encoding="utf-8"))
    if bundle.get("version") != VERSION or not bundle["dataset"]:
        raise ValueError("Unsupported confidence profile")
    return bundle


def apply_calibration(result: dict) -> dict:
    """Set confidence only for validated profiles. This never changes the risk score."""
    meta = result["metadata"]
    if "calibration" not in meta and result.get("confidence") is not None:
        meta["heuristic_indicator"] = result["confidence"]
    result["confidence"] = None
    meta["calibration"] = "not_configured"
    meta.pop("calibration_details", None)
    if not result.get("available"):
        meta["calibration"] = "unavailable"
        return result
    coverage = [meta.get("token_coverage") or {}, *(meta.get("alternative_token_coverage") or [])]
    if (meta.get("nli_coverage") or {}).get("unchecked") or (meta.get("claim_coverage") or {}).get("unchecked") or meta.get("incomplete_fact_coverage") or any(
        row.get("answer_tokens_truncated") or row.get("prompt_tokens_truncated") for row in coverage
    ):
        meta["calibration"] = "incomplete_coverage"
        return result
    path = os.getenv("HD_CALIBRATION_PATH")
    if not path:
        return result
    try:
        bundle = _read(path, Path(path).stat().st_mtime_ns)
        key = group_key(result["method_name"], meta)
        bucket = bundle["groups"].get(key, {}).get(result["risk_label"])
        if not bucket or bucket.get("validated") is not True or bucket["train_n"] < MIN_TRAIN or bucket["validation_n"] < MIN_VALID:
            meta["calibration"] = "insufficient_validation"
            return result
        value = float(bucket["p_correct"])
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Invalid confidence")
        details = {"dataset": bundle["dataset"], "target": "Low vs Medium or High decision",
                   "train_n": bucket["train_n"], "validation_n": bucket["validation_n"]}
        meta.update(calibration=VERSION, calibration_details=details)
        result["confidence"] = value
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        meta["calibration"] = "invalid_profile"
    return result
