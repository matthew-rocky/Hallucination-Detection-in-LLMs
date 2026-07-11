"""Uncertainty-baseline scoring and the optional trained probe path."""

from __future__ import annotations

import json
from pathlib import Path
import pickle
from typing import Any

import numpy as np

from utils.text_utils import safe_text

from .features import _clip_probability


PROBE_FEATURE_ORDER = [
    "mean_negative_log_prob",
    "token_log_prob_std",
    "entropy_mean",
    "entropy_std",
    "mean_token_probability",
    "top2_margin_mean",
    "hidden_norm_mean",
    "hidden_norm_var",
    "hidden_drift_mean",
    "layer_centroid_dispersion",
    "feature_sample_variance",
    "num_answer_tokens",
    "num_samples",
]

def _baseline_score(features: dict[str, float]) -> tuple[float, list[dict[str, Any]]]:
    mean_nll = _clip_probability(features["mean_negative_log_prob"] / 5.5)
    entropy_mean = _clip_probability(features["entropy_mean"] / 8.0)
    entropy_std = _clip_probability(features["entropy_std"] / 4.0)
    low_token_probability = _clip_probability(1.0 - features["mean_token_probability"])
    weak_margin = _clip_probability(1.0 - min(features["top2_margin_mean"] / 0.45, 1.0))

    score = (
        (0.34 * mean_nll)
        + (0.24 * entropy_mean)
        + (0.12 * entropy_std)
        + (0.18 * low_token_probability)
        + (0.12 * weak_margin)
    )
    sub_signals = [
        {
            "signal": "Mean negative log probability",
            "value": round(features["mean_negative_log_prob"], 4),
            "risk": round(mean_nll * 100.0, 1),
            "explanation": "Higher token surprisal indicates lower model confidence in the provided answer tokens.",
        },
        {
            "signal": "Token entropy mean",
            "value": round(features["entropy_mean"], 4),
            "risk": round(entropy_mean * 100.0, 1),
            "explanation": "Higher predictive entropy means the model spread probability mass across many alternatives.",
        },
        {
            "signal": "Token entropy variability",
            "value": round(features["entropy_std"], 4),
            "risk": round(entropy_std * 100.0, 1),
            "explanation": "Large swings in token entropy can indicate unstable confidence within the answer.",
        },
        {
            "signal": "Mean token probability",
            "value": round(features["mean_token_probability"], 4),
            "risk": round(low_token_probability * 100.0, 1),
            "explanation": "Lower token probability raises hallucination risk under the baseline uncertainty view.",
        },
        {
            "signal": "Top-2 margin mean",
            "value": round(features["top2_margin_mean"], 4),
            "risk": round(weak_margin * 100.0, 1),
            "explanation": "Small gaps between the top two next-token probabilities indicate local uncertainty.",
        },
    ]
    return _clip_probability(score), sub_signals

def _probe_vector(features: dict[str, float], num_samples: int, feature_var: float) -> np.ndarray:
    values = {
        **features,
        "feature_sample_variance": feature_var,
        "num_samples": float(num_samples),
    }
    return np.asarray([float(values.get(name, 0.0)) for name in PROBE_FEATURE_ORDER], dtype=float)

def _sample_variance(feature_dicts: list[dict[str, float]]) -> float:
    if len(feature_dicts) < 2:
        return 0.0
    vectors = np.asarray([[float(item.get(name, 0.0)) for name in PROBE_FEATURE_ORDER[:-2]] for item in feature_dicts], dtype=float)
    return float(np.mean(np.var(vectors, axis=0)))

def _load_probe_bundle(path: str) -> dict[str, Any] | None:
    if not safe_text(path):
        return None
    resolved = Path(path)
    if not resolved.exists():
        return None
    with open(resolved, "rb") as handle:
        return pickle.load(handle)

def train_probe_jsonl(*, feature_path: str, output_path: str) -> dict[str, Any]:
    """Train and save a simple logistic probe for SEP-lite inference."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    rows = []
    with open(feature_path, "r", encoding="utf-8") as handle:
        for line in handle:
            cleaned = safe_text(line)
            if not cleaned:
                continue
            rows.append(json.loads(cleaned))
    if len(rows) < 2:
        raise ValueError("At least two labeled rows are required to train the probe.")

    feature_names = rows[0].get("feature_names") or PROBE_FEATURE_ORDER
    features = np.asarray([row["features"] for row in rows], dtype=float)
    labels = np.asarray([int(row["label"]) for row in rows], dtype=int)
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("logreg", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )
    model.fit(features, labels)
    bundle = {
        "model": model,
        "feature_names": feature_names,
        "trained_rows": len(rows),
    }
    with open(output_path, "wb") as handle:
        pickle.dump(bundle, handle)
    return {"output_path": output_path, "trained_rows": len(rows), "feature_names": feature_names}
