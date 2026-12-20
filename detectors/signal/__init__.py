"""Internal-signal hallucination detectors backed by a local Hugging Face model.

Two local paths live here:
- ``uncertainty_baseline``: token-uncertainty scoring from one answer
- ``sep_lite``: SEP-inspired hidden-state features with optional probes

The SEP path is a compact approximation, not a full paper reproduction.

This package mirrors the public surface of the former single-file ``detectors/signal.py``
module: ``SignalConfig``, ``run_signal_detector``, ``get_signal_status``, ``append_probe_example``,
``train_probe_jsonl``, and ``PROBE_FEATURE_ORDER`` all still import from ``detectors.signal``.
The lower-level implementation is split across ``backend.py`` (HF model loading and hidden-state
feature extraction), ``features.py`` (deterministic text features), ``sep.py`` (SEP-inspired
scoring), ``baseline.py`` (uncertainty-baseline scoring and the probe path), and ``fallback.py``
(deterministic no-backend fallback scoring).

A handful of functions (``_init_hf``, ``get_signal_status``, ``_extract_features``, ``_claim_rows``,
``append_probe_example``, ``run_signal_detector``) stay defined directly in this file rather than in
a submodule: the test suite patches names like ``detectors.signal._extract_features`` with
``unittest.mock.patch``, which only takes effect on bare-name lookups resolved through *this*
module's namespace, so the functions that call them by their unqualified name must live here too.
"""

from dataclasses import dataclass
from functools import lru_cache
from importlib import metadata as importlib_metadata
import json
import os
import sys
import time
from typing import Any

from detectors.base import make_result, make_unavailable
from utils.text_utils import extract_claims, safe_text

from .backend import SignalBackend, load_tokenizer_and_model, run_forward_pass
from .baseline import (
    PROBE_FEATURE_ORDER,
    _baseline_score,
    _load_probe_bundle,
    _probe_vector,
    _sample_variance,
    train_probe_jsonl,
)
from .fallback import _sample_fallback
from .features import (
    _clip_probability, _offline_error, _sample_metrics, _scope_guard,
    _text_base_score, _text_features, parse_sampled_answers, public_model_name,
)
from .sep import _sep_explanation_text, _sep_score, _sep_score_bundle


DEFAULT_MODEL_NAME = os.getenv("HD_INTERNAL_MODEL", "distilgpt2")
DEFAULT_LAYER_SPEC = os.getenv("HD_INTERNAL_LAYERS", "-1,-3,-5")
DEFAULT_PROBE_PATH = os.getenv("HD_INTERNAL_PROBE_PATH", "")
DEFAULT_LOCAL_ONLY = os.getenv("HD_HF_LOCAL_ONLY", "0") != "0"


@dataclass(slots=True)
class SignalConfig:
    model_name: str = DEFAULT_MODEL_NAME
    layer_spec: str = DEFAULT_LAYER_SPEC
    local_files_only: bool = DEFAULT_LOCAL_ONLY
    max_total_tokens: int = 320
    max_answer_tokens: int = 160
    probe_path: str = DEFAULT_PROBE_PATH


def _package_version(package_name: str) -> str | None:
    try:
        return importlib_metadata.version(package_name)
    except importlib_metadata.PackageNotFoundError:
        return None


def _import_torch() -> Any:
    import torch

    return torch


def _import_transformers() -> tuple[Any, Any, Any]:
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    return transformers, AutoModelForCausalLM, AutoTokenizer


# Cache HF load.
@lru_cache(maxsize=4)
def _init_hf(model_name: str, local_files_only: bool) -> SignalBackend:
    backend = SignalBackend(
        tokenizer=None,
        model=None,
        device="cpu",
        python_executable=sys.executable,
        torch_installed=_package_version("torch") is not None,
        torch_version=_package_version("torch"),
        has_transformers=_package_version("transformers") is not None,
        transformers_version=_package_version("transformers"),
        backend_available=False,
        backend_status="unavailable",
        backend_status_label="HF backend unavailable",
        backend_error=None,
        model_name=model_name,
        local_files_only=local_files_only,
    )
    try:
        torch = _import_torch()
    except Exception as exc:
        backend.backend_error = f"torch import failed: {exc}"
        return backend
    try:
        transformers_module, AutoModelForCausalLM, AutoTokenizer = _import_transformers()
    except Exception as exc:
        backend.backend_error = f"transformers import failed: {exc}"
        return backend

    backend.torch_installed = True
    backend.has_transformers = True
    if backend.torch_version is None:
        backend.torch_version = getattr(torch, "__version__", None)
    if backend.transformers_version is None:
        backend.transformers_version = getattr(transformers_module, "__version__", None)

    preferred_device = "cuda" if bool(getattr(torch.cuda, "is_available", lambda: False)()) else "cpu"
    backend.device = preferred_device
    try:
        tokenizer, model, device = load_tokenizer_and_model(
            model_name=model_name,
            local_files_only=local_files_only,
            torch_module=torch,
            auto_model_cls=AutoModelForCausalLM,
            auto_tokenizer_cls=AutoTokenizer,
            preferred_device=preferred_device,
        )
    except Exception as exc:
        backend.backend_error = f"model/tokenizer load failed: {exc}"
        return backend

    backend.device = device
    backend.tokenizer = tokenizer
    backend.model = model
    backend.backend_available = True
    backend.backend_status = "available"
    backend.backend_status_label = "HF backend active"
    return backend


def get_signal_status(config: SignalConfig | None = None) -> dict[str, Any]:
    resolved_config = config or SignalConfig()
    backend = _init_hf(resolved_config.model_name, resolved_config.local_files_only)
    return {
        # The legacy status panel uses this key. Never disclose the installation path.
        "python_executable": f"{sys.version_info.major}.{sys.version_info.minor}",
        "torch_installed": backend.torch_installed,
        "torch_version": backend.torch_version,
        "transformers_installed": backend.has_transformers,
        "transformers_version": backend.transformers_version,
        "device": backend.device,
        "backend_available": backend.backend_available,
        "backend_status": backend.backend_status,
        "backend_status_label": backend.backend_status_label,
        "backend_error": _offline_error(backend.backend_error) if backend.backend_error else None,
        "backend_model_name": public_model_name(backend.model_name),
        "model_revision": getattr(getattr(backend.model, "config", None), "_commit_hash", None),
        "local_files_only": backend.local_files_only,
    }


def _extract_features(
    *,
    question: str,
    answer: str,
    config: SignalConfig,
) -> dict[str, Any]:
    backend = _init_hf(config.model_name, config.local_files_only)
    if not backend.backend_available or backend.tokenizer is None or backend.model is None:
        raise RuntimeError(backend.backend_error or f"HF backend is unavailable for {config.model_name}.")
    return run_forward_pass(backend=backend, question=question, answer=answer, config=config)


def _claim_rows(
    *,
    question: str,
    claims: list[str],
    config: SignalConfig,
    mode: str,
    answer: str,
    answer_score: float,
) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    for claim in claims[:8]:
        # A single unchanged claim is the answer itself. Reuse its score and any
        # fact-bank or sample adjustments, avoiding an extra forward pass.
        if claim.strip() == answer:
            claim_score = answer_score
        elif mode == "uncertainty_baseline":
            features = _extract_features(question=question, answer=claim, config=config)["features"]
            backend_claim_score, _ = _baseline_score(features)
            claim_text_features = _text_features(question, claim)
            text_claim_score, _, claim_diagnostics = _text_base_score(claim_text_features, return_diagnostics=True)
            claim_score = _clip_probability((0.80 * backend_claim_score) + (0.20 * text_claim_score))
            if claim_diagnostics["profile"]["contradiction_risk"] >= 0.40:
                claim_score = max(claim_score, 0.70)
        else:
            features = _extract_features(question=question, answer=claim, config=config)["features"]
            claim_score, _, _ = _sep_score(feature_dicts=[features], probe_bundle=None)
        if claim_score > 0.66:
            status = "high_risk"
        elif claim_score > 0.33:
            status = "mixed"
        else:
            status = "low_risk"
        findings.append(
            {
                "claim": claim,
                "status": status,
                "score": round(claim_score * 100.0, 1),
                "best_match": "Model-internal analysis only; no external evidence is used.",
                "reason": (
                    f"Local proxy model and {mode} checks gave a risk score of {claim_score:.2f}."
                ),
            }
        )
    return findings


def append_probe_example(
    *,
    output_path: str,
    question: str,
    answer: str,
    label: int,
    sampled_answers_text: str = "",
    config: SignalConfig | None = None,
    token_logprobs: list[list[float]] | None = None,
) -> dict[str, Any]:
    """Extract SEP-lite features and append them to a JSONL training file."""
    resolved_config = config or SignalConfig()
    examples = [safe_text(answer)] + parse_sampled_answers(sampled_answers_text)
    feature_records = [
        _extract_features(question=question, answer=item, config=resolved_config)
        for item in examples
        if safe_text(item)
    ]
    if not feature_records:
        raise ValueError("At least one non-empty answer is required to extract probe features.")

    feature_dicts = [record["features"] for record in feature_records]
    sample_variance = _sample_variance(feature_dicts)
    vector = _probe_vector(feature_dicts[0], len(feature_dicts), sample_variance)
    row = {
        "question": question,
        "answer": answer,
        "label": int(label),
        "feature_names": PROBE_FEATURE_ORDER,
        "features": vector.tolist(),
    }
    with open(output_path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")
    return row


def run_signal_detector(
    *,
    question: str,
    answer: str,
    method_name: str,
    mode: str,
    family: str = "internal-signal",
    sampled_answers_text: str = "",
    config: SignalConfig | None = None,
    token_logprobs: list[list[float]] | None = None,
) -> dict[str, Any]:
    """Run the local Hugging Face internal-signal detector."""
    start_time = time.perf_counter()
    resolved_config = config or SignalConfig()
    model_label = public_model_name(resolved_config.model_name)
    cleaned_answer = safe_text(answer)
    if not cleaned_answer:
        return make_unavailable(
            method_name=method_name,
            family=family,
            summary="The answer is empty, so no model-internal uncertainty features could be extracted.",
            explanation="The answer is empty, so no model-internal uncertainty features could be extracted.",
            evidence_used="No answer text was provided.",
            limitations="Internal-signal methods need answer text so a local language model can score it.",
            impl_status="unavailable",
            metadata={"mode": mode, "model_name": model_label},
        )

    # Check the complete set before loading weights or entering either fallback path.
    try:
        supplied_samples = parse_sampled_answers(sampled_answers_text)
    except ValueError as exc:
        return make_unavailable(
            method_name=method_name,
            family=family,
            summary=str(exc),
            explanation="No samples were scored. Reduce the number of alternatives and try again.",
            evidence_used="No evidence was processed.",
            limitations="Pairwise agreement is limited to bounded sample sets.",
            metadata={"mode": mode, "result_origin": "sample_limit"},
        )
    backend_status = get_signal_status(resolved_config)
    # Text fallback.
    if not backend_status["backend_available"]:
        backend_error = RuntimeError(
            _offline_error(
                backend_status.get("backend_error") or f"HF backend is unavailable for {model_label}."
            )
        )
        fallback_result = _sample_fallback(
            question=question,
            answer=cleaned_answer,
            sampled_answers_text=sampled_answers_text,
            method_name=method_name,
            mode=mode,
            family=family,
            config=resolved_config,
            backend_error=backend_error,
            start_time=start_time,
            token_logprobs=token_logprobs,
        )
        if fallback_result is not None:
            return fallback_result
        return make_unavailable(
            method_name=method_name,
            family=family,
            summary="The local Hugging Face backend could not be loaded for internal-signal scoring.",
            explanation=str(backend_error),
            evidence_used="No external evidence is used by this family.",
            limitations=(
                "This detector needs a locally available causal language model from Hugging Face. "
                "Run the app with the same Python interpreter that has torch, transformers, and the model cache available."
            ),
            impl_status="unavailable",
            metadata={
                "mode": mode,
                "model_name": model_label,
                "local_files_only": resolved_config.local_files_only,
                **backend_status,
                "backend_error": _offline_error(backend_status.get("backend_error")),
            },
            latency_ms=(time.perf_counter() - start_time) * 1000.0,
        )

    try:
        primary_record = _extract_features(
            question=question,
            answer=cleaned_answer,
            config=resolved_config,
        )
        alternatives = supplied_samples if mode == "sep_lite" else []
        sample_answers = [cleaned_answer] + alternatives
        sample_records = [primary_record]
        for sample in sample_answers[1:4]:
            sample_records.append(
                _extract_features(
                    question=question,
                    answer=sample,
                    config=resolved_config,
                )
            )
    except Exception as exc:
        fallback_result = _sample_fallback(
            question=question,
            answer=cleaned_answer,
            sampled_answers_text=sampled_answers_text,
            method_name=method_name,
            mode=mode,
            family=family,
            config=resolved_config,
            backend_error=exc,
            start_time=start_time,
            token_logprobs=token_logprobs,
        )
        if fallback_result is not None:
            return fallback_result
        return make_unavailable(
            method_name=method_name,
            family=family,
            summary="The local Hugging Face backend could not be loaded for internal-signal scoring.",
            explanation=_offline_error(exc),
            evidence_used="No external evidence is used by this family.",
            limitations=(
                "This detector needs a locally available causal language model from Hugging Face. "
                "By default it looks for cached weights so the prototype still works offline."
            ),
            impl_status="unavailable",
            metadata={
                "mode": mode,
                "model_name": model_label,
                "local_files_only": resolved_config.local_files_only,
                **backend_status,
            },
            latency_ms=(time.perf_counter() - start_time) * 1000.0,
        )

    primary_features = primary_record["features"]
    feature_dicts = [record["features"] for record in sample_records]

    if mode == "uncertainty_baseline":
        backend_score, backend_sub_signals = _baseline_score(primary_features)
        text_features = _text_features(question, cleaned_answer)
        baseline_text_score, text_signals, text_diags = _text_base_score(
            text_features,
            return_diagnostics=True,
        )
        # Model dominates.
        backend_weight = 0.78
        score = _clip_probability((backend_weight * backend_score) + ((1.0 - backend_weight) * baseline_text_score))
        if text_diags["profile"]["contradiction_risk"] >= 0.40 and text_features["claim_count"] >= 2:
            score = max(score, 0.72)
        if text_diags["temporal_bundle"]["explicit_year_mismatch"] or text_diags["profile"]["date_inconsistency_risk"] >= 0.44:
            score = max(score, 0.68)
        simple_fact_sanity = text_features.get("simple_fact_sanity")
        if simple_fact_sanity is not None:
            if simple_fact_sanity["verdict"] == "incorrect":
                score = max(score, 0.82)
            else:
                score = min(score, 0.18)
        sub_signals = backend_sub_signals + [
            {
                "signal": "Text-structure baseline cross-check",
                "value": round(baseline_text_score, 4),
                "risk": round(baseline_text_score * 100.0, 1),
                "explanation": "Teacher-forced uncertainty was combined with contradiction, numeric/date/entity inconsistency, and temporal-alignment text signals.",
            }
        ] + text_signals
        impl_status = "implemented"
        probe_loaded = False
        result_origin = "full_backend_scoring"
        result_origin_label = "Full backend scoring"
        explanation = (
            "Implemented uncertainty baseline using teacher-forced token probabilities from a local Hugging Face causal language model, "
            "then combined that signal with deterministic text-structure checks for contradiction, numeric/date/entity inconsistency, and temporal alignment."
        )
    else:
        probe_bundle = _load_probe_bundle(resolved_config.probe_path)
        score, sub_signals, probe_loaded = _sep_score(
            feature_dicts=feature_dicts,
            probe_bundle=probe_bundle,
        )
        sep_text_features = _text_features(question, cleaned_answer)
        sep_sample_metrics = _sample_metrics(question, cleaned_answer, sampled_answers_text)
        sep_proxy_bundle = _sep_score_bundle(
            question=question,
            answer=cleaned_answer,
            text_features=sep_text_features,
            sample_metrics=sep_sample_metrics,
            simple_fact_sanity=sep_text_features.get("simple_fact_sanity"),
        )
        # Backend dominates.
        backend_weight = 0.88 if probe_loaded else 0.82
        score = _clip_probability((backend_weight * score) + ((1.0 - backend_weight) * sep_proxy_bundle["score"]))
        if sep_proxy_bundle["risk_floor"] > 0.0:
            score = max(score, sep_proxy_bundle["risk_floor"])
        if sep_proxy_bundle["risk_cap"] is not None:
            score = min(score, float(sep_proxy_bundle["risk_cap"]))
        sub_signals = sub_signals + sep_proxy_bundle["text_sub_signals"]
        if sep_sample_metrics is not None:
            sub_signals = sub_signals + [
                {
                    "signal": "Explicit contradiction across samples",
                    "value": round(sep_proxy_bundle["sep_bundle"]["explicit_contradiction_score"], 4),
                    "risk": round(sep_proxy_bundle["sep_bundle"]["explicit_contradiction_score"] * 100.0, 1),
                    "explanation": "Explicit contradictions across sampled alternatives are weighted more heavily than generic wording drift.",
                },
                {
                    "signal": "Temporal consistency across samples",
                    "value": round(sep_proxy_bundle["sep_bundle"]["temporal_consistency_score"], 4),
                    "risk": round(sep_proxy_bundle["sep_bundle"]["temporal_inconsistency_score"] * 100.0, 1),
                    "explanation": "Year and month-year agreement is treated as mostly consistent, while year drift sharply raises SEP risk.",
                },
                {
                    "signal": "Numeric consistency across samples",
                    "value": round(sep_proxy_bundle["sep_bundle"]["numeric_consistency_score"], 4),
                    "risk": round(sep_proxy_bundle["sep_bundle"]["numeric_inconsistency_score"] * 100.0, 1),
                    "explanation": "Conflicting non-temporal numbers raise SEP risk more than harmless paraphrase variation.",
                },
                {
                    "signal": "Entity consistency across samples",
                    "value": round(sep_proxy_bundle["sep_bundle"]["entity_consistency_score"], 4),
                    "risk": round(sep_proxy_bundle["sep_bundle"]["entity_inconsistency_score"] * 100.0, 1),
                    "explanation": "Central entity drift across samples raises risk, while alias-level agreement stays reassuring.",
                },
                {
                    "signal": "Core claim consistency",
                    "value": round(sep_proxy_bundle["sep_bundle"]["core_claim_consistency_score"], 4),
                    "risk": round((1.0 - sep_proxy_bundle["sep_bundle"]["core_claim_consistency_score"]) * 100.0, 1),
                    "explanation": "Stable short factual targets and aligned core claims reduce SEP risk for paraphrases.",
                },
                {
                    "signal": "Semantic consensus across samples",
                    "value": round(sep_proxy_bundle["sep_bundle"]["semantic_consensus_score"], 4),
                    "risk": round((1.0 - sep_proxy_bundle["sep_bundle"]["semantic_consensus_score"]) * 100.0, 1),
                    "explanation": "Low semantic consensus matters, but less than explicit contradiction or factual drift.",
                },
                {
                    "signal": "Sample instability penalty",
                    "value": round(sep_proxy_bundle["sep_bundle"]["instability_penalty"], 4),
                    "risk": round(sep_proxy_bundle["sep_bundle"]["instability_penalty"] * 100.0, 1),
                    "explanation": "SEP aggregates contradiction first, then factual-slot inconsistency, then generic semantic drift.",
                },
                {
                    "signal": "Sample plurality disagreement",
                    "value": round(sep_proxy_bundle["sep_bundle"]["plurality_disagreement_score"], 4),
                    "risk": round(sep_proxy_bundle["sep_bundle"]["plurality_disagreement_score"] * 100.0, 1),
                    "explanation": "When the main answer conflicts with the plurality of short sampled answers, SEP risk stays elevated.",
                },
                {
                    "signal": "Suspicious consensus across samples",
                    "value": round(sep_proxy_bundle["sep_bundle"]["suspicious_consensus_score"], 4),
                    "risk": round(sep_proxy_bundle["sep_bundle"]["suspicious_consensus_score"] * 100.0, 1),
                    "explanation": "Stable agreement on the same unsupported specific claim should not be treated as automatically safe.",
                },
            ]
        impl_status = "approximate"
        result_origin = "sep_lite_probe_path" if probe_loaded else "full_backend_scoring"
        result_origin_label = "SEP-lite probe path" if probe_loaded else "Full backend scoring"
        explanation = _sep_explanation_text(
            score=score,
            fallback=False,
            profile=sep_proxy_bundle["sep_bundle"]["main_profile"],
            sep_bundle=sep_proxy_bundle["sep_bundle"] if sep_sample_metrics is not None else None,
            simple_fact_sanity=sep_text_features.get("simple_fact_sanity"),
            backend_features=primary_features,
            probe_loaded=probe_loaded,
        )

    fact_features = text_features if mode == "uncertainty_baseline" else sep_text_features
    incomplete_fact = _scope_guard(question, fact_features)
    coverage = primary_record.get("token_coverage", {})
    if incomplete_fact:
        score = max(score, 0.50)
        explanation = (
            "The local fact bank could not check this entire answer. "
            "Additional or ambiguous claims require evidence."
        )
    if mode == "sep_lite" and not alternatives:
        explanation += " No sampled alternatives were supplied. Agreement was not measured."
    if coverage.get("answer_tokens_truncated") or coverage.get("prompt_tokens_truncated"):
        score = max(score, 0.50)
        explanation += (
            f" The model omitted {coverage['prompt_tokens_truncated']} prompt tokens and "
            f"{coverage['answer_tokens_truncated']} answer tokens. Review the full text."
        )
    confidence = _clip_probability(0.45 + min(primary_features["num_answer_tokens"], 80.0) / 200.0)
    claims = extract_claims(cleaned_answer)
    claim_findings = _claim_rows(
        question=question,
        claims=claims,
        answer=cleaned_answer,
        answer_score=score,
        config=resolved_config,
        mode=mode,
    )
    latency_ms = (time.perf_counter() - start_time) * 1000.0

    source = "SEP-lite probe" if probe_loaded else "proxy language model"
    summary = (
        f"{method_name} used the {source} ({model_label}) on "
        f"{int(primary_features['num_answer_tokens'])} answer tokens. Risk score {score:.2f}."
    )
    if mode == "sep_lite":
        summary += (
            f" Compared {len(alternatives)} user-supplied alternatives."
            if alternatives else " Single-answer mode. Sample agreement is unavailable."
        )
    limitations = (
        "The local model estimates how surprising the supplied text is. The original generator’s "
        "uncertainty is unknown. A low score does not establish truth. "
        "Only a few short questions have a curated fact check."
    )
    if mode == "sep_lite":
        limitations += (
            " SEP-lite uses proxy hidden states and an optional probe. "
            "Text comparisons use all supplied alternatives. Model features use up to three."
        )
    intermediate_steps = [
        {
            "stage": "feature_extraction",
            "mode": mode,
            "model_name": model_label,
            "selected_layers": primary_features["selected_layers"],
            "num_tokens": int(primary_features["num_answer_tokens"]),
            "features": {key: round(float(value), 6) if isinstance(value, (float, int)) else value for key, value in primary_features.items()},
            "sample_count": len(sample_records),
            "token_coverage": coverage,
        },
        {
            "stage": "sub_signal_scoring",
            "sub_signals": sub_signals,
            "probe_loaded": probe_loaded,
        },
    ]

    return make_result(
        method_name=method_name,
        family=family,
        score=score,
        confidence=confidence,
        summary=summary,
        explanation=explanation,
        evidence_used="Teacher-forced local model uncertainty and hidden states; no external evidence retrieval.",
        evidence=[],
        citations=[],
        intermediate_steps=intermediate_steps,
        claim_findings=claim_findings,
        limitations=limitations,
        impl_status=impl_status,
        latency_ms=latency_ms,
        metadata={
            "mode": mode,
            "hf_model_name": model_label,
            "model_revision": backend_status.get("model_revision"),
            "backend_model_name": model_label,
            "backend_available": backend_status["backend_available"],
            "backend_status": backend_status["backend_status"],
            "backend_status_label": backend_status["backend_status_label"],
            "torch_version": backend_status["torch_version"],
            "transformers_version": backend_status["transformers_version"],
            "device": backend_status["device"],
            "local_files_only": backend_status["local_files_only"],
            "result_origin": result_origin,
            "result_origin_label": result_origin_label,
            "selected_layers": primary_features["selected_layers"],
            "probe_loaded": probe_loaded,
            "num_samples": len(sample_answers),
            "alternative_count": len(alternatives),
            "model_alternative_count": len(sample_records) - 1,
            "sample_agreement_available": bool(alternatives),
            "model_role": "local_proxy",
            "token_coverage": coverage,
            "alternative_token_coverage": [r.get("token_coverage", {}) for r in sample_records[1:]],
            "simple_fact_sanity": fact_features.get("simple_fact_sanity"),
            "incomplete_fact_coverage": incomplete_fact,
            "claim_limit_reached": len(claims) > 8,
            "feature_export_supported": True,
            "probe_training_supported": True,
            "baseline_backend_score": round(backend_score, 6) if mode == "uncertainty_baseline" else None,
            "baseline_text_proxy_score": round(baseline_text_score, 6) if mode == "uncertainty_baseline" else None,
            "baseline_backend_weight": backend_weight if mode == "uncertainty_baseline" else None,
        },
        mode_used=mode,
        sub_signals=sub_signals,
        sampled_answers=sample_answers if alternatives else [],
    )
