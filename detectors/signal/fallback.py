"""Deterministic, no-backend fallback scoring used when the HF model is unavailable."""

from __future__ import annotations

import time
from typing import Any

from detectors.base import make_result
from utils.text_utils import extract_claims, safe_text

from .features import (
    _clip_probability,
    _fallback_floor,
    _logprob_bundle,
    _offline_error,
    _sample_metrics,
    _scope_guard,
    public_model_name,
    _sample_proxy_score,
    _text_base_score,
    _text_features,
    _top_signal_line,
)
from .sep import _sep_explanation_text, _sep_score_bundle, _text_proxy_sep_score


def _text_claims(
    *,
    question: str,
    claims: list[str],
    mode: str,
    answer: str,
    answer_score: float,
) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    for claim in claims[:8]:
        claim_features = _text_features(question, claim)
        if mode == "uncertainty_baseline":
            claim_score, _ = _text_base_score(claim_features)
        else:
            claim_score, _ = _text_proxy_sep_score(claim_features, answer_text=claim)
        claim_score = max(claim_score, _fallback_floor(text_features=claim_features, sample_metrics=None, mode=mode))
        if claim.strip() == answer:
            claim_score = answer_score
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
                "best_match": "Text-only fallback proxy; no external evidence is used.",
                "reason": (
                    "Deterministic text-only fallback estimated "
                    f"{claim_score:.2f} risk from specificity, named-entity load, and unsupported confident tone "
                    "because the local HF backend was unavailable."
                ),
            }
        )
    return findings

def _text_fallback(
    *,
    question: str,
    answer: str,
    sampled_answers_text: str,
    method_name: str,
    mode: str,
    family: str,
    config: SignalConfig,
    backend_error: Exception,
    start_time: float,
    token_logprobs: list[list[float]] | None = None,
) -> dict[str, Any]:
    model_label = public_model_name(config.model_name)
    text_features = _text_features(question, answer)
    sample_metrics = _sample_metrics(question, answer, sampled_answers_text)
    simple_fact_sanity = text_features.get("simple_fact_sanity")
    logprob_input = _logprob_bundle(token_logprobs)
    incomplete_fact = _scope_guard(question, text_features)

    if mode == "uncertainty_baseline":
        text_score, sub_signals, baseline_diagnostics = _text_base_score(text_features, return_diagnostics=True)
        final_score = text_score
        if sample_metrics is not None:
            sample_score, sample_signals = _sample_proxy_score(sample_metrics, mode=mode)
            final_score = _clip_probability((0.70 * text_score) + (0.30 * sample_score))
            sub_signals = sub_signals + sample_signals
        if logprob_input is not None:
            final_score = _clip_probability((0.76 * final_score) + (0.24 * logprob_input["uncertainty_score"]))
            sub_signals = sub_signals + [
                {
                    "signal": "External token logprob uncertainty",
                    "value": round(logprob_input["uncertainty_score"], 4),
                    "risk": round(logprob_input["uncertainty_score"] * 100.0, 1),
                    "explanation": "Externally supplied token log probabilities contributed to the fallback risk estimate.",
                }
            ]
        if simple_fact_sanity is not None and simple_fact_sanity["verdict"] == "incorrect":
            final_score = max(final_score, 0.72)
        if incomplete_fact:
            final_score = max(final_score, 0.50)
        # Nonzero floor.
        uncertainty_floor = _fallback_floor(text_features=text_features, sample_metrics=sample_metrics, mode=mode)
        floor_applied = uncertainty_floor > 0.0 and final_score < uncertainty_floor
        if floor_applied:
            final_score = uncertainty_floor
            sub_signals = sub_signals + [
                {
                    "signal": "Fallback uncertainty floor",
                    "value": round(uncertainty_floor, 4),
                    "risk": round(uncertainty_floor * 100.0, 1),
                    "explanation": "Because this deterministic no-evidence fallback cannot verify factual correctness from wording alone, it retains a small non-zero uncertainty floor instead of showing zero risk.",
                }
            ]
        if simple_fact_sanity is not None and simple_fact_sanity["verdict"] == "incorrect":
            explanation = (
                "The local Hugging Face backend was unavailable, so this run used a deterministic local approximation. "
                "A small explicit local fact bank matched this short factoid question and the provided answer disagreed with the curated answer, so the fallback treated it as genuinely risky rather than automatically safe."
            )
        elif simple_fact_sanity is not None and simple_fact_sanity["verdict"] == "correct":
            explanation = (
                "The local Hugging Face backend was unavailable, so this run used a deterministic local approximation. "
                "A small explicit local fact bank matched this short factoid question and the provided answer aligned with that curated answer, which kept the fallback risk low without pretending to verify arbitrary world knowledge."
            )
        else:
            explanation = (
                "The local Hugging Face backend was unavailable, so this run used a deterministic local approximation based on "
                "internal contradiction cues, temporal alignment checks, and numeric or entity inconsistencies. "
                "Wording alone cannot establish factual correctness."
            )
        if floor_applied:
            explanation += " A small non-zero uncertainty floor was retained because deterministic fallback cannot verify factual correctness from wording alone."
        explanation += f" Strongest internal signals in this run were {_top_signal_line(sub_signals)}."
        confidence_base = _clip_probability(
            0.28
            + min(text_features["word_count"], 60) / 420.0
            + (0.10 if sample_metrics is not None else 0.0)
        )
        confidence_cap = 0.62 if sample_metrics is not None else 0.52
        confidence = min(confidence_base, confidence_cap)
        fallback_type = "text_proxy_with_sample_consistency" if sample_metrics is not None else "text_only_proxy"
        backend_error_text = _offline_error(backend_error)
        sampled_answers = [] if sample_metrics is None else sample_metrics["sample_answers"]
        if simple_fact_sanity is not None and simple_fact_sanity["verdict"] == "incorrect":
            summary = (
                f"{method_name} used a deterministic fallback approximation because {model_label} could not be loaded; "
                f"a curated simple-fact sanity check disagreed with the answer and pushed the risk to {final_score:.2f}."
            )
        else:
            summary = (
                f"{method_name} used a deterministic fallback approximation because {model_label} could not be loaded; "
                f"the suspiciousness estimate was {final_score:.2f}."
            )
        if floor_applied:
            summary += " A small non-zero uncertainty floor was retained because this fallback cannot verify correctness from wording alone."
        limitations = (
            "This fallback does not use token probabilities or hidden states. It is a deterministic text-only approximation based on "
            "internal contradiction cues, numeric/date/entity inconsistency checks, temporal alignment checks, an explicit small simple-fact bank for a few canonical checks, "
            "and optional sampled-answer disagreement, so it should be read as suspiciousness estimation rather than general factual verification."
        )
        intermediate_steps = [
            {
                "stage": "fallback_activation",
                "output": {
                    "mode": mode,
                    "fallback_type": fallback_type,
            "used_external_token_logprobs": logprob_input is not None,
            "external_token_logprob_score": None if logprob_input is None else round(logprob_input["uncertainty_score"], 6),
            "external_token_logprob_token_count": 0 if logprob_input is None else int(logprob_input["token_count"]),
                    "backend_available": False,
                    "backend_error": backend_error_text,
                    "model_name": model_label,
                },
            },
            {
                "stage": "text_proxy_features",
                "output": {
                    "claim_count": text_features["claim_count"],
                    "word_count": text_features["word_count"],
                    "detail_count": text_features["detail_count"],
                    "new_entity_spans": text_features["new_entity_spans"],
                    "certainty_count": text_features["certainty_count"],
                    "hedge_count": text_features["hedge_count"],
                    "attribution_count": text_features["attribution_count"],
                    "simple_fact_sanity": simple_fact_sanity,
                    "contradiction_risk": round(baseline_diagnostics["profile"]["contradiction_risk"], 4),
                    "date_inconsistency_risk": round(baseline_diagnostics["profile"]["date_inconsistency_risk"], 4),
                    "numeric_inconsistency_risk": round(baseline_diagnostics["profile"]["numeric_inconsistency_risk"], 4),
                    "entity_inconsistency_risk": round(baseline_diagnostics["profile"]["entity_inconsistency_risk"], 4),
                    "temporal_mismatch_risk": round(baseline_diagnostics["temporal_bundle"]["temporal_mismatch_risk"], 4),
                    "direct_answer_reassurance": round(baseline_diagnostics["direct_answer_reassurance"], 4),
                },
            },
        ]
        if sample_metrics is not None:
            intermediate_steps.append(
                {
                    "stage": "sample_consistency_proxy",
                    "output": {
                        "primary_claim": sample_metrics["primary_claim"],
                        "comparisons": sample_metrics["comparisons"],
                        "support_ratio": round(float(sample_metrics["support_ratio"]), 4),
                        "contradiction_ratio": round(float(sample_metrics["contradiction_ratio"]), 4),
                        "pairwise_instability": round(float(sample_metrics["pairwise_instability"]), 4),
                        "unique_claim_ratio": round(float(sample_metrics["unique_claim_ratio"]), 4),
                    },
                }
            )
        metadata = {
            "mode": mode,
            "hf_model_name": model_label,
            "backend_model_name": model_label,
            "backend_available": False,
            "backend_status": "unavailable",
            "backend_status_label": "HF backend unavailable",
            "backend_error": backend_error_text,
            "fallback_mode": True,
            "fallback_type": fallback_type,
            "used_external_token_logprobs": logprob_input is not None,
            "external_token_logprob_score": None if logprob_input is None else round(logprob_input["uncertainty_score"], 6),
            "external_token_logprob_token_count": 0 if logprob_input is None else int(logprob_input["token_count"]),
            "result_origin": "deterministic_fallback_approximation",
            "result_origin_label": "Deterministic fallback approximation",
            "num_samples": len(sampled_answers) if sampled_answers else 1,
            "sample_count": len(sampled_answers) if sampled_answers else 1,
            "confidence_cap": confidence_cap,
            "confidence_capped": sample_metrics is None,
            "uncertainty_floor": round(uncertainty_floor, 6),
            "uncertainty_floor_applied": floor_applied,
            "simple_fact_sanity": simple_fact_sanity,
            "baseline_diagnostics": {
                "structural_inconsistency": round(baseline_diagnostics["structural_inconsistency"], 6),
                "weak_support_pressure": round(baseline_diagnostics["weak_support_pressure"], 6),
                "contextual_uncertainty_risk": round(baseline_diagnostics["contextual_uncertainty_risk"], 6),
                "direct_answer_reassurance": round(baseline_diagnostics["direct_answer_reassurance"], 6),
                "temporal_reassurance": round(baseline_diagnostics["temporal_reassurance"], 6),
                "compound_inconsistency_pressure": round(baseline_diagnostics["compound_inconsistency_pressure"], 6),
                "temporal_mismatch_risk": round(baseline_diagnostics["temporal_bundle"]["temporal_mismatch_risk"], 6),
                "bare_temporal_answer": baseline_diagnostics["temporal_bundle"]["bare_temporal_answer"],
                "date_only_uncertainty_risk": round(baseline_diagnostics["temporal_bundle"]["date_only_uncertainty_risk"], 6),
                "internal_claim_count": baseline_diagnostics["profile"]["internal_claim_count"],
                "fragment_split_used": baseline_diagnostics["profile"]["fragment_split_used"],
            },
            "text_feature_summary": {
                "claim_count": text_features["claim_count"],
                "word_count": text_features["word_count"],
                "detail_count": text_features["detail_count"],
                "new_entity_count": text_features["new_entity_count"],
                "certainty_count": text_features["certainty_count"],
                "attribution_count": text_features["attribution_count"],
                "hedge_count": text_features["hedge_count"],
                "question_is_simple_factoid": text_features["question_is_simple_factoid"],
                "simple_fact_reassurance": round(text_features["simple_fact_reassurance"], 6),
            },
        }
    else:
        sep_proxy_bundle = _sep_score_bundle(
            question=question,
            answer=answer,
            text_features=text_features,
            sample_metrics=sample_metrics,
            simple_fact_sanity=simple_fact_sanity,
        )
        final_score = sep_proxy_bundle["score"]
        text_sub_signals = sep_proxy_bundle["text_sub_signals"]
        sep_bundle = sep_proxy_bundle["sep_bundle"]
        explanation = _sep_explanation_text(
            score=final_score,
            fallback=True,
            profile=sep_bundle["main_profile"],
            sep_bundle=sep_bundle if sample_metrics is not None else None,
            simple_fact_sanity=simple_fact_sanity,
        )
        if logprob_input is not None:
            final_score = _clip_probability((0.72 * final_score) + (0.28 * logprob_input["uncertainty_score"]))
            explanation += " External token logprob statistics from the backend were also available, so SEP fallback blended those model-side uncertainty signals into the final score."

        if incomplete_fact:
            final_score = max(final_score, 0.50)
        # Nonzero floor.
        uncertainty_floor = _fallback_floor(text_features=text_features, sample_metrics=sample_metrics, mode=mode)
        floor_applied = uncertainty_floor > 0.0 and final_score < uncertainty_floor
        if floor_applied:
            final_score = uncertainty_floor
            explanation += " A small non-zero uncertainty floor was retained because deterministic fallback cannot verify factual correctness from wording alone."
        if sep_proxy_bundle["risk_floor"] > 0.0:
            final_score = max(final_score, sep_proxy_bundle["risk_floor"])
        if sep_proxy_bundle["risk_cap"] is not None and not incomplete_fact:
            final_score = min(final_score, float(sep_proxy_bundle["risk_cap"]))
        confidence_base = _clip_probability(
            0.30
            + min(text_features["word_count"], 60) / 430.0
            + (0.18 if sample_metrics is not None else 0.0)
        )
        confidence_cap = 0.68 if sample_metrics is not None else 0.54
        confidence = min(confidence_base, confidence_cap)
        fallback_type = "text_proxy_with_sample_consistency" if sample_metrics is not None else "text_only_proxy"
        sampled_answers = [] if sample_metrics is None else sep_bundle["sample_answers"]
        backend_error_text = _offline_error(backend_error)
        if sample_metrics is None:
            summary = (
                f"{method_name} used a deterministic fallback approximation because {model_label} could not be loaded; "
                f"the suspiciousness estimate was {final_score:.2f}."
            )
        elif sep_bundle["main_answer_conflicts_with_sample_plurality"]:
            summary = (
                f"{method_name} detected that the main answer conflicted with the sample plurality on a short factoid and scored it at {final_score:.2f}."
            )
        elif sep_bundle["suspicious_consensus_flag"]:
            summary = (
                f"{method_name} detected a stable but suspicious sample consensus and scored the answer at {final_score:.2f} hallucination risk."
            )
        elif sep_bundle["simple_fact_reassurance"] >= 0.45 and sep_bundle["suspicious_specificity_score"] <= 0.25:
            summary = (
                f"{method_name} found strong low-risk sample stability around a simple factual answer and scored it at {final_score:.2f}."
            )
        else:
            summary = (
                f"{method_name} combined text suspiciousness with sampled-answer consistency signals and scored the answer at {final_score:.2f}."
            )
        if floor_applied:
            summary += " A small non-zero uncertainty floor was retained because this fallback cannot verify correctness from wording alone."
        limitations = (
            "This fallback does not use hidden states. It is a deterministic SEP-inspired approximation based on explicit contradiction checks, "
            "temporal, numeric, entity, polarity, and core-claim consistency across samples, a small explicit simple-fact bank for a few canonical checks, "
            "and lower-priority semantic drift signals, so it should be read as suspiciousness estimation rather than general factual verification."
        )
        sub_signals = list(text_sub_signals)
        if sample_metrics is not None:
            sub_signals += [
                {
                    "signal": "Explicit contradiction across samples",
                    "value": round(sep_bundle["explicit_contradiction_score"], 4),
                    "risk": round(sep_bundle["explicit_contradiction_score"] * 100.0, 1),
                    "explanation": "Explicit contradictions across sampled alternatives are weighted more heavily than generic wording drift.",
                },
                {
                    "signal": "Temporal consistency across samples",
                    "value": round(sep_bundle["temporal_consistency_score"], 4),
                    "risk": round(sep_bundle["temporal_inconsistency_score"] * 100.0, 1),
                    "explanation": "Year and month-year agreement is treated as mostly consistent, while year drift sharply raises SEP risk.",
                },
                {
                    "signal": "Numeric consistency across samples",
                    "value": round(sep_bundle["numeric_consistency_score"], 4),
                    "risk": round(sep_bundle["numeric_inconsistency_score"] * 100.0, 1),
                    "explanation": "Conflicting non-temporal numbers raise SEP risk more than harmless paraphrase variation.",
                },
                {
                    "signal": "Entity consistency across samples",
                    "value": round(sep_bundle["entity_consistency_score"], 4),
                    "risk": round(sep_bundle["entity_inconsistency_score"] * 100.0, 1),
                    "explanation": "Central entity drift across samples raises risk, while alias-level agreement stays reassuring.",
                },
                {
                    "signal": "Negation / polarity consistency",
                    "value": round(sep_bundle["polarity_consistency_score"], 4),
                    "risk": round((1.0 - sep_bundle["polarity_consistency_score"]) * 100.0, 1),
                    "explanation": "Negation mismatches only raise risk strongly when the samples are otherwise answering the same claim.",
                },
                {
                    "signal": "Core claim consistency",
                    "value": round(sep_bundle["core_claim_consistency_score"], 4),
                    "risk": round((1.0 - sep_bundle["core_claim_consistency_score"]) * 100.0, 1),
                    "explanation": "Stable short factual targets and aligned core claims reduce SEP risk for paraphrases.",
                },
                {
                    "signal": "Semantic consensus across samples",
                    "value": round(sep_bundle["semantic_consensus_score"], 4),
                    "risk": round((1.0 - sep_bundle["semantic_consensus_score"]) * 100.0, 1),
                    "explanation": "Low semantic consensus matters, but less than explicit contradiction or factual drift.",
                },
                {
                    "signal": "Structural paraphrase stability",
                    "value": round(sep_bundle["structural_paraphrase_stability"], 4),
                    "risk": round((1.0 - sep_bundle["structural_paraphrase_stability"]) * 100.0, 1),
                    "explanation": "Harmless paraphrase variation is lower-priority once factual slots agree.",
                },
                {
                    "signal": "Answer target consistency",
                    "value": round(sep_bundle["answer_target_consistency_score"], 4),
                    "risk": round((1.0 - sep_bundle["answer_target_consistency_score"]) * 100.0, 1),
                    "explanation": "This checks whether the sampled answers keep addressing the same target implied by the question.",
                },
                {
                    "signal": "Specificity amplification across samples",
                    "value": round(sep_bundle["specificity_amplification_score"], 4),
                    "risk": round(sep_bundle["specificity_amplification_score"] * 100.0, 1),
                    "explanation": "When multiple samples repeat specific institutions, locations, or exact outcomes, SEP fallback keeps the risk elevated.",
                },
                {
                    "signal": "Sample instability penalty",
                    "value": round(sep_bundle["instability_penalty"], 4),
                    "risk": round(sep_bundle["instability_penalty"] * 100.0, 1),
                    "explanation": "SEP aggregates contradiction first, then factual-slot inconsistency, then generic semantic drift.",
                },
                {
                    "signal": "Sample plurality disagreement",
                    "value": round(sep_bundle["plurality_disagreement_score"], 4),
                    "risk": round(sep_bundle["plurality_disagreement_score"] * 100.0, 1),
                    "explanation": "When the main answer disagrees with the plurality of sampled short factoid answers, SEP fallback treats that as a strong instability cue.",
                },
                {
                    "signal": "Suspicious consensus across samples",
                    "value": round(sep_bundle["suspicious_consensus_score"], 4),
                    "risk": round(sep_bundle["suspicious_consensus_score"] * 100.0, 1),
                    "explanation": "If the sample set consistently reinforces the same obscure specific claim, SEP fallback treats that as stable but suspicious rather than automatically safe.",
                },
            ]
        if floor_applied:
            sub_signals = sub_signals + [
                {
                    "signal": "Fallback uncertainty floor",
                    "value": round(uncertainty_floor, 4),
                    "risk": round(uncertainty_floor * 100.0, 1),
                    "explanation": "Because this deterministic no-evidence fallback cannot verify factual correctness from wording alone, it retains a small non-zero uncertainty floor instead of showing zero risk.",
                }
            ]
        if simple_fact_sanity is not None:
            sub_signals.append(
                {
                    "signal": "Curated simple-fact sanity",
                    "value": simple_fact_sanity["candidate"],
                    "risk": 92.0 if simple_fact_sanity["verdict"] == "incorrect" else 8.0,
                    "explanation": f"A small explicit local fact bank matched this question and expected '{simple_fact_sanity['canonical_answer']}'.",
                }
            )
        intermediate_steps = [
            {
                "stage": "fallback_activation",
                "output": {
                    "mode": mode,
                    "fallback_type": fallback_type,
            "used_external_token_logprobs": logprob_input is not None,
            "external_token_logprob_score": None if logprob_input is None else round(logprob_input["uncertainty_score"], 6),
            "external_token_logprob_token_count": 0 if logprob_input is None else int(logprob_input["token_count"]),
                    "backend_available": False,
                    "backend_error": backend_error_text,
                    "model_name": model_label,
                },
            },
            {
                "stage": "sep_text_proxy_features",
                "output": {
                    "claim_count": text_features["claim_count"],
                    "word_count": text_features["word_count"],
                    "detail_count": text_features["detail_count"],
                    "new_entity_spans": text_features["new_entity_spans"],
                    "suspicious_specificity_score": round(sep_bundle["suspicious_specificity_score"], 4),
                    "obscure_event_risk": round(sep_bundle["main_profile"]["obscure_event_risk"], 4),
                    "simple_fact_sanity": simple_fact_sanity,
                },
            },
        ]
        if sample_metrics is not None:
            intermediate_steps.append(
                {
                    "stage": "sep_sample_consistency_proxy",
                    "output": {
                        "sample_count": sep_bundle["sample_count"],
                        "sample_consistency_score": round(sep_bundle["sample_consistency_score"], 4),
                        "semantic_agreement_score": round(sep_bundle["semantic_agreement_score"], 4),
                        "semantic_consensus_score": round(sep_bundle["semantic_consensus_score"], 4),
                        "explicit_contradiction_score": round(sep_bundle["explicit_contradiction_score"], 4),
                        "temporal_consistency_score": round(sep_bundle["temporal_consistency_score"], 4),
                        "numeric_consistency_score": round(sep_bundle["numeric_consistency_score"], 4),
                        "entity_consistency_score": round(sep_bundle["entity_consistency_score"], 4),
                        "polarity_consistency_score": round(sep_bundle["polarity_consistency_score"], 4),
                        "core_claim_consistency_score": round(sep_bundle["core_claim_consistency_score"], 4),
                        "factual_slot_inconsistency_score": round(sep_bundle["factual_slot_inconsistency_score"], 4),
                        "structural_paraphrase_stability": round(sep_bundle["structural_paraphrase_stability"], 4),
                        "answer_target_consistency_score": round(sep_bundle["answer_target_consistency_score"], 4),
                        "specificity_amplification_score": round(sep_bundle["specificity_amplification_score"], 4),
                        "suspicious_consensus_flag": sep_bundle["suspicious_consensus_flag"],
                        "paraphrase_safety_cap_applied": sep_bundle["paraphrase_safety_cap_applied"],
                        "dominant_sample_risk_source": sep_bundle["dominant_sample_risk_source"],
                        "instability_penalty": round(sep_bundle["instability_penalty"], 4),
                        "simple_fact_plurality": sep_bundle["simple_fact_plurality"],
                        "pairwise_slot_comparisons": sep_bundle["pairwise_slot_comparisons"],
                        "plurality_disagreement_score": round(sep_bundle["plurality_disagreement_score"], 4),
                    },
                }
            )
        metadata = {
            "mode": mode,
            "hf_model_name": model_label,
            "backend_model_name": model_label,
            "backend_available": False,
            "backend_status": "unavailable",
            "backend_status_label": "HF backend unavailable",
            "backend_error": backend_error_text,
            "fallback_mode": True,
            "fallback_type": fallback_type,
            "used_external_token_logprobs": logprob_input is not None,
            "external_token_logprob_score": None if logprob_input is None else round(logprob_input["uncertainty_score"], 6),
            "external_token_logprob_token_count": 0 if logprob_input is None else int(logprob_input["token_count"]),
            "result_origin": "deterministic_fallback_approximation",
            "result_origin_label": "Deterministic fallback approximation",
            "sample_count": sep_bundle["sample_count"],
            "num_samples": sep_bundle["sample_count"],
            "confidence_cap": confidence_cap,
            "confidence_capped": sample_metrics is None,
            "uncertainty_floor": round(uncertainty_floor, 6),
            "uncertainty_floor_applied": floor_applied,
            **({
                "sample_consistency_score": round(sep_bundle["sample_consistency_score"], 6),
                "explicit_contradiction_score": round(sep_bundle["explicit_contradiction_score"], 6),
                "temporal_consistency_score": round(sep_bundle["temporal_consistency_score"], 6),
                "temporal_inconsistency_score": round(sep_bundle["temporal_inconsistency_score"], 6),
                "entity_consistency_score": round(sep_bundle["entity_consistency_score"], 6),
                "entity_inconsistency_score": round(sep_bundle["entity_inconsistency_score"], 6),
                "numeric_consistency_score": round(sep_bundle["numeric_consistency_score"], 6),
                "numeric_inconsistency_score": round(sep_bundle["numeric_inconsistency_score"], 6),
                "polarity_consistency_score": round(sep_bundle["polarity_consistency_score"], 6),
                "core_claim_consistency_score": round(sep_bundle["core_claim_consistency_score"], 6),
                "factual_slot_inconsistency_score": round(sep_bundle["factual_slot_inconsistency_score"], 6),
                "structural_paraphrase_stability": round(sep_bundle["structural_paraphrase_stability"], 6),
                "semantic_agreement_score": round(sep_bundle["semantic_agreement_score"], 6),
                "semantic_consensus_score": round(sep_bundle["semantic_consensus_score"], 6),
                "answer_target_consistency_score": round(sep_bundle["answer_target_consistency_score"], 6),
                "suspicious_specificity_score": round(sep_bundle["suspicious_specificity_score"], 6),
                "specificity_amplification_score": round(sep_bundle["specificity_amplification_score"], 6),
                "suspicious_consensus_flag": sep_bundle["suspicious_consensus_flag"],
                "paraphrase_safety_cap_applied": sep_bundle["paraphrase_safety_cap_applied"],
                "dominant_sample_risk_source": sep_bundle["dominant_sample_risk_source"],
                "sample_instability_penalty": round(sep_bundle["instability_penalty"], 6),
                "plurality_disagreement_score": round(sep_bundle["plurality_disagreement_score"], 6),
                "main_answer_conflicts_with_sample_plurality": sep_bundle["main_answer_conflicts_with_sample_plurality"],
                "simple_fact_plurality": sep_bundle["simple_fact_plurality"],
            } if sample_metrics is not None else {}),
            "simple_fact_sanity": simple_fact_sanity,
            "text_feature_summary": {
                "claim_count": text_features["claim_count"],
                "word_count": text_features["word_count"],
                "detail_count": text_features["detail_count"],
                "new_entity_count": text_features["new_entity_count"],
                "certainty_count": text_features["certainty_count"],
                "attribution_count": text_features["attribution_count"],
                "hedge_count": text_features["hedge_count"],
                "question_is_simple_factoid": text_features["question_is_simple_factoid"],
                "simple_fact_reassurance": round(text_features["simple_fact_reassurance"], 6),
            },
        }
    metadata.update(
        alternative_count=metadata["sample_count"] - 1,
        model_alternative_count=0,
        sample_agreement_available=sample_metrics is not None,
        model_role="deterministic_fallback",
        incomplete_fact_coverage=incomplete_fact,
    )
    if incomplete_fact:
        explanation = (
            "Text fallback is active. The local fact bank could not check this entire answer. "
            "Additional or ambiguous claims require evidence."
        )
        summary = f"{method_name} used text fallback with incomplete fact coverage. Risk score {final_score:.2f}."
    if mode == "sep_lite" and sample_metrics is None:
        explanation += " No sampled alternatives were supplied. Agreement was not measured."
    claim_findings = _text_claims(
        question=question,
        claims=extract_claims(answer),
        mode=mode,
        answer=answer,
        answer_score=final_score,
    )
    latency_ms = (time.perf_counter() - start_time) * 1000.0
    return make_result(
        method_name=method_name,
        family=family,
        score=final_score,
        confidence=confidence,
        summary=summary,
        explanation=explanation,
        evidence_used="Text-only answer features and optional sampled-answer consistency; no external evidence retrieval.",
        evidence=[],
        citations=[],
        intermediate_steps=intermediate_steps,
        claim_findings=claim_findings,
        limitations=limitations,
        impl_status="approximate",
        latency_ms=latency_ms,
        metadata=metadata,
        mode_used=mode,
        sub_signals=sub_signals,
        sampled_answers=sampled_answers,
    )

def _sample_fallback(
    *,
    question: str,
    answer: str,
    sampled_answers_text: str,
    method_name: str,
    mode: str,
    family: str,
    config: SignalConfig,
    backend_error: Exception,
    start_time: float,
    token_logprobs: list[list[float]] | None = None,
) -> dict[str, Any] | None:
    if not safe_text(answer):
        return None
    return _text_fallback(
        question=question,
        answer=answer,
        sampled_answers_text=sampled_answers_text,
        method_name=method_name,
        mode=mode,
        family=family,
        config=config,
        backend_error=backend_error,
        start_time=start_time,
        token_logprobs=token_logprobs,
    )
