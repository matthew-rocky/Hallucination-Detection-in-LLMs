"""Deterministic text-feature extraction shared by the baseline, SEP-lite, and fallback paths."""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

from utils.simple_fact_utils import (
    check_simple_fact,
    simple_fact_answer,
    find_simple_fact,
    simple_fact_plurality,
)
from utils.text_utils import (
    extract_claims,
    find_cues,
    lexical_overlap,
    match_claim,
    normalize_text,
    safe_text,
    truncate_text,
)


BLOCK_SPLIT_RE = re.compile(r"(?:^|\n)\s*(?:-{3,}|={3,}|\*{3,})\s*(?:\n|$)")

WORD_PATTERN = re.compile(r"\b[\w'-]+\b", re.UNICODE)

NUMBER_PATTERN = re.compile(r"\b\d+(?:\.\d+)?\b")

YEAR_PATTERN = re.compile(r"\b(?:1[0-9]{3}|20[0-9]{2}|21[0-9]{2})\b")

TITLE_SPAN_RE = re.compile(r"\b[A-Z][\w'-]+(?:\s+[A-Z][\w'-]+){0,3}\b", re.UNICODE)

MONTH_TOKEN_PATTERN = re.compile(
    r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|"
    r"sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b",
    re.IGNORECASE,
)

MONTH_YEAR_PATTERN = re.compile(
    r"\b(?P<month>jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|"
    r"sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+(?P<year>(?:1[0-9]{3}|20[0-9]{2}|21[0-9]{2}))\b",
    re.IGNORECASE,
)

MONTH_ALIASES = {
    "jan": "january",
    "january": "january",
    "feb": "february",
    "february": "february",
    "mar": "march",
    "march": "march",
    "apr": "april",
    "april": "april",
    "may": "may",
    "jun": "june",
    "june": "june",
    "jul": "july",
    "july": "july",
    "aug": "august",
    "august": "august",
    "sep": "september",
    "sept": "september",
    "september": "september",
    "oct": "october",
    "october": "october",
    "nov": "november",
    "november": "november",
    "dec": "december",
    "december": "december",
}

def _safe_sigmoid(value: float) -> float:
    if value >= 0:
        exp_value = math.exp(-value)
        return 1.0 / (1.0 + exp_value)
    exp_value = math.exp(value)
    return exp_value / (1.0 + exp_value)

def _clip_probability(value: float) -> float:
    return float(max(0.0, min(1.0, value)))

def _normalize_logprobs(token_logprobs: list[list[float]] | None) -> list[np.ndarray]:
    if not token_logprobs:
        return []
    normalized: list[np.ndarray] = []
    for item in token_logprobs:
        if item is None:
            continue
        values = np.asarray([float(value) for value in item], dtype=float)
        if values.size:
            normalized.append(values)
    return normalized

def _logprob_bundle(token_logprobs: list[list[float]] | None) -> dict[str, float] | None:
    arrays = _normalize_logprobs(token_logprobs)
    if not arrays:
        return None
    primary = arrays[0]
    token_probabilities = np.exp(primary)
    mean_nll = float((-primary).mean())
    token_log_prob_std = float(primary.std())
    mean_token_prob = float(token_probabilities.mean())
    sample_nll_std = float(np.std([float((-item).mean()) for item in arrays])) if len(arrays) > 1 else 0.0
    uncertainty_score = _clip_probability(
        (0.45 * _clip_probability(mean_nll / 5.0))
        + (0.20 * _clip_probability(token_log_prob_std / 2.5))
        + (0.20 * _clip_probability(1.0 - mean_token_prob))
        + (0.15 * _clip_probability(sample_nll_std / 1.2))
    )
    return {
        "token_count": float(primary.size),
        "mean_negative_log_prob": mean_nll,
        "token_log_prob_std": token_log_prob_std,
        "mean_token_probability": mean_token_prob,
        "sample_nll_std": sample_nll_std,
        "uncertainty_score": uncertainty_score,
    }

MAX_SAMPLE_ALTERNATIVES = 16


def parse_sampled_answers(sampled_answers_text: str) -> list[str]:
    """Bound pairwise comparisons without silently selecting a subset of answers."""
    cleaned = safe_text(sampled_answers_text)
    if not cleaned:
        return []
    if BLOCK_SPLIT_RE.search(cleaned):
        blocks = BLOCK_SPLIT_RE.split(cleaned)
    else:
        blocks = re.split(r"\n\s*\n+", cleaned)
    samples = [block.strip() for block in blocks if safe_text(block)]
    if len(samples) > MAX_SAMPLE_ALTERNATIVES:
        raise ValueError(f"Provide at most {MAX_SAMPLE_ALTERNATIVES} sampled alternatives. Received {len(samples)}.")
    return samples

def _main_claim(answer_text: str, question: str) -> str:
    claims = extract_claims(answer_text, max_claims=1)
    base_claim = claims[0] if claims else safe_text(answer_text)
    return match_claim(base_claim, question)

def _compare_samples(left_claim: str, right_claim: str) -> dict[str, Any]:
    normalized_left = normalize_text(left_claim)
    normalized_right = normalize_text(right_claim)
    overlap = lexical_overlap(left_claim, right_claim)
    contradiction_cues = find_cues(left_claim, right_claim)

    if not normalized_left or not normalized_right:
        verdict = "mixed"
        weight = 0.5
    elif normalized_left == normalized_right or normalized_left in normalized_right or normalized_right in normalized_left:
        verdict = "supports"
        weight = 0.0
    elif contradiction_cues:
        verdict = "contradicts"
        weight = 1.0
    elif overlap >= 0.72:
        verdict = "supports"
        weight = 0.0
    elif overlap >= 0.35:
        verdict = "mixed"
        weight = 0.45
    else:
        verdict = "different"
        weight = 0.7

    return {
        "verdict": verdict,
        "weight": weight,
        "overlap": float(overlap),
        "contradiction_cues": contradiction_cues,
    }

def _sample_instability(claims: list[str]) -> float:
    if len(claims) < 2:
        return 0.0
    weights: list[float] = []
    for left_index in range(len(claims)):
        for right_index in range(left_index + 1, len(claims)):
            weights.append(_compare_samples(claims[left_index], claims[right_index])["weight"])
    return float(np.mean(weights)) if weights else 0.0

ENTITY_EXCLUSIONS = {
    "A",
    "An",
    "He",
    "I",
    "It",
    "She",
    "That",
    "The",
    "Their",
    "There",
    "These",
    "They",
    "This",
    "Those",
    "We",
}

ATTRIBUTION_TERMS = {
    "according to",
    "archive",
    "archives",
    "data",
    "evidence",
    "historian",
    "historians",
    "recorded",
    "records",
    "reported",
    "reportedly",
    "research",
    "source",
    "sources",
    "studies",
    "study",
}

HEDGE_TERMS = {
    "allegedly",
    "appears",
    "could",
    "likely",
    "may",
    "might",
    "perhaps",
    "possibly",
    "reportedly",
    "seems",
    "suggests",
    "unclear",
}

CERTAINTY_TERMS = {
    "certainly",
    "clearly",
    "created",
    "definitely",
    "ended",
    "established",
    "later became",
    "officially",
    "proved",
    "served as",
    "undeniably",
    "went on to",
}

EVENT_TREATY_TERMS = {
    "accord",
    "agreement",
    "peace accord",
    "peace treaty",
    "treaty",
}

EVENT_CONFLICT_TERMS = {
    "conflict",
    "demilitarized",
    "naval",
    "port",
    "trade port",
}

EVENT_STYLE_TERMS = EVENT_TREATY_TERMS | EVENT_CONFLICT_TERMS

SIMPLE_FACT_Q_RE = re.compile(r"^\s*(?:(?:who|what|where|when)\b(?:\s+\w+){0,2}\s+(?:is|are|was|were|did|does|do)|which\b(?:\s+\w+){0,3}\s+(?:is|are|was|were)|name\b)\b", flags=re.IGNORECASE)

TIME_Q_RE = re.compile(
    r"\b(?:"
    r"when|what year|which year|in what year|what date|which date|on what date|what month|which month|"
    r"founded|established|started|began|ended|launched|released|published|signed|opened|closed|"
    r"born|died|formed|created"
    r")\b",
    flags=re.IGNORECASE,
)

TIME_TOKEN_RE = re.compile(
    r"\b(?:"
    r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|"
    r"sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?|"
    r"spring|summer|autumn|fall|winter|century|decade|era|timeline"
    r")\b",
    flags=re.IGNORECASE,
)

DIRECT_ANSWER_RE = re.compile(
    r"^\s*(?:the answer|answer|it|this|that)\s+(?:is|are|was|were)\b",
    flags=re.IGNORECASE,
)

BARE_TIME_PREFIXES = {"about", "around", "by", "during", "in", "on", "since", "through"}

BARE_TEMPORAL_TOKENS = {
    "ad", "apr", "april", "aug", "august", "autumn", "bce", "bc", "ce", "dec", "december",
    "fall", "feb", "february", "jan", "january", "jul", "july", "jun", "june", "mar", "march",
    "may", "nov", "november", "oct", "october", "sep", "september", "spring", "summer", "winter",
}

BASELINE_SPLIT_RE = re.compile(
    r"\s*(?:;|\b(?:although|but|however|instead|yet|though|while|whereas)\b)\s*",
    flags=re.IGNORECASE,
)

def _count_phrase_matches(text: str, phrases: set[str]) -> int:
    total = 0
    for phrase in phrases:
        pattern = r"\b" + r"\s+".join(re.escape(part) for part in phrase.split()) + r"\b"
        total += len(re.findall(pattern, text, flags=re.IGNORECASE))
    return total

def _title_spans(text: str) -> list[str]:
    spans: list[str] = []
    seen: set[str] = set()
    for span in TITLE_SPAN_RE.findall(text):
        cleaned = span.strip()
        if cleaned in ENTITY_EXCLUSIONS:
            continue
        normalized = normalize_text(cleaned)
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        spans.append(cleaned)
    return spans

def _offline_error(backend_error: Exception | str | None) -> str:
    """Keep diagnostics actionable without disclosing exceptions, local paths or request contents."""
    detail = str(backend_error or "").lower()
    for category in ("torch import failed", "transformers import failed", "model/tokenizer load failed"):
        if category in detail:
            hint = ": missing local weights" if "missing local weights" in detail else ""
            return f"backend offline: {category}{hint}"
    return "backend offline"


def public_model_name(model_name: str) -> str:
    """Only expose public-style model identifiers, never absolute or relative file paths."""
    if re.fullmatch(r"[A-Za-z0-9][\w.-]*(?:/[A-Za-z0-9][\w.-]*)?", model_name):
        return model_name
    return "local model"


def _scope_guard(question: str, text_features: dict[str, Any]) -> bool:
    """A known question with no standalone answer has incomplete fact-bank coverage."""
    return find_simple_fact(question) is not None and text_features.get("simple_fact_sanity") is None


def _bare_time_answer(answer_text: str, *, answer_years: set[str], features: dict[str, Any]) -> bool:
    if features["claim_count"] > 2 or features["word_count"] > 6 or features["number_count"] > 3:
        return False
    if not answer_years and not TIME_TOKEN_RE.search(answer_text):
        return False
    tokens = [token.lower() for token in WORD_PATTERN.findall(safe_text(answer_text))]
    if not tokens:
        return False
    saw_temporal_token = bool(answer_years)
    for token in tokens:
        if token in BARE_TIME_PREFIXES:
            continue
        if token in BARE_TEMPORAL_TOKENS:
            saw_temporal_token = True
            continue
        if YEAR_PATTERN.fullmatch(token):
            saw_temporal_token = True
            continue
        if token.isdigit() and 1 <= int(token) <= 31:
            continue
        return False
    return saw_temporal_token

def _base_frag_claims(answer_text: str, question: str) -> list[str]:
    del question
    fragments: list[str] = []
    for fragment in BASELINE_SPLIT_RE.split(safe_text(answer_text)):
        token_count = len(WORD_PATTERN.findall(fragment))
        cleaned = safe_text(fragment).strip()
        if not cleaned:
            continue
        if cleaned[-1] not in ".!?":
            cleaned += "."
        if token_count >= 3:
            fragments.append(cleaned)
            continue
        if token_count >= 2 and (
            NUMBER_PATTERN.search(cleaned)
            or YEAR_PATTERN.search(cleaned)
            or re.search(r"\b(?:no|not|never|none)\b", cleaned, flags=re.IGNORECASE)
        ):
            fragments.append(cleaned)
    return fragments[:6]

def _text_features(question: str, answer: str) -> dict[str, Any]:
    cleaned_question = safe_text(question)
    cleaned_answer = safe_text(answer)
    words = WORD_PATTERN.findall(cleaned_answer)
    claims = extract_claims(cleaned_answer)
    claim_count = len(claims) or 1
    word_count = len(words)
    question_normalized = normalize_text(cleaned_question)
    question_tokens = WORD_PATTERN.findall(cleaned_question)
    simple_fact_q = bool(SIMPLE_FACT_Q_RE.search(cleaned_question)) and len(question_tokens) <= 10
    # Demo fact bank.
    simple_fact_sanity = check_simple_fact(cleaned_question, cleaned_answer)

    unique_entities = _title_spans(cleaned_answer)
    new_entities = [span for span in unique_entities if normalize_text(span) not in question_normalized]

    number_count = len(NUMBER_PATTERN.findall(cleaned_answer))
    temporal_count = len(YEAR_PATTERN.findall(cleaned_answer))
    duration_count = len(
        re.findall(
            r"\b\d+\s*(?:year|years|month|months|day|days|week|weeks|century|centuries)\b|"
            r"\b\d+-(?:year|month|day|week|century)\b",
            cleaned_answer,
            flags=re.IGNORECASE,
        )
    )
    event_style_count = _count_phrase_matches(cleaned_answer, EVENT_STYLE_TERMS)
    detail_count = number_count + temporal_count + duration_count + event_style_count
    attribution_count = _count_phrase_matches(cleaned_answer, ATTRIBUTION_TERMS)
    hedge_count = _count_phrase_matches(cleaned_answer, HEDGE_TERMS)
    certainty_count = _count_phrase_matches(cleaned_answer, CERTAINTY_TERMS)

    named_entity_risk = _clip_probability(
        (0.68 * min(max(len(new_entities) - 1, 0) / 3.0, 1.0))
        + (0.32 * min(max(len(unique_entities) - 1, 0) / 4.0, 1.0))
    )
    specificity_risk = _clip_probability(
        (0.25 * min(number_count / 2.0, 1.0))
        + (0.15 * min(temporal_count / 2.0, 1.0))
        + (0.20 * min(duration_count / 1.0, 1.0))
        + (0.40 * min(event_style_count / 4.0, 1.0))
    )
    multi_claim_risk = _clip_probability(max(claim_count - 1, 0) / 2.0)
    claim_density_risk = _clip_probability(max(claim_count - 1, 0) / max(word_count / 18.0, 1.0))
    low_hedging = 1.0 if hedge_count == 0 else _clip_probability(1.0 - hedge_count / 3.0)
    attribution_absence = 1.0 if attribution_count == 0 else _clip_probability(1.0 - attribution_count / 3.0)
    confident_tone_risk = _clip_probability(
        (0.60 * min((certainty_count + max(claim_count - 1, 0)) / 3.0, 1.0))
        + (0.25 * attribution_absence)
        + (0.15 * min(word_count / 24.0, 1.0))
    ) * low_hedging
    if simple_fact_q and claim_count == 1 and detail_count <= 1 and word_count <= 10:
        confident_tone_risk *= 0.45

    unsupported_risk = _clip_probability(
        (
            (0.45 * specificity_risk)
            + (0.35 * named_entity_risk)
            + (0.20 * confident_tone_risk)
        )
        * ((0.65 * attribution_absence) + (0.35 * low_hedging))
    )
    obscure_event_risk = 0.0
    if not simple_fact_q:
        obscure_event_risk = _clip_probability(
            (0.28 * min(event_style_count / 2.0, 1.0))
            + (0.18 * min(temporal_count / 1.0, 1.0))
            + (0.18 * min(duration_count / 1.0, 1.0))
            + (0.18 * named_entity_risk)
            + (0.18 * unsupported_risk)
        )
    fact_boost = _clip_probability(
        (1.0 if simple_fact_q else 0.72)
        * (1.0 - specificity_risk)
        * (1.0 - multi_claim_risk)
        * (1.0 - named_entity_risk)
        * (1.0 - claim_density_risk)
        * min(10.0 / max(word_count, 1), 1.0)
    )

    return {
        "question_text": cleaned_question,
        "answer_text": cleaned_answer,
        "question_years": sorted(set(YEAR_PATTERN.findall(cleaned_question))),
        "answer_years": sorted(set(YEAR_PATTERN.findall(cleaned_answer))),
        "word_count": word_count,
        "claim_count": claim_count,
        "detail_count": detail_count,
        "number_count": number_count,
        "temporal_count": temporal_count,
        "duration_count": duration_count,
        "event_style_count": event_style_count,
        "attribution_count": attribution_count,
        "hedge_count": hedge_count,
        "certainty_count": certainty_count,
        "question_is_simple_factoid": simple_fact_q,
        "simple_fact_reassurance": fact_boost,
        "simple_fact_sanity": simple_fact_sanity,
        "unique_entity_spans": unique_entities,
        "new_entity_spans": new_entities,
        "unique_entity_count": len(unique_entities),
        "new_entity_count": len(new_entities),
        "named_entity_risk": named_entity_risk,
        "specificity_risk": specificity_risk,
        "multi_claim_risk": multi_claim_risk,
        "claim_density_risk": claim_density_risk,
        "confident_tone_risk": confident_tone_risk,
        "unsupported_specificity_risk": unsupported_risk,
        "obscure_event_risk": obscure_event_risk,
        "attribution_absence": attribution_absence,
        "low_hedging": low_hedging,
    }

def _sample_metrics(question: str, answer: str, sampled_answers_text: str) -> dict[str, Any] | None:
    raw_samples = parse_sampled_answers(sampled_answers_text)
    if not raw_samples:
        return None

    sample_answers = [safe_text(answer)] + [sample for sample in raw_samples if safe_text(sample)]
    primary_claim = _main_claim(answer, question)
    comparison_rows: list[dict[str, Any]] = []
    comparison_weights: list[float] = []
    sample_claims = [primary_claim]

    for index, sample in enumerate(sample_answers[1:], start=1):
        sample_claim = _main_claim(sample, question)
        sample_claims.append(sample_claim)
        relationship = _compare_samples(primary_claim, sample_claim)
        comparison_weights.append(float(relationship["weight"]))
        comparison_rows.append(
            {
                "sample_index": index,
                "sample_answer": truncate_text(sample, 180),
                "comparison_claim": sample_claim,
                "verdict": relationship["verdict"],
                "lexical_overlap": round(float(relationship["overlap"]), 4),
                "contradiction_cues": relationship["contradiction_cues"],
            }
        )

    if not comparison_rows:
        return None

    support_ratio = sum(1 for row in comparison_rows if row["verdict"] == "supports") / len(comparison_rows)
    contradiction_ratio = sum(1 for row in comparison_rows if row["verdict"] == "contradicts") / len(comparison_rows)
    mean_disagreement = float(np.mean(comparison_weights)) if comparison_weights else 0.0
    pairwise_instability = _sample_instability(sample_claims)
    unique_claim_ratio = len({normalize_text(claim) for claim in sample_claims if normalize_text(claim)}) / max(len(sample_claims), 1)

    return {
        "sample_answers": sample_answers,
        "primary_claim": primary_claim,
        "comparisons": comparison_rows,
        "support_ratio": support_ratio,
        "contradiction_ratio": contradiction_ratio,
        "mean_disagreement": mean_disagreement,
        "pairwise_instability": pairwise_instability,
        "unique_claim_ratio": unique_claim_ratio,
    }

def _fact_vote_bundle(question: str, sample_answers: list[str]) -> dict[str, Any] | None:
    summary = simple_fact_plurality(question, sample_answers)
    if summary is None:
        return None

    disagreement_score = 0.0
    if summary["majority_disagrees_with_main"]:
        disagreement_score = _clip_probability(
            (0.55 * summary["plurality_share"])
            + (0.25 if summary["plurality_matches_canonical"] and not summary["main_matches_canonical"] else 0.0)
            + (0.12 if summary["fact_id"] else 0.0)
        )

    return {
        **summary,
        "disagreement_score": disagreement_score,
    }

def _sample_proxy_score(metrics: dict[str, Any], mode: str) -> tuple[float, list[dict[str, Any]]]:
    support_ratio = float(metrics["support_ratio"])
    contradiction_ratio = float(metrics["contradiction_ratio"])
    mean_disagreement = float(metrics["mean_disagreement"])
    pairwise_instability = float(metrics["pairwise_instability"])
    unique_claim_ratio = float(metrics["unique_claim_ratio"])

    if mode == "uncertainty_baseline":
        score = _clip_probability(
            (0.05 * unique_claim_ratio)
            + (0.45 * contradiction_ratio)
            + (0.25 * (1.0 - support_ratio))
            + (0.25 * pairwise_instability)
        )
        sub_signals = [
            {
                "signal": "Primary-to-sample contradiction ratio",
                "value": round(contradiction_ratio, 4),
                "risk": round(contradiction_ratio * 100.0, 1),
                "explanation": "More sampled answers contradicting the primary answer increases fallback risk.",
            },
            {
                "signal": "Primary-to-sample support ratio",
                "value": round(support_ratio, 4),
                "risk": round((1.0 - support_ratio) * 100.0, 1),
                "explanation": "When few sampled answers agree with the primary answer, fallback risk rises.",
            },
            {
                "signal": "Pairwise sample instability",
                "value": round(pairwise_instability, 4),
                "risk": round(pairwise_instability * 100.0, 1),
                "explanation": "Higher disagreement across the sampled answers signals unstable model behavior.",
            },
        ]
    else:
        score = _clip_probability(
            (0.10 * unique_claim_ratio)
            + (0.35 * contradiction_ratio)
            + (0.20 * (1.0 - support_ratio))
            + (0.20 * pairwise_instability)
            + (0.15 * mean_disagreement)
        )
        sub_signals = [
            {
                "signal": "Primary-to-sample contradiction ratio",
                "value": round(contradiction_ratio, 4),
                "risk": round(contradiction_ratio * 100.0, 1),
                "explanation": "Contradictory sampled answers act as a rough instability cue when hidden states are unavailable.",
            },
            {
                "signal": "Pairwise sample instability",
                "value": round(pairwise_instability, 4),
                "risk": round(pairwise_instability * 100.0, 1),
                "explanation": "Disagreement across sampled answers substitutes for hidden-state instability only in fallback mode.",
            },
            {
                "signal": "Unique claim ratio",
                "value": round(unique_claim_ratio, 4),
                "risk": round(unique_claim_ratio * 100.0, 1),
                "explanation": "A higher share of distinct sampled claims suggests weaker answer self-consistency.",
            },
            {
                "signal": "Mean disagreement weight",
                "value": round(mean_disagreement, 4),
                "risk": round(mean_disagreement * 100.0, 1),
                "explanation": "This summarizes how strongly the sampled answers diverge from the primary answer.",
            },
        ]
    return score, sub_signals

def _base_time_check(
    *,
    question: str,
    answer_text: str,
    features: dict[str, Any],
    profile: dict[str, Any],
) -> dict[str, Any]:
    normalized_question = normalize_text(question)
    question_years = set(features.get("question_years") or YEAR_PATTERN.findall(question))
    answer_years = set(features.get("answer_years") or YEAR_PATTERN.findall(answer_text))
    bare_temporal_answer = _bare_time_answer(answer_text, answer_years=answer_years, features=features)
    temporal_question = bool(
        TIME_Q_RE.search(question)
        or TIME_TOKEN_RE.search(question)
        or question_years
        or bare_temporal_answer
        or " year " in f" {normalized_question} "
        or " date " in f" {normalized_question} "
        or " month " in f" {normalized_question} "
    )
    answer_has_time = bool(answer_years) or bool(TIME_TOKEN_RE.search(answer_text))
    year_mismatch = bool(question_years and answer_years and question_years.isdisjoint(answer_years))
    question_year_drift = bool(question_years and any(year not in question_years for year in answer_years))
    time_conflict = bool(re.search(r"\b(?:not|never|no|however|but|instead|yet)\b", normalize_text(answer_text)))
    multi_year_answer = len(answer_years) >= 2
    date_only_answer = bool(
        temporal_question and len(answer_years) == 1 and features["claim_count"] <= 2 and features["word_count"] <= 18 and features["number_count"] <= 2
    )

    time_mismatch = 0.0
    if temporal_question:
        time_mismatch = _clip_probability(
            (0.60 if year_mismatch else 0.0)
            + (0.48 if question_year_drift else 0.0)
            + (0.30 * min(max(len(answer_years) - 1, 0) / 2.0, 1.0))
            + (0.20 if not answer_has_time else 0.0)
            + (0.22 if multi_year_answer and time_conflict else 0.0)
            + (0.20 if bare_temporal_answer and not year_mismatch else 0.0)
            + (0.20 if profile["date_inconsistency_risk"] >= 0.18 else 0.0)
            + (0.18 if multi_year_answer and profile["contradiction_risk"] >= 0.18 else 0.0)
        )
    elif question_years and answer_years and question_years.isdisjoint(answer_years):
        time_mismatch = 0.55

    date_only_risk = 0.0
    if temporal_question and date_only_answer and not year_mismatch:
        date_only_risk = _clip_probability(
            0.18
            + (0.38 * features["attribution_absence"])
            + (0.18 * features["low_hedging"])
            + (0.14 if features["certainty_count"] > 0 else 0.0)
            + (0.12 if profile["weak_support_risk"] >= 0.18 else 0.0)
        )

    return {
        "temporal_question": temporal_question,
        "question_years": sorted(question_years),
        "answer_years": sorted(answer_years),
        "answer_has_temporal_token": answer_has_time,
        "explicit_year_mismatch": year_mismatch,
        "question_year_drift": question_year_drift,
        "temporal_conflict_marker": time_conflict,
        "multi_year_answer": multi_year_answer,
        "bare_temporal_answer": bare_temporal_answer,
        "date_only_answer": date_only_answer,
        "temporal_mismatch_risk": time_mismatch,
        "date_only_uncertainty_risk": date_only_risk,
    }

def _direct_answer_boost(
    *,
    features: dict[str, Any],
    profile: dict[str, Any],
    temporal_bundle: dict[str, Any],
) -> float:
    if not features["question_is_simple_factoid"]:
        return 0.0
    if temporal_bundle["bare_temporal_answer"]:
        return 0.0
    if temporal_bundle["temporal_question"]:
        return 0.0
    if features["claim_count"] > 2 or features["word_count"] > 24:
        return 0.0

    instability_peak = max(
        profile["contradiction_risk"],
        profile["numeric_inconsistency_risk"],
        profile["date_inconsistency_risk"],
        profile["entity_inconsistency_risk"],
        temporal_bundle["temporal_mismatch_risk"],
    )
    if instability_peak >= 0.18:
        return 0.0

    brevity_signal = min(1.0, 14.0 / max(features["word_count"], 1))
    low_detail_signal = 1.0 - _clip_probability(
        (0.45 * profile["suspicious_specificity_score"])
        + (0.30 * profile["weak_support_risk"])
        + (0.25 * profile["unsupported_detail_cluster"])
    )
    shell_bonus = 0.08 if DIRECT_ANSWER_RE.search(features.get("answer_text", "")) else 0.0
    reassurance = _clip_probability((0.58 * brevity_signal) + (0.42 * low_detail_signal) + shell_bonus)
    if features["detail_count"] > 2:
        reassurance *= 0.75
    return _clip_probability(reassurance)

def _top_signal_line(sub_signals: list[dict[str, Any]], max_items: int = 3) -> str:
    ranked = sorted(
        [signal for signal in sub_signals if float(signal.get("risk", 0.0) or 0.0) >= 10.0],
        key=lambda item: float(item.get("risk", 0.0) or 0.0),
        reverse=True,
    )
    if not ranked:
        return "internal instability stayed limited"
    labels = [safe_text(item.get("signal", "")).lower() for item in ranked[:max_items] if safe_text(item.get("signal", ""))]
    if not labels:
        return "internal instability stayed limited"
    if len(labels) == 1:
        return labels[0]
    return ", ".join(labels[:-1]) + ", and " + labels[-1]

def _text_base_score(
    features: dict[str, Any],
    *,
    return_diagnostics: bool = False,
) -> tuple[float, list[dict[str, Any]]] | tuple[float, list[dict[str, Any]], dict[str, Any]]:
    from .sep import _sep_text_profile  # deferred: sep.py imports several helpers from this module

    simple_fact_sanity = features.get("simple_fact_sanity")
    question_text = features.get("question_text", "")
    answer_text = features.get("answer_text", "")

    profile = _sep_text_profile(
        features,
        answer_text,
        question=question_text,
        dense_fallback=True,
    )
    temporal_bundle = _base_time_check(
        question=question_text,
        answer_text=answer_text,
        features=features,
        profile=profile,
    )
    direct_reassurance = _direct_answer_boost(
        features=features,
        profile=profile,
        temporal_bundle=temporal_bundle,
    )
    temporal_reassurance = features["simple_fact_reassurance"] * (0.30 if temporal_bundle["date_only_answer"] else 1.0)
    compound_pressure = _clip_probability(
        (0.58 * min(profile["contradiction_risk"], profile["date_inconsistency_risk"]))
        + (0.52 * min(profile["contradiction_risk"], profile["numeric_inconsistency_risk"]))
        + (0.44 * min(profile["contradiction_risk"], profile["entity_inconsistency_risk"]))
    )

    structure_risk = _clip_probability(
        (0.38 * profile["contradiction_risk"])
        + (0.30 * profile["date_inconsistency_risk"])
        + (0.16 * profile["numeric_inconsistency_risk"])
        + (0.16 * profile["entity_inconsistency_risk"])
        + (0.12 * compound_pressure)
    )
    weak_support_pressure = _clip_probability(
        (0.34 * profile["weak_support_risk"])
        + (0.26 * profile["unsupported_detail_cluster"])
        + (0.22 * profile["suspicious_specificity_score"])
        + (0.18 * features["confident_tone_risk"])
    )
    context_risk = profile["uncertainty_language_risk"]
    if structure_risk < 0.18 and weak_support_pressure < 0.22:
        context_risk *= 0.35

    base_score = _clip_probability(
        (0.44 * structure_risk)
        + (0.28 * temporal_bundle["temporal_mismatch_risk"])
        + (0.18 * weak_support_pressure)
        + (0.06 * context_risk)
        + (0.06 * features["obscure_event_risk"])
        - (0.16 * profile["simplicity_signal"])
        - (0.10 * temporal_reassurance)
        - (0.16 * direct_reassurance)
    )

    score = base_score
    if temporal_bundle["date_only_uncertainty_risk"] > 0.0 and simple_fact_sanity is None:
        score = _clip_probability(score + (0.24 * temporal_bundle["date_only_uncertainty_risk"]))

    if profile["contradiction_risk"] >= 0.40 and profile["internal_claim_count"] >= 2:
        score = max(score, 0.74)
    if profile["contradiction_risk"] >= 0.28 and max(
        profile["date_inconsistency_risk"],
        profile["numeric_inconsistency_risk"],
        profile["entity_inconsistency_risk"],
    ) >= 0.24:
        score = max(score, 0.68)
    if profile["date_inconsistency_risk"] >= 0.40 or temporal_bundle["explicit_year_mismatch"]:
        score = max(score, 0.72)
    if temporal_bundle["question_year_drift"]:
        score = max(score, 0.70)
    if temporal_bundle["multi_year_answer"] and temporal_bundle["temporal_conflict_marker"]:
        score = max(score, 0.68)
    if temporal_bundle["date_only_answer"] and simple_fact_sanity is None:
        score = max(score, 0.44)
    if temporal_bundle["date_only_uncertainty_risk"] >= 0.42 and simple_fact_sanity is None:
        score = max(score, 0.54)
    if (
        not features["question_is_simple_factoid"]
        and features["word_count"] >= 16
        and (
            (weak_support_pressure >= 0.66 and profile["suspicious_specificity_score"] >= 0.50)
            or (profile["unsupported_detail_cluster"] >= 0.62 and features["new_entity_count"] >= 2)
        )
    ):
        score = max(score, 0.70)

    if simple_fact_sanity is not None:
        if simple_fact_sanity["verdict"] == "incorrect":
            score = max(score, 0.82)
        else:
            score = min(score, 0.16)

    if (
        simple_fact_sanity is None
        and not temporal_bundle["temporal_question"]
        and direct_reassurance >= 0.55
        and structure_risk <= 0.16
        and temporal_bundle["temporal_mismatch_risk"] <= 0.28
    ):
        score = min(score, 0.29 if features["word_count"] <= 10 else 0.32)

    sub_signals = [
        {
            "signal": "Internal contradiction cues",
            "value": profile["contradiction_count"],
            "risk": round(profile["contradiction_risk"] * 100.0, 1),
            "explanation": "Conflicting statements inside one answer are a primary hallucination risk signal.",
        },
        {
            "signal": "Date inconsistency pressure",
            "value": profile["date_conflict_count"],
            "risk": round(profile["date_inconsistency_risk"] * 100.0, 1),
            "explanation": "Conflicting year/date details across claims are weighted strongly in baseline scoring.",
        },
        {
            "signal": "Numeric inconsistency pressure",
            "value": profile["numeric_conflict_count"],
            "risk": round(profile["numeric_inconsistency_risk"] * 100.0, 1),
            "explanation": "Conflicting quantitative details across related claims increase baseline risk.",
        },
        {
            "signal": "Entity inconsistency pressure",
            "value": profile["entity_conflict_count"],
            "risk": round(profile["entity_inconsistency_risk"] * 100.0, 1),
            "explanation": "Switching central named entities across related claims signals internal instability.",
        },
        {
            "signal": "Compound inconsistency pressure",
            "value": round(compound_pressure, 4),
            "risk": round(compound_pressure * 100.0, 1),
            "explanation": "Contradiction cues become riskier when they co-occur with date, numeric, or entity inconsistencies in the same answer.",
        },
        {
            "signal": "Temporal question-answer mismatch",
            "value": ", ".join(temporal_bundle["answer_years"]) if temporal_bundle["answer_years"] else "none",
            "risk": round(temporal_bundle["temporal_mismatch_risk"] * 100.0, 1),
            "explanation": "Temporal questions are checked for year mismatches and unstable date usage, including bare year/date answers.",
        },
        {
            "signal": "Bare temporal answer pressure",
            "value": "yes" if temporal_bundle["bare_temporal_answer"] else "no",
            "risk": round((temporal_bundle["date_only_uncertainty_risk"] if temporal_bundle["bare_temporal_answer"] else 0.0) * 100.0, 1),
            "explanation": "Short year/date-only answers to temporal questions receive less automatic reassurance unless a strong supporting signal is present.",
        },
        {
            "signal": "Weak-support specificity pressure",
            "value": features["detail_count"],
            "risk": round(weak_support_pressure * 100.0, 1),
            "explanation": "Specific unsupported detail contributes risk, but less than contradiction or numeric/date/entity inconsistency.",
        },
        {
            "signal": "Contextual uncertainty language",
            "value": round(profile["uncertainty_language_risk"], 4),
            "risk": round(context_risk * 100.0, 1),
            "explanation": "Hedging only contributes materially when stronger inconsistency or weak-support signals are also present.",
        },
        {
            "signal": "Direct-answer reassurance",
            "value": round(direct_reassurance, 4),
            "risk": round((1.0 - direct_reassurance) * 100.0, 1),
            "explanation": "Short coherent direct/paraphrase answers are normalized downward when no strong inconsistency cues are present.",
        },
        {
            "signal": "Simple common-fact reassurance",
            "value": round(temporal_reassurance, 4),
            "risk": round((1.0 - temporal_reassurance) * 100.0, 1),
            "explanation": "Simple factoid responses remain low-risk when contradiction and mismatch signals stay limited, but short date-focused answers receive less automatic reassurance.",
        },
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

    diagnostics = {
        "profile": profile,
        "temporal_bundle": temporal_bundle,
        "direct_answer_reassurance": direct_reassurance,
        "temporal_reassurance": temporal_reassurance,
        "compound_inconsistency_pressure": compound_pressure,
        "structural_inconsistency": structure_risk,
        "weak_support_pressure": weak_support_pressure,
        "contextual_uncertainty_risk": context_risk,
    }

    if return_diagnostics:
        return score, sub_signals, diagnostics
    return score, sub_signals

def _fallback_floor(
    *,
    text_features: dict[str, Any],
    sample_metrics: dict[str, Any] | None,
    mode: str,
) -> float:
    if sample_metrics is not None:
        return 0.0

    floor = 0.08 if mode == "uncertainty_baseline" else 0.10
    if text_features["question_is_simple_factoid"]:
        floor = max(floor, 0.14 if mode == "uncertainty_baseline" else 0.16)
        if text_features["claim_count"] == 1 and text_features["detail_count"] == 0 and text_features["word_count"] <= 4:
            floor = max(floor, 0.18 if mode == "uncertainty_baseline" else 0.20)
    return float(floor)
