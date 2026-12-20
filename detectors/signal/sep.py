"""SEP-inspired scoring: text-proxy factual-slot comparison and the real backend scorer."""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from utils.text_utils import (
    contains_negation,
    extract_claims,
    find_cues,
    lexical_overlap,
    match_claim,
    normalize_text,
    safe_text,
)
from utils.simple_fact_utils import find_simple_fact, simple_fact_answer, simple_fact_plurality

from .features import (
    MONTH_ALIASES,
    MONTH_TOKEN_PATTERN,
    MONTH_YEAR_PATTERN,
    NUMBER_PATTERN,
    WORD_PATTERN,
    YEAR_PATTERN,
    _base_frag_claims,
    _clip_probability,
    _count_phrase_matches,
    _fact_vote_bundle,
    _main_claim,
    _text_features,
    _title_spans,
)


SEP_PROXY_STOPWORDS = {
    "a",
    "about",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "during",
    "for",
    "from",
    "had",
    "has",
    "have",
    "happened",
    "how",
    "in",
    "into",
    "is",
    "it",
    "its",
    "me",
    "of",
    "on",
    "or",
    "tell",
    "that",
    "the",
    "their",
    "there",
    "this",
    "to",
    "was",
    "were",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
}

SEP_INST_TERMS = {
    "accord",
    "agreement",
    "authority",
    "countries",
    "global",
    "guidance",
    "international",
    "nations",
    "policy",
    "signed",
    "summit",
    "treaty",
}

SEP_MED_TERMS = {
    "clinical",
    "framework",
    "medical",
    "protocol",
    "regulation",
    "robotic",
    "standards",
    "surgery",
    "surgical",
    "universal",
}

SEP_OBSCURE_TERMS = SEP_INST_TERMS | SEP_MED_TERMS

SEP_CONTRAST_TERMS = {
    "although",
    "but",
    "despite",
    "however",
    "instead",
    "yet",
}

SEP_PLACE_RE = re.compile(
    r"\b(?:in|at|from|to|near|outside|inside|across|through|between)\s+"
    r"([A-Z][\w'-]+(?:\s+[A-Z][\w'-]+){0,2})\b",
    re.UNICODE,
)

def _norm_sep_token(token: str) -> str:
    cleaned = safe_text(token).lower().strip("'\"")
    if cleaned.endswith("ies") and len(cleaned) > 4:
        cleaned = cleaned[:-3] + "y"
    elif cleaned.endswith("s") and len(cleaned) > 4 and not cleaned.endswith("ss"):
        cleaned = cleaned[:-1]
    return cleaned

def _sep_tokens(text: str) -> set[str]:
    return {
        token
        for token in (_norm_sep_token(raw) for raw in WORD_PATTERN.findall(safe_text(text)))
        if len(token) > 2 and token not in SEP_PROXY_STOPWORDS
    }

def _sep_anchor_tokens(question: str) -> set[str]:
    return _sep_tokens(question)

def _sep_entity_set(text: str) -> set[str]:
    return {_norm_sep_token(span) for span in _title_spans(text)}

def _location_spans(text: str) -> list[str]:
    spans: list[str] = []
    seen: set[str] = set()
    for span in SEP_PLACE_RE.findall(safe_text(text)):
        cleaned = span.strip()
        normalized = normalize_text(cleaned)
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        spans.append(cleaned)
    return spans

def _sep_numeric_set(text: str) -> set[str]:
    cleaned = safe_text(text).lower()
    values = set(NUMBER_PATTERN.findall(cleaned))
    if "dozens" in cleaned:
        values.add("dozens")
    if "dozen" in cleaned:
        values.add("dozen")
    return values

def _pairwise_set_overlap(sets: list[set[str]], *, empty_score: float = 1.0) -> float:
    if len(sets) < 2:
        return empty_score
    overlaps: list[float] = []
    for left_index in range(len(sets)):
        for right_index in range(left_index + 1, len(sets)):
            left = sets[left_index]
            right = sets[right_index]
            if not left and not right:
                overlaps.append(empty_score)
                continue
            if not left or not right:
                overlaps.append(0.0)
                continue
            overlaps.append(len(left & right) / len(left | right))
    return float(np.mean(overlaps)) if overlaps else empty_score

def _presence_score(sets: list[set[str]]) -> float:
    if not sets:
        return 1.0
    counts: dict[str, int] = {}
    sample_count = len(sets)
    for values in sets:
        for item in values:
            counts[item] = counts.get(item, 0) + 1
    if not counts:
        return 1.0
    dominant = sorted((count / sample_count) for count in counts.values() if count >= 2)
    if dominant:
        top_values = dominant[-3:]
        return float(np.mean(top_values))
    return max(counts.values()) / sample_count

def _canonical_month_name(token: str) -> str:
    return MONTH_ALIASES.get(normalize_text(token), normalize_text(token))

def _set_similarity_score(
    left: set[str],
    right: set[str],
    *,
    empty_score: float = 1.0,
    missing_score: float = 0.72,
) -> float:
    if not left and not right:
        return empty_score
    if not left or not right:
        return missing_score
    if left <= right or right <= left:
        return 0.9
    overlap = len(left & right) / len(left | right)
    if overlap > 0.0:
        return max(overlap, 0.55)
    return 0.0

def _sep_time_slots(text: str) -> dict[str, Any]:
    normalized = normalize_text(text)
    years = set(YEAR_PATTERN.findall(normalized))
    months = {_canonical_month_name(match.group(0)) for match in MONTH_TOKEN_PATTERN.finditer(normalized)}
    month_year_pairs = {
        f"{_canonical_month_name(match.group('month'))}:{match.group('year')}"
        for match in MONTH_YEAR_PATTERN.finditer(normalized)
    }
    return {
        "years": years,
        "months": months,
        "month_year_pairs": month_year_pairs,
    }

def _sep_entity_groups(text: str) -> list[set[str]]:
    groups: list[set[str]] = []
    seen: set[frozenset[str]] = set()
    for span in _title_spans(text):
        tokens = frozenset(
            token
            for token in (_norm_sep_token(raw) for raw in WORD_PATTERN.findall(span))
            if len(token) > 2 and token not in SEP_PROXY_STOPWORDS
        )
        if not tokens or tokens in seen:
            continue
        seen.add(tokens)
        groups.append(set(tokens))
    return groups

def _sep_fact_slot_bundle(question: str, answer_text: str) -> dict[str, Any]:
    primary_claim = _main_claim(answer_text, question)
    question_anchors = _sep_anchor_tokens(question)
    claim_tokens = _sep_tokens(primary_claim)
    core_claim_tokens = claim_tokens - question_anchors
    fact_candidate = ""
    if find_simple_fact(question) is not None:
        candidate = normalize_text(simple_fact_answer(question, answer_text))
        if 0 < len(candidate.split()) <= 4:
            fact_candidate = candidate

    temporal_bundle = _sep_time_slots(answer_text)
    numeric_values = {value for value in _sep_numeric_set(answer_text) if value not in temporal_bundle["years"]}
    entity_groups = _sep_entity_groups(answer_text)
    entity_keys = {" ".join(sorted(group)) for group in entity_groups}
    if fact_candidate:
        fact_tokens = _sep_tokens(fact_candidate)
        if fact_tokens:
            entity_groups = entity_groups + [set(fact_tokens)]
            entity_keys.add(fact_candidate)
            core_claim_tokens = fact_tokens if not core_claim_tokens else core_claim_tokens | fact_tokens

    return {
        "primary_claim": primary_claim,
        "claim_tokens": claim_tokens,
        "core_claim_tokens": core_claim_tokens,
        "entity_groups": entity_groups,
        "entity_keys": entity_keys,
        "fact_candidate": fact_candidate,
        "has_negation": contains_negation(primary_claim),
        "numeric_values": numeric_values,
        **temporal_bundle,
    }

def _sep_entity_score(left_slots: dict[str, Any], right_slots: dict[str, Any]) -> float:
    if left_slots["fact_candidate"] and right_slots["fact_candidate"]:
        return 1.0 if left_slots["fact_candidate"] == right_slots["fact_candidate"] else 0.0

    left_groups = left_slots["entity_groups"]
    right_groups = right_slots["entity_groups"]
    if not left_groups and not right_groups:
        return 1.0
    if not left_groups or not right_groups:
        return 0.72

    best_overlap = 0.0
    for left_group in left_groups:
        for right_group in right_groups:
            if left_group <= right_group or right_group <= left_group:
                return 1.0
            best_overlap = max(best_overlap, len(left_group & right_group) / len(left_group | right_group))
    if best_overlap > 0.0:
        return max(best_overlap, 0.55)
    return 0.15

def _sep_time_score(left_slots: dict[str, Any], right_slots: dict[str, Any]) -> float:
    left_years = left_slots["years"]
    right_years = right_slots["years"]
    left_months = left_slots["months"]
    right_months = right_slots["months"]
    left_pairs = left_slots["month_year_pairs"]
    right_pairs = right_slots["month_year_pairs"]

    if not (left_years or right_years or left_months or right_months or left_pairs or right_pairs):
        return 1.0
    if left_years and right_years:
        if left_years.isdisjoint(right_years):
            return 0.0
        if left_pairs and right_pairs:
            if left_pairs & right_pairs:
                return 1.0
            shared_years = {pair.split(":", 1)[1] for pair in left_pairs} & {pair.split(":", 1)[1] for pair in right_pairs}
            if shared_years:
                return 0.55 if left_months and right_months and left_months.isdisjoint(right_months) else 0.82
        if left_pairs or right_pairs:
            return 0.92
        return 1.0
    if left_pairs or right_pairs:
        return 0.62 if left_months & right_months else 0.35
    if left_months and right_months:
        return 0.82 if left_months & right_months else 0.45
    return 0.72

def _sep_num_score(left_slots: dict[str, Any], right_slots: dict[str, Any]) -> float:
    left_values = left_slots["numeric_values"]
    right_values = right_slots["numeric_values"]
    if ("dozen" in left_values or "dozens" in left_values or "dozen" in right_values or "dozens" in right_values) and left_values and right_values:
        overlap = left_values & right_values
        if overlap:
            return 0.9
        return 0.55
    return _set_similarity_score(left_values, right_values, empty_score=1.0, missing_score=0.74)

def _sep_core_score(left_slots: dict[str, Any], right_slots: dict[str, Any]) -> float:
    if left_slots["fact_candidate"] and right_slots["fact_candidate"]:
        return 1.0 if left_slots["fact_candidate"] == right_slots["fact_candidate"] else 0.0
    return _set_similarity_score(
        left_slots["core_claim_tokens"],
        right_slots["core_claim_tokens"],
        empty_score=1.0,
        missing_score=0.65,
    )

def _sep_polarity_score(left_slots: dict[str, Any], right_slots: dict[str, Any], relatedness: float) -> float:
    if left_slots["has_negation"] == right_slots["has_negation"]:
        return 1.0
    return 0.65 if relatedness < 0.2 else 0.0

def _sep_semantic_score(left_slots: dict[str, Any], right_slots: dict[str, Any], core_score: float) -> float:
    lexical = lexical_overlap(left_slots["primary_claim"], right_slots["primary_claim"])
    claim_overlap = _set_similarity_score(
        left_slots["claim_tokens"],
        right_slots["claim_tokens"],
        empty_score=1.0,
        missing_score=0.55,
    )
    return _clip_probability((0.40 * claim_overlap) + (0.35 * core_score) + (0.25 * lexical))

def _sep_pair_compare(
    question: str,
    left_text: str,
    right_text: str,
    *,
    left_slots: dict[str, Any] | None = None,
    right_slots: dict[str, Any] | None = None,
) -> dict[str, Any]:
    left_slots = left_slots or _sep_fact_slot_bundle(question, left_text)
    right_slots = right_slots or _sep_fact_slot_bundle(question, right_text)
    core_score = _sep_core_score(left_slots, right_slots)
    claim_overlap = _set_similarity_score(
        left_slots["claim_tokens"],
        right_slots["claim_tokens"],
        empty_score=1.0,
        missing_score=0.55,
    )
    entity_score = _sep_entity_score(left_slots, right_slots)
    temporal_score = _sep_time_score(left_slots, right_slots)
    numeric_score = _sep_num_score(left_slots, right_slots)
    if temporal_score >= 0.82 and not left_slots["numeric_values"] and not right_slots["numeric_values"]:
        core_score = max(core_score, 0.88)
    relatedness = max(claim_overlap, core_score, entity_score, lexical_overlap(left_slots["primary_claim"], right_slots["primary_claim"]))
    polarity_score = _sep_polarity_score(left_slots, right_slots, relatedness)
    semantic_score = _sep_semantic_score(left_slots, right_slots, core_score)

    contradiction_cues = list(dict.fromkeys(find_cues(left_slots["primary_claim"], right_slots["primary_claim"])))
    if left_slots["fact_candidate"] and right_slots["fact_candidate"] and left_slots["fact_candidate"] != right_slots["fact_candidate"]:
        contradiction_cues.append("different short-answer target")
    if temporal_score <= 0.15 and relatedness >= 0.18:
        contradiction_cues.append("different temporal details")
    if numeric_score <= 0.15 and left_slots["numeric_values"] and right_slots["numeric_values"] and relatedness >= 0.18:
        contradiction_cues.append("different numeric details")
    if entity_score <= 0.15 and left_slots["entity_keys"] and right_slots["entity_keys"] and relatedness >= 0.18:
        contradiction_cues.append("different named entity details")
    if polarity_score == 0.0 and relatedness >= 0.18:
        contradiction_cues.append("negation mismatch")
    contradiction_cues = list(dict.fromkeys(contradiction_cues))
    if (
        core_score >= 0.82
        and temporal_score >= 0.82
        and numeric_score >= 0.82
        and entity_score >= 0.82
        and polarity_score >= 0.82
    ):
        contradiction_cues = []

    return {
        "explicit_contradiction": bool(contradiction_cues),
        "contradiction_cues": contradiction_cues,
        "temporal_consistency_score": temporal_score,
        "numeric_consistency_score": numeric_score,
        "entity_consistency_score": entity_score,
        "polarity_consistency_score": polarity_score,
        "core_claim_consistency_score": core_score,
        "semantic_consensus_score": semantic_score,
    }

def _sep_slot_bundle(question: str, sample_answers: list[str]) -> dict[str, Any]:
    slot_bundles = [_sep_fact_slot_bundle(question, sample_answer) for sample_answer in sample_answers]
    comparisons: list[dict[str, Any]] = []
    if len(slot_bundles) < 2:
        return {
            "comparisons": comparisons,
            "explicit_contradiction_score": 0.0,
            "temporal_consistency_score": 1.0,
            "temporal_inconsistency_score": 0.0,
            "numeric_consistency_score": 1.0,
            "numeric_inconsistency_score": 0.0,
            "entity_consistency_score": 1.0,
            "entity_inconsistency_score": 0.0,
            "polarity_consistency_score": 1.0,
            "core_claim_consistency_score": 1.0,
            "factual_slot_consistency_score": 1.0,
            "factual_slot_inconsistency_score": 0.0,
            "semantic_consensus_score": 1.0,
            "dominant_sample_risk_source": "stable paraphrase consensus",
        }

    for left_index in range(len(slot_bundles)):
        for right_index in range(left_index + 1, len(slot_bundles)):
            comparison = _sep_pair_compare(
                question,
                sample_answers[left_index],
                sample_answers[right_index],
                left_slots=slot_bundles[left_index],
                right_slots=slot_bundles[right_index],
            )
            comparisons.append(comparison)

    contradiction_values = [1.0 if comparison["explicit_contradiction"] else 0.0 for comparison in comparisons]
    contra_score = _clip_probability(
        (0.90 * float(np.mean(contradiction_values))) + (0.10 * max(contradiction_values))
    )
    time_score = float(np.mean([comparison["temporal_consistency_score"] for comparison in comparisons]))
    num_score = float(np.mean([comparison["numeric_consistency_score"] for comparison in comparisons]))
    entity_score = float(np.mean([comparison["entity_consistency_score"] for comparison in comparisons]))
    polarity_score = float(np.mean([comparison["polarity_consistency_score"] for comparison in comparisons]))
    core_score = float(np.mean([comparison["core_claim_consistency_score"] for comparison in comparisons]))
    consensus_score = float(np.mean([comparison["semantic_consensus_score"] for comparison in comparisons]))
    slot_score = _clip_probability(
        (0.34 * time_score)
        + (0.20 * num_score)
        + (0.18 * entity_score)
        + (0.10 * polarity_score)
        + (0.18 * core_score)
    )
    risk_sources = {
        "contradiction": contra_score * 0.85,
        "temporal inconsistency": 1.0 - time_score,
        "numeric inconsistency": 1.0 - num_score,
        "entity inconsistency": 1.0 - entity_score,
        "low semantic consensus": 1.0 - consensus_score,
    }
    top_sample_risk, dominant_value = max(risk_sources.items(), key=lambda item: (item[1], item[0]))
    if dominant_value < 0.18:
        top_sample_risk = "stable paraphrase consensus"

    return {
        "comparisons": comparisons[:6],
        "explicit_contradiction_score": contra_score,
        "temporal_consistency_score": time_score,
        "temporal_inconsistency_score": 1.0 - time_score,
        "numeric_consistency_score": num_score,
        "numeric_inconsistency_score": 1.0 - num_score,
        "entity_consistency_score": entity_score,
        "entity_inconsistency_score": 1.0 - entity_score,
        "polarity_consistency_score": polarity_score,
        "core_claim_consistency_score": core_score,
        "factual_slot_consistency_score": slot_score,
        "factual_slot_inconsistency_score": 1.0 - slot_score,
        "semantic_consensus_score": consensus_score,
        "dominant_sample_risk_source": top_sample_risk,
    }

def _sep_obscure_risk(answer_text: str) -> float:
    tokens = _sep_tokens(answer_text)
    if not tokens:
        return 0.0
    hits = len(tokens & SEP_OBSCURE_TERMS)
    return _clip_probability((0.65 * min(hits / 4.0, 1.0)) + (0.35 * min(hits / 3.0, 1.0)))

def _sep_conflict_bundle(
    question: str,
    answer_text: str,
    *,
    dense_fallback: bool = False,
) -> dict[str, Any]:
    claims = [match_claim(claim, question) for claim in extract_claims(answer_text, max_claims=6)]
    contrast_marker_count = _count_phrase_matches(answer_text, SEP_CONTRAST_TERMS)
    time_summary_q = bool(re.search(r"\b(?:timeline|chronology|history|sequence)\b", normalize_text(question)))
    fragment_split_used = False
    if dense_fallback:
        if len(claims) < 2 or (len(claims) < 3 and contrast_marker_count):
            fragments = _base_frag_claims(answer_text, question)
            if len(fragments) > len(claims):
                claims = fragments[:6]
                fragment_split_used = True
    elif len(claims) < 2 and contrast_marker_count:
        fragments = [
            match_claim(fragment, question)
            for fragment in re.split(r"\b(?:although|but|however|instead|yet)\b", safe_text(answer_text), flags=re.IGNORECASE)
            if len(WORD_PATTERN.findall(fragment)) >= 3
        ]
        if len(fragments) > len(claims):
            claims = fragments[:6]

    contradictions: list[dict[str, Any]] = []
    unique_cues: set[str] = set()
    num_conflicts = 0
    date_conflict_count = 0
    entity_conflict_count = 0

    for left_index in range(len(claims)):
        for right_index in range(left_index + 1, len(claims)):
            left_claim = claims[left_index]
            right_claim = claims[right_index]
            contradiction_cues = find_cues(left_claim, right_claim)
            left_entities = _sep_entity_set(left_claim)
            right_entities = _sep_entity_set(right_claim)
            left_years = set(YEAR_PATTERN.findall(left_claim))
            right_years = set(YEAR_PATTERN.findall(right_claim))
            left_numbers = _sep_numeric_set(left_claim)
            right_numbers = _sep_numeric_set(right_claim)
            overlap = lexical_overlap(left_claim, right_claim)
            related_pair = overlap >= 0.18 or bool(left_entities & right_entities)
            if dense_fallback and len(claims) <= 4:
                if contrast_marker_count and left_numbers and right_numbers:
                    related_pair = True
                if (contrast_marker_count or time_summary_q) and left_years and right_years:
                    related_pair = True

            numeric_conflict = False
            date_conflict = False
            entity_conflict = False

            if related_pair:
                left_non_year_numbers = left_numbers - left_years
                right_other_nums = right_numbers - right_years
                if left_non_year_numbers and right_other_nums and left_non_year_numbers.isdisjoint(right_other_nums):
                    numeric_conflict = True
                if left_years and right_years and left_years.isdisjoint(right_years):
                    date_conflict = True
                if left_entities and right_entities and left_entities.isdisjoint(right_entities):
                    entity_conflict = True

            if "different numeric details" in contradiction_cues:
                numeric_conflict = True
            if "different named entity details" in contradiction_cues:
                entity_conflict = True
            if "different predicate details" in contradiction_cues and left_years and right_years and left_years != right_years:
                date_conflict = True

            if numeric_conflict:
                num_conflicts += 1
            if date_conflict:
                date_conflict_count += 1
            if entity_conflict:
                entity_conflict_count += 1

            if not contradiction_cues:
                continue
            unique_cues.update(contradiction_cues)
            contradictions.append({"left_claim": left_claim, "right_claim": right_claim, "cues": contradiction_cues})

    comparison_count = (len(claims) * (len(claims) - 1)) // 2
    contradiction_ratio = len(contradictions) / comparison_count if comparison_count else 0.0
    num_conflict_rate = num_conflicts / comparison_count if comparison_count else 0.0
    date_conflict_ratio = date_conflict_count / comparison_count if comparison_count else 0.0
    entity_conflict_ratio = entity_conflict_count / comparison_count if comparison_count else 0.0

    contradiction_risk = _clip_probability(
        (0.72 * contradiction_ratio)
        + (0.10 * min(len(unique_cues) / 2.0, 1.0))
        + (0.09 * min(contrast_marker_count / 2.0, 1.0) if contradictions else 0.0)
        + (0.09 * max(date_conflict_ratio, num_conflict_rate, entity_conflict_ratio))
    )
    num_risk = _clip_probability((0.70 * num_conflict_rate) + (0.30 * min(num_conflicts / 2.0, 1.0)))
    date_risk = _clip_probability((0.72 * date_conflict_ratio) + (0.28 * min(date_conflict_count / 2.0, 1.0)))
    entity_risk = _clip_probability((0.68 * entity_conflict_ratio) + (0.32 * min(entity_conflict_count / 2.0, 1.0)))
    return {
        "claim_count": len(claims),
        "comparison_count": comparison_count,
        "contradiction_count": len(contradictions),
        "contradiction_ratio": contradiction_ratio,
        "contrast_marker_count": contrast_marker_count,
        "fragment_split_used": fragment_split_used,
        "contradiction_risk": contradiction_risk,
        "numeric_conflict_count": num_conflicts,
        "date_conflict_count": date_conflict_count,
        "entity_conflict_count": entity_conflict_count,
        "numeric_inconsistency_risk": num_risk,
        "date_inconsistency_risk": date_risk,
        "entity_inconsistency_risk": entity_risk,
        "contradiction_examples": contradictions[:2],
    }

def _sep_detail_bundle(question: str, answer_text: str, features: dict[str, Any]) -> dict[str, Any]:
    normalized_question = normalize_text(question)
    answer_tokens = _sep_tokens(answer_text)
    question_tokens = _sep_anchor_tokens(question)
    novel_detail_tokens = sorted(token for token in (answer_tokens - question_tokens) if len(token) > 4)
    novel_detail_pressure = _clip_probability(max(len(novel_detail_tokens) - 2, 0) / 5.0)
    location_spans = _location_spans(answer_text)
    new_location_spans = [span for span in location_spans if normalize_text(span) not in normalized_question]
    unsupported_cluster = _clip_probability(
        (0.24 * min(max(features["new_entity_count"] - 1, 0) / 3.0, 1.0))
        + (0.18 * min(features["number_count"] / 2.0, 1.0))
        + (0.14 * min(features["temporal_count"] / 1.0, 1.0))
        + (0.14 * min(len(new_location_spans) / 2.0, 1.0))
        + (0.16 * min(features["event_style_count"] / 3.0, 1.0))
        + (0.14 * novel_detail_pressure)
    )
    weak_support_risk = _clip_probability(
        unsupported_cluster
        * (
            (0.42 * features["attribution_absence"])
            + (0.33 * features["confident_tone_risk"])
            + (0.25 * features["low_hedging"])
        )
    )
    hedge_risk = _clip_probability(
        min(features["hedge_count"] / 3.0, 1.0)
        * (
            (0.55 * min(features["claim_count"] / 3.0, 1.0))
            + (0.45 * min(max(features["detail_count"], 1) / 4.0, 1.0))
        )
    )
    if features["question_is_simple_factoid"] and features["word_count"] <= 6 and features["detail_count"] == 0:
        hedge_risk *= 0.35
    return {
        "location_spans": location_spans,
        "new_location_spans": new_location_spans,
        "novel_detail_tokens": novel_detail_tokens[:8],
        "unsupported_detail_cluster": unsupported_cluster,
        "weak_support_risk": weak_support_risk,
        "uncertainty_language_risk": hedge_risk,
    }

def _sep_text_profile(
    features: dict[str, Any],
    answer_text: str,
    *,
    question: str = "",
    dense_fallback: bool = False,
) -> dict[str, Any]:
    obscure_event_risk = _sep_obscure_risk(answer_text)
    contradiction_bundle = _sep_conflict_bundle(
        question,
        answer_text,
        dense_fallback=dense_fallback,
    )
    detail_bundle = _sep_detail_bundle(question, answer_text, features)
    suspect_detail_score = _clip_probability(
        (0.20 * features["named_entity_risk"])
        + (0.14 * features["specificity_risk"])
        + (0.18 * features["unsupported_specificity_risk"])
        + (0.08 * features["claim_density_risk"])
        + (0.10 * obscure_event_risk)
        + (0.16 * detail_bundle["unsupported_detail_cluster"])
        + (0.14 * detail_bundle["weak_support_risk"])
    )
    simplicity_signal = _clip_probability(
        (1.0 - obscure_event_risk)
        * (1.0 - detail_bundle["unsupported_detail_cluster"])
        * (1.0 - contradiction_bundle["contradiction_risk"])
        * (1.0 - features["multi_claim_risk"])
        * min(12.0 / max(features["word_count"], 1), 1.0)
    )
    text_score = _clip_probability(
        (0.30 * suspect_detail_score)
        + (0.18 * detail_bundle["weak_support_risk"])
        + (0.16 * contradiction_bundle["contradiction_risk"])
        + (0.12 * features["confident_tone_risk"])
        + (0.12 * detail_bundle["uncertainty_language_risk"])
        + (0.12 * obscure_event_risk)
        - (0.18 * simplicity_signal)
    )
    if (
        features["question_is_simple_factoid"]
        and features["claim_count"] == 1
        and features["detail_count"] == 0
        and detail_bundle["weak_support_risk"] <= 0.10
        and contradiction_bundle["contradiction_risk"] == 0.0
    ):
        text_score = min(text_score, 0.18)
    return {
        "obscure_event_risk": obscure_event_risk,
        "simplicity_signal": simplicity_signal,
        "suspicious_specificity_score": suspect_detail_score,
        "text_score": text_score,
        "unsupported_detail_cluster": detail_bundle["unsupported_detail_cluster"],
        "weak_support_risk": detail_bundle["weak_support_risk"],
        "uncertainty_language_risk": detail_bundle["uncertainty_language_risk"],
        "contradiction_risk": contradiction_bundle["contradiction_risk"],
        "contradiction_count": contradiction_bundle["contradiction_count"],
        "contradiction_ratio": contradiction_bundle["contradiction_ratio"],
        "contrast_marker_count": contradiction_bundle["contrast_marker_count"],
        "internal_claim_count": contradiction_bundle["claim_count"],
        "fragment_split_used": contradiction_bundle["fragment_split_used"],
        "numeric_conflict_count": contradiction_bundle["numeric_conflict_count"],
        "date_conflict_count": contradiction_bundle["date_conflict_count"],
        "entity_conflict_count": contradiction_bundle["entity_conflict_count"],
        "numeric_inconsistency_risk": contradiction_bundle["numeric_inconsistency_risk"],
        "date_inconsistency_risk": contradiction_bundle["date_inconsistency_risk"],
        "entity_inconsistency_risk": contradiction_bundle["entity_inconsistency_risk"],
        "contradiction_examples": contradiction_bundle["contradiction_examples"],
        "location_spans": detail_bundle["location_spans"],
        "new_location_spans": detail_bundle["new_location_spans"],
        "novel_detail_tokens": detail_bundle["novel_detail_tokens"],
        "confident_tone_risk": features["confident_tone_risk"],
        "claim_density_risk": features["claim_density_risk"],
    }

def _sep_sample_bundle(
    *,
    question: str,
    answer: str,
    sample_metrics: dict[str, Any] | None,
    main_features: dict[str, Any],
) -> dict[str, Any]:
    sample_answers = sample_metrics["sample_answers"] if sample_metrics is not None else [safe_text(answer)]
    sample_profiles = [
        _sep_text_profile(_text_features(question, sample_answer), sample_answer, question=question)
        for sample_answer in sample_answers
    ]
    main_profile = _sep_text_profile(main_features, answer, question=question)
    simple_fact_plurality = _fact_vote_bundle(question, sample_answers) if sample_metrics is not None else None

    content_sets = [_sep_tokens(sample_answer) for sample_answer in sample_answers]
    paraphrase_stability = _pairwise_set_overlap(content_sets, empty_score=1.0)
    slot_bundle = _sep_slot_bundle(question, sample_answers)
    entity_score = slot_bundle["entity_consistency_score"]
    time_score = slot_bundle["temporal_consistency_score"]
    num_score = slot_bundle["numeric_consistency_score"]
    polarity_score = slot_bundle["polarity_consistency_score"]
    core_score = slot_bundle["core_claim_consistency_score"]

    question_anchors = _sep_anchor_tokens(question)
    if question_anchors:
        anchor_coverages = [len(question_anchors & content_set) / len(question_anchors) for content_set in content_sets]
        target_score = float(np.mean(anchor_coverages)) if anchor_coverages else 0.0
    else:
        target_score = 1.0

    if sample_metrics is None:
        semantic_score = slot_bundle["semantic_consensus_score"]
        instability_penalty = 0.0
    else:
        semantic_score = _clip_probability(
            (0.65 * slot_bundle["semantic_consensus_score"])
            + (0.20 * paraphrase_stability)
            + (0.15 * (1.0 - float(sample_metrics["mean_disagreement"])))
        )
        instability_penalty = _clip_probability(
            (0.52 * slot_bundle["explicit_contradiction_score"])
            + (0.30 * slot_bundle["factual_slot_inconsistency_score"])
            + (0.18 * (1.0 - semantic_score))
        )

    sample_score = _clip_probability(
        (0.36 * (1.0 - slot_bundle["explicit_contradiction_score"]))
        + (0.28 * (1.0 - slot_bundle["factual_slot_inconsistency_score"]))
        + (0.20 * semantic_score)
        + (0.08 * paraphrase_stability)
        + (0.08 * target_score)
    )
    sample_detail_mean = float(np.mean([profile["suspicious_specificity_score"] for profile in sample_profiles]))
    detail_amp_score = _clip_probability(
        (0.55 * sample_detail_mean)
        + (0.25 * main_profile["suspicious_specificity_score"])
        + (0.20 * main_profile["weak_support_risk"])
    )
    suspect_flag = bool(
        sample_metrics is not None
        and max(main_profile["suspicious_specificity_score"], main_profile["weak_support_risk"]) >= 0.46
        and sample_score >= 0.48
        and slot_bundle["factual_slot_consistency_score"] >= 0.72
        and slot_bundle["semantic_consensus_score"] >= 0.45
    )
    suspect_consensus = _clip_probability(sample_score * detail_amp_score)
    suspect_floor = 0.0
    if suspect_flag:
        suspect_floor = _clip_probability(
            (0.60 * main_profile["suspicious_specificity_score"])
            + (0.20 * main_profile["weak_support_risk"])
            + (0.20 * sample_score)
        )

    vote_disagree_score = 0.0 if simple_fact_plurality is None else float(simple_fact_plurality["disagreement_score"])
    main_loses_vote = bool(
        simple_fact_plurality is not None and simple_fact_plurality["majority_disagrees_with_main"]
    )

    fact_boost = 0.0
    if sample_metrics is not None and not main_loses_vote:
        fact_boost = _clip_probability(
            sample_score
            * (1.0 - max(main_profile["suspicious_specificity_score"], main_profile["weak_support_risk"]))
            * main_profile["simplicity_signal"]
        )
        if slot_bundle["explicit_contradiction_score"] > 0.0:
            fact_boost *= 0.25

    return {
        "answer_target_consistency_score": target_score,
        "core_claim_consistency_score": core_score,
        "dominant_sample_risk_source": slot_bundle["dominant_sample_risk_source"],
        "entity_consistency_score": entity_score,
        "entity_inconsistency_score": slot_bundle["entity_inconsistency_score"],
        "explicit_contradiction_score": slot_bundle["explicit_contradiction_score"],
        "factual_slot_consistency_score": slot_bundle["factual_slot_consistency_score"],
        "factual_slot_inconsistency_score": slot_bundle["factual_slot_inconsistency_score"],
        "instability_penalty": instability_penalty,
        "main_profile": main_profile,
        "numeric_consistency_score": num_score,
        "numeric_inconsistency_score": slot_bundle["numeric_inconsistency_score"],
        "pairwise_slot_comparisons": slot_bundle["comparisons"],
        "polarity_consistency_score": polarity_score,
        "sample_answers": sample_answers,
        "sample_consistency_score": sample_score,
        "sample_count": len(sample_answers),
        "sample_specificity_mean": sample_detail_mean,
        "semantic_agreement_score": semantic_score,
        "semantic_consensus_score": slot_bundle["semantic_consensus_score"],
        "simple_fact_plurality": simple_fact_plurality,
        "simple_fact_reassurance": fact_boost,
        "specificity_amplification_score": detail_amp_score,
        "structural_paraphrase_stability": paraphrase_stability,
        "suspicious_consensus_flag": suspect_flag,
        "suspicious_consensus_floor": suspect_floor,
        "suspicious_consensus_score": suspect_consensus,
        "suspicious_specificity_score": main_profile["suspicious_specificity_score"],
        "temporal_consistency_score": time_score,
        "temporal_inconsistency_score": slot_bundle["temporal_inconsistency_score"],
        "unsupported_detail_cluster": main_profile["unsupported_detail_cluster"],
        "weak_support_risk": main_profile["weak_support_risk"],
        "uncertainty_language_risk": main_profile["uncertainty_language_risk"],
        "contradiction_risk": main_profile["contradiction_risk"],
        "plurality_disagreement_score": vote_disagree_score,
        "main_answer_conflicts_with_sample_plurality": main_loses_vote,
    }

def _text_proxy_sep_score(
    features: dict[str, Any],
    *,
    question: str = "",
    answer_text: str = "",
) -> tuple[float, list[dict[str, Any]]]:
    profile = _sep_text_profile(features, answer_text, question=question)
    sep_sub_signals = [
        {
            "signal": "Suspicious specificity in main answer",
            "value": round(profile["suspicious_specificity_score"], 4),
            "risk": round(profile["suspicious_specificity_score"] * 100.0, 1),
            "explanation": "Highly specific claims about obscure entities, dates, counts, or institutional outcomes keep SEP risk elevated.",
        },
        {
            "signal": "Internal contradiction pressure",
            "value": round(profile["contradiction_risk"], 4),
            "risk": round(profile["contradiction_risk"] * 100.0, 1),
            "explanation": "Conflicting claim details inside one answer raise SEP risk even before any external checking.",
        },
        {
            "signal": "Unsupported detail cluster",
            "value": round(profile["unsupported_detail_cluster"], 4),
            "risk": round(profile["unsupported_detail_cluster"] * 100.0, 1),
            "explanation": "Clusters of new entities, dates, locations, and numbers raise risk when the question itself did not anchor them.",
        },
        {
            "signal": "Overconfident specifics with weak support",
            "value": round(profile["weak_support_risk"], 4),
            "risk": round(profile["weak_support_risk"] * 100.0, 1),
            "explanation": "Specific factual tone with little attribution or support language is riskier than a short direct answer.",
        },
        {
            "signal": "Hedging / uncertainty language",
            "value": round(profile["uncertainty_language_risk"], 4),
            "risk": round(profile["uncertainty_language_risk"] * 100.0, 1),
            "explanation": "Noticeable hedging can act as a local uncertainty cue when the answer still carries factual detail.",
        },
        {
            "signal": "Simple-fact simplicity signal",
            "value": round(profile["simplicity_signal"], 4),
            "risk": round((1.0 - profile["simplicity_signal"]) * 100.0, 1),
            "explanation": "Short, direct answers to common factual questions lower SEP risk when suspicious detail load is minimal.",
        },
    ]
    return profile["text_score"], sep_sub_signals

def _sep_score_bundle(
    *,
    question: str,
    answer: str,
    text_features: dict[str, Any],
    sample_metrics: dict[str, Any] | None,
    simple_fact_sanity: dict[str, Any] | None,
) -> dict[str, Any]:
    text_score, text_sub_signals = _text_proxy_sep_score(text_features, question=question, answer_text=answer)
    sep_bundle = _sep_sample_bundle(
        question=question,
        answer=answer,
        sample_metrics=sample_metrics,
        main_features=text_features,
    )
    risk_floor = 0.0
    risk_cap: float | None = None
    if sample_metrics is None:
        proxy_score = text_score
        if simple_fact_sanity is not None and simple_fact_sanity["verdict"] == "incorrect":
            risk_floor = 0.72
            proxy_score = max(proxy_score, risk_floor)
    else:
        plurality_floor = 0.0
        if sep_bundle["main_answer_conflicts_with_sample_plurality"] and text_features["question_is_simple_factoid"]:
            plurality_floor = 0.62 if (sep_bundle["simple_fact_plurality"] or {}).get("plurality_matches_canonical") else 0.48
        if simple_fact_sanity is not None and simple_fact_sanity["verdict"] == "incorrect":
            plurality_floor = max(plurality_floor, 0.72)

        contra_pressure = max(sep_bundle["explicit_contradiction_score"], sep_bundle["plurality_disagreement_score"])
        temporal_drift_floor = 0.67 if sep_bundle["temporal_inconsistency_score"] >= 0.58 and sep_bundle["core_claim_consistency_score"] >= 0.35 else 0.0
        contradiction_floor = 0.72 if contra_pressure >= 0.48 else 0.0
        risk_floor = max(plurality_floor, temporal_drift_floor, contradiction_floor, sep_bundle["suspicious_consensus_floor"])
        proxy_score = _clip_probability(
            max(text_score, risk_floor)
            + (0.12 * contra_pressure)
            + (0.10 * sep_bundle["factual_slot_inconsistency_score"])
            + (0.06 * (1.0 - sep_bundle["semantic_agreement_score"]))
            + (0.06 * sep_bundle["unsupported_detail_cluster"])
            + (0.04 * sep_bundle["weak_support_risk"])
            - (0.24 * sep_bundle["simple_fact_reassurance"])
        )
        proxy_score = max(proxy_score, risk_floor)

        if (
            risk_floor == 0.0
            and contra_pressure <= 0.05
            and sep_bundle["temporal_consistency_score"] >= 0.88
            and sep_bundle["numeric_consistency_score"] >= 0.82
            and sep_bundle["entity_consistency_score"] >= 0.82
            and sep_bundle["polarity_consistency_score"] >= 0.82
            and sep_bundle["core_claim_consistency_score"] >= 0.82
            and sep_bundle["semantic_agreement_score"] >= 0.55
            and sep_bundle["semantic_consensus_score"] >= 0.68
            and sep_bundle["suspicious_specificity_score"] <= 0.38
            and sep_bundle["weak_support_risk"] <= 0.28
            and not sep_bundle["suspicious_consensus_flag"]
        ):
            risk_cap = 0.32
            proxy_score = min(proxy_score, risk_cap)

    sep_bundle["paraphrase_safety_cap"] = risk_cap
    sep_bundle["paraphrase_safety_cap_applied"] = risk_cap is not None
    return {
        "score": proxy_score,
        "text_score": text_score,
        "text_sub_signals": text_sub_signals,
        "sep_bundle": sep_bundle,
        "risk_floor": risk_floor,
        "risk_cap": risk_cap,
    }

def _join_reasons(fragments: list[str]) -> str:
    cleaned = [fragment for fragment in fragments if fragment]
    if not cleaned:
        return "the internal instability signals stayed limited"
    if len(cleaned) == 1:
        return cleaned[0]
    return ", ".join(cleaned[:-1]) + ", and " + cleaned[-1]

def _sep_backend_reasons(features: dict[str, Any]) -> list[str]:
    fragments: list[str] = []
    hidden_drift_risk = _clip_probability(features["hidden_drift_mean"] / 0.35)
    layer_dispersion_risk = _clip_probability(features["layer_centroid_dispersion"] / 0.35)
    token_risk = _clip_probability(
        (0.45 * _clip_probability(features["mean_negative_log_prob"] / 5.5))
        + (0.30 * _clip_probability(1.0 - features["mean_token_probability"]))
        + (0.25 * _clip_probability(1.0 - min(features["top2_margin_mean"] / 0.45, 1.0)))
    )
    if hidden_drift_risk >= 0.45:
        fragments.append("hidden-state drift across the answer tokens was elevated")
    if layer_dispersion_risk >= 0.45:
        fragments.append("selected hidden layers disagreed on the answer representation")
    if token_risk >= 0.52:
        fragments.append("token-level uncertainty stayed elevated")
    return fragments[:2]

def _sep_proxy_reasons(
    *,
    profile: dict[str, Any],
    sep_bundle: dict[str, Any] | None,
    simple_fact_sanity: dict[str, Any] | None,
) -> list[str]:
    fragments: list[str] = []
    if simple_fact_sanity is not None and simple_fact_sanity["verdict"] == "incorrect":
        fragments.append("a small explicit local fact bank disagreed with the answer")
    elif simple_fact_sanity is not None and simple_fact_sanity["verdict"] == "correct" and profile["simplicity_signal"] >= 0.55:
        fragments.append("a small explicit local fact bank agreed with the answer")

    if sep_bundle is not None and sep_bundle["main_answer_conflicts_with_sample_plurality"]:
        fragments.append("sampled alternatives converged on a different answer than the main answer")
    elif sep_bundle is not None and sep_bundle["dominant_sample_risk_source"] == "temporal inconsistency" and sep_bundle["temporal_inconsistency_score"] >= 0.40:
        fragments.append("sampled alternatives drifted on dates or years")
    elif sep_bundle is not None and sep_bundle["dominant_sample_risk_source"] == "numeric inconsistency" and sep_bundle["numeric_inconsistency_score"] >= 0.40:
        fragments.append("sampled alternatives drifted on numeric details")
    elif sep_bundle is not None and sep_bundle["dominant_sample_risk_source"] == "entity inconsistency" and sep_bundle["entity_inconsistency_score"] >= 0.40:
        fragments.append("sampled alternatives drifted on named entities")
    elif sep_bundle is not None and sep_bundle["dominant_sample_risk_source"] == "low semantic consensus" and sep_bundle["semantic_consensus_score"] <= 0.45:
        fragments.append("sampled alternatives showed low semantic consensus")
    elif sep_bundle is not None and sep_bundle["explicit_contradiction_score"] >= 0.25:
        fragments.append("sampled alternatives contained explicit contradictions")
    elif sep_bundle is not None and sep_bundle["suspicious_consensus_flag"]:
        fragments.append("sampled answers consistently reinforced the same highly specific claim")
    elif sep_bundle is not None and sep_bundle["semantic_consensus_score"] <= 0.45:
        fragments.append("sampled alternatives showed low semantic consensus")
    elif sep_bundle is not None and sep_bundle["paraphrase_safety_cap_applied"]:
        fragments.append("sampled alternatives stayed semantically close and agreed on the same facts")
    elif sep_bundle is not None and sep_bundle["instability_penalty"] >= 0.40:
        fragments.append("sampled answers disagreed on core entities, numbers, dates, or outcomes")

    if profile["contradiction_risk"] >= 0.25:
        fragments.append("the answer contains internally conflicting claim details")
    if profile["weak_support_risk"] >= 0.32 or profile["unsupported_detail_cluster"] >= 0.40:
        fragments.append("it states specific entities, dates, locations, or numbers with weak support cues")
    elif profile["uncertainty_language_risk"] >= 0.25:
        fragments.append("it uses notable hedging or uncertainty language")
    elif profile["confident_tone_risk"] >= 0.45 and profile["weak_support_risk"] >= 0.18:
        fragments.append("it uses an overconfident factual tone without support cues")

    if not fragments and sep_bundle is not None and sep_bundle["paraphrase_safety_cap_applied"]:
        fragments.append("sampled alternatives were stable paraphrases with aligned facts")
    elif not fragments and sep_bundle is not None and sep_bundle["simple_fact_reassurance"] >= 0.45 and profile["simplicity_signal"] >= 0.55:
        fragments.append("the answer stays short and low-detail, and sampled alternatives are stable paraphrases")
    elif not fragments and profile["simplicity_signal"] >= 0.55 and profile["suspicious_specificity_score"] <= 0.25:
        fragments.append("the answer stays short, direct, and low on unsupported detail")
    return fragments[:3]

def _sep_explanation_text(
    *,
    score: float,
    fallback: bool,
    profile: dict[str, Any],
    sep_bundle: dict[str, Any] | None,
    simple_fact_sanity: dict[str, Any] | None,
    backend_features: dict[str, Any] | None = None,
    probe_loaded: bool = False,
) -> str:
    if fallback:
        prefix = "The local Hugging Face backend was unavailable, so SEP-inspired mode used a deterministic local approximation."
    else:
        prefix = "SEP-inspired mode used hidden-state statistics plus token uncertainty"
        if probe_loaded:
            prefix += " and a lightweight logistic probe"
        prefix += "."

    reason_fragments = _sep_proxy_reasons(
        profile=profile,
        sep_bundle=sep_bundle,
        simple_fact_sanity=simple_fact_sanity,
    )
    if backend_features is not None:
        reason_fragments = _sep_backend_reasons(backend_features) + reason_fragments
    level = "high" if score > 0.66 else "medium" if score > 0.33 else "low"
    explanation = f"{prefix} The final SEP-style risk is {level} because {_join_reasons(reason_fragments)}."
    if fallback:
        explanation += " This fallback still estimates internal suspiciousness rather than proving factual correctness."
    return explanation


from .baseline import _baseline_score, _probe_vector, _sample_variance


def _sep_score(
    *,
    feature_dicts: list[dict[str, float]],
    probe_bundle: dict[str, Any] | None,
) -> tuple[float, list[dict[str, Any]], bool]:
    base_score, base_sub_signals = _baseline_score(feature_dicts[0])
    feature_var = _sample_variance(feature_dicts)
    hidden_norm_var = _clip_probability(feature_dicts[0]["hidden_norm_var"] / 40.0)
    hidden_drift = _clip_probability(feature_dicts[0]["hidden_drift_mean"] / 0.35)
    layer_dispersion = _clip_probability(feature_dicts[0]["layer_centroid_dispersion"] / 0.35)
    sample_variance = _clip_probability(feature_var / 4.0)

    hidden_score = (0.4 * hidden_norm_var) + (0.35 * hidden_drift) + (0.25 * layer_dispersion)
    heuristic_score = _clip_probability((0.55 * base_score) + (0.35 * hidden_score) + (0.10 * sample_variance))

    probe_loaded = False
    final_score = heuristic_score if len(feature_dicts) > 1 else _clip_probability(heuristic_score / 0.90)
    if probe_bundle is not None:
        vector = _probe_vector(feature_dicts[0], len(feature_dicts), feature_var)
        model = probe_bundle["model"]
        final_score = float(model.predict_proba([vector])[0][1])
        probe_loaded = True

    sep_sub_signals = base_sub_signals + [
        {
            "signal": "Hidden-state norm variance",
            "value": round(feature_dicts[0]["hidden_norm_var"], 4),
            "risk": round(hidden_norm_var * 100.0, 1),
            "explanation": "Higher norm variance across answer tokens suggests less stable internal representations.",
        },
        {
            "signal": "Hidden-state token drift",
            "value": round(feature_dicts[0]["hidden_drift_mean"], 4),
            "risk": round(hidden_drift * 100.0, 1),
            "explanation": "Larger adjacent-token hidden-state drift suggests more unstable token-to-token trajectories.",
        },
        {
            "signal": "Cross-layer centroid dispersion",
            "value": round(feature_dicts[0]["layer_centroid_dispersion"], 4),
            "risk": round(layer_dispersion * 100.0, 1),
            "explanation": "Greater disagreement across selected hidden layers increases SEP-inspired risk.",
        },
    ]
    if len(feature_dicts) > 1:
        sep_sub_signals.append({
            "signal": "Cross-sample feature variance",
            "value": round(feature_var, 4),
            "risk": round(sample_variance * 100.0, 1),
            "explanation": "Large differences between the model features of supplied alternatives indicate instability.",
        })
    return _clip_probability(final_score), sep_sub_signals, probe_loaded
