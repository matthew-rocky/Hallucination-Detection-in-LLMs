"""Service wrapper around the existing detector method implementations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from starlette.concurrency import run_in_threadpool

from data.sample_cases import list_cases, sample_pairs_for
from detectors.base import make_unavailable
from methods.cove_check import run_cove
from methods.critic_check import run_critic
from methods.internal_check import run_internal
from methods.rag_check import run_rag
from methods.retrieval_check import run_retrieval
from methods.sep_check import run_sep
from methods.source_check import run_source
from methods.verify_flow import run_verify
from retrieval.chunking import load_doc_bytes
from retrieval.indexing import request_index_cache
from ui.input_forms import UPLOAD_WIDGET_KEY, validate_inputs
from ui.method_descriptions import (
    FIELD_SPECS,
    METHOD_ORDER,
    get_method_profile,
    method_meta,
    optional_fields_for,
    required_fields_for,
    visible_fields_for,
)
from utils.text_utils import has_text


METHOD_RUNNERS = {
    "Internal-Signal Baseline": run_internal,
    "SEP-Inspired Internal Signal": run_sep,
    "Source-Grounded Consistency": run_source,
    "Retrieval-Grounded Checker": run_retrieval,
    "RAG Grounded Check": run_rag,
    "Verification-Based Workflow": run_verify,
    "CoVe-Style Verification": run_cove,
    "CRITIC-lite Tool Check": run_critic,
}

METHOD_COLORS = {
    "Internal-Signal Baseline": "cyan",
    "SEP-Inspired Internal Signal": "purple",
    "Source-Grounded Consistency": "green",
    "Retrieval-Grounded Checker": "teal",
    "RAG Grounded Check": "amber",
    "Verification-Based Workflow": "orange",
    "CoVe-Style Verification": "indigo",
    "CRITIC-lite Tool Check": "rose",
}

DOC_METHODS = {
    method_name for method_name in METHOD_ORDER if method_meta(method_name).get("supports_uploads")
}


def get_methods() -> list[dict[str, Any]]:
    """Return frontend-friendly metadata for every supported method."""
    methods = []
    for method_name in METHOD_ORDER:
        metadata = method_meta(method_name)
        profile = get_method_profile(method_name)
        methods.append(
            {
                "id": _method_id(method_name),
                "name": method_name,
                "family": metadata.get("family", ""),
                "how_it_works": metadata.get("how_it_works", ""),
                "short_purpose": metadata.get("short_purpose", ""),
                "best_for": metadata.get("best_for", ""),
                "required_fields": metadata.get("required_fields", []),
                "optional_fields": metadata.get("optional_fields", []),
                "visible_fields": metadata.get("visible_fields", []),
                "ignored_fields": metadata.get("ignored_fields", []),
                "supports_uploads": bool(metadata.get("supports_uploads")),
                "implementation": metadata.get("implementation", ""),
                "caption": metadata.get("caption", ""),
                "input_requirements": {
                    "required": required_fields_for([method_name]),
                    "optional": optional_fields_for([method_name]),
                    "visible": visible_fields_for([method_name]),
                },
                "strengths": [metadata.get("main_strength", "")],
                "weaknesses": [metadata.get("main_weakness", "")],
                "recommended_use": metadata.get("best_for", ""),
                "color": METHOD_COLORS.get(method_name, "cyan"),
                "tone": METHOD_COLORS.get(method_name, "cyan"),
                "profile": profile,
            }
        )
    return methods


def _method_id(method_name: str) -> str:
    """Build a stable API id from a display method name."""
    return (
        method_name.lower()
        .replace(" / ", "-")
        .replace(" ", "-")
        .replace("/", "-")
        .replace("style", "style")
        .replace("--", "-")
    )


def get_field_specs() -> dict[str, dict[str, Any]]:
    """Expose input labels and placeholders to the dashboard."""
    return FIELD_SPECS


def get_samples() -> list[dict[str, Any]]:
    """Return curated sample cases."""
    samples = []
    for case in list_cases():
        question = case.get("question", "")
        answer = case.get("answer", "")
        evidence = case.get("evidence_text", "")
        source = case.get("source_text", "")
        samples.append(
            {
                **case,
                "recommended_methods": case.get("method_targets", []),
                "sampled_answers_text": case.get("answer_samples", ""),
                "question_preview": _preview(question),
                "answer_preview": _preview(answer),
                "evidence_preview": _preview(evidence or source),
                "available_inputs": [
                    key
                    for key in ("question", "answer", "source_text", "evidence_text", "sampled_answers_text")
                    if has_text(case.get("answer_samples" if key == "sampled_answers_text" else key, ""))
                ],
            }
        )
    return samples


def _preview(text: str, limit: int = 150) -> str:
    """Return a short single-line preview for frontend cards."""
    compact = " ".join(str(text or "").split())
    return compact if len(compact) <= limit else f"{compact[: limit - 1]}..."


def get_sample_pairs() -> dict[str, dict[str, Any]]:
    """Return low/high curated sample pairs per method."""
    return {method_name: sample_pairs_for(method_name) for method_name in METHOD_ORDER}


def summarize_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Build a compact response summary for dashboards."""
    scored = [r for r in results if r.get("available") and r.get("risk_score") is not None]
    labels = [str(result.get("risk_label") or result.get("label") or "") for result in scored]
    risks = [float(result["risk_score"]) for result in scored]
    return {
        "method_count": len(results),
        "claims_checked": sum(len(result.get("claim_findings") or []) for result in scored),
        "low": sum(1 for label in labels if label == "Low"),
        "medium": sum(1 for label in labels if label == "Medium"),
        "high": sum(1 for label in labels if label == "High"),
        "avg_risk": round(sum(risks) / len(risks), 2) if risks else None,
    }


def order_results(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sort results using the stable method order used by the original UI."""
    order_lookup = {method_name: index for index, method_name in enumerate(METHOD_ORDER)}
    return sorted(results, key=lambda item: order_lookup.get(item.get("method_name", ""), len(order_lookup)))


def normalize_selected_methods(mode: str, selected_methods: list[str]) -> list[str]:
    """Resolve and validate method selection for quick and compare modes."""
    if mode not in ("quick", "compare"):
        raise ValueError("Select quick or compare mode.")
    if not isinstance(selected_methods, list) or not selected_methods:
        raise ValueError("Select at least one detector.")
    if any(not isinstance(m, str) or m not in METHOD_RUNNERS for m in selected_methods):
        raise ValueError("Unknown detector. Choose a method listed in /api/methods.")
    methods = list(dict.fromkeys(selected_methods))
    if mode == "quick" and len(methods) != 1:
        raise ValueError("Quick mode requires exactly one detector.")
    return methods


def validate_analysis_payload(
    selected_methods: list[str], payload: dict[str, str], uploaded_documents: list | None = None
) -> list[str]:
    """Reuse the Streamlit validation rules against a plain dictionary."""
    state = {
        "question_input": payload.get("question", ""),
        "answer_input": payload.get("answer", ""),
        "source_input": payload.get("source_text", ""),
        "evidence_input": payload.get("evidence_text", ""),
        "sampled_answers_input": payload.get("sampled_answers_text", ""),
        UPLOAD_WIDGET_KEY: uploaded_documents or [],
    }
    return validate_inputs(selected_methods, state)


def runner_args(method_name: str, payload: dict[str, str], uploaded_documents: list | None = None) -> dict[str, Any]:
    """Build clean per-method kwargs so hidden fields do not leak into a run."""
    metadata = method_meta(method_name)
    visible_fields = set(metadata.get("visible_fields", []))
    kwargs: dict[str, Any] = {
        "question": payload.get("question", "") if "question" in visible_fields else "",
        "answer": payload.get("answer", ""),
        "source_text": payload.get("source_text", "") if "source_text" in visible_fields else "",
        "evidence_text": payload.get("evidence_text", "") if "evidence_text" in visible_fields else "",
        "sampled_answers_text": payload.get("sampled_answers_text", "") if "sampled_answers" in visible_fields else "",
    }
    if method_name in DOC_METHODS:
        kwargs["extra_documents"] = uploaded_documents or []
    if method_name == "Verification-Based Workflow":
        kwargs["allow_web"] = False
    return kwargs


def normalize_result(method_name: str, result: dict[str, Any]) -> dict[str, Any]:
    """Ensure each runner returns the shared detector shape."""
    if not isinstance(result, dict):
        raise TypeError(f"{method_name} returned {type(result).__name__} instead of a result dictionary.")
    if result.get("method_name") != method_name or not isinstance(result.get("available"), bool):
        raise ValueError(f"{method_name} did not return the shared detector schema.")
    if result["available"] and not (0 <= result["risk_score"] <= 100):
        raise ValueError("Invalid risk score.")
    if not result["available"]:
        # Local diagnostics sometimes include parser exceptions or file paths.
        result["explanation"] = result["summary"]
    for key in ("details", "metadata"):
        info = result.get(key) or {}
        info.pop("python_executable", None)
        info.pop("backend_error", None)
    return result


def error_result(method_name: str) -> dict[str, Any]:
    """Convert a method-level failure into a stable unavailable result."""
    metadata = method_meta(method_name)
    return make_unavailable(
        method_name=method_name,
        family=metadata.get("family", "unknown"),
        summary=f"{method_name} hit a runtime error and could not complete this run.",
        explanation="The detector could not complete this check. No risk score was assigned.",
        evidence_used="No result trace was produced because execution stopped before the method finished.",
        limitations="Retry after the underlying input or dependency issue is fixed.",
        impl_status="unavailable",
        metadata={
            "api_runtime_guard": True,
            "backend_status": "error",
            "backend_status_label": "Runtime error",
            "result_origin": "api_runtime_guard",
            "result_origin_label": "API runtime guard",
        },
    )


def run_analysis(
    *,
    mode: str,
    selected_methods: list[str],
    payload: dict[str, str],
    uploaded_documents: list | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Run selected methods and return ordered shared-schema results."""
    active_methods = normalize_selected_methods(mode, selected_methods)
    documents = uploaded_documents or []
    warnings = validate_analysis_payload(active_methods, payload, documents)
    if warnings:
        return [], warnings

    # Keep each file as one titled SourceDoc, separate from the pasted evidence.
    results = []
    with request_index_cache():
        for method_name in active_methods:
            try:
                runner = METHOD_RUNNERS[method_name]
                result = normalize_result(method_name, runner(**runner_args(method_name, payload, documents)))
            except Exception:
                result = error_result(method_name)
            if not result["available"]:
                warnings.append(f"{method_name} was unavailable and has no risk score.")
            results.append(result)
    return order_results(results), warnings


def visible_fields(selected_methods: list[str]) -> list[str]:
    """Return the dynamic input field union for a selected method set."""
    return visible_fields_for(selected_methods)


class UploadTooLargeError(Exception):
    """Raised when a streamed upload exceeds the configured byte budget."""


_UPLOAD_READ_CHUNK_BYTES = 256 * 1024


async def _read_with_byte_budget(file: Any, max_bytes: int) -> bytes:
    """Read an UploadFile in chunks, aborting as soon as the byte budget is exceeded.

    Reads in bounded chunks and checks the running total rather than trusting the client-supplied
    ``file.size`` (which can be absent or spoofed), so an oversized file is rejected regardless of
    what it claims to be.
    """
    total = 0
    chunks: list[bytes] = []
    while True:
        chunk = await file.read(_UPLOAD_READ_CHUNK_BYTES)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise UploadTooLargeError("Upload exceeds the per-file or total size limit.")
        chunks.append(chunk)
    return b"".join(chunks)


def _parse_upload(filename: str, content: bytes):
    """Reject unreadable input instead of silently treating broken JSON as prose."""
    suffix = Path(filename).suffix.lower()
    if suffix != ".pdf":
        text = content.decode("utf-8-sig")
        if "\x00" in text:
            raise ValueError("Binary data in a text upload.")
        if suffix == ".json":
            json.loads(text)
        elif suffix == ".jsonl":
            for line in text.splitlines():
                if line.strip():
                    json.loads(line)
        content = text.encode("utf-8")
    doc = load_doc_bytes(filename, content)
    if not has_text(doc.text):
        raise ValueError("No readable text.")
    return doc


async def load_upload_documents(
    files: list[Any] | None, *, max_bytes: int, max_total_bytes: int, max_chars: int
) -> list[Any]:
    """Reject an entire batch if any document cannot be used as evidence."""
    documents = []
    for index, file in enumerate(files or [], start=1):
        content = await _read_with_byte_budget(file, min(max_bytes, max_total_bytes))
        max_total_bytes -= len(content)
        try:
            filename = Path(file.filename.replace("\\", "/")).name
            doc = await run_in_threadpool(_parse_upload, filename, content)
        except Exception as exc:
            raise ValueError(f"File {index} is empty, unreadable or incorrectly formatted.") from exc
        max_chars -= len(doc.text)
        if max_chars < 0:
            raise UploadTooLargeError("Extracted evidence exceeds the total character limit.")
        documents.append(doc)
    return documents
