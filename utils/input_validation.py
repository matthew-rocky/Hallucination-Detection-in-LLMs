"""Shared detector input rules, independent of widget state and HTTP requests."""

from collections.abc import Mapping, Sequence

from ui.method_descriptions import method_meta, methods_requiring, visible_fields_for
from utils.text_utils import has_text


def validate_analysis_payload(
    selected_methods: list[str],
    payload: Mapping[str, str],
    uploaded_documents: Sequence[object] | None = None,
) -> list[str]:
    """Accept a file in place of pasted evidence only when every consumer supports it."""
    if not selected_methods:
        return ["Select at least one method before running the analysis."]

    errors = []
    if not has_text(payload.get("answer", "")):
        errors.append("An LLM answer is required before the analysis can run.")

    visible = set(visible_fields_for(selected_methods))
    if "source_text" in visible and not has_text(payload.get("source_text", "")):
        errors.append("Source text is required for the selected source-grounded method.")

    if "evidence_text" in visible and not has_text(payload.get("evidence_text", "")):
        consumers = methods_requiring(selected_methods, "evidence_text")
        if not uploaded_documents or any(not method_meta(name).get("supports_uploads") for name in consumers):
            errors.append("Evidence text is required for the selected grounded or verification methods.")
    return errors
