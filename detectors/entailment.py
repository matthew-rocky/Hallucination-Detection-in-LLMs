"""Optional, pinned cross-encoder for joint premise/hypothesis verification.

Unlike sentence similarity, this model reads the passage and claim together. There
is no remote inference. Only public model assets are downloaded in required mode.
"""
from contextvars import ContextVar
from functools import lru_cache, wraps
from threading import Lock
import os

MODEL = "cross-encoder/nli-MiniLM2-L6-H768"
REVISION = "b95119ce93d3e065de6214e38cd4a97b0f2f2c6d"
_lock = Lock()
_coverage: ContextVar[dict | None] = ContextVar("nli_coverage", default=None)


def track_nli(function):
    """Keep coverage local to a single detector invocation, even in comparison mode."""
    @wraps(function)
    def run(*args, **kwargs):
        token = _coverage.set({"checked": 0, "unchecked": 0})
        try:
            return function(*args, **kwargs)
        finally:
            _coverage.reset(token)
    return run


@lru_cache(maxsize=2)
def _load(mode: str):
    if mode == "off":
        return None
    if mode not in ("required", "cached"):
        raise ValueError("HD_NLI_MODE must be off, cached or required")
    local = mode == "cached" or os.getenv("HD_HF_LOCAL_ONLY") == "1"
    try:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        options = dict(revision=REVISION, local_files_only=local, trust_remote_code=False)
        tokenizer = AutoTokenizer.from_pretrained(MODEL, **options)
        model = AutoModelForSequenceClassification.from_pretrained(
            MODEL, use_safetensors=True, **options
        ).eval()
        labels = [model.config.id2label[i].lower() for i in range(3)]
        if set(labels) != {"contradiction", "neutral", "entailment"}:
            raise ValueError("Unrecognized entailment labels")
        return tokenizer, model, labels
    except (ImportError, OSError, ValueError, RuntimeError):
        if mode == "required":
            raise
        return None


def get_model():
    with _lock:
        return _load(os.getenv("HD_NLI_MODE", "off").lower())


def backend_name() -> str:
    if get_model() is None:
        return "rules"
    return f"{MODEL}@{REVISION}"


def backend_metadata() -> dict:
    name = backend_name()
    counts = _coverage.get()
    if not counts or name == "rules":
        return {"nli_backend": name}
    if not counts["checked"]:
        name = "rules (NLI not run)"
    elif counts["unchecked"]:
        name += " (partial)"
    return {"nli_backend": name, "nli_coverage": counts.copy()}


def predict(premises: list[str], hypothesis: str) -> list[dict[str, float] | None]:
    """A missing row denotes an overlong pair. An empty list denotes disabled NLI."""
    bundle = get_model()
    if not bundle or not premises:
        return []
    import torch

    tokenizer, model, labels = bundle
    pairs = tokenizer(premises, [hypothesis] * len(premises), padding=False,
                      truncation=False, verbose=False)
    limit = min(512, tokenizer.model_max_length)
    indices = [i for i, ids in enumerate(pairs["input_ids"]) if len(ids) <= limit]
    rows = [None] * len(premises)
    if not indices:
        return rows
    batch = tokenizer.pad([{k: values[i] for k, values in pairs.items()} for i in indices],
                          padding=True, return_tensors="pt", verbose=False)
    with torch.inference_mode():
        probabilities = model(**batch).logits.softmax(dim=-1).tolist()
    for i, row in zip(indices, probabilities, strict=True):
        rows[i] = dict(zip(labels, row, strict=True))
    return rows


def review_hits(hits: list[dict], hypothesis: str) -> None:
    """Apply conservative NLI vetoes or corroboration to the top retrieved passages."""
    if not hits or not hypothesis.strip():
        return
    rows = predict([h["text"] for h in hits], hypothesis)
    if not rows:
        return
    counts = _coverage.get()
    for hit, row in zip(hits, rows, strict=True):
        if counts is not None:
            counts["unchecked" if row is None else "checked"] += 1
        if row is None:
            hit["nli_skipped"] = "pair_too_long"
            if not hit["decisive_contradiction"]:
                hit.update(grounding_status="insufficient evidence", support_type="none",
                           reason="The untruncated passage and claim exceed the model context.")
            continue
        hit["nli"] = {k: round(v, 4) for k, v in row.items()}
        if hit["decisive_contradiction"]:
            continue
        if row["contradiction"] >= 0.90 and hit["combined_support"] >= 0.20:
            hit.update(grounding_status="contradicted", support_type="contradicted",
                       contradiction_cues=["cross-encoder contradiction"],
                       reason="The entailment model found a conflicting passage.",
                       decisive_contradiction=True)
        elif row["neutral"] >= 0.90 and hit["grounding_status"] != "contradicted":
            hit.update(grounding_status="insufficient evidence", support_type="none",
                       reason="The entailment model found the passage inconclusive.")
        elif row["entailment"] >= 0.95 and not hit["contradiction_cues"]:
            hit.update(grounding_status="supported", support_type="entailment",
                       reason="The entailment model found support in this passage.")
