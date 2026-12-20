"""Optional, pinned cross-encoder for joint premise/hypothesis verification.

Unlike sentence similarity, this model reads the passage and claim together. There
is no remote inference. Only public model assets are downloaded in required mode.
"""
from functools import lru_cache
from threading import Lock
import os

MODEL = "cross-encoder/nli-MiniLM2-L6-H768"
REVISION = "b95119ce93d3e065de6214e38cd4a97b0f2f2c6d"
_lock = Lock()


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


def predict(premises: list[str], hypothesis: str) -> list[dict[str, float]]:
    """One batch per claim. Do not use a silently truncated input as evidence."""
    bundle = get_model()
    if not bundle or not premises:
        return []
    import torch

    tokenizer, model, labels = bundle
    pairs = tokenizer(premises, [hypothesis] * len(premises), padding=True,
                      truncation=False, return_tensors="pt", verbose=False)
    if pairs["input_ids"].shape[1] > 512:
        return []
    with torch.inference_mode():
        probabilities = model(**pairs).logits.softmax(dim=-1).tolist()
    return [dict(zip(labels, row)) for row in probabilities]


def review_hits(hits: list[dict], hypothesis: str) -> None:
    """Apply conservative NLI vetoes or corroboration to the top retrieved passages."""
    if not hits or not hypothesis.strip():
        return
    candidates = hits[:4]
    rows = predict([h["text"] for h in candidates], hypothesis)
    for hit, row in zip(candidates, rows):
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
