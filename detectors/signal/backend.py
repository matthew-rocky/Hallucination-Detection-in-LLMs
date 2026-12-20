"""HF model/tokenizer loading and hidden-state feature extraction mechanics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from utils.text_utils import safe_text
from utils.model_versions import DISTILGPT2_REVISION


@dataclass(slots=True)
class SignalBackend:
    tokenizer: Any | None
    model: Any | None
    device: str
    python_executable: str
    torch_installed: bool
    torch_version: str | None
    has_transformers: bool
    transformers_version: str | None
    backend_available: bool
    backend_status: str
    backend_status_label: str
    backend_error: str | None
    model_name: str
    local_files_only: bool

def _import_transformers() -> tuple[Any, Any, Any]:
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    return transformers, AutoModelForCausalLM, AutoTokenizer

def _layer_indices(layer_spec: str, hidden_count: int) -> list[int]:
    max_index = hidden_count - 1
    resolved: list[int] = []
    for raw_part in layer_spec.split(","):
        part = raw_part.strip()
        if not part:
            continue
        index = int(part)
        if index < 0:
            index = hidden_count + index
        index = max(1, min(max_index, index))
        if index not in resolved:
            resolved.append(index)
    return resolved or [max_index]

def _cosine_drift(vectors: np.ndarray) -> float:
    if len(vectors) < 2:
        return 0.0
    left = vectors[:-1]
    right = vectors[1:]
    left_norm = np.linalg.norm(left, axis=1, keepdims=True)
    right_norm = np.linalg.norm(right, axis=1, keepdims=True)
    normalized_left = np.divide(left, np.clip(left_norm, 1e-12, None))
    normalized_right = np.divide(right, np.clip(right_norm, 1e-12, None))
    cosine = np.sum(normalized_left * normalized_right, axis=1)
    return float(np.mean(1.0 - cosine))

def _centroid_spread(centroids: list[np.ndarray]) -> float:
    if len(centroids) < 2:
        return 0.0
    distances: list[float] = []
    for left_index in range(len(centroids)):
        for right_index in range(left_index + 1, len(centroids)):
            left = centroids[left_index]
            right = centroids[right_index]
            left = left / max(np.linalg.norm(left), 1e-12)
            right = right / max(np.linalg.norm(right), 1e-12)
            distances.append(float(1.0 - np.dot(left, right)))
    return float(np.mean(distances)) if distances else 0.0

def _hidden_features(hidden_states: tuple[Any, ...], answer_start: int, layer_spec: str) -> dict[str, float | list[int]]:
    selected_layers = _layer_indices(layer_spec, len(hidden_states))
    mean_norms: list[float] = []
    variances: list[float] = []
    drifts: list[float] = []
    centroids: list[np.ndarray] = []

    for layer_index in selected_layers:
        layer_tensor = hidden_states[layer_index][0, answer_start:, :].detach().cpu().numpy()
        if layer_tensor.size == 0:
            continue
        token_norms = np.linalg.norm(layer_tensor, axis=1)
        mean_norms.append(float(np.mean(token_norms)))
        variances.append(float(np.var(token_norms)))
        drifts.append(_cosine_drift(layer_tensor))
        centroids.append(np.mean(layer_tensor, axis=0))

    return {
        "selected_layers": selected_layers,
        "hidden_norm_mean": float(np.mean(mean_norms)) if mean_norms else 0.0,
        "hidden_norm_var": float(np.mean(variances)) if variances else 0.0,
        "hidden_drift_mean": float(np.mean(drifts)) if drifts else 0.0,
        "layer_centroid_dispersion": _centroid_spread(centroids),
    }

def _prepare_model_inputs(tokenizer: Any, question: str, answer: str, config: SignalConfig) -> tuple[list[int], list[int], dict[str, int]]:
    prompt_text = f"Question: {safe_text(question)}\nAnswer:" if safe_text(question) else "Answer:"
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    answer_ids = tokenizer.encode(" " + safe_text(answer), add_special_tokens=False)
    if not answer_ids:
        raise ValueError("The answer could not be tokenized into any model tokens.")

    # A causal model requires a preceding prompt position to score the first answer token.
    if not prompt_ids or config.max_total_tokens < 2 or config.max_answer_tokens < 1:
        raise ValueError("The token budget must include both prompt and answer tokens.")
    original_prompt, original_answer = len(prompt_ids), len(answer_ids)
    answer_ids = answer_ids[: min(config.max_answer_tokens, config.max_total_tokens - 1)]
    prompt_ids = prompt_ids[-(config.max_total_tokens - len(answer_ids)):]
    return prompt_ids, answer_ids, {
        "prompt_tokens_truncated": original_prompt - len(prompt_ids),
        "answer_tokens_truncated": original_answer - len(answer_ids),
        "answer_tokens_scored": len(answer_ids),
    }


def run_forward_pass(*, backend: SignalBackend, question: str, answer: str, config: SignalConfig) -> dict[str, Any]:
    """Run one teacher-forced forward pass and compute token/hidden-state features."""
    import torch

    tokenizer = backend.tokenizer
    model = backend.model
    prompt_ids, answer_ids, coverage = _prepare_model_inputs(tokenizer, question, answer, config)
    input_ids = prompt_ids + answer_ids
    answer_start = len(prompt_ids)

    tensor = torch.tensor([input_ids], dtype=torch.long, device=backend.device)
    with torch.no_grad():
        outputs = model(input_ids=tensor, output_hidden_states=True)

    shift_logits = outputs.logits[:, :-1, :]
    shift_labels = tensor[:, 1:]
    answer_slice_start = max(answer_start - 1, 0)
    answer_slice_end = answer_slice_start + len(answer_ids)
    answer_logits = shift_logits[:, answer_slice_start:answer_slice_end, :]
    answer_labels = shift_labels[:, answer_slice_start:answer_slice_end]

    log_probs = torch.log_softmax(answer_logits, dim=-1)
    probabilities = torch.exp(log_probs)
    token_log_probs = log_probs.gather(-1, answer_labels.unsqueeze(-1)).squeeze(-1)
    token_probabilities = torch.exp(token_log_probs)
    entropy = -(probabilities * log_probs).sum(dim=-1)
    top_two = torch.topk(probabilities, k=2, dim=-1).values
    top2_margin = top_two[..., 0] - top_two[..., 1]

    hidden_features = _hidden_features(outputs.hidden_states, answer_start, config.layer_spec)
    token_strings = tokenizer.convert_ids_to_tokens(answer_ids)

    features = {
        "mean_negative_log_prob": float((-token_log_probs).mean().item()),
        "token_log_prob_std": float(token_log_probs.std(unbiased=False).item()),
        "entropy_mean": float(entropy.mean().item()),
        "entropy_std": float(entropy.std(unbiased=False).item()),
        "mean_token_probability": float(token_probabilities.mean().item()),
        "top2_margin_mean": float(top2_margin.mean().item()),
        "num_answer_tokens": float(len(answer_ids)),
        **hidden_features,
    }
    return {
        "features": features,
        "tokens": token_strings,
        "token_coverage": coverage,
        "answer_token_count": len(answer_ids),
    }


def load_tokenizer_and_model(
    *,
    model_name: str,
    local_files_only: bool,
    torch_module: Any,
    auto_model_cls: Any,
    auto_tokenizer_cls: Any,
    preferred_device: str,
) -> tuple[Any, Any, str]:
    """Instantiate the tokenizer/model pair and place it on a device. Raises on failure."""
    options = {"revision": DISTILGPT2_REVISION} if model_name == "distilgpt2" else {}
    tokenizer = auto_tokenizer_cls.from_pretrained(model_name, local_files_only=local_files_only, **options)
    model = auto_model_cls.from_pretrained(model_name, local_files_only=local_files_only, **options)
    if getattr(tokenizer, "pad_token", None) is None and getattr(tokenizer, "eos_token", None) is not None:
        tokenizer.pad_token = tokenizer.eos_token

    device = preferred_device
    if preferred_device == "cuda":
        try:
            model.to("cuda")
        except Exception:
            device = "cpu"
            model.to("cpu")
    else:
        model.to("cpu")
    model.eval()
    return tokenizer, model, device
