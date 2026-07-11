"""Dataset loaders for the benchmark harness.

Two sources are supported:

- ``halueval_qa``: the QA subset of HaluEval (RUCAIBox/HaluEval), downloaded from the official
  GitHub repository on first use and cached under ``benchmarks/data/``.
- ``synthetic``: a built-in perturbation dataset generated from ``data/sample_cases.py`` by
  programmatically swapping entities, numbers, dates, and polarity in the answer text to create
  labeled hallucinated variants alongside the original faithful answers.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from data.sample_cases import SAMPLE_CASES


DATA_DIR = Path(__file__).resolve().parent / "data"
HALUEVAL_QA_URL = "https://raw.githubusercontent.com/RUCAIBox/HaluEval/main/data/qa_data.json"
HALUEVAL_QA_CACHE = DATA_DIR / "halueval_qa_data.jsonl"


@dataclass
class BenchmarkExample:
    """One labeled (question, answer, evidence) triple for benchmark evaluation."""

    example_id: str
    question: str
    answer: str
    evidence_text: str
    source_text: str
    label: int  # 1 = hallucinated/unsupported, 0 = faithful/supported
    origin: str
    perturbation: str = field(default="")


def _download(url: str, dest: Path, timeout: float = 20.0) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urlopen(url, timeout=timeout) as response:  # noqa: S310 - fixed, trusted GitHub raw URL
            data = response.read()
    except (URLError, OSError, ValueError):
        return False
    dest.write_bytes(data)
    return True


def load_halueval_qa(limit: int | None = 300) -> tuple[list[BenchmarkExample], str]:
    """Load (a subset of) the HaluEval QA dataset, downloading and caching it on first use.

    Returns ``(examples, message)``. If the dataset cannot be fetched or parsed, ``examples`` is
    empty and ``message`` explains why, so callers can fall back to the synthetic dataset.
    """
    if not HALUEVAL_QA_CACHE.exists():
        if not _download(HALUEVAL_QA_URL, HALUEVAL_QA_CACHE):
            return [], (
                "Could not download HaluEval qa_data.json from GitHub (offline or blocked)."
            )

    try:
        lines = HALUEVAL_QA_CACHE.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        return [], f"Could not read cached HaluEval file ({exc})."

    rows = [line for line in lines if line.strip()]
    if limit is not None:
        rows = rows[: max(0, limit)]

    examples: list[BenchmarkExample] = []
    for index, line in enumerate(rows):
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        question = str(record.get("question", "")).strip()
        knowledge = str(record.get("knowledge", "")).strip()
        right_answer = str(record.get("right_answer", "")).strip()
        hallucinated_answer = str(record.get("hallucinated_answer", "")).strip()
        if not (question and knowledge and right_answer and hallucinated_answer):
            continue
        examples.append(
            BenchmarkExample(
                example_id=f"halueval-qa-{index}-faithful",
                question=question,
                answer=right_answer,
                evidence_text=knowledge,
                source_text=knowledge,
                label=0,
                origin="halueval_qa",
            )
        )
        examples.append(
            BenchmarkExample(
                example_id=f"halueval-qa-{index}-hallucinated",
                question=question,
                answer=hallucinated_answer,
                evidence_text=knowledge,
                source_text=knowledge,
                label=1,
                origin="halueval_qa",
            )
        )

    if not examples:
        return [], "HaluEval qa_data.json was downloaded but contained no usable rows."
    return examples, f"Loaded {len(examples)} labeled examples from HaluEval QA ({len(rows)} source rows)."


# ---------------------------------------------------------------------------
# Synthetic perturbation dataset
# ---------------------------------------------------------------------------

FAKE_ENTITY_POOL = [
    "Marcus Webb",
    "Elena Ruiz",
    "Priya Anand",
    "Johnathan Byrne",
    "Ingrid Solberg",
    "Global Dynamics Corp",
    "Northgate Industries",
    "Ashford Collective",
    "Bellmere Group",
]
_ENTITY_STOPWORDS = {"the", "it", "this", "that", "these", "those", "a", "an"}
CAP_ENTITY_RE = re.compile(r"\b(?:[A-Z]{2,}|[A-Z][a-z]+)(?:\s+(?:[A-Z]{2,}|[A-Z][a-z]+)){0,2}\b")
NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
POLARITY_PAIRS = [
    ("approved", "rejected"),
    ("open", "closed"),
    ("increase", "decrease"),
    ("increased", "decreased"),
    ("free", "paid"),
    ("supports", "opposes"),
    ("confirmed", "denied"),
    ("completed", "cancelled"),
    ("won", "lost"),
    ("successful", "unsuccessful"),
]


def _perturb_number(text: str, rng: random.Random) -> str | None:
    match = NUMBER_RE.search(text)
    if not match:
        return None
    original = match.group(0)
    value = float(original)
    delta = rng.choice([-1, 1]) * max(1, round(abs(value) * 0.4))
    new_value = value + delta
    replacement = str(int(new_value)) if float(original).is_integer() else str(round(new_value, 1))
    if replacement == original:
        replacement = str(int(value) + 7)
    return text[: match.start()] + replacement + text[match.end() :]


def _perturb_year(text: str, rng: random.Random) -> str | None:
    match = YEAR_RE.search(text)
    if not match:
        return None
    original = int(match.group(0))
    offset = rng.choice([-5, -3, -2, 2, 3, 5])
    return text[: match.start()] + str(original + offset) + text[match.end() :]


def _perturb_entity(text: str, rng: random.Random) -> str | None:
    matches = [m for m in CAP_ENTITY_RE.finditer(text) if m.group(0).lower() not in _ENTITY_STOPWORDS]
    if not matches:
        return None
    match = rng.choice(matches)
    original = match.group(0)
    candidates = [name for name in FAKE_ENTITY_POOL if name.lower() != original.lower()]
    replacement = rng.choice(candidates)
    return text[: match.start()] + replacement + text[match.end() :]


def _perturb_polarity(text: str, rng: random.Random) -> str | None:
    for left, right in POLARITY_PAIRS:
        if re.search(rf"\b{re.escape(left)}\b", text, flags=re.IGNORECASE):
            return re.sub(rf"\b{re.escape(left)}\b", right, text, count=1, flags=re.IGNORECASE)
        if re.search(rf"\b{re.escape(right)}\b", text, flags=re.IGNORECASE):
            return re.sub(rf"\b{re.escape(right)}\b", left, text, count=1, flags=re.IGNORECASE)
    return None


PERTURBATIONS = {
    "number_swap": _perturb_number,
    "date_swap": _perturb_year,
    "entity_swap": _perturb_entity,
    "polarity_flip": _perturb_polarity,
}


def generate_synthetic_dataset(limit: int | None = None) -> list[BenchmarkExample]:
    """Build a labeled hallucination-detection dataset from ``data/sample_cases.py``.

    Each case contributes one faithful example (the original answer, label 0) plus one
    hallucinated example per perturbation strategy that actually applies to it (label 1).
    """
    examples: list[BenchmarkExample] = []
    for case in SAMPLE_CASES:
        question = str(case.get("question", "")).strip()
        answer = str(case.get("answer", "")).strip()
        if not question or not answer:
            continue
        evidence_text = str(case.get("evidence_text", "")).strip()
        source_text = str(case.get("source_text", "")).strip()

        examples.append(
            BenchmarkExample(
                example_id=f"synthetic-{case['id']}-faithful",
                question=question,
                answer=answer,
                evidence_text=evidence_text,
                source_text=source_text,
                label=0,
                origin="synthetic_perturbation",
            )
        )

        for name, perturb in PERTURBATIONS.items():
            rng = random.Random(f"{case['id']}:{name}")
            perturbed = perturb(answer, rng)
            if not perturbed or perturbed.strip() == answer:
                continue
            examples.append(
                BenchmarkExample(
                    example_id=f"synthetic-{case['id']}-{name}",
                    question=question,
                    answer=perturbed,
                    evidence_text=evidence_text,
                    source_text=source_text,
                    label=1,
                    origin="synthetic_perturbation",
                    perturbation=name,
                )
            )

    if limit is not None:
        examples = examples[: max(0, limit)]
    return examples


def load_dataset(name: str, limit: int | None) -> tuple[list[BenchmarkExample], str]:
    """Load a named dataset, falling back to the synthetic set when a remote source is unavailable."""
    if name == "synthetic":
        examples = generate_synthetic_dataset(limit=limit)
        return examples, f"Generated {len(examples)} synthetic perturbation examples from data/sample_cases.py."

    if name == "halueval_qa":
        examples, message = load_halueval_qa(limit=limit)
        if examples:
            return examples, message
        fallback = generate_synthetic_dataset(limit=limit)
        return fallback, (
            f"{message} Falling back to the synthetic perturbation set "
            f"({len(fallback)} examples) so the benchmark can still run offline."
        )

    raise ValueError(f"Unknown dataset '{name}'. Choose 'halueval_qa' or 'synthetic'.")
