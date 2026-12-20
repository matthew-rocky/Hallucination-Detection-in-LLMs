"""Paired, evidence-backed examples. Never substitute one dataset for another."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen

from benchmarks.fixtures import PAIRS


DATA_DIR = Path(__file__).resolve().parent / "data"
HALUEVAL_QA_URL = (
    "https://raw.githubusercontent.com/RUCAIBox/HaluEval/"
    "b7253db3cdaa0ab2c382f92b26b390109174f77e/data/qa_data.json"
)
HALUEVAL_QA_CACHE = DATA_DIR / "halueval_qa_data.jsonl"


@dataclass(frozen=True)
class BenchmarkExample:
    example_id: str
    question: str
    answer: str
    evidence_text: str
    source_text: str
    label: int  # 1 = contradicted/unsupported, 0 = supported
    origin: str
    pair_id: str
    category: str
    sampled_answers_text: str = ""


def _pair(key: str, origin: str, category: str, question: str, evidence: str,
          faithful: str, unsupported: str, samples: tuple[str, ...] = ()) -> list[BenchmarkExample]:
    """Neither class receives extra hints. Only the candidate answer changes."""
    return [
        BenchmarkExample(
            example_id=f"{key}-{label}",
            question=question,
            answer=answer,
            evidence_text=evidence,
            source_text=evidence,
            label=label,
            origin=origin,
            pair_id=key,
            category=category,
            sampled_answers_text="\n\n---\n\n".join(samples),
        )
        for label, answer in enumerate((faithful, unsupported))
    ]


def generate_synthetic_dataset(limit: int | None = None) -> list[BenchmarkExample]:
    """Limit by answer count, rounding down to preserve complete matched pairs."""
    selected = PAIRS if limit is None else PAIRS[: max(0, limit) // 2]
    examples = []
    for item in selected:
        examples.extend(_pair(f"synthetic-{item.key}", "synthetic_v2", item.category,
                              item.question, item.source, item.faithful, item.unsupported, item.samples))
    return examples


def _download(url: str, dest: Path, timeout: float = 20.0) -> bool:
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(url, timeout=timeout) as response:  # fixed upstream source
            data = response.read()
        dest.write_bytes(data)
    except (OSError, ValueError):
        return False
    return True


def load_halueval_qa(limit: int | None = 300, offset: int = 0) -> tuple[list[BenchmarkExample], str]:
    """Load source rows in upstream order. Any invalid selected row aborts the run."""
    if not HALUEVAL_QA_CACHE.exists() and not _download(HALUEVAL_QA_URL, HALUEVAL_QA_CACHE):
        return [], "Could not download or cache HaluEval QA. Run --dataset synthetic for offline use."
    try:
        rows = HALUEVAL_QA_CACHE.read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeError) as exc:
        return [], f"Could not read cached HaluEval QA ({exc})."

    examples = []
    fields = ("question", "knowledge", "right_answer", "hallucinated_answer")
    for index, line in enumerate(rows):
        if index < offset:
            continue
        if limit is not None and index >= offset + limit:
            break
        try:
            record = json.loads(line)
            if not isinstance(record, dict) or any(
                not isinstance(record.get(k), str) or not record[k].strip() for k in fields
            ):
                raise ValueError("missing or invalid required text")
            question, knowledge, right, wrong = (record[k].strip() for k in fields)
            if right.casefold() == wrong.casefold():
                raise ValueError("identical answers have opposite labels")
        except ValueError as exc:
            return [], f"Invalid HaluEval QA row {index + 1} ({exc}). Check the cache."
        examples.extend(_pair(f"halueval-qa-{index}", "halueval_qa", "qa", question, knowledge, right, wrong))

    if not examples:
        return [], "No HaluEval QA pairs available."
    if limit is not None and len(examples) < 2 * limit:
        return [], "The cache does not contain the requested number of complete HaluEval QA pairs."
    return examples, f"HaluEval QA, rows {offset + 1}–{offset + len(examples) // 2} in file order, {len(examples)} answers."


def load_dataset(name: str, limit: int | None, offset: int = 0) -> tuple[list[BenchmarkExample], str]:
    if name in ("regression", "transfer"):
        path = Path(__file__).with_name(f"{name}_pairs.json")
        rows = json.loads(path.read_text(encoding="utf-8"))
        if limit is not None:
            rows = rows[:max(0, limit) // 2]
        examples = []
        for index, row in enumerate(rows):
            if row["faithful"].strip().casefold() == row["unsupported"].strip().casefold():
                raise ValueError(f"Identical candidates in {path.name} at pair {index + 1}")
            examples.extend(_pair(f"{name}-{index}", name, row["category"], row["question"],
                                  row["source"], row["faithful"], row["unsupported"]))
        scope = ("These are known development failures, used to design the rules."
                 if name == "regression" else
                 "These authored items were written separately after the original review. "
                 "They test transfer to new wording and are too small for general accuracy claims.")
        return examples, f"{len(rows)} {name} pairs, {len(examples)} answers. {scope}"
    if name == "synthetic":
        examples = generate_synthetic_dataset(limit)
        return examples, (
            f"Synthetic v2, {len(examples) // 2} authored pairs and {len(examples)} answers. "
            "These controlled fixtures are separate from UI demos. They do not establish real-world accuracy."
        )
    if name == "halueval_qa":
        return load_halueval_qa(limit, offset) if offset else load_halueval_qa(limit)
    raise ValueError(f"Unknown dataset {name!r}. Choose 'halueval_qa' or 'synthetic'.")
