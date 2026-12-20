# Evaluation protocol

The unit of comparison is a pair. The question and evidence stay fixed while a supported answer and an unsupported answer compete against the same threshold. Every method sees the same examples. The runners receive only their permitted inputs. An unsupported answer has label 1. At a risk score of **50 or above**, the experiment flags the answer for review.

## What a neural verifier changes

The following comparison holds the Source-Grounded Consistency workflow, input order and retrieval model fixed. Each run used a CPU, two compute threads and the same GitHub Actions runner. Median latency measures one scored answer after warmup. It excludes startup, downloads, network calls and UI rendering.

| Paired data | Verifier | Unsupported caught | False alarms | Accuracy | Median latency |
|---|---|---:|---:|---:|---:|
| New wording | Rules | 1/18 | 2/18 | 47.2% | 23 ms |
| New wording | Rules + NLI | 10/18 | 7/18 | 58.3% | 60 ms |
| Synthetic v2 | Rules | 9/24 | 8/24 | 52.1% | 24 ms |
| Synthetic v2 | Rules + NLI | 16/24 | 12/24 | 58.3% | 63 ms |
| HaluEval QA rows 301–400 | Rules | 27/100 | 11/100 | 58.0% | 46 ms |
| HaluEval QA rows 301–400 | Rules + NLI | 67/100 | 27/100 | 70.0% | 173 ms |

The neural verifier found more unsupported answers in every set. On HaluEval QA, it caught 40 additional unsupported answers at the cost of 16 more false alarms per 200 answers. In the new wording set, it caught 5 of 6 incorrect paraphrases, 3 of 6 role reversals and 2 of 6 weekday errors. It also flagged 4 of the 6 correct weekday answers. Treat dates, role assignments, arithmetic and multi-step answers as cases for human review.

[Scores, confusion matrices and runtime details](results/nli_comparison.json) · [Original CI run](https://github.com/matthew-rocky/Hallucination-Detection-in-LLMs/actions/runs/50653748823) · [Verifier code](../detectors/entailment.py)

The natural language inference (NLI) model reads each premise and hypothesis together. The rules still apply. A high-confidence contradiction can raise risk, a neutral passage can lose support, and entailment can corroborate a claim. Very long pairs are marked unchecked. A result with incomplete model coverage receives no calibrated confidence. The pinned checkpoint is `cross-encoder/nli-MiniLM2-L6-H768` at `b95119ce93d3e065de6214e38cd4a97b0f2f2c6d`. The local Python default is rules only. Enable NLI explicitly when its additional false alarms and latency are acceptable.

Run these commands from the project root after installing the dependencies. In PowerShell, use `$env:HD_NLI_MODE="required"` in place of `export HD_NLI_MODE=required`.

```bash
export HD_NLI_MODE=required
python -m benchmarks.check_nli
python -m benchmarks.compare_nli --include-external
```

The comparison runs both modes in one process. Omit `--include-external` to skip HaluEval. To build the API with the verifier already cached, use `docker build --build-arg WITH_NLI=1 -t hallucination-api .`. The image uses cached mode by default. Set `HD_NLI_MODE=required` at runtime to fail if the model cannot be loaded. Keep `HD_CALIBRATION_PATH` unset for this configuration until you fit and test a matching profile.

## Reproduce the rules runs

Use a fresh shell with `HD_NLI_MODE=off` and no calibration profile. The benchmark fails explicitly if a requested dataset or split is unavailable. The output path determines the names of the JSON summary and its Markdown companion. The separate JSONL contains per-method observations.

```bash
python -m benchmarks.run_benchmark --dataset regression --methods grounded --output artifacts/regression.json
python -m benchmarks.run_benchmark --dataset transfer --methods grounded --output artifacts/transfer.json
python -m benchmarks.run_benchmark --dataset synthetic --output artifacts/synthetic.json
python -m benchmarks.run_benchmark --dataset halueval_qa --limit 300 --output artifacts/development.json --predictions artifacts/development.jsonl
python -m benchmarks.calibrate artifacts/development.jsonl --dataset "HaluEval QA b7253db, rows 1-300" --output artifacts/calibration.json
```

Set `HD_CALIBRATION_PATH=artifacts/calibration.json` in your shell before running the separate evaluation. In PowerShell use `$env:HD_CALIBRATION_PATH="artifacts/calibration.json"`. For Bash use `export HD_CALIBRATION_PATH=artifacts/calibration.json`.

```bash
python -m benchmarks.run_benchmark --dataset halueval_qa --offset 300 --limit 100 --output artifacts/holdout.json --predictions artifacts/holdout.jsonl
python -m benchmarks.publish_scores artifacts/holdout.json artifacts/holdout.jsonl
python -m unittest discover -s tests -p test_published_results.py -v
```

For HaluEval, `--limit` and `--offset` count upstream rows. Each row supplies two answers. For authored sets, `--limit` counts answers and rounds down to whole pairs. The source is [HaluEval QA at b7253db](https://github.com/RUCAIBox/HaluEval/blob/b7253db3cdaa0ab2c382f92b26b390109174f77e/data/qa_data.json). The cache lives under `benchmarks/data/`. Compare the normalized example SHA-256 with the published value before comparing outcomes. Remove a stale local cache if the digest differs.

## How to read the records

- [Regression](regression_pairs.json) contains the 40 pairs used in developing the rules. These are known failures. A perfect score here says only that the fixes still work on those cases.
- [Transfer](transfer_pairs.json) contains 18 separately authored pairs about roles, weekdays and paraphrases. Both candidates have equal word counts. This small set was scored after the original rules were written.
- [Synthetic v2](fixtures.py) contains 24 authored pairs with matching length and punctuation. Eight answers have additional SEP samples. These examples and the transfer set are generated fixtures, without independent human adjudication.
- The HaluEval development and holdout rows use different questions and evidence. The recorded order is deterministic. The holdout remains susceptible to the same style biases as the development data. None of these checks establishes performance on live model traffic.
- [Result files](results/) include actual backend counts, model snapshots, package versions, runtime, unavailable results and errors. Each `.scores.json` file aligns example IDs, labels, scores and optional confidence by array index. These files omit raw HaluEval text. The aggregate checks recompute the reported confusion matrices, precision, recall, F1, accuracy, AUROC and confidence Brier scores.
- Accuracy and F1 use scored answers. The paired metric requires both labels in a pair to be classified correctly. A threshold sweep in the JSON is exploratory. The headline table always uses the prespecified cutoff. Punctuation, length, missing-token overlap and flag-everything controls expose shortcuts.
- The original 200-case paper evaluation is a separate study. Reproduction would require the original inputs, labels, decisions and scoring configuration. No generated examples stand in for those missing records.

## What confidence means

The optional [profile](results/calibration_example.json) estimates how often a **Low vs Medium/High** decision is correct for a given method, backend and risk band. Its boundary is 33, distinct from the experiment’s cutoff of 50. Pair IDs assign approximately two thirds of development pairs to fitting and one third to internal validation. Each estimate uses add-one smoothing and requires at least 25 fitting observations and 10 validation observations. Its validation Brier score must be no worse than the constant fitting-set estimate. Unknown settings and unvalidated bands abstain.

The [holdout table](results/halueval_holdout.md) reports coverage with the Brier score. Verification-Based returned an estimate on just 38 of 200 answers. A score measured on that subset cannot establish the reliability of the other 162 answers. The profile is an experiment on one distribution. Leave it off for unrelated data, model revisions and new domains.

## Additional research tools

For a custom probe, provide a JSONL file with `question`, `answer`, integer `label` and optional `sampled_answers_text`. Keep all training pairs separate from evaluation. Load only locally trusted saved probes or indexes.

```bash
python -m scripts.export_internal_probe_features --input-jsonl data/probe_train.jsonl --output-jsonl artifacts/features.jsonl
python -m scripts.train_internal_probe --feature-jsonl artifacts/features.jsonl --output artifacts/internal_probe.pkl
python -m scripts.build_retrieval_index --evidence-file path/to/evidence.txt --output artifacts/retrieval_index.pkl --backend tfidf
```
