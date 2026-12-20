<div align="center">

# Hallucination Detection in LLMs

**Compare eight ways to check an answer. Inspect each claim, the retrieved evidence and the reason for its risk score.**

[![CI](https://github.com/matthew-rocky/Hallucination-Detection-in-LLMs/actions/workflows/ci.yml/badge.svg)](https://github.com/matthew-rocky/Hallucination-Detection-in-LLMs/actions/workflows/ci.yml)
[![Live demo](https://img.shields.io/badge/Try_the_dashboard-007f76?logo=vercel)](https://hallucination-detection-in-ll-ms.vercel.app/)
[![Research report](https://img.shields.io/badge/Read_the_paper-PDF-b83a4b)](./Report/Report%20-%20A%20Systematization%20of%20Hallucination%20Detection%20in%20Large%20Language%20Models.pdf)
[![License](https://img.shields.io/badge/License-MIT-465774)](LICENSE)

<img src="assets/dashboard-preview.png" alt="Hallucination detection dashboard with a risk score and evidence inspection" width="900" />

</div>

## Try a claim

In **Retrieval-Grounded Checker**, enter the following text and run the check. Change only the city in the answer and run it again.

| Field | Value |
|---|---|
| Question | What is the capital of Canada? |
| Answer | Toronto is the capital of Canada. |
| Evidence | Ottawa is the capital city of Canada. |

In a local API run with the default rules and MiniLM embeddings, the Toronto answer scored **94/100 risk**. Replacing Toronto with Ottawa gave **10/100**. The wording overlaps in both cases. The city determines which answer the evidence supports.

The dashboard checks a claim against the supplied material. An incomplete source can make a true statement look unsupported. A mistaken source can support a false statement. Inspect the cited passage before relying on a result.

## Read the evidence

| Workflow | What it measures | Main limitation |
|---|---|---|
| Internal-Signal Baseline | Token uncertainty from a local causal language model | A proxy model cannot recover the original generator’s probabilities. |
| SEP-Inspired Internal Signal | Hidden-state features, optional probe and agreement across supplied samples | Single-answer runs lack a comparison sample. Several answers can share a mistake. |
| Source-Grounded Consistency | Claim support in a supplied passage | Relevant text may still leave the claim unresolved. |
| Retrieval-Grounded Checker | Claims matched to retrieved passages and uploaded documents | Retrieval can miss the decisive passage. |
| RAG Grounded Check | Evidence support after retrieval | Checks a supplied answer. It does not regenerate the answer. |
| Verification-Based Workflow | Targeted verification of individual facts | Fact extraction can miss qualifications. |
| CoVe-Style Verification | Claim-specific questions, evidence and revision | A simplified local adaptation of the verification workflow. |
| CRITIC-lite Tool Check | Local evidence checks and proposed corrections | No general-purpose live fact checking. |

The grounded workflows share components, so agreement among them can reflect the same underlying check. The detector reports the active backend, coverage and limitations. Risk is a **0–100 review score**. Low covers scores through 33, Medium covers scores above 33 through 66, and High covers scores above 66. Unavailable results have no score and do not enter averages. Confidence stays unavailable unless a matching empirical profile passes validation.

## What the benchmark shows

| Evaluation | Scope | Result with the default rules |
|---|---|---|
| [Regression checks](benchmarks/results/regression_results.md) | 40 known development pairs | All six grounded workflows flagged 40 of 40 unsupported answers and cleared 40 of 40 supported answers. |
| [New wording](benchmarks/results/transfer_results.md) | 18 new pairs with equal word counts | Source-Grounded caught 1 of 18 unsupported answers with 2 false alarms. |
| [Synthetic v2](benchmarks/results/synthetic_results.md) | 24 matched pairs, separate from demo cases | Verification-Based caught 11 of 24 unsupported answers with 9 false alarms. |
| [HaluEval QA development](benchmarks/results/halueval_qa_results.md) | 300 pairs, rows 1–300 | CRITIC-lite had the highest detector accuracy at 57.5%. |
| [HaluEval QA holdout](benchmarks/results/halueval_holdout.md) | 100 different pairs, rows 301–400 | Verification-Based led at 63.0% accuracy. It missed 61 of 100 unsupported answers. |

These numbers use a fixed experiment cutoff of 50. A punctuation-only control reached 95.5% on the HaluEval holdout. The two answer classes often differ in style, which limits what high scores on that dataset establish about reasoning.

[Compare the same checker with and without an entailment model](benchmarks/README.md) · [Inspect every score](benchmarks/results/) · [Read the paired examples](benchmarks/fixtures.py)

On the 200 held-out answers, the optional entailment model increased **Source-Grounded accuracy from 58% to 70%**. It detected 67 of 100 unsupported answers, up from 27, while false alarms rose from 11 to 27. The paired comparison includes runtime and model identifiers.

The [original research report](./Report/Report%20-%20A%20Systematization%20of%20Hallucination%20Detection%20in%20Large%20Language%20Models.pdf) reports 90.5% accuracy for Source-Grounded Consistency on a separate 200-case study. Its original case-level records are absent from this repository, so the current harness cannot reproduce that number. The previous 65-example demo benchmark was retired because demo intent and labels conflicted.

## Run locally

The tested setup uses Python 3.11, Node.js 24 and npm. Use an isolated Python environment. The first model run may download weights.

```bash
git clone https://github.com/matthew-rocky/Hallucination-Detection-in-LLMs.git
cd Hallucination-Detection-in-LLMs
python -m venv .venv
```

Activate with `source .venv/bin/activate` on macOS or Linux, or `.\.venv\Scripts\Activate.ps1` in PowerShell. Then run the following commands from the repository root.

```bash
python -m pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
npm --prefix frontend ci
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

In another terminal at the repository root, run `npm --prefix frontend run dev`. Open [the dashboard](http://localhost:3000) or [the API reference](http://127.0.0.1:8000/docs). Windows users can also use [START_FULLSTACK.bat](START_FULLSTACK.bat) after installing dependencies. The earlier Streamlit interface remains available through `python -m streamlit run app.py`.

### API example

With the API running, save this as a Python script or paste it into a Python console.

```python
import httpx

response = httpx.post(
    "http://127.0.0.1:8000/api/analyze",
    json={
        "mode": "quick",
        "selected_methods": ["Retrieval-Grounded Checker"],
        "question": "What is the capital of Canada?",
        "answer": "Toronto is the capital of Canada.",
        "evidence_text": "Ottawa is the capital city of Canada.",
    },
    timeout=90,
)
response.raise_for_status()
result = response.json()["results"][0]
print(result["risk_score"], result["claim_findings"])
```

Use `GET /api/methods` and `GET /api/fields` for required inputs, `GET /api/samples` and `GET /api/sample-pairs` for demos, and `GET /health` for service status. Use `POST /api/upload-analyze` for multipart requests. Send a JSON-encoded array in `selected_methods` and repeat the `files` field for each document.

### Data handling and deployment

- The public dashboard sends submitted text and documents to its hosted backend. Use a local instance for sensitive material. Files can contain hidden personal information.
- Both API routes accept up to 8,000 combined text characters. SEP accepts up to 16 alternatives. Upload-aware methods can use files as evidence without pasted text.
- The API accepts TXT, Markdown, JSON, JSONL and text-bearing PDFs. Limits are five files, 2 MiB each, 5 MiB combined and 100,000 extracted characters. Image-only PDFs need text extraction first.
- The dashboard keeps up to 20 runs in memory. Reports can include the original question, answer and evidence excerpts. The JSON export includes input sizes and SHA-256 digests where available. Review exports before sharing.
- The Docker image serves the API on port 7860. Set `NEXT_PUBLIC_API_BASE_URL` before building the dashboard for a hosted API. Check allowed origins in [backend/main.py](backend/main.py). Deploy the API and dashboard separately and verify both after a release.
- The demo has per-client rate limits. A public service with sensitive data would also need authentication, retention controls, workload isolation and independently measured reliability.

### Configuration

| Variable | Purpose |
|---|---|
| `HD_NLI_MODE` | `off` uses rules, `cached` uses the pinned local entailment model when present, and `required` requires the model. See the [comparison and setup](benchmarks/README.md). |
| `HD_HF_LOCAL_ONLY=1` | Use locally cached model assets. Preload weights before disconnecting. |
| `HD_CALIBRATION_PATH` | Optional path to a validated reliability profile. Leave unset for new domains. |
| `HD_INTERNAL_MODEL` | Causal model for internal-signal workflows. Defaults to DistilGPT2. |
| `HD_INTERNAL_LAYERS` | Hidden-state layer selection, default `-1,-3,-5`. |
| `HD_INTERNAL_PROBE_PATH` | Optional trusted local probe bundle. |

## Test and contribute

```bash
python -m unittest discover -s tests -v
npm --prefix frontend test
npm --prefix frontend run build
python -m benchmarks.run_benchmark --dataset synthetic --output artifacts/synthetic.json
```

CI also launches FastAPI and Next.js in Chromium, checks sample switching and claim counts, and runs real CPU inference with the pinned entailment checkpoint. For a detector change, add a pair containing a supported answer and a plausible near miss. Include the evidence, expected verdict, affected methods and a test. Report regressions and false alarms alongside improvements. Keep new evaluation cases separate from the examples used to tune a rule.

**Matthew Rocky** · Systems Science and Engineering, Interdisciplinary AI · University of Ottawa  
[GitHub](https://github.com/matthew-rocky) · [LinkedIn](https://www.linkedin.com/in/matthew-rocky/) · [MIT license](LICENSE)
