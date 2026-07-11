---
title: Hallucination Detection in LLMs
emoji: 🔍
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
---

<div align="center">

# 🧠 Hallucination Detection in LLMs

### A full-stack dashboard for comparing hallucination-detection and verification strategies in large language model outputs

<p>
  <a href="https://github.com/matthew-rocky/Hallucination-Detection-in-LLMs"><img src="https://img.shields.io/badge/GitHub-Repository-181717?style=for-the-badge&logo=github&logoColor=white" /></a>
  <a href="https://github.com/matthew-rocky/Hallucination-Detection-in-LLMs/actions/workflows/ci.yml"><img src="https://github.com/matthew-rocky/Hallucination-Detection-in-LLMs/actions/workflows/ci.yml/badge.svg" /></a>
  <a href="https://hallucination-detection-in-ll-ms.vercel.app/"><img src="https://img.shields.io/badge/Live%20Demo-Online-00C7B7?style=for-the-badge&logo=vercel&logoColor=white" /></a>
  <a href="./Report/Report%20-%20A%20Systematization%20of%20Hallucination%20Detection%20in%20Large%20Language%20Models.pdf"><img src="https://img.shields.io/badge/Research%20Report-PDF-EF4444?style=for-the-badge&logo=adobeacrobatreader&logoColor=white" /></a>
</p>

<p>
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/FastAPI-Backend-009688?style=flat-square&logo=fastapi&logoColor=white" />
  <img src="https://img.shields.io/badge/Next.js-Frontend-000000?style=flat-square&logo=nextdotjs&logoColor=white" />
  <img src="https://img.shields.io/badge/React-UI-61DAFB?style=flat-square&logo=react&logoColor=black" />
  <img src="https://img.shields.io/badge/TypeScript-Type%20Safe-3178C6?style=flat-square&logo=typescript&logoColor=white" />
  <img src="https://img.shields.io/badge/TailwindCSS-Styling-06B6D4?style=flat-square&logo=tailwindcss&logoColor=white" />
  <img src="https://img.shields.io/badge/Streamlit-Legacy%20App-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" />
</p>

<p>
  <b>FastAPI backend</b> · <b>Next.js dashboard</b> · <b>8 detector workflows</b> · <b>RAG grounding</b> · <b>Claim-level evidence</b> · <b>Citations</b> · <b>Report export</b>
</p>

</div>

---

## ✨ Overview

**Hallucination Detection in LLMs** is a local-first, full-stack research dashboard for analyzing whether an LLM answer is likely to be unsupported, contradicted, or unreliable.

The project compares multiple hallucination-detection families under one interface, including internal-signal methods, source-grounded checks, retrieval-grounded checks, RAG-style grounding, verification workflows, CoVe-style verification, and CRITIC-lite tool checking.

It was designed as a companion system for the report:

> **A Systematization of Hallucination Detection in Large Language Models**

The goal is not to claim that one detector is universally best. Instead, the system makes detector behavior visible so users can compare how different evidence assumptions, retrieval paths, and verification strategies change the final risk assessment.

---

## 📄 Research Report

This project is based on the accompanying research report:

**A Systematization of Hallucination Detection in Large Language Models**

The report organizes hallucination-detection methods by detector family, evidence assumptions, and verification strategy, and explains the design motivation behind the dashboard.

<p align="center">
  <a href="./Report/Report%20-%20A%20Systematization%20of%20Hallucination%20Detection%20in%20Large%20Language%20Models.pdf">
    <img src="https://img.shields.io/badge/Read%20Full%20Report-PDF-EF4444?style=for-the-badge&logo=adobeacrobatreader&logoColor=white" />
  </a>
</p>


## 🚀 Live Demo

> **Live demo:** [hallucination-detection-in-ll-ms.vercel.app](https://hallucination-detection-in-ll-ms.vercel.app/)

```md
[🚀 Live Demo](https://hallucination-detection-in-ll-ms.vercel.app/)
```

Note: the backend runs on a free Hugging Face Space, which sleeps after periods of inactivity — the first request may take up to a minute while it wakes up.

---

## 🖼️ Preview

<p align="center">
  <img src="assets/dashboard-preview.png" alt="Hallucination Detection Dashboard Preview" width="900" />
</p>

---

## 🌟 Key Features

| Feature | Description |
|---|---|
| ⚡ **Quick Check Mode** | Run one selected detector on the current answer for a focused hallucination-risk review. |
| 🧪 **Compare Methods Mode** | Run multiple detectors side by side and compare risk scores, confidence, evidence, citations, and traces. |
| 🧠 **Eight Detection Workflows** | Includes internal-signal, SEP-inspired, source-grounded, retrieval-grounded, RAG-style, verification-based, CoVe-style, and CRITIC-lite approaches. |
| 📚 **Local Evidence Pipeline** | Supports evidence ingestion, document chunking, retrieval, citation generation, and claim-level support analysis. |
| 🔎 **Claim-Level Findings** | Breaks answers into claim-like units and labels them as supported, contradicted, weakly supported, or unclear where applicable. |
| 📊 **Risk & Confidence Charts** | Visual comparison of returned detector scores using Recharts. |
| 🧭 **Method Flow Visualization** | Interactive detector pipeline view powered by React Flow. |
| 📁 **Document Upload Support** | Upload local documents as additional grounding evidence for supported detector methods. |
| 🧾 **Markdown / JSON Export** | Generate a structured report from the latest analysis for documentation or review. |
| 🧩 **Fallback-Aware Design** | Keeps the app usable even when optional local ML backends or model weights are unavailable. |
| 🧪 **Regression Tests** | Includes behavior and regression tests for detector outputs, fallback paths, traces, retrieval, and revision quality. |

---

## 🧠 Detector Methods

| # | Method | Family | Main Idea | Input Needs |
|---:|---|---|---|---|
| 1 | 🧬 **Internal-Signal Baseline** | Internal signal | Uses local model uncertainty signals when available, with deterministic fallback behavior. | Question + Answer |
| 2 | 🌀 **SEP-Inspired Internal Signal** | Internal signal / SEP-lite | Compares sampled-answer stability, drift, and uncertainty-inspired features. | Question + Answer + Sampled Answers |
| 3 | 📄 **Source-Grounded Consistency** | Source grounded | Checks whether the answer is supported by a provided source passage. | Answer + Source Text |
| 4 | 🔍 **Retrieval-Grounded Checker** | Retrieval grounded | Retrieves local evidence chunks and checks claims against them with citations. | Answer + Evidence Text / Documents |
| 5 | 🧩 **RAG Grounded Check** | RAG-style grounding | Performs post-hoc grounding of an existing answer against retrieved evidence. | Question + Answer + Evidence |
| 6 | ✅ **Verification-Based Workflow** | Verification | Extracts claims, creates checking questions, retrieves evidence, and aggregates verdicts. | Question + Answer + Evidence |
| 7 | 🔁 **CoVe-Style Verification** | Chain-of-verification inspired | Uses a verify-and-revise workflow to inspect claims and produce a grounded revision when possible. | Question + Answer + Evidence |
| 8 | 🛠️ **CRITIC-lite Tool Check** | Tool-augmented checking | Routes claims through lightweight local tools such as retrieval and numeric checks. | Question + Answer + Evidence |

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[User Input] --> B{Mode}
    B -->|Quick Check| C[Single Detector]
    B -->|Compare Methods| D[Multiple Detectors]

    C --> E[FastAPI Backend]
    D --> E[FastAPI Backend]

    E --> F[Detector Service]
    F --> G[Method Runners]

    G --> H1[Internal Signal]
    G --> H2[Source Grounding]
    G --> H3[Retrieval Grounding]
    G --> H4[Verification Workflow]
    G --> H5[CoVe-Style Check]
    G --> H6[CRITIC-lite Check]

    H2 --> I[Evidence / Source Text]
    H3 --> J[Local Retrieval Index]
    H4 --> J
    H5 --> J
    H6 --> J

    J --> K[Chunks + Similarity + Citations]
    I --> K

    K --> L[Shared Result Schema]
    H1 --> L

    L --> M[Next.js Dashboard]
    M --> N[Risk Cards]
    M --> O[Evidence Panels]
    M --> P[Charts]
    M --> Q[Method Flow]
    M --> R[Markdown / JSON Export]
```

---

## 🧰 Tech Stack

### 🖥️ Frontend

- **Next.js 15**
- **React 19**
- **TypeScript**
- **Tailwind CSS**
- **Framer Motion**
- **Lucide React**
- **Recharts**
- **React Flow** via `@xyflow/react`

### ⚙️ Backend

- **Python**
- **FastAPI**
- **Uvicorn**
- **Pydantic**
- **python-multipart** for uploads

### 🧠 AI / Retrieval / Data

- **Transformers**
- **PyTorch**
- **Sentence Transformers**
- **Scikit-learn**
- **Pandas**
- **NumPy**
- **pypdf**

### 🧪 Legacy / Alternative UI

- **Streamlit** app available through `app.py`

---

## 📂 Project Structure

```text
.
├── app.py                         # Streamlit app entry point
├── backend/                       # FastAPI backend
│   ├── main.py                    # API routes and CORS configuration
│   ├── schemas.py                 # Request/response schemas
│   └── services/                  # Detector service wrapper
├── data/                          # Curated sample cases
├── detectors/                     # Lower-level detector implementations
├── methods/                       # Public method wrappers used by UI/API
├── retrieval/                     # Chunking, embeddings, indexing, search
├── frontend/                      # Next.js dashboard
│   ├── app/                       # App router pages and global CSS
│   ├── components/                # Dashboard UI components
│   └── lib/                       # API client, risk helpers, TypeScript types
├── scripts/                       # Retrieval/probe utility scripts
├── tests/                         # Unit and regression tests
├── ui/                            # Streamlit UI components
├── utils/                         # Grounding, scoring, revision, text helpers
├── Report/                        # Research report PDF
├── requirements.txt               # Python dependencies
├── package.json                   # Root helper scripts
└── START_FULLSTACK.bat            # Windows launcher for backend + frontend
```

---

## ⚡ Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/matthew-rocky/Hallucination-Detection-in-LLMs.git
cd Hallucination-Detection-in-LLMs
```

### 2. Create a Python environment

```bash
python -m venv .venv
```

Activate it:

```bash
# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

### 3. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 4. Install frontend dependencies

```bash
cd frontend
npm install
cd ..
```

### 5. Start the FastAPI backend

```bash
python -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

### 6. Start the Next.js frontend

Open a second terminal:

```bash
cd frontend
npm run dev
```

Then open:

```text
http://localhost:3000
```

---

## 🪟 Windows One-Click Start

On Windows, you can use:

```bat
START_FULLSTACK.bat
```

This launches the FastAPI backend and the Next.js frontend in separate terminals.

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Backend status, method count, and sample count |
| `GET` | `/api/methods` | Detector metadata for the dashboard |
| `GET` | `/api/fields` | Dynamic input field definitions |
| `GET` | `/api/samples` | Curated sample cases |
| `GET` | `/api/sample-pairs` | Low/high sample pairs for detector comparison |
| `POST` | `/api/analyze` | Run selected detector methods |
| `POST` | `/api/upload-analyze` | Run selected methods with uploaded evidence documents |

Example request:

```bash
curl -X POST http://127.0.0.1:8000/api/analyze ^
  -H "Content-Type: application/json" ^
  -d "{\"mode\":\"quick\",\"selected_methods\":[\"Retrieval-Grounded Checker\"],\"question\":\"What is the capital of Canada?\",\"answer\":\"Toronto is the capital of Canada.\",\"evidence_text\":\"Ottawa is the capital city of Canada.\"}"
```

---

## 🧾 Shared Result Schema

Each detector returns a shared result object so the dashboard can compare outputs consistently.

Common fields include:

```text
method_name
family
risk_score
risk_label
confidence
summary
explanation
evidence
citations
claim_findings
intermediate_steps
revised_answer
implementation_status
metadata
```

This makes it possible to compare different detector families even when they rely on different assumptions or evidence sources.

---

## 🧪 Running Tests

```bash
python -m unittest discover -s tests -v
```

The tests cover:

- ✅ Shared result schema behavior
- ✅ Demo method outputs
- ✅ Internal-signal fallback paths
- ✅ Retrieval runtime paths
- ✅ Source-grounded behavior
- ✅ Method trace generation
- ✅ Revision quality
- ✅ Sample case pairs
- ✅ UI method configuration

---

## 📊 Benchmark Results

The detectors are evaluated with a small, dependency-light benchmark harness in [`benchmarks/`](benchmarks/), not just spot-checked against a handful of demo cases. It supports two datasets:

- **`synthetic`** (default, no network required): generated from [`data/sample_cases.py`](data/sample_cases.py) by programmatically swapping entities, numbers, dates, and polarity in existing answers to create labeled hallucinated variants alongside the original faithful answers.
- **`halueval_qa`**: the QA subset of [HaluEval](https://github.com/RUCAIBox/HaluEval), downloaded and cached on first use. If the download fails (offline/blocked), the harness falls back to the synthetic set automatically with a clear message instead of failing.

For each detector it reports precision/recall/F1/accuracy at a fixed risk-score threshold of 50 (the app's own Medium/High boundary), AUROC (threshold-independent), and the best F1 achievable across a full threshold sweep.

**Reproduce:**

```bash
python -m benchmarks.run_benchmark --dataset synthetic
python -m benchmarks.run_benchmark --dataset halueval_qa --limit 300
```

**Latest results — `synthetic` dataset (65 examples: 16 faithful, 49 hallucinated), full local backend (torch + sentence-transformers) active:**

| Method | Evaluated | Unavailable | Precision@50 | Recall@50 | F1@50 | Accuracy@50 | AUROC | Best F1 (any threshold) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Internal-Signal Baseline | 65 | 0 | 0.782 | 0.878 | 0.827 | 0.723 | 0.617 | 0.865 (t=20) |
| SEP-Inspired Internal Signal | 65 | 0 | 0.778 | 1.000 | 0.875 | 0.785 | 0.634 | 0.875 (t=40) |
| Source-Grounded Consistency | 18 | 47 | 0.857 | 0.857 | 0.857 | 0.778 | 0.679 | 0.875 (t=0) |
| Retrieval-Grounded Checker | 53 | 12 | 0.842 | 0.780 | 0.810 | 0.717 | 0.636 | 0.872 (t=0) |
| RAG Grounded Check | 53 | 12 | 0.842 | 0.780 | 0.810 | 0.717 | 0.636 | 0.872 (t=0) |
| Verification-Based Workflow | 53 | 12 | 0.842 | 0.780 | 0.810 | 0.717 | 0.638 | 0.872 (t=0) |
| CoVe-Style Verification | 53 | 12 | 0.842 | 0.780 | 0.810 | 0.717 | 0.636 | 0.872 (t=0) |
| CRITIC-lite Tool Check | 53 | 12 | 0.850 | 0.829 | 0.840 | 0.755 | 0.665 | 0.872 (t=0) |

Full machine-readable output: [`benchmarks/results/synthetic_results.json`](benchmarks/results/synthetic_results.json) / [`.md`](benchmarks/results/synthetic_results.md).

**Honest interpretation:**

- **All eight detectors land in a broadly similar F1 band (0.81–0.88) at the fixed threshold** when their required backend is available: Internal-Signal and SEP-Inspired use real teacher-forced token uncertainty from a local causal LM (`distilgpt2` by default) here, while the six grounded methods compare the claim directly against the (unperturbed) evidence text. Without a local torch/transformers install, Internal-Signal and SEP fall back to a much cruder deterministic text-only heuristic and score far worse (F1 as low as 0.15) — the fallback path exists so the app still runs offline, but it is not a substitute for the real backend, and this benchmark is run with the real backend active so the numbers above reflect what a normal `pip install -r requirements.txt` deployment actually sees.
- **AUROC is modest across the board (0.62–0.68).** None of these detectors are strong (0.9+) separators; these are lexical/structural heuristics and one small local LM, not learned classifiers or LLM-based judges, and this dataset's perturbations range from easy (a swapped number) to subtle (a swapped polarity word).
- **The "best F1 (any threshold)" column is intentionally not the headline number.** On this small (65-example), imbalanced (49:16) dataset, sweeping thresholds can land close to a "flag everything as hallucinated" operating point, which inflates F1 without being a useful decision rule. The fixed-threshold and AUROC numbers are more representative of real behavior.
- **Coverage varies by method.** Source-Grounded Consistency only evaluates 18/65 examples because it strictly requires `source_text`, while the other grounded methods also accept `evidence_text` and cover 53/65. This is a property of the demo dataset (only some sample cases include grounding text), not a bug in the harness.

This is not a claim of state-of-the-art performance — it is an honest, reproducible measurement of what these lightweight heuristic detectors actually catch, run against a dataset the code did not see during development. See the Limitations section below for the broader caveats.

---

## 📚 Retrieval Utilities

Build a retrieval index from one evidence file:

```bash
python scripts/build_retrieval_index.py --evidence-file path/to/evidence.txt --output artifacts/retrieval_index.pkl --backend tfidf
```

Build from multiple local documents:

```bash
python scripts/build_retrieval_index.py --document docs/memo.txt --document docs/notes.json --output artifacts/retrieval_index.pkl
```

Supported document types include plain text-like files, JSON/JSONL, and PDFs when `pypdf` is installed.

---

## 🧬 SEP-lite Probe Workflow

Export internal-probe features:

```bash
python scripts/export_internal_probe_features.py --input-jsonl data/probe_train.jsonl --output-jsonl artifacts/internal_probe_features.jsonl --overwrite
```

Train a lightweight internal probe:

```bash
python scripts/train_internal_probe.py --feature-jsonl artifacts/internal_probe_features.jsonl --output artifacts/internal_probe.pkl
```

Point the app at the trained probe:

```bash
# Windows
set HD_INTERNAL_PROBE_PATH=artifacts\internal_probe.pkl

# macOS / Linux
export HD_INTERNAL_PROBE_PATH=artifacts/internal_probe.pkl
```

---

## ⚙️ Optional Environment Variables

| Variable | Purpose |
|---|---|
| `NEXT_PUBLIC_API_BASE_URL` | Override the frontend API base URL |
| `HD_INTERNAL_MODEL` | Set the local Hugging Face model for internal-signal scoring |
| `HD_INTERNAL_LAYERS` | Select hidden-state layers for internal-signal / SEP-lite paths |
| `HD_HF_LOCAL_ONLY` | Force local-only Hugging Face loading |
| `HD_INTERNAL_PROBE_PATH` | Path to an optional trained internal probe bundle |

Example:

```bash
set HD_INTERNAL_MODEL=distilgpt2
set HD_INTERNAL_LAYERS=-1,-3,-5
set HD_HF_LOCAL_ONLY=1
```

---

## 🧭 Dashboard Pages

| Page | Purpose |
|---|---|
| 🏠 **Overview** | Project status, method counts, risk metrics, and quick actions |
| 💬 **Ask Studio** | Chatbot-style answer audit interface |
| 🧪 **Analyze** | Advanced method-aware form with dynamic required inputs |
| 📦 **Samples** | Curated low/high cases for testing detector behavior |
| 📊 **Results** | Risk card, explanation, claims, evidence, citations, traces, and metadata |
| ⚖️ **Compare** | Side-by-side method ranking and risk/confidence charts |
| 🧭 **Method Flow** | Interactive React Flow visualization of detector pipelines |
| 📚 **Method Library** | Detector cards with metadata, strengths, weaknesses, and required fields |
| 🧾 **Report / Export** | Markdown and JSON exports from the latest analysis |

---

## 🎯 Why This Project Matters

LLM hallucination is not one single problem. A false answer can happen because a model is uncertain, because retrieval missed evidence, because the answer contradicts a source, or because the system has no grounding at all.

This project makes those assumptions visible by asking:

- 🧠 Does the model appear internally uncertain?
- 📄 Is the answer consistent with a source passage?
- 🔎 Can local retrieval find supporting evidence?
- ⚠️ Are any claims contradicted by evidence?
- ✅ Can verification questions expose unsupported claims?
- 🛠️ Can lightweight tools improve the critique?
- 🔁 Can the system produce a safer revised answer?

---

## ⚠️ Limitations

**All eight detectors in this project are lightweight, deterministic heuristic approximations of the published detection methods they are named after — not reproductions of the original papers.** They use lexical overlap, regex-based entity/date/number extraction, and local embedding or TF-IDF similarity rather than the learned models, large-scale retrieval, or LLM-based judges the original research typically relies on. This is a research and demonstration system, not a production safety guarantee.

- The SEP-inspired path is a compact local approximation, not a full semantic-entropy reproduction.
- RAG checking is post-hoc grounding over an existing answer, not end-to-end RAG generation.
- CoVe and CRITIC-lite revisions are deterministic and evidence-based, not full LLM rewrites.
- Retrieval quality depends heavily on the evidence supplied by the user.
- Fallback heuristics can flag suspicious answers, but they cannot prove truth by themselves.
- The dashboard is intended for inspection, teaching, comparison, and prototyping.

For a measured picture of what these heuristics actually catch (and where they fail), see [Benchmark Results](#-benchmark-results) above — it reports precision/recall/F1/AUROC per detector on a reproducible dataset rather than asserting performance.

---

## 📄 Research Report

The repository includes the report:

📘 **A Systematization of Hallucination Detection in Large Language Models**

The report frames hallucination detection by detector families and evidence assumptions rather than treating all detectors as interchangeable.

---

## 👤 Author

**Matthew Rocky**  
M.S. in Systems Science & Engineering, Concentration in Interdisciplinary AI
University of Ottawa

<p>
  <a href="https://github.com/matthew-rocky"><img src="https://img.shields.io/badge/GitHub-matthew--rocky-181717?style=for-the-badge&logo=github&logoColor=white" /></a>
  <a href="https://www.linkedin.com/in/matthew-rocky/"><img src="https://img.shields.io/badge/LinkedIn-Matthew%20Rocky-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white" /></a>
</p>

---


<div align="center">

### 🧠 Built for trustworthy AI, transparent verification, and practical LLM reliability research

</div>
