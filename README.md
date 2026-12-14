<p align="center">
  <img src="docs/assets/phishme-banner.svg" alt="phishMe — Local-First Chrome Phishing Guard with Fine-Tuned SLM and RAG" width="100%" />
</p>

<p align="center">
  <strong>Private, local-first phishing detection for Google Chrome</strong> — combining an instant on-device Linear Baseline with a 4-bit fine-tuned small language model (<code>Qwen2.5-3B-Instruct</code>) and a Dual Evidence Store RAG engine that explains <em>why</em> a page is suspicious.
</p>

<p align="center">
  <a href="#quick-start">Quick Start</a> &middot;
  <a href="#chrome-extension">Chrome Extension</a> &middot;
  <a href="#detector-modes">Detector Modes</a> &middot;
  <a href="#architecture">Architecture</a> &middot;
  <a href="#training--evaluation-pipeline">Training &amp; Evaluation</a> &middot;
  <a href="#security--privacy">Security &amp; Privacy</a> &middot;
  <a href="#benchmarks">Benchmarks</a>
</p>

---

> **Experimental Research Product:** phishMe is an open-source research prototype designed for local privacy, honest cross-dataset evaluation, and transparent model comparison. It is **not** a substitute for Chrome Safe Browsing or enterprise security controls.

## Overview

Most phishing detectors are either black-box cloud APIs that inspect every URL you visit, or tiny classifiers that overfit their training dataset and drown users in false alarms on unseen pages.

**phishMe** solves this locally on your own machine:

- **Chrome Manifest V3 Extension** with a color-coded status hero, live radial risk gauge, in-page warning banner, one-click detector switching, active-tab debounced scanning, and automatic **Linear Baseline** fallback when the local GPU service is offline.
- **Dual Evidence Store RAG** combining a versioned offline **Brand Registry** (**213 high-target brands / 331 verified official domains**) with a zero-daemon embedded **SQLite FTS5 + FAISS** Case Precedent Index powered by CPU `BAAI/bge-small-en-v1.5` embeddings.
- **Fine-Tuned Small Language Model (SLM)** using 4-bit NF4 QLoRA on **`Qwen/Qwen2.5-3B-Instruct`** (fits comfortably on an 8 GB consumer GPU such as an RTX 4060 Ti), hot-swapping two separate LoRA adapters (`adapter-closed-book` and RAFT-style `adapter-rag`) inside a single local process.
- **Calibrated Verdicts + Grounded Rationales** deriving continuous risk scores `p(phishing) ∈ [0, 1]` from constrained verdict-token logprobs (validation temperature-calibrated), emitting structured JSON rationales, and programmatically rejecting hallucinated citation IDs.
- **Prompt-Injection & Secret Defense** extracting a bounded **Distilled DOM Card** that strips hidden DOM elements (`display:none`, `visibility:hidden`, `aria-hidden`, `hidden`, scripts, comments) and never captures passwords, user form values, or URL query parameter values.
- **Leakage-Safe Benchmarking** evaluating all four rungs of the **Comparison Ladder** on identical Leakage-Group-disjoint splits with paired bootstrap 95% confidence intervals and fail-closed zero-leakage audits.

---

## Detector Modes

Switch live between all four detectors right inside the Chrome extension popup or evaluate them side-by-side via CLI:

| Mode | Engine | RAG Evidence | Hardware | Output | Typical Role |
|---|---|---|---|---|---|
| **`rag_ft`** *(Primary)* | `Qwen2.5-3B-Instruct` + `adapter-rag` | Brand Registry + Case Precedents | Local GPU (8 GB VRAM) | Calibrated score + Verdict Band + cited Grounded Rationale | Primary local V4 detector |
| **`closed_book_ft`** | `Qwen2.5-3B-Instruct` + `adapter-closed-book` | None | Local GPU (8 GB VRAM) | Calibrated score + Verdict Band + DOM-signal rationale | Isolates fine-tuning gain without retrieval |
| **`base_rag`** | Untuned `Qwen2.5-3B-Instruct` | Brand Registry + Case Precedents | Local GPU (8 GB VRAM) | Calibrated score + Verdict Band + cited rationale | Isolates retrieval gain without fine-tuning |
| **`linear_baseline`** | Frozen V3 SGD Log-Loss (`phishme-features-v1`) | None | Pure in-browser JS (CPU) | Probability score (`< 1 ms`, `~5.7 MB`) | Instant offline fallback & educational baseline |

---

## Architecture

```mermaid
flowchart LR
    Page["Active Chrome Tab<br/>(HTTP/HTTPS)"] --> Ext["Chrome MV3 Extension<br/>content.js + popup"]
    Ext -->|"Instant (< 1 ms)<br/>URL + Title + DOM flags"| Linear["On-Device Linear Baseline<br/>(web/scorer.js + model.json)"]
    Ext -->|"Debounced Active Tab<br/>Distilled DOM Card + Bearer Token<br/>127.0.0.1 only"| API["Local FastAPI Service<br/>(127.0.0.1:8765)"]
    API --> Brands["Brand Registry<br/>213 Brands / 331 Official Domains<br/>Exact + Typosquat Matcher"]
    API --> Store["Case Precedent Index<br/>SQLite FTS5 + FAISS<br/>CPU bge-small-en-v1.5"]
    Brands --> SLM["4-bit Qwen2.5-3B-Instruct<br/>Hot-Swappable LoRA Adapters<br/>(base / closed_book / rag)"]
    Store --> SLM
    SLM -->|"Calibrated Logit Score +<br/>Verified Citations + Rationale"| Ext
```

---

## Quick Start

### Prerequisites

| Tool | Minimum Version | Required For |
|---|---|---|
| **Python** | 3.9+ (3.12 recommended) | Pipeline, RAG index, training, local FastAPI service |
| **Node.js** | 18+ | Building and testing the Chrome extension |
| **Google Chrome / Chromium** | 114+ | Running the unpacked extension & E2E test suite |
| **NVIDIA GPU (optional)** | 8 GB+ VRAM (CUDA) | 4-bit QLoRA training & GPU SLM serving |

### 1. Clone and Create Environment

**Windows (PowerShell):**

```powershell
git clone https://github.com/Bookantna/phishMe.git
cd phishMe
python -m venv .venv
.\.venv\Scripts\Activate.ps1
npm ci
```

**macOS / Linux (Bash):**

```bash
git clone https://github.com/Bookantna/phishMe.git
cd phishMe
python3 -m venv .venv
source .venv/bin/activate
npm ci
```

### 2. Install Python Extras

Choose the profile that fits your hardware:

```bash
# Core + Linear Baseline + dev tools (fast, zero PyTorch)
python -m pip install -e ".[dev]"

# CPU RAG index + hardened local FastAPI server
python -m pip install -e ".[dev,rag,serve]"

# Full V4 GPU stack (CUDA PyTorch + Transformers + PEFT + BitsAndBytes + TRL + RAG + Serve)
python -m pip install -e ".[dev,v4]"
```

| Extra | Packages Included |
|---|---|
| `dev` | `pytest`, `ruff`, `mypy`, `httpx` |
| `rag` | `faiss-cpu`, `sentence-transformers` (`BAAI/bge-small-en-v1.5`) |
| `serve` | `fastapi`, `uvicorn` |
| `slm` | `torch`, `transformers`, `peft`, `bitsandbytes`, `trl`, `accelerate` |
| `cloud` | `datasets` (pinned PhreshPhish streaming), `nbformat` |
| `tree` | `lightgbm` (legacy V3 tests only) |
| `v4` | Full V4 stack (`rag` + `slm` + `serve` + `cloud`) |

---

## Chrome Extension

The Chrome extension works **out of the box** with the bundled on-device Linear Baseline (`< 1 ms`, zero network calls) and unlocks **Fine-Tuned SLM + RAG** with grounded explanations when paired with the local `127.0.0.1` service.

### Extension Highlights

- **Semantic Color States**: Distinct, high-contrast color worlds in the popup and toolbar badge — Emerald-Teal (`No phishing signal detected`, `OK`), Marigold-Amber (`Suspicious signal`, `?`), Crimson-Coral (`Possible phishing`, `!`), and Ocean-Cobalt (`Standby`).
- **Live Radial Risk Gauge**: Real-time calibrated probability ring alongside model score, warning threshold, and current host pill.
- **Grounded Rationale & Citation Pills**: Displays the SLM's concise explanation with color-coded `brand:*` (cobalt) and `prec:*` (amber) verified Evidence Citations.
- **1-Click Mode Switcher**: Four tactile detector chips (`FT + RAG`, `Closed-Book`, `Base + RAG`, `Linear V3`) right inside the popup.
- **GPU-Friendly Active-Tab Scanning**: Debounced 350 ms auto-scan on the active tab only, canonical-URL session caching, and a manual-only toggle so background tabs never wake your GPU.
- **Automatic Linear Fallback**: When `v4-serve` is stopped or no token is saved, the extension immediately falls back to the bundled Linear Baseline with a clear status callout.

### Build and Load in Google Chrome

1. **Build the unpacked extension** using a trained `model-linear.json` (generated by `v4-train` or `v3-train`):

   ```bash
   npm run build:extension -- --model artifacts/v4/models/model-linear.json --outdir extension/dist
   ```

   The build script validates `model-linear.json` against the strict `phishme-model-v1` schema, writes an auditable `build-info.json` with SHA-256 hashes, and verifies that the bundled JavaScript contains **no** `eval`, `new Function`, or non-loopback remote URLs.

2. **Install in Chrome**:
   - Open `chrome://extensions`.
   - Toggle **Developer mode** ON (top right).
   - Click **Load unpacked** and select the `extension/dist` folder.
   - Note your unpacked **Extension ID** (32 lowercase letters shown on the extension card) and pin **phishMe** to your toolbar.

3. **Connect the Local V4 Service (Optional — for Fine-Tuned SLM + RAG)**:

   Start the loopback server allowlisting your Extension ID:

   ```bash
   python -m phishme v4-serve \
     --store-dir artifacts/v4/store \
     --artifacts-dir artifacts/v4/models \
     --calibration-file artifacts/v4/eval/v4-calibration.json \
     --host 127.0.0.1 \
     --port 8765 \
     --allowed-origin chrome-extension://<YOUR_32_CHAR_EXTENSION_ID>
   ```

   - The server reads your bearer token from `PHISHME_V4_TOKEN` or generates one into `artifacts/v4/store/.v4-token` (never logged to stdout).
   - Open the phishMe popup -> expand **Local V4 service (127.0.0.1)** -> paste the token -> click **Save local settings**.

See [extension/README.md](extension/README.md) for full permissions, build invariants, and E2E test details.

---

## Training & Evaluation Pipeline

Run the full V4 pipeline end-to-end from a single CLI (`python -m phishme <command> --help`):

```bash
# 1. Validate the versioned offline Brand Registry (213 brands, 331 official domains)
python -m phishme v4-brand-validate

# 2. Prepare Leakage-Group-safe splits with Distilled DOM Cards
#    (streams pinned PhreshPhish rev eabec4b; optionally add --phish-zip / --benign-zip)
python -m phishme v4-prepare \
  --phresh-limit 5000 \
  --output artifacts/v4/splits

# 3. Build the read-only Dual Evidence Store (train split only) and verify zero leakage
python -m phishme v4-index \
  --splits-dir artifacts/v4/splits \
  --output artifacts/v4/store

# 4. Train Linear Baseline + closed-book & RAG LoRA adapters (add --dry-run on CPU)
python -m phishme v4-train \
  --splits-dir artifacts/v4/splits \
  --store-dir artifacts/v4/store \
  --output artifacts/v4/models

# 5. Evaluate all four Comparison Ladder rungs under Four-Pillar V4 gates
python -m phishme v4-eval \
  --splits-dir artifacts/v4/splits \
  --store-dir artifacts/v4/store \
  --artifacts-dir artifacts/v4/models \
  --output artifacts/v4/eval
```

### CLI Reference

| Command | Stage | Purpose |
|---|---|---|
| `v4-brand-validate` | Registry | Validate the offline Brand Registry schema, uniqueness, and SHA-256 |
| `v4-prepare` | Data | Deduplicate, extract Distilled DOM Cards + V3 features, and build Leakage-Group-safe splits |
| `v4-index` | RAG | Build embedded SQLite FTS5 + FAISS Case Precedent Index (`train` only) and run zero-leakage audit |
| `v4-train` | Training | Fit V3 Linear Baseline (`model-linear.json`) + train `adapter-closed-book` and `adapter-rag` QLoRA adapters |
| `v4-eval` | Evaluation | Score all four Comparison Ladder rungs, export `v4-calibration.json`, and run Four-Pillar gates |
| `v4-serve` | Serving | Serve local V4 detectors strictly on `127.0.0.1` with bearer-token and Origin hardening |
| `v3-train`, `v3-eval`, `v3-browser` | Legacy V3 | Untouched V3 PhishPedia training, cross-dataset evaluation, and headless-Chrome browser benchmark |

### Four-Pillar V4 Acceptance Gates

| Pillar | What Is Measured | Target / Rule |
|---|---|---|
| **1. Detection & Generalization** | AP, F1 (validation-only threshold), ROC-AUC, Brier, FPR, low-base-rate slices (`0.05%`–`5%`), paired bootstrap 95% CIs vs. Linear Baseline (+ optional PhishLang CSV) | Statistically grounded improvement over Linear Baseline on identical frozen splits |
| **2. RAG Retrieval & Anti-Leakage** | Brand Hit Rate, Domain-Ownership Precision, Case Precedent Recall@k, automated `audit_zero_leakage` | **Fail-closed:** zero sample, domain, or Leakage Group overlap between store and val/test |
| **3. Groundedness & Security** | Valid-JSON rate, programmatic Citation Faithfulness (including inline prose IDs), DOM Prompt-Injection test suite | Valid JSON `>= 99%`, Citation Faithfulness `100%`, hidden injections stripped |
| **4. Local Resource Gates** | Measured CUDA peak VRAM and end-to-end latency (DOM Card + RAG + SLM) | Peak VRAM `<= 7.5 GB` (RTX 4060 Ti 8 GB), `p95 <= 3.0 s` |

---

## Security & Privacy

phishMe is built around strict **local-only** privacy boundaries:

| Boundary | Guarantee |
|---|---|
| **Zero Cloud Transmission** | No page URL, DOM feature, or rationale is ever sent to a remote server. V4 communicates exclusively with `127.0.0.1`. |
| **Secret Redaction** | The Distilled DOM Card extracts URL query *key names* and input *types* (`password`, `email`, `otp`) only — **never** query values, passwords, form values, or raw HTML. |
| **Prompt-Injection Defense** | Hidden DOM elements (`display:none`, `visibility:hidden`, `aria-hidden="true"`, `hidden`, `opacity:0`, `font-size:0`, scripts, styles, comments) are stripped before RAG or SLM input, and page text is wrapped in untrusted-data delimiters. |
| **Loopback Hardening** | `v4-serve` refuses non-`127.0.0.1` bind hosts, enforces constant-time bearer-token authentication, and denies all browser `Origin` headers unless explicitly allowlisted via `--allowed-origin`. |
| **Extension Token Isolation** | Bearer tokens are stored in `chrome.storage.local` and served only to verified extension popup views (`!sender.tab`), never to content scripts running inside webpages. |
| **Minimal Chrome Permissions** | Requests only `storage` and `http://*/*` / `https://*/*` — never `tabs`, `webRequest`, `history`, `notifications`, or `nativeMessaging`. |

---

## Benchmarks

### Historical V3 Negative Result (Motivation for V4)

V3 trained classical models on PhishPedia (46,786 deduplicated rows; Leakage-Group splits) and evaluated them on an unseen 500-row slice (275 benign, 225 phishing) of the frozen PhreshPhish test split:

| Variant | PhishPedia Val AP | PhishPedia Val F1 | PhreshPhish AP | PhreshPhish F1 | Precision | Recall | FPR | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Linear** *(retained as V4 Baseline)* | `0.9999` | `0.9979` | `0.4398` | `0.5365` | `0.4341` | `0.7022` | `0.7491` | `0.4623` |
| Tree (LightGBM, retired from V4) | `1.0000` | `0.9994` | `0.3970` | `0.5373` | `0.4045` | `0.8000` | `0.9636` | `0.3933` |
| Hybrid (OOF Stacking, retired from V4) | `1.0000` | `0.9995` | `0.4024` | `0.5236` | `0.3981` | `0.7644` | `0.9455` | `0.4169` |

**Why V4 was built:** Near-perfect within-corpus validation scores did not transfer because PhishPedia's separately crawled phishing and benign ZIPs introduced archive shortcuts. V4 fixes both the corpus (promoting PhreshPhish's unified temporal `train` split per [ADR-0004](docs/adr/0004-phreshphish-temporal-train-primary-corpus.md)) and the model (upgrading from hashed character n-grams to semantic SLM reasoning grounded in a 213-brand registry and split-isolated precedents).

**Linear Baseline Browser Gates:** The exported `model-linear.json` (`~5.7 MB`) passed headless-Chrome size (`<= 25 MB`) and p95 latency (`<= 250 ms`) gates over 200 runs.

---

## Project Structure

```text
phishMe/
├── src/phishme/
│   ├── dom_card.py         # Bounded Distilled DOM Card + hidden-DOM prompt-injection stripping
│   ├── rag/                # Brand Registry (213 brands), CPU embedder, SQLite FTS5 + FAISS store
│   ├── slm/                # Prompts, Rationale Builder (LOGO + Retrieval Dropout), logit scorer, QLoRA
│   ├── service/            # Hardened 127.0.0.1 FastAPI inference & RAG server
│   ├── v4_eval.py          # Leakage-safe V4 split prep & Four-Pillar Comparison Ladder runner
│   ├── v4_cli.py           # v4-* CLI subcommands
│   └── *.py                # Retained V3 Linear Baseline, shared splitting/eval math, legacy V3 modules
├── extension/              # Chrome Manifest V3 extension (colorful popup, Shadow DOM banner, V4 client + fallback)
├── web/                    # Pure-JS Linear Baseline scorer (web/scorer.js) & Python/JS parity tests
├── tests/                  # Python pytest suite (166 tests covering V3 baseline + all V4 seams)
├── docs/
│   ├── adr/                # Architecture Decision Records (0001–0007)
│   └── assets/             # Product banner SVG
├── GLOSSARY.md             # Canonical domain vocabulary
└── METHOD.md               # Formal research protocol, leakage rules, and metric definitions
```

---

## Development & Testing

Run the full local verification suite:

```bash
# Python test suite (base + V4 seams)
python -m pytest -q

# Static type checking (V4 modules) and linting
mypy src/phishme/dom_card.py src/phishme/rag src/phishme/slm src/phishme/service src/phishme/v4_eval.py src/phishme/v4_cli.py
ruff check src tests

# JavaScript scorer parity, V4 thin-client unit tests, and extension build tests
npm test

# End-to-end Chrome extension verification (launches real headless Chrome)
npm run test:extension:e2e
```

---

## Data Provenance & Licenses

Raw datasets, model checkpoints, and generated evaluation artifacts are excluded from Git.

| Resource | Role | Source | License |
|---|---|---|---|
| **PhreshPhish** | Primary V4 temporal `train` + frozen `test` split | Hugging Face (`phreshphish/phreshphish`, rev `eabec4b`) | CC BY 4.0 (anti-phishing research only) |
| **PhishPedia** | Optional V4 augmentation & V3 historical baseline | [Official site](https://sites.google.com/view/phishpedia-site/) | CC0-1.0 |
| **PhishLang** | Optional pretrained MobileBERT reference baseline | [UTA-SPRLab/phishlang](https://github.com/UTA-SPRLab/phishlang) | See upstream |
| **Qwen2.5-3B-Instruct** | Default V4 base SLM | Hugging Face (`Qwen/Qwen2.5-3B-Instruct`) | Apache-2.0 |
| **bge-small-en-v1.5** | Default CPU RAG embedder | Hugging Face (`BAAI/bge-small-en-v1.5`) | MIT |

---

## Documentation

- [GLOSSARY.md](GLOSSARY.md) — Canonical V4 domain language (`Distilled DOM Card`, `Evidence Store`, `Comparison Ladder`, `LOGO Retrieval`, etc.)
- [docs/adr/](docs/adr/) — Architecture Decision Records (`0001`–`0007`) documenting every hard-to-reverse V4 trade-off
- [METHOD.md](METHOD.md) — Research questions, split rules, feature contracts, calibration, and evaluation protocols
- [extension/README.md](extension/README.md) — Chrome extension installation, permissions, privacy boundary, and local V4 pairing
- [Implement.md](Implement.md) — Historical implementation and verification log
