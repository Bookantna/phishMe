# phishMe

A lightweight phishing detection pipeline built around one question: **does a
model that looks near-perfect on its own benchmark still work on data it has
never seen?**

phishMe evaluates phishing web pages across a four-rung educational **Comparison Ladder** under strict anti-leakage evaluation:

1. **Linear Baseline** — the frozen V3 hashed-feature SGD classifier running purely in-browser (retained unchanged for educational comparison)
2. **Closed-Book Fine-Tuned Detector** — 4-bit QLoRA fine-tuned small language model (`Qwen/Qwen2.5-3B-Instruct`, config-swappable) over **Distilled DOM Cards**
3. **Base-Model RAG Detector (ablation)** — untuned base SLM augmented with the **Dual Evidence Store**
4. **Fine-Tuned RAG Detector (primary)** — RAFT-style QLoRA fine-tuned SLM + **Dual Evidence Store** emitting calibrated logit scores, **Verdict Bands**, and **Grounded Rationales** with verified **Evidence Citations**

> **Status:** active V4 research prototype. V3 cross-dataset results showed classical models do not generalize (see [Results](#results)); V4 replaces `tree`/`hybrid` with fine-tuned SLM + RAG while keeping the V3 Linear Baseline intact for apples-to-apples comparison. The extension is experimental and is not a substitute for Chrome Safe Browsing.

## Highlights

- **Leakage-aware splits:** URLs are de-duplicated, then train, validation, and
  test sets are kept disjoint by registrable domain and phishing family, so
  near-duplicate sites never appear in more than one split.
- **Honest evaluation:** thresholds and the primary model are chosen on
  validation data only. The holdout is scored once, and cross-dataset
  comparisons use paired bootstrap 95% confidence intervals (10,000
  resamples).
- **Three model variants:** a sparse linear classifier (SGD log-loss), a
  LightGBM gradient-boosted tree, and an out-of-fold stacking hybrid.
- **Browser deployment gates:** a headless-Chrome harness checks that the
  model payload is at most 25 MB and that p95 scoring latency is at most
  250 ms.
- **Python/JavaScript parity:** browser feature extraction and scoring
  (`web/scorer.js`) are tested against the Python implementation.
- **Reproducibility:** pinned dataset revisions, fixed seeds, and SHA-256
  manifests for audited artifacts.

## Results

### In-distribution vs. cross-dataset

The three variants were trained on the PhishPedia benchmark (46,786 rows after
de-duplication; 28,068 train / 9,356 validation / 9,362 test, seed 42). They
were then scored on a 500-record slice (275 benign, 225 phishing) of the
frozen PhreshPhish test split, which none of the models saw during training
or tuning.

| Variant | Validation AP | Validation F1 | Cross-dataset AP | Cross-dataset F1 | Precision | Recall | FPR | AUC |
|---------|--------------:|--------------:|-----------------:|-----------------:|----------:|-------:|----:|----:|
| Linear  | 0.9999 | 0.9979 | 0.4398 | 0.5365 | 0.4341 | 0.7022 | 0.7491 | 0.4623 |
| Tree    | 1.0000 | 0.9994 | 0.3970 | 0.5373 | 0.4045 | 0.8000 | 0.9636 | 0.3933 |
| Hybrid  | 1.0000 | 0.9995 | 0.4024 | 0.5236 | 0.3981 | 0.7644 | 0.9455 | 0.4169 |

**Finding (negative result):** near-perfect in-distribution scores do not
transfer. On unseen data, precision drops to 0.40–0.43, the false-positive rate
rises to 75–96%, and AUC falls below 0.5. The models appear to learn
characteristics of the source corpus rather than general phishing signals.

This slice is the first 500 records in stream order, so the confidence
intervals are wide. A definitive result requires the full 168,060-record test
split.

### Browser deployment

The fully trained linear model (about 5.7 MB) passed both deployment gates in
headless Chrome over 200 scoring runs. Per-page latency was below the
harness's timer resolution.

## How it works

```text
PhishPedia archives ──► adapters ──► de-duplication ──► grouped splits ──► train 3 variants
                                                                               │
                                            validation-only threshold and model selection
                                                                               │
              ┌───────────────────────────────┬─────────────────────────────────┤
              ▼                               ▼                                 ▼
   in-distribution holdout       frozen PhreshPhish test set        export linear model (JSON)
     (scored once)              (paired bootstrap vs. PhishLang)               │
                                                                    web scorer / Chrome extension
```

The research question, data provenance, split rules, and metric definitions
are documented in [METHOD.md](METHOD.md).

## Project structure

```text
src/phishme/     Python package: data adapters, features, models, training,
                 evaluation, cross-dataset runner, export, CLI
tests/           pytest suite
web/             browser scorer, benchmark page, Python/JS parity tests
extension/       Chrome Manifest V3 extension with unit and end-to-end tests
scripts/         PhishLang baseline scoring, browser measurement, utilities
notebooks/       Colab notebooks for dataset download and inspection
docs/            design specs and implementation plans
```

## Getting started

Requirements: Python 3.9+, Node.js 18+, and Chrome or Chromium for the browser
and extension tests.

```bash
git clone https://github.com/Bookantna/phishMe.git
cd phishMe
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
python -m pip install -e '.[dev,tree,cloud]'
npm install
```

Run the checks:

```bash
python -m pytest                     # Python test suite
ruff check .                         # lint
npm test                             # parity and extension unit tests
npm run test:extension:e2e           # extension end-to-end tests (headless Chrome)
```

Optional extras: `tree` installs LightGBM, and `cloud` installs Hugging Face
`datasets` for streaming PhreshPhish.

## V4 Usage (Linear Baseline + Fine-Tuned SLM + RAG)

Install optional V4 extras (`rag`, `slm`, `serve`, or all via `v4`):

```bash
python -m pip install -e '.[dev,rag,serve]'   # CPU RAG + local FastAPI service
python -m pip install -e '.[v4]'              # full GPU QLoRA + RAG + local service
```

Run the V4 workflow end-to-end:

```bash
# 1. Validate the versioned offline Brand Registry (213 high-target brands)
python -m phishme v4-brand-validate

# 2. Prepare Leakage-Group-safe splits with Distilled DOM Cards (PhreshPhish or JSONL)
python -m phishme v4-prepare --phresh-limit 5000 --output artifacts/v4/splits

# 3. Build the read-only Dual Evidence Store (train split only) and run zero-leakage audit
python -m phishme v4-index --splits-dir artifacts/v4/splits --output artifacts/v4/store

# 4. Train Linear Baseline + closed-book & RAG LoRA adapters (add --dry-run on CPU)
python -m phishme v4-train --splits-dir artifacts/v4/splits --store-dir artifacts/v4/store --output artifacts/v4/models

# 5. Evaluate all four Comparison Ladder rungs under Four-Pillar V4 gates
python -m phishme v4-eval --splits-dir artifacts/v4/splits --store-dir artifacts/v4/store --artifacts-dir artifacts/v4/models --output artifacts/v4/eval

# 6. Start the hardened loopback-only FastAPI service for the Chrome extension
python -m phishme v4-serve --store-dir artifacts/v4/store --artifacts-dir artifacts/v4/models --host 127.0.0.1 --port 8765
```

| V4 Command | Purpose |
|------------|---------|
| `v4-brand-validate` | Validate the offline Brand Registry catalog and print counts/SHA-256 |
| `v4-prepare` | Build Leakage-Group-safe train/validation/test JSONLs with Distilled DOM Cards |
| `v4-index` | Build embedded SQLite FTS5 + FAISS Evidence Store (`train` only) and run zero-leakage audit |
| `v4-train` | Fit V3 Linear Baseline + train `adapter-closed-book` and `adapter-rag` LoRA adapters |
| `v4-eval` | Run Four-Pillar evaluation (Detection vs. Linear Baseline, Retrieval/Zero-Leakage, Groundedness/Injection, Local VRAM/Latency) |
| `v4-serve` | Serve local V4 detectors strictly on `127.0.0.1` with bearer-token and Origin hardening |

## Usage (V3 Legacy Pipeline)

Datasets are not included. Download them from their official sources first
(see [Data and licenses](#data-and-licenses)).

**Train** all three variants on the official PhishPedia archives. The archives
are read directly as ZIP files, with no extraction step:

```bash
python -m phishme v3-train \
  --phish-zip path/to/phish_sample_30k.zip \
  --benign-zip path/to/benign_sample_30k.zip \
  --output artifacts/v3
```

**Evaluate** on the frozen PhreshPhish test split and compare against PhishLang
predictions using paired bootstrap:

```bash
python -m phishme v3-eval \
  --output artifacts/v3 \
  --phishlang-csv path/to/phishlang-predictions.csv \
  --records path/to/phreshphish-test.jsonl   # omit to stream the pinned split
```

**Measure** browser deployment metrics for an exported model:

```bash
python -m phishme v3-browser --model artifacts/v3/model-linear.json --output artifacts/v3/browser
```

| Command | Purpose |
|---------|---------|
| `v3-train` | Train linear, tree, and hybrid variants; write models, `validation-report.json`, and `run.json` |
| `v3-eval` | Cross-dataset evaluation; write `cross-dataset-report.json` |
| `v3-browser` | Headless-Chrome latency and memory check; write `browser-metrics.json` |
| `audit`, `local` | Earlier baseline on the PhiUSIIL dataset |
| `phresh-smoke` | Bounded PhreshPhish streaming and training smoke test |

Run `python -m phishme <command> --help` for all flags. Useful options include
`--limit` for small smoke runs, `--epochs`, `--batch-size`, and `--seed`.

## Chrome extension

The extension runs the exported linear model entirely in the browser. It
extracts the same URL and DOM features as `web/scorer.js`, shows a per-tab
badge, and displays a dismissible warning on positive classifications. Pages
are never sent to a server, and the extension requests only `storage` and
page access permissions.

```bash
npm run build:extension -- --model artifacts/v3/model-linear.json --outdir extension/dist
```

Then load `extension/dist` from `chrome://extensions` with Developer mode
enabled. A negative result reads "No phishing signal detected," never "safe."
See [extension/README.md](extension/README.md) for details on permissions,
privacy, and testing.

## Data and licenses

| Dataset | Role | Source | License |
|---------|------|--------|---------|
| PhishPedia | Training and in-distribution evaluation | [Official site](https://sites.google.com/view/phishpedia-site/) | CC0-1.0 |
| PhreshPhish | Frozen cross-dataset test set | Hugging Face, pinned revision `eabec4b` | CC BY 4.0 (anti-phishing research only) |
| PhishLang | Pretrained MobileBERT reference baseline | [UTA-SPRLab/phishlang](https://github.com/UTA-SPRLab/phishlang) | See upstream |

Raw datasets, HTML, model checkpoints, predictions, and generated reports are
kept out of Git. PhreshPhish test records are never used for training,
threshold selection, or tuning.

## Roadmap

- [x] Leakage-safe PhishPedia training pipeline with audited artifacts
- [x] Cross-dataset evaluation on a PhreshPhish smoke slice
- [x] Browser deployment gates and a local Chrome extension
- [ ] Batched-window PhishLang scoring (the current batch-1 scorer takes about 100–120 ms per window, which is too slow for large pages)
- [ ] Full 168,060-record cross-dataset report with paired bootstrap against PhishLang
- [ ] Feature and training changes aimed at cross-dataset generalization

## Documentation

- [GLOSSARY.md](GLOSSARY.md): canonical domain vocabulary for phishMe V4
- [docs/adr/](docs/adr/): Architecture Decision Records (`0001`–`0007`) documenting V4 trade-offs
- [METHOD.md](METHOD.md): research question, data provenance, split rules, metrics
- [Cross-dataset design (V3)](docs/superpowers/specs/2026-08-08-phishme-v3-cross-dataset-design.md)
- [Original pipeline design](docs/superpowers/specs/2026-08-05-phishme-research-pipeline-design.md)
- [Implement.md](Implement.md): implementation and verification log
