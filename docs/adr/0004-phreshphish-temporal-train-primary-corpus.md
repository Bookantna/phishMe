# PhreshPhish temporal train split as primary V4 corpus over PhishPedia split archives

V3 forbade training on PhreshPhish's official train split and trained exclusively on PhishPedia's separately published phishing and benign ZIP archives. That experiment produced a clear negative result: near-perfect within-corpus scores (`~1.00 AP`) collapsed on unseen PhreshPhish test data (`0.40–0.44 AP`, `75–96% FPR`) because models exploited two-archive collection shortcuts. For V4, we promote PhreshPhish's unified temporal `train` split to the primary training and validation corpus (with optional PhishPedia augmentation when local archives are supplied), while keeping the frozen PhreshPhish `test` split strictly untouched across both training and RAG indexing.

## Considered Options

- **Keep PhishPedia-only training (strict V3 protocol)**: preserves exact apples-to-apples V3 comparison, but keeps poisoning training with two-archive crawler artifacts and requires re-downloading ~40 GiB of local ZIPs first.
- **Scrape fresh live feeds (OpenPhish / Tranco)**: current data, but loses pinned dataset provenance and reproducibility.
- **PhreshPhish temporal `train` primary + optional PhishPedia augmentation (chosen)**: single collection pipeline removes two-archive shortcuts, streams directly from the pinned Hugging Face revision (`eabec4b`), and supports bounded stratified local budgets for 8 GB VRAM iteration.

## Consequences

- V4 metrics are not directly comparable to V3's PhishPedia-only cross-dataset numbers; instead, the Linear Baseline is re-evaluated on the exact same V4 splits so every rung of the Comparison Ladder is apples-to-apples.
- PhreshPhish `test` remains strictly frozen and never enters fine-tuning, validation threshold selection, or the Case Precedent Index.
