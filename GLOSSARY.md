# phishMe

A phishing detection and research system that evaluates web pages using a frozen classical baseline alongside fine-tuned and retrieval-augmented detectors under strict anti-leakage evaluation.

## Language

### Detection & Safety

**Page Snapshot**:
The captured URL, document title, and raw or live page markup submitted for phishing evaluation.
_Avoid_: raw page, sample, request

**Distilled DOM Card**:
The bounded, deterministic summary extracted from a Page Snapshot — parsed URL parts without query values, metadata, form-action domains, input types without user values, headings, structural flags, and sanitized visible copy — consumed by both retrieval and language-model detectors.
_Avoid_: HTML snippet, prompt input, feature vector

**Verdict**:
A phishing or benign classification for a Page Snapshot paired with a calibrated confidence score, a Verdict Band, and, for generative detectors, a Grounded Rationale.
_Avoid_: prediction, result, output

**Verdict Band**:
The three user-facing risk states mapped from a calibrated phishing score — `phishing`, `suspicious`, and `benign` (displayed as *"No phishing signal detected"*).
_Avoid_: risk tier, severity level, bucket

**Grounded Rationale**:
A concise explanation supporting a Verdict that explicitly cites observed Distilled DOM Card signals and retrieved Evidence Store entries.
_Avoid_: summary, commentary, free-text reasoning

**Evidence Citation**:
An explicit reference inside a Grounded Rationale pointing to a specific Brand Profile, Case Precedent, or Distilled DOM Card signal that supports the Verdict.
_Avoid_: source link, footnote, tag

**DOM Prompt Injection**:
Adversarial text embedded in a webpage's markup — often inside hidden elements — attempting to manipulate a language-model detector into emitting a false benign Verdict.
_Avoid_: HTML attack, jailbreak text

### Evidence & Retrieval

**Evidence Store**:
The retrieval corpus backing RAG, consisting of the Brand Registry and the Case Precedent Index.
_Avoid_: knowledge base, vector database, RAG store

**Brand Registry**:
The versioned offline catalog of verified Brand Profiles used to distinguish legitimate brand ownership from impersonation.
_Avoid_: brand list, allowlist, domain catalog

**Brand Profile**:
A single entry in the Brand Registry defining a brand's canonical name, aliases, official registrable domains, legitimate login patterns, and identity cues.
_Avoid_: brand row, allowlist entry, brand doc

**Case Precedent**:
A sanitized historical phishing or benign Distilled DOM Card indexed for similarity retrieval and strictly isolated from held-out evaluation splits.
_Avoid_: historical sample, neighbor, training doc

**Leave-One-Leakage-Group-Out (LOGO) Retrieval**:
Retrieval during training-data construction that excludes all Case Precedents sharing the query's Leakage Group so the model cannot memorize self-matches.
_Avoid_: self-filtering, train-time masking

### Supervision, Evaluation & Baselines

**Rationale Builder**:
The deterministic synthesizer that constructs verified Grounded Rationales from ground-truth labels, Distilled DOM Card signals, and split-isolated retrieved evidence for training supervision.
_Avoid_: label generator, synthetic prompt script

**Retrieval Dropout**:
Intentionally omitting or supplying irrelevant retrieved evidence for a fraction of RAG training examples so the detector remains calibrated when the Evidence Store has no useful match.
_Avoid_: noisy RAG, negative sampling

**Leakage Group**:
A connected cluster of Page Snapshots sharing a registrable domain or phishing family that must remain wholly within a single split and never leak into retrieval during evaluation.
_Avoid_: cluster, domain group, split bucket

**Comparison Ladder**:
The four-rung benchmark progression evaluated on identical splits: Linear Baseline, Closed-Book Fine-Tuned Detector, Base-Model RAG Detector (ablation), and Fine-Tuned RAG Detector (primary).
_Avoid_: model zoo, variant grid, ensemble

**Linear Baseline**:
The unchanged V3 hashed-feature linear classifier retained solely for educational comparison against the fine-tuned and RAG-augmented detectors.
_Avoid_: legacy model, classical model, old scorer
