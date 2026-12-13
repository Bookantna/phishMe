# Logit-derived calibrated scoring over self-reported LLM confidence

Generative language models produce poorly calibrated numeric scores when asked to emit a confidence value as JSON text (often clustering around values like `0.90` or `0.95`), which distorts Average Precision, Brier score, and paired bootstrap comparisons against the Linear Baseline. For V4 generative detectors, we derive the continuous phishing score `p(phishing) ∈ [0, 1]` from constrained verdict-token logprobs calibrated on the validation split, while generating the Grounded Rationale and Evidence Citations as structured JSON alongside it.

## Considered Options

- **Self-reported JSON confidence text**: works with any black-box inference API that hides logprobs, but degrades ranking calibration and makes AP/Brier comparisons against the Linear Baseline unreliable.
- **Discrete binary output only**: cannot compute Average Precision, ROC-AUC, Brier score, or continuous validation threshold sweeps.
- **Constrained verdict-token logprobs + validation temperature calibration (chosen)**: yields true continuous probabilities for apples-to-apples paired bootstrap against the Linear Baseline while keeping generated rationales intact.

## Consequences

- Any local inference backend serving V4 detectors must expose first-token verdict logprobs (supported directly by PyTorch/PEFT and `llama-cpp-python`).
- Binary benchmark metrics apply a validation-selected threshold to the calibrated score identically to V3, while UI/API responses map it to the three Verdict Bands (`phishing`, `suspicious`, `benign`).
