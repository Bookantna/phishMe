# Dual Evidence Store with versioned offline Brand Registry and split-isolated Case Precedents

Rather than indexing a single unstructured corpus or relying on live threat-intelligence APIs, V4 builds a Dual Evidence Store combining (1) a versioned offline Brand Registry of canonical brand-to-domain profiles committed in the repository and (2) a Case Precedent Index of sanitized historical phishing and benign Distilled DOM Cards strictly isolated from held-out evaluation splits.

## Considered Options

- **Brand Registry only**: zero corpus-artifact leakage and high impersonation precision, but weak on non-brand generic credential scams.
- **Case Precedents only**: purely data-driven kNN retrieval, but cannot authoritatively confirm whether a domain legitimately belongs to a claimed brand.
- **Live external threat feeds**: always current, but breaks offline determinism, reproducibility, and local-only privacy guarantees.
- **Dual Evidence Store with offline Brand Registry + split-isolated Case Precedents (chosen)**: directly addresses V3's failure to verify brand ownership while preserving deterministic, leakage-free benchmarking.

## Consequences

- Every evaluation run must enforce zero Leakage Group overlap between the Case Precedent Index and the validation/test split.
- Adding or updating target brands happens through versioned catalog edits and CLI validation rather than runtime network calls.
