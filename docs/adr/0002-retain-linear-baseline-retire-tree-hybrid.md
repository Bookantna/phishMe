# Retain Linear Baseline only and retire V3 Tree and Hybrid variants

In V3, the Hybrid OOF stacking model was selected as the primary in-distribution variant over LightGBM Tree and Linear SGD. For V4, we retain only the Linear Baseline unchanged (including its pure-JS `web/scorer.js` parity) for educational comparison, and retire the `tree` and `hybrid` variants from active V4 benchmarking.

## Considered Options

- **Keep all three V3 classical variants (`linear`, `tree`, `hybrid`)**: preserves full V3 parity, but keeps LightGBM/stacking maintenance overhead for variants that all failed cross-dataset (`0.40–0.44 AP`, `75–96% FPR`).
- **Delete V3 completely**: cleanest slate, but loses the direct educational contrast showing what fine-tuning and RAG improve over hashed-feature linear classification.
- **Retain Linear Baseline only in V4 and leave V3 legacy files intact on disk (chosen)**: keeps the simplest, fastest, browser-portable classical reference as rung 1 of the four-rung Comparison Ladder (`Linear Baseline -> Fine-Tuned -> Base + RAG -> Fine-Tuned + RAG`) and leaves existing V3 files/tests untouched for historical continuity without LightGBM/stacking drag on V4.

## Consequences

- Active V4 training and evaluation pipelines no longer require LightGBM or out-of-fold stacking.
- Any educational comparison against classical ML uses the Linear Baseline on the exact same splits and frozen test records.
