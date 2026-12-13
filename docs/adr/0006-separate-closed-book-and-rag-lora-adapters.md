# Two separate LoRA adapters for closed-book and RAG-aware fine-tuning

The V4 Comparison Ladder evaluates both a Closed-Book Fine-Tuned Detector and a Fine-Tuned RAG Detector on the same base model (`Qwen/Qwen2.5-3B-Instruct` by default). Rather than training a single joint adapter or applying RAG on top of a closed-book-only adapter, we train two distinct LoRA adapters on identical splits: `adapter-closed-book` (Distilled DOM Cards only) and `adapter-rag` (RAFT-style training with Leave-One-Leakage-Group-Out retrieved evidence plus ~15% Retrieval Dropout and irrelevant distractors).

## Considered Options

- **Single joint LoRA adapter (50/50 closed-book and RAG mix)**: halves training runs and serves one checkpoint, but blurs the educational boundary between pure closed-book fine-tuning and RAG-aware fine-tuning.
- **Closed-book LoRA only, with RAG prompted at inference**: fails to teach the model to weigh conflicting evidence, reject noisy retrievals, or emit strict Evidence Citations.
- **Two distinct LoRA adapters sharing one 4-bit base model (chosen)**: keeps the four-rung Comparison Ladder scientifically unconfounded while keeping adapter weights small (~20–50 MB each) and hot-swappable inside one local FastAPI process.

## Consequences

- Training executes two separate QLoRA runs per experiment seed, doubling fine-tuning wall time relative to a single joint adapter.
- The local serving process keeps one quantized base model loaded in 8 GB VRAM and switches adapters on demand for live mode comparison (`Base + RAG`, `Closed-Book FT`, `FT + RAG`).
