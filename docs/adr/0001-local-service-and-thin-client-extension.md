# Local inference and RAG service with optional thin-client extension

V3 enforced a pure-browser runtime (`<= 25 MB`, zero network calls) because its linear model could run directly in vanilla JavaScript inside the Chrome extension. For V4's fine-tuned small model and Dual Evidence Store RAG pipeline, we move inference and retrieval into a local Python service on `localhost`, backing the CLI/evaluation harness and an optional local-only thin-client Chrome extension.

## Considered Options

- **Pure in-browser (WebGPU / ONNX / Transformers.js)**: preserves zero-backend execution, but severely caps model size and forces a tiny static retrieval index.
- **Offline CLI/API research pipeline only**: simpler, but drops live browser testing entirely.
- **Local Python service + optional thin-client extension (chosen)**: keeps all browsing data strictly on the user's machine while unlocking GPU-backed fine-tuned inference and full local RAG retrieval.

## Consequences

- V3's pure-JS `<= 25 MB` extension gate applies only to the unchanged Linear Baseline; V4 defines separate local latency and VRAM acceptance gates.
- The extension's privacy boundary shifts from "no network calls" to "loopback-only (`localhost`), no external data transmission."
