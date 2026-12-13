# Zero-daemon embedded hybrid RAG store with CPU embeddings

Pure dense vector search misses exact registrable-domain ownership and subtle typosquatting (`paypal.com` vs. `paypa1-secure.com`), while hosting an external vector database server or running GPU embeddings competes with the 3B–4B SLM for the local 8 GB VRAM budget. We implement the Dual Evidence Store as a zero-daemon embedded index combining deterministic exact/fuzzy Brand Registry matching with SQLite (FTS5 BM25 + Leakage Group metadata filtering) and FAISS dense vectors powered by a compact CPU-friendly embedder (`BAAI/bge-small-en-v1.5`, ~130 MB).

## Considered Options

- **ChromaDB or Qdrant (embedded or server mode)**: rich RAG ecosystem features, but heavier runtime footprint on Windows and less deterministic on-disk artifact hashing.
- **Pure dense vector search across a single collection**: simplest implementation, but sacrifices authoritative domain-ownership verification and lexical typosquatting precision.
- **Deterministic Brand Registry matcher + SQLite FTS5 + FAISS + CPU `bge-small-en-v1.5` (chosen)**: zero background daemons on Windows, SHA-256 auditable index files, strict SQL-level `Leakage Group` and `split` filtering, and full 8 GB VRAM reserved for the SLM.

## Consequences

- Every Case Precedent query enforces split and `Leakage Group` exclusion directly via SQLite metadata before ranking, preventing training self-retrieval and test leakage.
- Scaling to millions of live precedents would eventually motivate an external vector service, which is outside V4's local-first single-machine scope.
