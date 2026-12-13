from __future__ import annotations

import hashlib
import math
import re
from typing import Any, Protocol, runtime_checkable

import numpy as np

DEFAULT_EMBEDDER_MODEL = "BAAI/bge-small-en-v1.5"
_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")


@runtime_checkable
class Embedder(Protocol):
    """Adapter interface for encoding text into L2-normalized float32 embeddings."""

    model_id: str
    dimension: int

    def embed(self, texts: list[str]) -> np.ndarray:
        """Encode texts into an array of shape (len(texts), dimension) with unit L2 norm."""


class BgeSmallEmbedder:
    """CPU-first sentence-transformer embedder reserving GPU VRAM for the SLM."""

    def __init__(self, model_id: str = DEFAULT_EMBEDDER_MODEL, *, device: str = "cpu") -> None:
        self.model_id = model_id
        self._device = device
        self._model: Any = None
        self.dimension = 384

    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:  # pragma: no cover - optional rag extra
                raise RuntimeError(
                    "optional dependency 'sentence-transformers' is required; install phishme[rag]"
                ) from exc
            self._model = SentenceTransformer(self.model_id, device=self._device)
            dim = self._model.get_sentence_embedding_dimension()
            if dim is not None:
                self.dimension = int(dim)
        return self._model

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        model = self._load()
        vectors = model.encode(
            texts,
            batch_size=32,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)


class HashingEmbedder:
    """Zero-dependency deterministic L2-normalized hashing embedder for offline smoke runs."""

    def __init__(self, dimension: int = 256) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive")
        self.model_id = f"phishme-hashing-embedder-d{dimension}"
        self.dimension = int(dimension)

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        matrix = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            tokens = _TOKEN_RE.findall((text or "").lower())
            for token in tokens:
                digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
                raw_int = int.from_bytes(digest, "little")
                bucket = raw_int % self.dimension
                sign = 1.0 if (raw_int >> 63) == 0 else -1.0
                matrix[row_idx, bucket] += sign
            norm = float(math.sqrt(float(np.dot(matrix[row_idx], matrix[row_idx]))))
            if norm > 0.0:
                matrix[row_idx] /= norm
        return matrix


def normalize_vectors(vectors: np.ndarray, expected_dim: int) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != expected_dim:
        raise ValueError(f"expected embeddings shape (n, {expected_dim}), got {arr.shape}")
    if len(arr) == 0:
        return arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 0.0, norms, 1.0)
    return (arr / safe_norms).astype(np.float32, copy=False)
