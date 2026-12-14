"""Turning text into vectors ("embeddings").

An embedding is a list of numbers that captures what a piece of text MEANS.
Texts with similar meaning get similar numbers, so "sleep apnea machine" ends
up close to "CPAP therapy" even though they share no words.

We use the free, open-source model BAAI/bge-small-en-v1.5 through the
`fastembed` library. It runs on your own CPU (no API key, no cost) and is
small enough for Streamlit Community Cloud.

`HashEmbedder` is a tiny fake used only by the automated tests, so the tests
run offline without downloading a model.
"""

from __future__ import annotations

import hashlib
import re

import numpy as np

from . import config


def _normalize_rows(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (m / norms).astype(np.float32)


class FastEmbedder:
    name: str

    def __init__(self, model_name: str = config.EMBED_MODEL):
        from fastembed import TextEmbedding  # heavy import, so only when needed

        self.name = f"fastembed:{model_name}"
        self._model = TextEmbedding(model_name=model_name)

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return _normalize_rows(np.array(list(self._model.passage_embed(texts))))

    def embed_query(self, text: str) -> np.ndarray:
        # bge models expect a short instruction in front of QUERIES (not passages);
        # fastembed's query_embed adds it for us.
        return _normalize_rows(np.array(list(self._model.query_embed([text]))))[0]


class HashEmbedder:
    """Offline stand-in for tests: hashes words into a fixed-size vector."""

    def __init__(self, dim: int = 384):
        self.dim = dim
        self.name = f"hash:{dim}"

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        for tok in tokens + [a + "_" + b for a, b in zip(tokens, tokens[1:])]:
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0 if (h >> 8) % 2 else -1.0
        return v

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return _normalize_rows(np.stack([self._vec(t) for t in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        return _normalize_rows(self._vec(text)[None, :])[0]


def get_embedder(kind: str | None = None):
    kind = kind or config.EMBEDDER
    if kind == "fastembed":
        return FastEmbedder()
    if kind == "hash":
        return HashEmbedder()
    raise ValueError(f"Unknown COVERCHECK_EMBEDDER '{kind}'. Use 'fastembed' or 'hash'.")
