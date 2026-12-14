"""Finding the right policy text for a question ("retrieval").

We run TWO searches and combine them ("hybrid search"):

  * Semantic search (embeddings): understands meaning.
      "breathing machine for sleep apnea" finds the CPAP policy.
  * Keyword search (BM25, the classic search-engine formula): great at exact
      terms that embeddings blur, like "AHI", "LDCT", "TAVR" or "240.4".

Then we merge the two ranked lists with Reciprocal Rank Fusion (RRF):
each chunk gets 1/(60 + its rank) from each list, added up. A chunk that is
near the top of BOTH lists wins. RRF needs no tuning, which is why it is the
standard way to combine searches.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from rank_bm25 import BM25Okapi

from . import config
from .chunk import Chunk
from .embed import FastEmbedder, HashEmbedder
from .index import Index

STOPWORDS = set(
    """a an and are as at be by can could do does for from has have how i if in is it
    its me my of on or our patient patients medicare cover covered coverage should
    that the their them they this to under was what when which who will with would
    you your""".split()
)
NCD_ID_IN_QUERY = re.compile(r"\b(\d{2,3}\.\d{1,2}(?:\.\d{1,2})*)\b")


def tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+(?:\.[0-9]+)*", text.lower())
    return [t for t in tokens if t not in STOPWORDS and (len(t) > 1 or t.isdigit())]


@dataclass
class Hit:
    chunk: Chunk
    score: float              # fused score used for ranking
    similarity: float         # cosine similarity from semantic search (0..1-ish)
    dense_rank: int | None    # 1 = best; None = not in the semantic top list
    keyword_rank: int | None  # 1 = best; None = not in the keyword top list


@dataclass
class RetrievalResult:
    query: str
    hits: list[Hit]
    best_similarity: float    # how close the single best chunk is, by meaning
    mode: str

    @property
    def ncd_ids(self) -> list[str]:
        seen: list[str] = []
        for h in self.hits:
            if h.chunk.ncd_id not in seen:
                seen.append(h.chunk.ncd_id)
        return seen


def embedder_for(meta: dict):
    """Recreate the exact embedder the index was built with."""
    name = meta["embedder"]
    if name.startswith("fastembed:"):
        return FastEmbedder(name.split(":", 1)[1])
    if name.startswith("hash:"):
        return HashEmbedder(int(name.split(":", 1)[1]))
    raise ValueError(f"Unknown embedder in index meta: {name}")


class Retriever:
    def __init__(self, index: Index, embedder=None):
        self.index = index
        self.embedder = embedder or embedder_for(index.meta)
        if self.embedder.name != index.meta["embedder"]:
            raise ValueError(
                f"Index was built with {index.meta['embedder']} but the query embedder is "
                f"{self.embedder.name}. Queries and chunks must use the same model."
            )
        self.chunks = index.chunks
        self.retired = np.array([c.retired for c in self.chunks])
        self.bm25 = BM25Okapi([tokenize(c.embed_text) for c in self.chunks])

    def search(
        self,
        query: str,
        top_k: int = config.TOP_K,
        mode: str = "hybrid",
        include_retired: bool = config.INCLUDE_RETIRED,
    ) -> RetrievalResult:
        if mode not in {"hybrid", "dense", "keyword"}:
            raise ValueError("mode must be 'hybrid', 'dense' or 'keyword'")
        allowed = np.ones(len(self.chunks), dtype=bool) if include_retired else ~self.retired

        # 1) semantic search
        q = self.embedder.embed_query(query)
        dense = self.index.embeddings @ q
        dense = np.where(allowed, dense, -np.inf)
        dense_order = [int(i) for i in np.argsort(-dense)[: config.CANDIDATES] if np.isfinite(dense[i])]

        # 2) keyword search
        kw = np.asarray(self.bm25.get_scores(tokenize(query)))
        kw = np.where(allowed, kw, -np.inf)
        kw_order = [int(i) for i in np.argsort(-kw)[: config.CANDIDATES] if kw[i] > 0]

        dense_rank = {i: r for r, i in enumerate(dense_order, start=1)}
        kw_rank = {i: r for r, i in enumerate(kw_order, start=1)}

        # 3) combine
        if mode == "dense":
            fused = {i: 1.0 / (config.RRF_K + r) for i, r in dense_rank.items()}
        elif mode == "keyword":
            fused = {i: 1.0 / (config.RRF_K + r) for i, r in kw_rank.items()}
        else:
            fused = {}
            for ranks in (dense_rank, kw_rank):
                for i, r in ranks.items():
                    fused[i] = fused.get(i, 0.0) + 1.0 / (config.RRF_K + r)

        # 4) if the user typed an NCD number like "240.4", trust it
        for wanted in NCD_ID_IN_QUERY.findall(query):
            for i, c in enumerate(self.chunks):
                if c.ncd_id == wanted and allowed[i]:
                    fused[i] = fused.get(i, 0.0) + 1.0

        ranked = sorted(fused, key=lambda i: fused[i], reverse=True)[:top_k]
        hits = [
            Hit(
                chunk=self.chunks[i],
                score=float(fused[i]),
                similarity=float(dense[i]) if np.isfinite(dense[i]) else 0.0,
                dense_rank=dense_rank.get(i),
                keyword_rank=kw_rank.get(i),
            )
            for i in ranked
        ]
        finite = dense[np.isfinite(dense)]
        best = float(finite.max()) if finite.size else 0.0
        return RetrievalResult(query=query, hits=hits, best_similarity=best, mode=mode)
