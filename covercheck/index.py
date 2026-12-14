"""Step 4 of the pipeline: build the search index and save it to disk.

The "index" is just three files in data/index/:
  chunks.jsonl     one chunk of policy text per line
  embeddings.npy   one vector per chunk (same order as chunks.jsonl)
  meta.json        which embedding model was used, when, and how many chunks

Why not a vector database? With a few thousand chunks, plain numpy does an
exact search in a few milliseconds and has nothing to install, host, or pay
for. A vector database (Qdrant, pgvector) becomes worth it around 100k+
chunks. See docs/DECISIONS.md, decision 3.

Run it with:  python -m covercheck.index
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import config
from .chunk import Chunk, chunk_all
from .embed import get_embedder
from .parse_ncd import load_sections


@dataclass
class Index:
    chunks: list[Chunk]
    embeddings: np.ndarray  # shape (n_chunks, dim), each row length 1
    meta: dict


def build_index(sections_path: Path | None = None, out_dir: Path | None = None, embedder=None) -> Index:
    out_dir = out_dir or config.INDEX_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    sections = load_sections(sections_path)
    chunks = chunk_all(sections)
    if not chunks:
        raise RuntimeError("No chunks were produced. Did parsing find any sections?")

    embedder = embedder or get_embedder()
    print(f"Embedding {len(chunks)} chunks with {embedder.name} (first run downloads the model)...")
    t0 = time.time()
    vectors = []
    batch = 64
    for start in range(0, len(chunks), batch):
        texts = [c.embed_text for c in chunks[start : start + batch]]
        vectors.append(embedder.embed_passages(texts))
        done = min(start + batch, len(chunks))
        print(f"  {done}/{len(chunks)}", end="\r", flush=True)
    embeddings = np.vstack(vectors).astype(np.float32)
    print(f"\nEmbedded in {time.time() - t0:.0f}s, vector size {embeddings.shape[1]}")

    meta = {
        "embedder": embedder.name,
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_chunks": len(chunks),
        "n_ncds": len({c.ncd_id for c in chunks}),
        "dim": int(embeddings.shape[1]),
        "chunk_max_chars": config.CHUNK_MAX_CHARS,
        "source": "Medicare NCD Manual, Pub. 100-03, Chapter 1, Parts 1-4",
    }
    with open(out_dir / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
    np.save(out_dir / "embeddings.npy", embeddings)
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Saved index to {out_dir}: {meta['n_chunks']} chunks from {meta['n_ncds']} NCDs")
    return Index(chunks, embeddings, meta)


def load_index(index_dir: Path | None = None) -> Index:
    index_dir = index_dir or config.INDEX_DIR
    path = index_dir / "chunks.jsonl"
    if not path.exists():
        raise FileNotFoundError(
            f"No index found in {index_dir}. Build it first:\n"
            "  python -m covercheck.download\n  python -m covercheck.parse_ncd\n  python -m covercheck.index"
        )
    with open(path, encoding="utf-8") as f:
        chunks = [Chunk(**json.loads(line)) for line in f if line.strip()]
    embeddings = np.load(index_dir / "embeddings.npy")
    meta = json.loads((index_dir / "meta.json").read_text())
    if len(chunks) != embeddings.shape[0]:
        raise RuntimeError("Index is corrupted: chunk count and vector count differ. Rebuild it.")
    return Index(chunks, embeddings, meta)


def main() -> int:
    build_index()
    print("Next: python scripts/ask.py \"Does Medicare cover CPAP for sleep apnea?\"")
    return 0


if __name__ == "__main__":
    sys.exit(main())
