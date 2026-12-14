"""Shared test helpers. Tests run fully offline: no PDFs, no model downloads, no API keys."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from covercheck.chunk import chunk_all
from covercheck.embed import HashEmbedder
from covercheck.index import Index
from covercheck.parse_ncd import Line, normalize, parse_lines
from covercheck.retrieve import Retriever

FIXTURE = Path(__file__).parent / "fixtures" / "sample_manual.txt"


def fixture_lines() -> list[Line]:
    """Read the fixture; a line that is just a number starts a new page (like a PDF page break)."""
    lines, page = [], 1
    for raw in FIXTURE.read_text(encoding="utf-8").splitlines():
        text = normalize(raw)
        if not text:
            continue
        if re.fullmatch(r"\d{1,4}", text):
            page = int(text)
            continue
        lines.append(Line(page, text))
    return lines


@pytest.fixture(scope="session")
def sections():
    return parse_lines(fixture_lines(), "part4")


@pytest.fixture(scope="session")
def index(sections):
    import numpy as np

    chunks = chunk_all(sections)
    emb = HashEmbedder()
    vectors = emb.embed_passages([c.embed_text for c in chunks])
    meta = {"embedder": emb.name, "n_chunks": len(chunks), "built_at": "test", "n_ncds": len({c.ncd_id for c in chunks})}
    return Index(chunks=chunks, embeddings=np.asarray(vectors), meta=meta)


@pytest.fixture(scope="session")
def retriever(index):
    return Retriever(index)


def dump(obj) -> str:  # handy when debugging a failing test
    return json.dumps(obj, indent=2, default=str)
