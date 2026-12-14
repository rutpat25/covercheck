"""Step 3 of the pipeline: cut each NCD section into small "chunks".

Why chunk? A search engine (and the LLM) works best on short, focused pieces of
text. One NCD can be 10 pages long; a chunk is about half a page.

Two tricks that make retrieval much better:
  1. We cut at the NCD's own sub-headings first ("A. General",
     "B. Nationally Covered Indications", "C. Nationally Non-Covered
     Indications", "D. Other"), so a chunk rarely mixes "covered" and
     "not covered" text.
  2. Every chunk gets a small header ("NCD 240.4 CPAP ... | B. Nationally
     Covered Indications") glued to the front of the text we embed. Without
     it, a chunk that just says "the patient must have an AHI of 15 or more"
     would not mention CPAP at all, and search could miss it.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from . import config
from .parse_ncd import Section

SUBHEAD_RE = re.compile(r"^([A-H])\s*[.\-]\s+([A-Z][A-Za-z ,/&()'-]{2,80})$")


@dataclass
class Chunk:
    chunk_id: str        # e.g. "240.4#2"
    ncd_id: str          # e.g. "240.4"
    title: str           # short title of the NCD
    subsection: str      # e.g. "B. Nationally Covered Indications" ("" if none)
    part: str
    page: int            # PDF page where this chunk starts (for "open the source" links)
    retired: bool
    text: str            # the original policy text (shown to users, sent to the LLM)
    embed_text: str      # header + text (what we actually search over)

    def to_dict(self) -> dict:
        return asdict(self)


def _split_by_subheading(section: Section) -> list[tuple[str, list[list]]]:
    """Group body lines under their 'A. General' style sub-headings."""
    groups: list[tuple[str, list[list]]] = [("", [])]
    for page, text in section.body:
        m = SUBHEAD_RE.match(text)
        if m:
            groups.append((f"{m.group(1)}. {m.group(2).strip()}", [[page, text]]))
        else:
            groups[-1][1].append([page, text])
    return [(name, lines) for name, lines in groups if lines]


def _window(lines: list[list], max_chars: int, overlap: int) -> list[list[list]]:
    """Pack lines into windows of at most max_chars, with a small overlap.

    We prefer to end a window right after a line that ends a sentence, so
    chunks do not stop in the middle of a rule.
    """
    windows: list[list[list]] = []
    current: list[list] = []
    size = 0
    for line in lines:
        current.append(line)
        size += len(line[1]) + 1
        ends_sentence = line[1].rstrip().endswith((".", ":", ";"))
        if size >= max_chars or (size >= max_chars * 0.8 and ends_sentence):
            windows.append(current)
            # carry the last few lines forward as overlap
            carry, carry_size = [], 0
            for prev in reversed(current):
                if carry_size + len(prev[1]) > overlap:
                    break
                carry.insert(0, prev)
                carry_size += len(prev[1]) + 1
            current, size = list(carry), carry_size
    if current and (not windows or current != windows[-1][-len(current):]):
        windows.append(current)
    return windows


_NOISE_LINE = re.compile(r"^(N/?A\.?|\(This NCD last reviewed [^)]*\))$", re.IGNORECASE)


def _is_crumb(text: str) -> bool:
    """True if a chunk has no real content (only a sub-heading, 'N/A', or the review note)."""
    meaningful = [
        ln for ln in text.splitlines()
        if ln.strip() and not _NOISE_LINE.match(ln.strip()) and not SUBHEAD_RE.match(ln.strip())
    ]
    return len(" ".join(meaningful)) < 40


def chunk_section(
    section: Section,
    max_chars: int = config.CHUNK_MAX_CHARS,
    overlap: int = config.CHUNK_OVERLAP_CHARS,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for subsection, lines in _split_by_subheading(section):
        for window in _window(lines, max_chars, overlap):
            text = "\n".join(t for _, t in window).strip()
            if _is_crumb(text):  # e.g. just "D. Other / N/A / (This NCD last reviewed ...)"
                continue
            header = f"NCD {section.ncd_id} {section.short_title}"
            if subsection:
                header += f" | {subsection}"
            chunks.append(
                Chunk(
                    chunk_id=f"{section.ncd_id}#{len(chunks)}",
                    ncd_id=section.ncd_id,
                    title=section.short_title,
                    subsection=subsection,
                    part=section.part,
                    page=window[0][0],
                    retired=section.retired,
                    text=text,
                    embed_text=f"{header}\n{text}",
                )
            )
    return chunks


def chunk_all(sections: list[Section]) -> list[Chunk]:
    out: list[Chunk] = []
    for s in sections:
        if s.is_category:
            continue
        out.extend(chunk_section(s))
    return out
