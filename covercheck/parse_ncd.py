"""Step 2 of the pipeline: turn the NCD Manual PDFs into clean "sections".

One section = one National Coverage Determination, for example
"240.4 - Continuous Positive Airway Pressure (CPAP) Therapy for OSA".

How we find a section (this is the important trick):
  * The manual has a TABLE OF CONTENTS that lists every heading, and later the
    BODY repeats each heading followed by its text.
  * In the body, every heading is followed within a few lines by a revision
    line that starts with "(Rev." e.g. "(Rev. 96, Issued: 10-15-08, ...)".
  * Table-of-contents entries never have that line.
So: a line that looks like "240.4 - Some Title" AND is followed by "(Rev." is a
real section heading. Everything until the next real heading is its text.

Run it with:  python -m covercheck.parse_ncd
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import config

HEADING_RE = re.compile(r"^(\d{2,3}(?:\.\d{1,2}){0,3})\s*-\s*(\S.*)$")
EFFECTIVE_RE = re.compile(r"\((?:Various\s+)?Effective[^)]*\)", re.IGNORECASE)
LAST_REVIEWED_RE = re.compile(r"\(This NCD last reviewed ([^)]*?)\.?\)", re.IGNORECASE)
PAGE_NUMBER_RE = re.compile(r"^\d{1,4}$")
MAX_TITLE_CONTINUATION_LINES = 4

DASHES = str.maketrans({"\u2013": "-", "\u2014": "-", "\u2212": "-", "\u00a0": " "})


@dataclass
class Line:
    page: int
    text: str


@dataclass
class Section:
    ncd_id: str
    title: str            # full heading text, e.g. "... (Effective March 13, 2008)"
    short_title: str      # heading without the "(Effective ...)" / "(RETIRED)" parts
    part: str             # "part1" .. "part4"
    page: int             # PDF page (1-based) where the heading is
    rev: str              # the "(Rev. ...)" line
    retired: bool
    is_category: bool     # a grouping heading such as "200 - Pharmacology"
    effective: list[str] = field(default_factory=list)
    last_reviewed: str | None = None
    body: list[list] = field(default_factory=list)  # [[page, text], ...]

    @property
    def text(self) -> str:
        return "\n".join(t for _, t in self.body)


def normalize(line: str) -> str:
    line = line.translate(DASHES)
    line = re.sub(r"\s+", " ", line)
    return line.strip()


def pdf_to_lines(path: Path) -> list[Line]:
    """Extract every non-empty line of a PDF, remembering its page number."""
    from pypdf import PdfReader  # imported here so tests can run without a PDF

    reader = PdfReader(str(path))
    lines: list[Line] = []
    for page_no, page in enumerate(reader.pages, start=1):
        for raw in (page.extract_text() or "").splitlines():
            text = normalize(raw)
            if text and not PAGE_NUMBER_RE.match(text):
                lines.append(Line(page_no, text))
    return lines


def _match_body_heading(lines: list[Line], i: int):
    """If lines[i] starts a real body section, return (id, title, rev_index)."""
    m = HEADING_RE.match(lines[i].text)
    if not m:
        return None
    title_parts = [m.group(2)]
    j = i + 1
    while j < len(lines) and j - i <= MAX_TITLE_CONTINUATION_LINES:
        text = lines[j].text
        if text.startswith("(Rev"):
            return m.group(1), " ".join(title_parts), j
        if HEADING_RE.match(text):
            return None  # another heading came first: this was a table-of-contents entry
        title_parts.append(text)
        j += 1
    return None


def _consume_rev_lines(lines: list[Line], j: int) -> tuple[str, int]:
    """Read one or more '(Rev. ...)' lines (they can wrap). Returns (rev_text, next_index)."""
    rev_parts: list[str] = []
    while j < len(lines) and lines[j].text.startswith("(Rev"):
        rev_parts.append(lines[j].text)
        j += 1
        # A revision line can wrap onto the next line before its closing ")"
        hops = 0
        while ")" not in rev_parts[-1] and j < len(lines) and hops < 2:
            rev_parts[-1] += " " + lines[j].text
            j += 1
            hops += 1
    return " | ".join(rev_parts), j


def _clean_title(title: str) -> str:
    title = EFFECTIVE_RE.sub("", title)
    title = re.sub(r"\(RETIRED\)", "", title, flags=re.IGNORECASE)
    title = re.sub(r"\(Various Effective Dates\s*Below\)", "", title, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", title).strip(" -")


def parse_lines(lines: list[Line], part: str) -> list[Section]:
    """Split a list of lines into Sections. Pure function: easy to unit test."""
    starts = []  # (line_index, ncd_id, title, rev_index)
    for i in range(len(lines)):
        hit = _match_body_heading(lines, i)
        if hit:
            starts.append((i, *hit))

    sections: list[Section] = []
    for n, (i, ncd_id, title, rev_idx) in enumerate(starts):
        rev, body_start = _consume_rev_lines(lines, rev_idx)
        body_end = starts[n + 1][0] if n + 1 < len(starts) else len(lines)
        body = [[ln.page, ln.text] for ln in lines[body_start:body_end]]
        body_text = " ".join(t for _, t in body)
        reviewed = LAST_REVIEWED_RE.search(body_text)
        sections.append(
            Section(
                ncd_id=ncd_id,
                title=title,
                short_title=_clean_title(title),
                part=part,
                page=lines[i].page,
                rev=rev,
                retired="RETIRED" in title.upper(),
                is_category=len(body_text) < 200
                and ("no coverage determination" in body_text.lower() or len(body_text) < 40),
                effective=[e.strip("()") for e in EFFECTIVE_RE.findall(title)],
                last_reviewed=reviewed.group(1).strip() if reviewed else None,
                body=body,
            )
        )
    return _dedupe(sections)


def _dedupe(sections: list[Section]) -> list[Section]:
    """If the same ID shows up twice, keep the version with more text."""
    best: dict[str, Section] = {}
    for s in sections:
        if s.ncd_id not in best or len(s.text) > len(best[s.ncd_id].text):
            if s.ncd_id in best:
                print(f"  [warn] duplicate heading {s.ncd_id}; keeping the longer one")
            best[s.ncd_id] = s
    return [s for s in sections if best[s.ncd_id] is s]


def section_to_json(s: Section) -> str:
    return json.dumps(asdict(s), ensure_ascii=False)


def load_sections(path: Path | None = None) -> list[Section]:
    path = path or (config.PROCESSED_DIR / "sections.jsonl")
    with open(path, encoding="utf-8") as f:
        return [Section(**json.loads(line)) for line in f if line.strip()]


def main() -> int:
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    all_sections: list[Section] = []
    for part in config.NCD_PARTS:
        pdf = config.RAW_DIR / f"ncd_{part}.pdf"
        if not pdf.exists():
            print(f"[FAIL] missing {pdf}. Run: python -m covercheck.download")
            return 1
        lines = pdf_to_lines(pdf)
        sections = parse_lines(lines, part)
        print(f"{part}: {len(lines):>6} lines -> {len(sections):>4} sections")
        all_sections.extend(sections)

    out = config.PROCESSED_DIR / "sections.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for s in all_sections:
            f.write(section_to_json(s) + "\n")

    active = [s for s in all_sections if not s.retired and not s.is_category]
    print(
        f"\nTotal: {len(all_sections)} sections | {len(active)} active NCDs | "
        f"{sum(s.retired for s in all_sections)} retired | "
        f"{sum(s.is_category for s in all_sections)} category headings"
    )
    print(f"Saved to {out}")
    print("Next: python scripts/check_sections.py  (spot-checks that parsing worked)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
