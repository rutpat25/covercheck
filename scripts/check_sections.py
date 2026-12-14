"""Spot-check that parsing worked. Run after `python -m covercheck.parse_ncd`.

It checks that sections we KNOW exist in the NCD Manual were found, and flags
things that usually mean the parser got confused. Read the output: you are
the quality check here.
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from covercheck.parse_ncd import load_sections  # noqa: E402

# Section numbers that appear in the published tables of contents or CMS update notices.
MUST_EXIST = [
    "10.1", "10.2", "90.1", "160.27", "200.1", "210.1", "210.2", "210.5", "210.6",
    "210.7", "240.1", "240.2", "240.4", "240.4.1", "240.8", "240.9", "310.1",
]


def main() -> int:
    sections = load_sections()
    by_id = {s.ncd_id: s for s in sections}
    print(f"{len(sections)} sections loaded\n")

    print("Sections per part:")
    for part, n in sorted(Counter(s.part for s in sections).items()):
        print(f"  {part}: {n}")

    missing = [i for i in MUST_EXIST if i not in by_id]
    print(f"\nKnown sections found: {len(MUST_EXIST) - len(missing)}/{len(MUST_EXIST)}")
    for i in MUST_EXIST:
        s = by_id.get(i)
        print(f"  {'OK ' if s else 'MISSING'} {i:<8} {s.short_title[:70] if s else ''}")

    problems = 0
    print("\nThings that usually mean a parsing mistake:")
    for s in sections:
        if len(s.title) > 220:
            problems += 1
            print(f"  very long title (heading probably swallowed text): {s.ncd_id}: {s.title[:90]}...")
        if not s.is_category and not s.retired and len(s.text) < 80:
            problems += 1
            print(f"  almost empty section: {s.ncd_id} {s.short_title[:60]!r} -> {s.text[:60]!r}")
    if not problems:
        print("  none found")

    sample = by_id.get("240.4")
    if sample:
        print("\nFirst 600 characters of NCD 240.4 (compare with the PDF):\n")
        print(sample.text[:600])

    ok = not missing
    print("\nRESULT:", "PASS" if ok else "FAIL (see MISSING above; send me this output)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
