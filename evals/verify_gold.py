"""Check the test set against the real manual BEFORE trusting any eval score.

    python evals/verify_gold.py

For every question it prints the NCD the answer should come from, and that
NCD's real title from your parsed data. YOUR job (this is real PM work):
  1. Confirm each title matches the question. If an NCD number is missing or
     wrong, find the right section in the PDF and fix gold.jsonl.
  2. Open the section and confirm "acceptable_verdicts" is right.
  3. Change "verified": false to true for each line you checked.
A test set you did not check is just guesses, and so are the scores it produces.
"""

from __future__ import annotations

from common import load_gold

from covercheck.parse_ncd import load_sections


def main() -> int:
    by_id = {s.ncd_id: s for s in load_sections()}
    gold = load_gold()
    missing = 0
    for g in gold:
        flag = "verified" if g.get("verified") else "TO CHECK"
        print(f"\n[{g['id']}] ({g['type']}, {flag}) {g['question']}")
        for nid in g.get("expected_ncds", []):
            s = by_id.get(nid)
            if s is None:
                missing += 1
                print(f"   MISSING  NCD {nid} is not in the parsed manual. Find the right section number.")
            else:
                tag = " (RETIRED!)" if s.retired else ""
                print(f"   OK       NCD {nid}: {s.short_title[:80]}{tag} [{s.part}, page {s.page}]")
        print(f"   expected verdicts: {g.get('acceptable_verdicts')}")
    unverified = sum(1 for g in gold if not g.get("verified"))
    print(f"\n{len(gold)} questions | {missing} missing NCD numbers | {unverified} not yet verified by you")
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
