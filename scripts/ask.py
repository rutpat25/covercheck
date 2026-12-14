"""Ask CoverCheck a question from the terminal (no web app needed).

    python scripts/ask.py "Is CPAP covered for sleep apnea with an AHI of 20?"
    python scripts/ask.py --search-only "home oxygen"     # just show what retrieval finds
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from covercheck.answer import ask  # noqa: E402
from covercheck.index import load_index  # noqa: E402
from covercheck.llm import LLMError, get_llm  # noqa: E402
from covercheck.retrieve import Retriever  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("question")
    p.add_argument("--search-only", action="store_true", help="show retrieved chunks, do not call the LLM")
    p.add_argument("--mode", default="hybrid", choices=["hybrid", "dense", "keyword"])
    args = p.parse_args()

    retriever = Retriever(load_index())
    if args.search_only:
        res = retriever.search(args.question, mode=args.mode)
        print(f"best similarity: {res.best_similarity:.3f}\n")
        for n, h in enumerate(res.hits, 1):
            c = h.chunk
            print(f"{n}. NCD {c.ncd_id} {c.title[:60]} | {c.subsection} | sim={h.similarity:.3f} "
                  f"dense#{h.dense_rank} keyword#{h.keyword_rank}")
            print("   " + c.text[:200].replace("\n", " ") + "...\n")
        return 0

    try:
        a = ask(args.question, retriever, get_llm())
    except LLMError as exc:
        print(f"LLM problem: {exc}")
        return 1
    print(f"\nVERDICT: {a.verdict_label}")
    print(f"ANSWER:  {a.one_line_answer}")
    for title, items in [("Coverage criteria", a.coverage_criteria),
                         ("Documentation to gather", a.documentation_checklist),
                         ("Limits and exclusions", a.limits_and_exclusions)]:
        if items:
            print(f"\n{title}:")
            for it in items:
                print(f"  - {it.text}  [NCD {it.source}]")
    if a.follow_up_question:
        print(f"\nFollow-up: {a.follow_up_question}")
    for w in a.warnings:
        print(f"\nWARNING: {w}")
    print(f"\n(model {a.model}, {a.latency_ms} ms, best similarity {a.best_similarity:.3f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
