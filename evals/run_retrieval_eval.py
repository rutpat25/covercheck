"""Retrieval eval: does search find the right policy? (free: no LLM calls)

    python evals/run_retrieval_eval.py

Metrics, per search mode (keyword only, semantic only, hybrid):
  hit@1  - the very first result is from the right NCD
  hit@3  - the right NCD is somewhere in the top 3 results
  hit@6  - ... in the top 6 (that is what the LLM sees by default)
  MRR    - mean reciprocal rank: 1.0 if always first, 0.5 if always second, ...

It also shows how "similar" the best result is for in-scope vs out-of-scope
questions, and suggests a MIN_SIMILARITY threshold for abstaining.
"""

from __future__ import annotations

import csv
import statistics

from common import load_gold, md_table, pct

from covercheck import config
from covercheck.index import load_index
from covercheck.retrieve import Retriever

MODES = ["keyword", "dense", "hybrid"]
KS = [1, 3, 6]


def first_rank(result, expected: set[str]) -> int | None:
    for rank, h in enumerate(result.hits, start=1):
        if h.chunk.ncd_id in expected:
            return rank
    return None


def main() -> int:
    gold = load_gold()
    retriever = Retriever(load_index())
    scored = [g for g in gold if g.get("expected_ncds")]
    out_scope = [g for g in gold if g["type"] == "out_of_scope"]
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    rows, per_question = [], []
    for mode in MODES:
        hits = {k: 0 for k in KS}
        rr = []
        for g in scored:
            res = retriever.search(g["question"], top_k=max(KS), mode=mode)
            r = first_rank(res, set(g["expected_ncds"]))
            for k in KS:
                hits[k] += int(r is not None and r <= k)
            rr.append(1 / r if r else 0.0)
            per_question.append({"id": g["id"], "mode": mode, "rank": r or "", "top_ncds": " ".join(res.ncd_ids),
                                 "expected": " ".join(g["expected_ncds"]), "question": g["question"]})
        rows.append([mode] + [pct(hits[k], len(scored)) for k in KS] + [f"{statistics.mean(rr):.2f}"])

    table = md_table(["mode"] + [f"hit@{k}" for k in KS] + ["MRR"], rows)
    print(f"\nRetrieval on {len(scored)} questions with a known answer\n")
    print(table)

    # misses for hybrid (the mode the app uses)
    misses = [p for p in per_question if p["mode"] == "hybrid" and (p["rank"] == "" or p["rank"] > 3)]
    if misses:
        print("\nHybrid misses (right NCD not in top 3). Look at these: they are your next improvements.")
        for m in misses:
            print(f"  {m['id']}: expected {m['expected']}, got {m['top_ncds']} | {m['question'][:70]}")

    # similarity threshold analysis
    ins = [retriever.search(g["question"]).best_similarity for g in scored]
    outs = [retriever.search(g["question"]).best_similarity for g in out_scope]
    print("\nBest-match similarity (higher = closer):")
    print(f"  in-scope     min {min(ins):.3f}  median {statistics.median(ins):.3f}")
    if outs:
        print(f"  out-of-scope max {max(outs):.3f}  median {statistics.median(outs):.3f}")
        best_t, best_acc = None, -1.0
        for t in sorted(set(ins + outs)):
            acc = (sum(s >= t for s in ins) + sum(s < t for s in outs)) / (len(ins) + len(outs))
            if acc > best_acc:
                best_t, best_acc = t, acc
        print(f"  threshold that best separates them: {best_t:.3f} ({best_acc:.0%} correct). "
              f"Current MIN_SIMILARITY = {config.MIN_SIMILARITY}")
        print("  Tip: pick a value a bit BELOW the lowest in-scope score, so real questions are never "
              "refused; the LLM itself handles the rest (it can still say 'no national policy').")

    (config.RESULTS_DIR / "retrieval.md").write_text(table + "\n")
    with open(config.RESULTS_DIR / "retrieval_per_question.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_question[0].keys()))
        w.writeheader()
        w.writerows(per_question)
    print(f"\nSaved {config.RESULTS_DIR / 'retrieval.md'} and retrieval_per_question.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
