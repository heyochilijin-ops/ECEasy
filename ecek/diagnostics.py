"""Task 2.4 — retrieval diagnostics.

Two modes:

    --query "..."     show, for one question, every stage of the pipeline: the chunk, its
                      dense rank, its BM25 rank, its fused position and its re-ranked
                      position, plus whether a named reference course was found.

    --benchmark       print the per-category summary of the latest evaluation run, so a
                      change to retrieval can be judged without opening the JSON by hand.

Examples

    python -m ecek.diagnostics --query "prerequisites for ELEC 3200" --expect "ELEC 3200"
    python -m ecek.diagnostics --benchmark --config hybrid_rerank
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"


def show_query(query: str, expect: str | None, config: str, k: int) -> int:
    from ecek.retrieval import load

    r = load()
    hits = r.search(query, k=k, config=config)
    print(f"query   : {query}")
    print(f"config  : {config}")
    print(f"expected: {expect or '—'}\n")
    header = f"{'#':<3}{'code':<12}{'section':<34}{'dense':>6}{'bm25':>6}{'fuse':>7}{'rerank':>7}  relevant"
    print(header)
    print("-" * len(header))
    found = False
    for h in hits:
        st = h["stages"]
        relevant = bool(expect) and expect.replace(" ", "").upper() in h["code"].replace(" ", "").upper()
        found = found or relevant
        print(f"{h['rank']:<3}{h['code']:<12}{h['section'][:33]:<34}"
              f"{str(st.get('dense', '—')):>6}{str(st.get('bm25', '—')):>6}"
              f"{(h['fusion_score'] or 0):>7.4f}{str(st.get('rerank', '—')):>7}  {'yes' if relevant else ''}")
    if expect:
        print(f"\nreference document found in top {k}: {'YES' if found else 'NO'}")
    return 0 if (not expect or found) else 2


def show_benchmark(config: str) -> int:
    path = REPORTS / f"eval_{config}_latest.json"
    if not path.exists():
        print(f"no results at {path}; run: python -m ecek.eval --config {config}")
        return 1
    data = json.loads(path.read_text(encoding="utf-8"))
    s = data["summary"]
    print(f"config: {s['config']}   questions: {s['questions']}")
    print(f"recall@5 {s['recall_at_5']}   precision@5 {s['precision_at_5']}   mrr {s['mrr']}")
    print(f"evidence@5 {s['evidence_at_5']}   median latency {s['median_latency_s']}s\n")
    print(f"{'category':<36}{'n':>4}{'answerable':>11}{'recall@5':>10}{'mrr':>8}{'top score':>11}")
    for cat, row in s["by_category"].items():
        print(f"{cat:<36}{row['n']:>4}{row['answerable']:>11}"
              f"{str(row['recall_at_5']):>10}{str(row['mrr']):>8}{row['mean_top_score']:>11}")
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--query")
    ap.add_argument("--expect")
    ap.add_argument("--config", default="hybrid_rerank")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--benchmark", action="store_true")
    args = ap.parse_args()
    if args.benchmark:
        raise SystemExit(show_benchmark(args.config))
    if not args.query:
        ap.error("--query or --benchmark is required")
    raise SystemExit(show_query(args.query, args.expect, args.config, args.k))


if __name__ == "__main__":
    main()
