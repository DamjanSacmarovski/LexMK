"""Мери квалитет на пребарувањето: hit@K (дали очекуван член е во Топ-K) и MRR, наспроти keyword-пребарувач.

Користење:  python -m eval.run_eval [--verbose]
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

from app.config import settings  # noqa: E402
from app.keyword import keyword_search  # noqa: E402
from app.rag import search  # noqa: E402

QUESTIONS = Path(__file__).with_name("questions.jsonl")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    items = [json.loads(ln) for ln in QUESTIONS.read_text(encoding="utf-8").splitlines() if ln.strip()]
    hits = kw_hits = 0
    rr = 0.0
    t0 = time.time()
    for it in items:
        res = search(it["q"])["sources"]  # истиот пајплајн како во апликацијата
        # очекуваните членови се од консолидираниот текст (законите за измена имаат свои „Член 1, 2...“)
        doc = it.get("doc", "ЗКН")
        expect = {e if ":" in e else f"{doc}:{e}" for e in it["expect"]}
        rank = next((i + 1 for i, r in enumerate(res) if f"{r['short']}:{r['article']}" in expect), None)
        hits += rank is not None
        rr += 1 / rank if rank else 0
        kw = keyword_search(it["q"])
        kw_hits += kw["count"] > 0
        mark = "✓" if rank else "✗"
        print(f"{mark} {it['q']}")
        if args.verbose or not rank:
            print(f"    очекувано: {it['expect']}")
            print(f"    добиено:   {[(r['short'], r['article'], r['score']) for r in res]}")
    n = len(items)
    print(f"\nhit@{settings.top_k}: {hits}/{n} = {hits / n:.0%}   MRR: {rr / n:.2f}   "
          f"keyword (било каков резултат): {kw_hits}/{n}   ({(time.time() - t0) / n:.2f}s/прашање)")


if __name__ == "__main__":
    main()
