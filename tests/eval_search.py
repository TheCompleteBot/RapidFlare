"""Retrieval benchmark: current search_products vs fuzzy / BM25 / embedding alone vs hybrid RRF.

    .venv/bin/python -m tests.eval_search

Each query lists the product(s) that count as a correct answer (checked against the catalog).
Metrics: Hit@k (a correct product in the top k), MRR (1/rank of the first correct product, averaged),
Recall@k (share of ALL correct products found in the top k; several queries have more than one),
Precision@3, nDCG@5 (rank-weighted).
"""
import json
import math
from pathlib import Path

from agent import catalog_tools as ct
from agent.hybrid_search import hybrid_search

J2012, EAC, AIB, NRU, BLOX = "reComputer Industrial J2012", "EAC-2100", "AIB-MN33-S1", "NRU-120S", "Blox - MX1010-1"

QUERIES = [
    # (category, query, expected products)
    ("name / typo", "recomputr j2012", {J2012}),
    ("name / typo", "EAC2100", {EAC}),
    ("name / typo", "agx orin 64", {"Jetson AGX Orin 64GB"}),
    ("name / typo", "jetson nano", {"Jetson Nano"}),
    ("name / typo", "orin nano super devkit", {"Jetson Orin Nano Super Developer Kit"}),
    ("name / typo", "xavier nx 16", {"Jetson Xavier NX 16GB"}),
    ("manufacturer / line", "seeed", {J2012}),
    ("manufacturer / line", "vecow", {EAC}),
    ("manufacturer / line", "aetina mini series", {AIB}),
    ("manufacturer / line", "neousys box", {NRU}),
    ("spec term", "EN50155", {EAC}),
    ("spec term", "GMSL camera inputs", {EAC}),
    ("spec term", "IP67", {BLOX}),
    ("spec term", "JetPack 6.2", {AIB}),
    ("spec term", "QSFP 25GbE", {"IGX Thor Developer Kit Mini"}),
    ("spec term", "2.5 inch drive bays", {NRU}),
    ("spec term", "5G cellular", {AIB, EAC, J2012}),
    ("meaning", "computer for trains", {EAC}),
    ("meaning", "waterproof enclosure for outdoor use", {BLOX}),
    ("meaning", "brain for a humanoid robot", {"Jetson AGX Thor T5000"}),
    ("meaning", "safety-certified platform for industrial and medical robots",
     {"IGX Orin 700", "IGX T5000", "IGX Thor Developer Kit Mini"}),
    ("meaning", "tiny palm-sized AI box", {AIB}),
    ("meaning", "cheap kit for learning and prototyping", {"Jetson Orin Nano Super Developer Kit"}),
    ("meaning", "newest Blackwell generation module", {"Jetson AGX Thor T5000", "Jetson T4000", "IGX T5000"}),
    ("meaning", "rugged system that survives shock and vibration", {EAC, NRU, J2012}),
    ("meaning", "something to put on a factory DIN rail", {EAC, J2012}),
]

METHODS = {
    "current search_products": lambda q: [m["product_name"] for m in ct.search_products(q)["matches"]],
    "fuzzy only": lambda q: names(hybrid_search(q, signals=("fuzzy",))),
    "BM25 only": lambda q: names(hybrid_search(q, signals=("bm25",))),
    "embedding only": lambda q: names(hybrid_search(q, signals=("embedding",))),
    "hybrid RRF (all 3)": lambda q: names(hybrid_search(q)),
}


def names(result):
    # a benchmark must not silently measure a degraded system
    if result.get("signals_unavailable"):
        raise RuntimeError(f"signal unavailable during benchmark: {result['signals_unavailable']}")
    return [m["product_name"] for m in result["matches"]]


def first_hit(ranked, expected):
    return next((i + 1 for i, n in enumerate(ranked) if n in expected), None)


def metrics(ranked, expected, k):
    top = ranked[:k]
    rel = [1 if n in expected else 0 for n in top]
    dcg = sum(r / math.log2(i + 2) for i, r in enumerate(rel))
    idcg = sum(1 / math.log2(i + 2) for i in range(min(len(expected), k)))
    return {"recall": sum(rel) / len(expected), "precision": sum(rel) / k, "ndcg": dcg / idcg if idcg else 0}


def main():
    rows = {m: [] for m in METHODS}
    for cat, q, expected in QUERIES:
        for m, fn in METHODS.items():
            ranked = fn(q)
            first = first_hit(ranked, expected)
            rows[m].append({"category": cat, "query": q, "expected": sorted(expected), "ranked": ranked[:5],
                            "first_hit": first, "r1": metrics(ranked, expected, 1)["recall"],
                            "r3": metrics(ranked, expected, 3)["recall"], "r5": metrics(ranked, expected, 5)["recall"],
                            "p3": metrics(ranked, expected, 3)["precision"], "ndcg5": metrics(ranked, expected, 5)["ndcg"]})
    cats = list(dict.fromkeys(c for c, _, _ in QUERIES))
    summary = {}
    for m, rs in rows.items():
        n = len(rs)
        summary[m] = {
            "Hit@1": sum(r["first_hit"] == 1 for r in rs) / n,
            "Hit@3": sum(bool(r["first_hit"]) and r["first_hit"] <= 3 for r in rs) / n,
            "MRR": sum(1 / r["first_hit"] for r in rs if r["first_hit"]) / n,
            "Recall@1": sum(r["r1"] for r in rs) / n, "Recall@3": sum(r["r3"] for r in rs) / n,
            "Recall@5": sum(r["r5"] for r in rs) / n, "Precision@3": sum(r["p3"] for r in rs) / n,
            "nDCG@5": sum(r["ndcg5"] for r in rs) / n,
            "by_category_Hit@1": {c: f"{sum(r['first_hit'] == 1 for r in rs if r['category'] == c)}/"
                                     f"{sum(r['category'] == c for r in rs)}" for c in cats},
        }
    cols = ["Hit@1", "Hit@3", "MRR", "Recall@1", "Recall@3", "Recall@5", "Precision@3", "nDCG@5"]
    print(f"{'method':26} " + " ".join(f"{c:>11}" for c in cols))
    for m, s in summary.items():
        print(f"{m:26} " + " ".join(f"{s[c]:11.2f}" for c in cols))
    print("\nHit@1 by category:")
    for m, s in summary.items():
        print(f"  {m:26} {s['by_category_Hit@1']}")
    out = Path(__file__).resolve().parent.parent / "output" / "eval" / "retrieval.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"queries": len(QUERIES), "summary": summary, "rows": rows}, indent=1))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
