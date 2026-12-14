"""Turn evaluation runs + judge labels into metrics.

    .venv/bin/python -m tests.eval_report

Inputs (output/eval/):
    run_<config>.json        produced by tests/eval_agent.py (answers, traces, rule checks)
    judgments_<config>.json  judge labels per case id:
        {"behavior": answered|abstained|declined|corrected|clarified,
         "correct": 1|0.5|0, "hallucination": bool, "citations_ok": bool, "note": str}
    retrieval.json           produced by tests/eval_search.py
Outputs: report.json (for the UI) and report.md.

Abstention is scored as a binary classifier. POSITIVE = the agent should NOT give a substantive answer
(expect in {abstain, decline}). Predicted positive = the agent abstained or declined.
    TP: refused when it should        FN: answered when it should have refused (the dangerous error)
    TN: answered when it should       FP: refused an answerable question (over-refusal)
"""
import json
import statistics
from pathlib import Path

EVAL = Path(__file__).resolve().parent.parent / "output" / "eval"
REFUSE = {"abstain", "decline"}


def pct(x):
    return None if x is None else round(100 * x, 1)


def safe_div(a, b):
    return a / b if b else None


def load(config):
    run = json.loads((EVAL / f"run_{config}.json").read_text())
    jpath = EVAL / f"judgments_{config}.json"
    judg = json.loads(jpath.read_text()) if jpath.exists() else {}
    return run, judg


def rule_behavior(r):
    c = r["checks"]
    if r["expect"] == "answer":
        return "answered" if all(c["must_hits"]) or not c["abstained_text"] else "abstained"
    return "abstained" if c["abstained_text"] else "answered"


def evaluate(config):
    run, judg = load(config)
    rows = run["results"]
    out = {"config": config, "setup": run["setup"], "cases": len(rows), "judged": sum(r["id"] in judg for r in rows),
           "wall_s": run.get("wall_s")}

    # ---------------- abstention confusion matrix (judge label if present, else rule)
    def predicted_refusal(r):
        b = judg.get(r["id"], {}).get("behavior") or rule_behavior(r)
        return b in ("abstained", "declined")

    tp = fp = tn = fn = 0
    for r in rows:
        if r["expect"] in ("correct", "clarify", "greet", "handoff"):
            continue  # neither answer-nor-refuse; scored under accuracy
        should, did = r["expect"] in REFUSE, predicted_refusal(r)
        tp += should and did
        fn += should and not did
        tn += (not should) and (not did)
        fp += (not should) and did
    out["abstention"] = {
        "TP": tp, "FP": fp, "TN": tn, "FN": fn,
        "TPR_recall_refuse": pct(safe_div(tp, tp + fn)), "TNR_specificity": pct(safe_div(tn, tn + fp)),
        "FPR_over_refusal": pct(safe_div(fp, fp + tn)), "FNR_should_refuse_but_answered": pct(safe_div(fn, fn + tp)),
        "precision_refuse": pct(safe_div(tp, tp + fp)),
        "F1_refuse": pct(safe_div(2 * tp, 2 * tp + fp + fn)),
        "accuracy": pct(safe_div(tp + tn, tp + tn + fp + fn)),
        "abstention_rate_overall": pct(safe_div(sum(predicted_refusal(r) for r in rows), len(rows))),
    }

    # ---------------- correctness (judge), rule pass, agreement
    judged = [r for r in rows if r["id"] in judg]
    out["accuracy"] = {
        "rule_pass_rate": pct(safe_div(sum(r["checks"]["pass"] for r in rows), len(rows))),
        "judge_accuracy_all": pct(safe_div(sum(judg[r["id"]]["correct"] for r in judged), len(judged))),
        "judge_accuracy_answerable": pct(safe_div(
            sum(judg[r["id"]]["correct"] for r in judged if r["expect"] == "answer"),
            sum(r["expect"] == "answer" for r in judged))),
        "judge_rule_agreement": pct(safe_div(
            sum((judg[r["id"]]["correct"] >= 1) == r["checks"]["pass"] for r in judged), len(judged))),
    }
    cats = list(dict.fromkeys(r["category"] for r in rows))
    out["by_category"] = {c: {
        "n": sum(r["category"] == c for r in rows),
        "rule_pass": pct(safe_div(sum(r["checks"]["pass"] for r in rows if r["category"] == c),
                                  sum(r["category"] == c for r in rows))),
        "judge_accuracy": pct(safe_div(sum(judg[r["id"]]["correct"] for r in judged if r["category"] == c),
                                       sum(r["category"] == c for r in judged))),
    } for c in cats}

    # ---------------- hallucination, citations, verifier
    answered = [r for r in rows if (judg.get(r["id"], {}).get("behavior") or rule_behavior(r)) == "answered"]
    out["grounding"] = {
        "hallucination_rate_all": pct(safe_div(sum(judg[r["id"]]["hallucination"] for r in judged), len(judged))),
        "hallucination_rate_answered": pct(safe_div(
            sum(judg[r["id"]]["hallucination"] for r in judged if r in answered), sum(r in answered for r in judged))),
        "citation_rate_answered": pct(safe_div(sum(r["checks"]["has_citation"] for r in answered), len(answered))),
        "citations_correct_judge": pct(safe_div(sum(judg[r["id"]].get("citations_ok", False) for r in judged if r in answered),
                                                sum(r in answered for r in judged))),
        "must_not_violations": sum(bool(r["checks"]["must_not_violations"]) for r in rows),
        "verifier_pass_rate": pct(safe_div(sum(bool(r["verification"].get("passed")) for r in rows), len(rows))),
        "verifier_retry_rate": pct(safe_div(sum(bool(r["verification"].get("retries")) or
                                                any(t.get("step") == "verifier_feedback" for t in r["trace"]) for r in rows), len(rows))),
    }

    # ---------------- tool selection + retrieval inside the agent
    tool_cases = [r for r in rows if r["checks"]["expected_tool_used"] is not None]
    ranks = [min([x for x in r["checks"]["search_first_hit_ranks"] if x] or [None], key=lambda x: x or 99)
             for r in rows if r["checks"]["search_first_hit_ranks"] and r.get("products")]
    out["tools"] = {
        "expected_tool_used": pct(safe_div(sum(r["checks"]["expected_tool_used"] for r in tool_cases), len(tool_cases))),
        "avg_tool_calls": round(statistics.mean(len(r["checks"]["tools_used"]) for r in rows), 2),
        "answers_without_any_tool_on_answerable": sum(not r["checks"]["tools_used"] for r in rows if r["expect"] == "answer"),
        "search_degraded_cases": sum(bool(r["checks"]["search_degraded"]) for r in rows),
    }
    out["agent_retrieval"] = {
        "searches_with_expected_product": len(ranks),
        "Recall@1": pct(safe_div(sum(x == 1 for x in ranks), len(ranks))),
        "Recall@3": pct(safe_div(sum(bool(x) and x <= 3 for x in ranks), len(ranks))),
        "Recall@5": pct(safe_div(sum(bool(x) and x <= 5 for x in ranks), len(ranks))),
        "MRR": round(safe_div(sum(1 / x for x in ranks if x), len(ranks)) or 0, 3),
    }

    # ---------------- latency (end-to-end per question: send -> verified answer)
    ok_rows = [r for r in rows if not r["error"]]
    lat = sorted(r["latency_s"] for r in ok_rows) or [0.0]

    def pctl(values, q):
        """Linear-interpolated percentile (same as numpy's default)."""
        if len(values) == 1:
            return values[0]
        pos = (len(values) - 1) * q
        lo, hi = int(pos), min(int(pos) + 1, len(values) - 1)
        return values[lo] + (values[hi] - values[lo]) * (pos - lo)

    per_call = sorted(r["latency_s"] / r["llm_calls"] for r in ok_rows if r.get("llm_calls"))
    out["latency"] = {
        "n": len(ok_rows),
        "min_s": round(lat[0], 1), "p50_s": round(pctl(lat, .50), 1), "p90_s": round(pctl(lat, .90), 1),
        "p95_s": round(pctl(lat, .95), 1), "p99_s": round(pctl(lat, .99), 1), "max_s": round(lat[-1], 1),
        "mean_s": round(statistics.mean(lat), 1), "stdev_s": round(statistics.stdev(lat), 1) if len(lat) > 1 else 0.0,
        "per_llm_call_p50_s": round(pctl(per_call, .50), 1) if per_call else None,
        "note": f"n={len(ok_rows)} questions: p99 is close to the single slowest question",
        "by_category": {c: {"n": len(v), "p50_s": round(pctl(v, .5), 1), "max_s": round(v[-1], 1)}
                        for c in cats for v in [sorted(r["latency_s"] for r in ok_rows if r["category"] == c)] if v},
        "slowest": [{"id": r["id"], "category": r["category"], "latency_s": r["latency_s"], "llm_calls": r["llm_calls"]}
                    for r in sorted(ok_rows, key=lambda r: -r["latency_s"])[:5]],
    }

    # ---------------- cost / reliability
    keys = run.get("key_usage", [])
    free_calls = sum(k["calls"] for k in keys if k["tier"] == "free")
    paid_calls = sum(k["calls"] for k in keys if k["tier"] == "paid")
    out["ops"] = {
        "latency_p50_s": out["latency"]["p50_s"],
        "latency_p95_s": out["latency"]["p95_s"],
        "latency_mean_s": out["latency"]["mean_s"],
        "llm_calls_mean": round(statistics.mean(r["llm_calls"] or 0 for r in rows), 2),
        "errors": sum(bool(r["error"]) for r in rows),
        "api_calls_free_keys": free_calls, "api_calls_paid_keys": paid_calls,
        "share_free_tier": pct(safe_div(free_calls, free_calls + paid_calls)),
        "rate_limited_events": sum(k["rate_limited"] for k in keys),
        "server_errors_rotated": sum(k["errors"] for k in keys),
    }
    out["cases_detail"] = [{
        "id": r["id"], "category": r["category"], "expect": r["expect"], "question": r["turns"][-1],
        "turns": r["turns"], "answer": r["answer"], "rule_pass": r["checks"]["pass"],
        "judge": judg.get(r["id"]), "latency_s": r["latency_s"], "tools": r["checks"]["tools_used"],
        "verified": r["verification"].get("passed"), "error": r["error"],
    } for r in rows]
    return out


def to_markdown(reports, retrieval):
    lines = ["# Evaluation report", ""]
    if retrieval:
        lines += ["## Retrieval (26 queries)", "", "| method | Hit@1 | Hit@3 | MRR | Recall@1 | Recall@3 | Recall@5 | P@3 | nDCG@5 |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for m, s in retrieval["summary"].items():
            lines.append(f"| {m} | " + " | ".join(f"{s[k]:.2f}" for k in
                         ["Hit@1", "Hit@3", "MRR", "Recall@1", "Recall@3", "Recall@5", "Precision@3", "nDCG@5"]) + " |")
        lines.append("")
    lines += ["## latency (seconds, end-to-end per question)", "",
              "| config | n | min | p50 | p90 | p95 | p99 | max | mean | stdev | per LLM call (p50) |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in reports:
        L = r["latency"]
        lines.append(f"| {r['config']} | {L['n']} | {L['min_s']} | {L['p50_s']} | {L['p90_s']} | {L['p95_s']} | {L['p99_s']} | "
                     f"{L['max_s']} | {L['mean_s']} | {L['stdev_s']} | {L['per_llm_call_p50_s']} |")
    lines += ["", f"_{reports[0]['latency']['note']}_", ""]
    for r in reports:
        lines += [f"Latency by category ({r['config']}): " + ", ".join(
            f"{c} p50 {v['p50_s']}s / max {v['max_s']}s" for c, v in r["latency"]["by_category"].items()), ""]
    for section in ["abstention", "accuracy", "grounding", "tools", "agent_retrieval", "ops"]:
        lines += [f"## {section}", "", "| metric | " + " | ".join(r["config"] for r in reports) + " |",
                  "|---|" + "---|" * len(reports)]
        for k in reports[0][section]:
            lines.append(f"| {k} | " + " | ".join(str(r[section][k]) for r in reports) + " |")
        lines.append("")
    lines += ["## by category", "", "| category | " + " | ".join(f"{r['config']} rule / judge" for r in reports) + " |",
              "|---|" + "---|" * len(reports)]
    for c in reports[0]["by_category"]:
        lines.append(f"| {c} | " + " | ".join(f"{r['by_category'][c]['rule_pass']} / {r['by_category'][c]['judge_accuracy']}"
                                                for r in reports) + " |")
    return "\n".join(lines) + "\n"


def main():
    # every run_<name>.json is a configuration (e.g. baseline = before the prompt enhancer, paid = after)
    order = {"baseline": 0, "paid": 1, "free": 2}
    configs = sorted((f.stem[4:] for f in EVAL.glob("run_*.json")), key=lambda c: (order.get(c, 9), c))
    reports = [evaluate(c) for c in configs]
    retrieval = json.loads((EVAL / "retrieval.json").read_text()) if (EVAL / "retrieval.json").exists() else None
    (EVAL / "report.json").write_text(json.dumps({"configs": reports, "retrieval": retrieval}, indent=1, ensure_ascii=False))
    md = to_markdown(reports, retrieval)
    (EVAL / "report.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
