"""Benchmark: NeuroRoute vs fixed pipelines on data/benchmark.json.

    python -m neuroroute.benchmark --budget 0.5            # all 40 queries x 4 configs
    python -m neuroroute.benchmark --limit 12              # quick smoke run

Accuracy is keyword-match against the `accept` list of each query (a simple, transparent check).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from . import config
from .llm import make_client
from .pipeline import NeuroRoute

CONFIGS = ["fixed_small", "fixed_large", "fixed_full", "neuroroute"]
LABELS = {"fixed_small": "Always small", "fixed_large": "Always large",
          "fixed_full": "Always RAG+large+verify", "neuroroute": "NeuroRoute"}
RESULTS = config.ROOT / "results"


def is_correct(answer: str, accept: list[str]) -> bool:
    a = answer.lower().replace(",", "")
    return any(x.lower() in a for x in accept)


def load_queries(limit: int | None = None) -> list[dict]:
    qs = json.loads((config.ROOT / "data" / "benchmark.json").read_text(encoding="utf-8"))
    if limit:  # stratified: take a round-robin across categories
        by: dict[str, list] = {}
        for q in qs:
            by.setdefault(q["category"], []).append(q)
        out = []
        while len(out) < limit and any(by.values()):
            for k in list(by):
                if by[k] and len(out) < limit:
                    out.append(by[k].pop(0))
        return out
    return qs


def run(client, budget: float = 0.5, limit: int | None = None, configs=CONFIGS, progress=None) -> dict:
    nr = NeuroRoute(client)
    queries = load_queries(limit)
    rows = []
    total = len(queries) * len(configs)
    done = 0
    for q in queries:
        for cfg in configs:
            try:
                res = nr.run(q["query"], budget=budget) if cfg == "neuroroute" else nr.run_fixed(q["query"], cfg)
                ans, err = res.answer, ""
            except Exception as exc:  # keep going on API hiccups
                res, ans, err = None, "", str(exc)[:200]
            rows.append({
                "id": q["id"], "category": q["category"], "config": cfg, "correct": is_correct(ans, q["accept"]),
                "answer": ans[:300], "error": err,
                "cost": res.cost if res else 0.0, "latency_s": res.latency_s if res else 0.0,
                "final_tier": res.final_tier if res else "", "escalations": res.escalations if res else 0,
                "calls": len(res.calls) if res else 0,
            })
            done += 1
            if progress:
                progress(done / total, f"{q['id']} / {cfg}")
    summary = {}
    for cfg in configs:
        r = [x for x in rows if x["config"] == cfg]
        n = len(r) or 1
        summary[cfg] = {
            "label": LABELS[cfg], "n": len(r),
            "accuracy": sum(x["correct"] for x in r) / n,
            "avg_cost": sum(x["cost"] for x in r) / n,
            "total_cost": sum(x["cost"] for x in r),
            "avg_latency_s": sum(x["latency_s"] for x in r) / n,
            "escalation_rate": sum(1 for x in r if x["escalations"]) / n,
            "errors": sum(1 for x in r if x["error"]),
        }
    for cfg in configs:
        for ref in ("fixed_large", "fixed_full"):
            if ref in summary and summary[ref]["avg_cost"]:
                summary[cfg][f"cost_vs_{ref}"] = summary[cfg]["avg_cost"] / summary[ref]["avg_cost"]
    by_cat = {}
    for cfg in configs:
        for cat in sorted({x["category"] for x in rows}):
            r = [x for x in rows if x["config"] == cfg and x["category"] == cat]
            by_cat.setdefault(cat, {})[cfg] = sum(x["correct"] for x in r) / (len(r) or 1)
    return {
        "provider": client.provider, "simulated": bool(client.simulated), "models": client.models,
        "budget": budget, "n_queries": len(queries), "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "summary": summary, "by_category": by_cat, "rows": rows,
    }


def to_markdown(rep: dict) -> str:
    lines = ["| Pipeline | Accuracy | Avg cost / query | Avg latency | Cost vs always-large | Escalated |",
             "|---|---|---|---|---|---|"]
    for cfg, s in rep["summary"].items():
        rel = s.get("cost_vs_fixed_large")
        lines.append(f"| {s['label']} | {s['accuracy']:.0%} | ${s['avg_cost']:.5f} | {s['avg_latency_s']:.2f}s | "
                     f"{rel:.0%} | {s['escalation_rate']:.0%} |" if rel is not None else
                     f"| {s['label']} | {s['accuracy']:.0%} | ${s['avg_cost']:.5f} | {s['avg_latency_s']:.2f}s | - | - |")
    return "\n".join(lines)


def save(rep: dict) -> Path:
    RESULTS.mkdir(exist_ok=True)
    p = RESULTS / f"benchmark_{rep['provider']}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    p.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    (RESULTS / f"latest_{rep['provider']}.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    return p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=float, default=0.5)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--provider", default=None)
    a = ap.parse_args()
    client = make_client(a.provider)
    if client.simulated:
        print("!! MOCK MODE: tokens, latency and confidence are simulated. Do NOT report these numbers.\n")
    rep = run(client, a.budget, a.limit, progress=lambda f, m: print(f"\r{f:5.0%} {m:<24}", end="", flush=True))
    print()
    print(to_markdown(rep))
    print("\nAccuracy by category:", json.dumps(rep["by_category"], indent=1))
    print("saved:", save(rep))


if __name__ == "__main__":
    main()
