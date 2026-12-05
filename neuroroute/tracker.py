"""Cost / latency / path tracking across requests (session + JSONL log)."""
from __future__ import annotations

import json
import time
from pathlib import Path

from . import config
from .pipeline import Result

LOG = config.ROOT / "logs" / "requests.jsonl"


def baseline_large_cost(res: Result) -> float:
    """Estimated cost of answering the same query with the large model only (one call)."""
    gens = [c for c in res.calls if c.role == "generate"]
    out_t = gens[-1].out_tokens if gens else 30
    in_t = gens[0].in_tokens if gens else len(res.query) // 4 + 60
    return config.cost("large", in_t, out_t)


def summarize(res: Result) -> dict:
    return {
        "time": time.strftime("%H:%M:%S"),
        "query": res.query,
        "complexity": res.plan.complexity if res.plan else "-",
        "path": res.path or "calculator",
        "final_tier": res.final_tier,
        "escalations": res.escalations,
        "confidence": round(res.confidence, 2),
        "calls": len(res.calls),
        "in_tokens": res.in_tokens,
        "out_tokens": res.out_tokens,
        "cost_usd": round(res.cost, 6),
        "latency_s": round(res.latency_s, 3),
        "baseline_large_usd": round(baseline_large_cost(res), 6),
        "flagged": res.flagged,
        "simulated": res.simulated,
    }


class Tracker:
    def __init__(self, log: bool = True):
        self.rows: list[dict] = []
        self.log = log

    def add(self, res: Result) -> dict:
        row = summarize(res)
        self.rows.append(row)
        if self.log:
            LOG.parent.mkdir(exist_ok=True)
            with LOG.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return row

    def totals(self) -> dict:
        n = len(self.rows)
        if not n:
            return {"requests": 0, "cost": 0.0, "avg_latency": 0.0, "escalations": 0, "savings_pct": 0.0}
        cost = sum(r["cost_usd"] for r in self.rows)
        base = sum(r["baseline_large_usd"] for r in self.rows)
        return {
            "requests": n,
            "cost": cost,
            "avg_latency": sum(r["latency_s"] for r in self.rows) / n,
            "escalations": sum(r["escalations"] for r in self.rows),
            "savings_pct": (1 - cost / base) * 100 if base else 0.0,
        }
