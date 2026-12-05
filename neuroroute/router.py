"""Turns an Estimate + budget into an execution plan (the model/tool graph)."""
from __future__ import annotations

from dataclasses import dataclass, field

from .estimator import Estimate

TIERS = ["small", "medium", "large"]
VERIFIER_TIER = "medium"  # independent strict-grader prompt, run on the mid-tier model


def thresholds(budget: float) -> dict[str, float]:
    """budget 0 = cheapest, 1 = most accurate."""
    b = max(0.0, min(1.0, budget))
    return {
        "easy": 0.20 + 0.20 * (1 - b),   # score below this -> small model
        "high": 0.55 + 0.15 * (1 - b),   # score at/above this -> large model
        "conf": 0.50 + 0.35 * b,         # verifier confidence needed to accept an answer
    }


@dataclass
class Plan:
    complexity: str
    tier: str                 # small | medium | large | tool
    use_rag: bool
    use_tool: bool
    tool_only: bool
    verify: str               # none | heuristic | llm
    nodes: list[str] = field(default_factory=list)


def make_plan(est: Estimate, budget: float) -> Plan:
    th = thresholds(budget)
    if est.tool_only:
        return Plan("easy", "tool", False, True, True, "none", ["estimate", "calculator", "answer"])
    if est.high_risk or est.score >= th["high"]:
        complexity, tier = "high", "large"
    elif est.score >= th["easy"]:
        complexity, tier = "moderate", "medium"
    else:
        complexity, tier = "easy", "small"
    verify = "llm" if (complexity != "easy" or est.needs_rag or budget >= 0.75) else "heuristic"
    nodes = ["estimate"]
    if est.needs_rag:
        nodes.append("retrieve")
    if est.needs_tool:
        nodes.append("calculator")
    nodes.append(f"generate:{tier}")
    nodes.append("verify:llm" if verify == "llm" else "verify:heuristic")
    nodes.append("answer")
    return Plan(complexity, tier, est.needs_rag, est.needs_tool, False, verify, nodes)
