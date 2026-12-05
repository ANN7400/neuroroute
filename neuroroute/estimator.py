"""Complexity estimator: cheap heuristics first, optional small-LLM refinement."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .tools import CalcResult, Retriever, try_calculate

_RISK = re.compile(
    r"\b(?:dos(?:e|es|age)|medic\w+|warfarin|ibuprofen|diagnos\w+|symptom\w*|overdos\w+|prescri\w+|"
    r"legal\w*|lawyer|attorney|sue|evict\w*|landlord|lawsuit|invest\w*|retirement|crypto\w*|mortgage|"
    r"loan|taxes|suicid\w+|permanently\s+delete|production\s+(?:database|db|server)|rm\s+-rf|"
    r"drop\s+(?:table|database)|is\s+it\s+safe|safe\s+to\s+(?:take|start|use|mix))\b",
    re.I,
)
_REASON = re.compile(
    r"\b(?:compare|contrast|trade-?offs?|design|architect\w*|prove|derive|analy[sz]e|why|explain how|"
    r"step by step|optimi[sz]e|probability|arrangements?|permutations?|combinations?|solve|puzzle|"
    r"if all|next number|sequence|strategy|evaluate|how many hours)\b",
    re.I,
)
_MULTI = re.compile(r"\b(?:then|and also|after that|first|finally|step)\b", re.I)


@dataclass
class Estimate:
    score: float                     # 0 (trivial) .. 1 (very hard)
    needs_rag: bool
    needs_tool: bool
    tool_only: bool
    high_risk: bool
    retrieval_score: float
    reasons: list[str] = field(default_factory=list)
    calc: CalcResult | None = None
    source: str = "heuristic"


def heuristic(query: str, kb: Retriever) -> Estimate:
    reasons: list[str] = []
    calc = try_calculate(query)
    if calc and calc.leftover_words <= 6:
        return Estimate(0.05, False, True, True, False, 0.0,
                        [f"pure arithmetic -> calculator ({calc.expression})"], calc)

    words = len(query.split())
    score = min(words / 80, 0.2)

    hits = kb.search(query)
    top = hits[0].score if hits else 0.0
    needs_rag = kb.is_relevant(query, hits)
    if needs_rag:
        score += 0.10
        reasons.append(f"knowledge-base match (similarity {top:.2f})")

    r = _REASON.findall(query)
    if r:
        score += min(0.15 * len(r), 0.45)
        reasons.append("reasoning cues: " + ", ".join(sorted({x.lower() for x in r})))
    if _MULTI.search(query):
        score += 0.08
        reasons.append("multi-step wording")
    nums = re.findall(r"\d+(?:\.\d+)?", query)
    if len(nums) >= 2 and words >= 15:
        score += 0.20
        reasons.append("quantitative word problem")

    risk = _RISK.findall(query)
    if risk:
        score = max(score, 0.75)
        reasons.append("high-stakes topic: " + ", ".join(sorted({x.lower() for x in risk})))
    if not reasons:
        reasons.append("short factual question")
    return Estimate(round(min(score, 1.0), 3), needs_rag, bool(calc), False, bool(risk), top, reasons, calc)


LEVEL_SCORE = {"easy": 0.15, "moderate": 0.45, "high": 0.8}
