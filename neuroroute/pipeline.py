"""NeuroRoute pipeline: Input -> Complexity Estimator -> Model/Tool Graph -> Execution
-> Confidence Check -> Escalation / Termination."""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field

from . import config, estimator, router
from .llm import Client, LLMResult
from .router import TIERS, Plan, thresholds
from .tools import Hit, Retriever

SYS_GEN = ("You are a precise assistant. Answer in at most 3 short sentences. "
           "If CONTEXT is provided, rely on it and say so if it lacks the answer. "
           "If a TOOL RESULT is provided, treat it as correct.")
SYS_RISK = (" This is a high-stakes question: be accurate and careful, state uncertainty honestly, "
            "and recommend a qualified professional or a safe next step where appropriate.")
SYS_VERIFY = ('You are a strict answer verifier. Reply with ONLY a JSON object: '
              '{"confidence": <integer 0-100>, "supported": true|false, "issue": "<short reason>"}.')
HEDGES = ("i'm not sure", "i am not sure", "i don't know", "cannot determine", "not enough information",
          "unable to", "as an ai", "does not contain")


@dataclass
class CallRecord:
    role: str
    tier: str
    model: str
    in_tokens: int
    out_tokens: int
    cost: float
    latency_s: float
    simulated: bool


@dataclass
class Step:
    kind: str       # estimate | retrieve | tool | generate | verify | escalate | answer
    label: str
    detail: str = ""
    tier: str = ""
    status: str = "ok"


@dataclass
class Result:
    query: str
    mode: str = "neuroroute"
    answer: str = ""
    confidence: float = 0.0
    estimate: estimator.Estimate | None = None
    plan: Plan | None = None
    calls: list[CallRecord] = field(default_factory=list)
    steps: list[Step] = field(default_factory=list)
    retrieval: list[Hit] = field(default_factory=list)
    escalations: int = 0
    final_tier: str = ""
    flagged: str = ""
    extra_latency_s: float = 0.0
    simulated: bool = False

    @property
    def cost(self) -> float:
        return sum(c.cost for c in self.calls)

    @property
    def latency_s(self) -> float:
        return sum(c.latency_s for c in self.calls) + self.extra_latency_s

    @property
    def in_tokens(self) -> int:
        return sum(c.in_tokens for c in self.calls)

    @property
    def out_tokens(self) -> int:
        return sum(c.out_tokens for c in self.calls)

    @property
    def path(self) -> str:
        return " > ".join(s.label for s in self.steps if s.kind in ("retrieve", "tool", "generate", "escalate"))


def _parse_json(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass
    return None


def heuristic_confidence(answer: str) -> float:
    a = answer.strip().lower()
    if not a:
        return 0.0
    c = 0.9
    if any(h in a for h in HEDGES):
        c -= 0.35
    if len(a.split()) < 2:
        c -= 0.2
    return max(0.0, c)


class NeuroRoute:
    def __init__(self, client: Client, retriever: Retriever | None = None):
        self.client = client
        self.kb = retriever or Retriever()

    # ----------------------------------------------------------- primitives
    def _call(self, res: Result, role: str, tier: str, system: str, prompt: str,
              max_tokens: int, meta: dict) -> LLMResult:
        r = self.client.complete(tier, system, prompt, max_tokens=max_tokens, meta={"role": role, **meta})
        res.calls.append(CallRecord(role, tier, r.model, r.in_tokens, r.out_tokens,
                                    config.cost(tier, r.in_tokens, r.out_tokens), r.latency_s, r.simulated))
        res.simulated = res.simulated or r.simulated
        return r

    def _generate(self, res, tier, query, hits, tool_val, risk, difficulty) -> str:
        parts = []
        if hits:
            parts.append("CONTEXT:\n" + self.kb.format(hits))
        if tool_val:
            parts.append(f"TOOL RESULT: {tool_val}")
        parts.append(f"QUESTION: {query}")
        system = SYS_GEN + (SYS_RISK if risk else "")
        return self._call(res, "generate", tier, system, "\n\n".join(parts),
                          config.MAX_TOKENS, {"difficulty": difficulty}).text

    def _verify(self, res, gen_tier, query, hits, answer, difficulty) -> tuple[float, str]:
        prompt = f"QUESTION: {query}\n"
        if hits:
            prompt += f"CONTEXT:\n{self.kb.format(hits)}\n"
        prompt += (f"ANSWER: {answer}\n\nRate how likely the ANSWER is correct, complete and consistent "
                   "with the context (if any).")
        r = self._call(res, "verify", router.VERIFIER_TIER, SYS_VERIFY, prompt, 120,
                       {"difficulty": difficulty, "gen_tier": gen_tier})
        data = _parse_json(r.text)
        if not data:
            m = re.search(r"(\d{1,3})", r.text)
            return (min(int(m.group(1)), 100) / 100 if m else 0.5), "verifier output not JSON"
        conf = float(data.get("confidence", 50)) / 100
        if data.get("supported") is False:
            conf = min(conf, 0.4)
        return max(0.0, min(1.0, conf)), str(data.get("issue", ""))[:160]

    def _refine(self, res: Result, est: estimator.Estimate, query: str) -> None:
        prompt = ('Classify the difficulty of this request. Reply with ONLY JSON: '
                  '{"complexity":"easy|moderate|high","needs_retrieval":true|false}\n'
                  f"REQUEST: {query}")
        r = self._call(res, "estimate", "small", "You classify requests.", prompt, 60, {})
        data = _parse_json(r.text)
        level = (data or {}).get("complexity")
        if level in estimator.LEVEL_SCORE:
            old = est.score
            est.score = round((old + estimator.LEVEL_SCORE[level]) / 2, 3)
            est.source = "heuristic+llm"
            est.reasons.append(f"small-LLM refinement: {level} ({old:.2f} -> {est.score:.2f})")

    # ----------------------------------------------------------- main entry
    def run(self, query: str, budget: float = 0.5, force_escalation: bool = False,
            max_escalations: int = 2, max_cost: float | None = None) -> Result:
        res = Result(query=query)
        th = thresholds(budget)
        est = estimator.heuristic(query, self.kb)
        if not self.client.simulated and not est.tool_only and 0.28 <= est.score <= 0.55:
            self._refine(res, est, query)
        plan = router.make_plan(est, budget)
        res.estimate, res.plan = est, plan
        res.steps.append(Step("estimate", f"estimate: {plan.complexity}",
                              f"score {est.score:.2f} | " + "; ".join(est.reasons)))

        # --- calculator-only fast path (no LLM call at all)
        if plan.tool_only and est.calc:
            res.steps.append(Step("tool", "calculator", f"{est.calc.expression} = {est.calc.value}"))
            res.answer = f"The result is {est.calc.value}."
            res.confidence, res.final_tier = 0.97, "tool"
            res.steps.append(Step("answer", "answer", "deterministic tool result"))
            return res

        hits: list[Hit] = []
        if plan.use_rag:
            t0 = time.perf_counter()
            hits = self.kb.search(query)
            res.extra_latency_s += time.perf_counter() - t0
            res.retrieval = hits
            res.steps.append(Step("retrieve", "retrieve", f"{len(hits)} chunks, top similarity "
                                  f"{hits[0].score if hits else 0:.2f}"))
        tool_val = est.calc.value if (plan.use_tool and est.calc) else ""
        if tool_val:
            res.steps.append(Step("tool", "calculator", f"{est.calc.expression} = {tool_val}"))

        tier, attempt, answer, conf = plan.tier, 0, "", 0.0
        while True:
            answer = self._generate(res, tier, query, hits, tool_val, est.high_risk, est.score)
            res.steps.append(Step("generate", f"{tier} model", f"{len(answer.split())} words", tier=tier))

            mode = plan.verify if attempt == 0 else "llm"
            if mode == "llm":
                conf, issue = self._verify(res, tier, query, hits, answer, est.score)
                vlabel = f"verify ({router.VERIFIER_TIER})"
            else:
                conf, issue, vlabel = heuristic_confidence(answer), "rule-based check", "verify (rules)"
            if force_escalation and attempt == 0:
                conf, issue = min(conf, 0.35), "forced low confidence for demo"
            res.steps.append(Step("verify", f"{vlabel}: {conf:.2f}", issue, tier=tier,
                                  status="ok" if conf >= th["conf"] else "low"))

            if conf >= th["conf"]:
                break
            over_budget = max_cost is not None and res.cost >= max_cost
            if tier == "large" or attempt >= max_escalations or over_budget:
                res.flagged = ("Low confidence after escalation - human review recommended"
                               if not over_budget else "Cost cap reached - answer may be unreliable")
                break
            nxt = TIERS[TIERS.index(tier) + 1]
            attempt += 1
            res.escalations += 1
            res.steps.append(Step("escalate", f"escalate {tier} > {nxt}",
                                  f"confidence {conf:.2f} < {th['conf']:.2f}", status="escalated"))
            tier = nxt
            if not hits and self.kb.is_relevant(query):  # give the stronger model retrieval too
                hits = self.kb.search(query)
                res.retrieval = hits
                res.steps.append(Step("retrieve", "retrieve", "added on escalation"))

        res.answer, res.confidence, res.final_tier = answer, conf, tier
        res.steps.append(Step("answer", "answer", res.flagged or "accepted"))
        return res

    # ----------------------------------------------------------- fixed baselines
    def run_fixed(self, query: str, kind: str) -> Result:
        """Fixed pipelines used as baselines: fixed_small | fixed_large | fixed_full."""
        res = Result(query=query, mode=kind)
        est = estimator.heuristic(query, self.kb)
        tier = "small" if kind == "fixed_small" else "large"
        hits, tool_val = [], ""
        if kind == "fixed_full":
            hits = self.kb.search(query)
            res.retrieval = hits
            tool_val = est.calc.value if est.calc else ""
        answer = self._generate(res, tier, query, hits, tool_val, False, est.score)
        res.steps.append(Step("generate", f"{tier} model", tier=tier))
        res.confidence = 0.0
        if kind == "fixed_full":
            res.confidence, _ = self._verify(res, tier, query, hits, answer, est.score)
            res.steps.append(Step("verify", f"verify ({router.VERIFIER_TIER})"))
        res.answer, res.final_tier = answer, tier
        return res
