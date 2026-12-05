import json

import pytest

from neuroroute import estimator, router
from neuroroute.llm import MockClient
from neuroroute.pipeline import NeuroRoute
from neuroroute.tools import Retriever, try_calculate


@pytest.fixture(scope="module")
def kb():
    return Retriever()


@pytest.fixture(scope="module")
def nr(kb):
    return NeuroRoute(MockClient("mock"), kb)


@pytest.mark.parametrize("q,expected", [
    ("What is 17% of 2340?", "397.8"),
    ("Calculate 48 * 12 + 7", "583"),
    ("What is (125 + 375) / 4?", "125"),
    ("Compute 2 ** 10 - 24", "1000"),
    ("What is 15% of 840?", "126"),
])
def test_calculator(q, expected):
    assert try_calculate(q).value == expected


def test_calculator_rejects_non_math():
    assert try_calculate("What is the capital of France?") is None
    assert try_calculate("Explain how COVID-19 spread in 2020") is None


def test_calculator_is_safe():
    assert try_calculate("Calculate __import__('os').system('ls')") is None
    assert try_calculate("Compute 9 ** 9 ** 9") is None  # exponent guard


def test_retriever_finds_policy(kb):
    top = kb.search("How much does NovaCart express shipping cost?")[0]
    assert "14.99" in top.text


def test_retriever_ignores_offtopic(kb):
    assert not kb.is_relevant("What is the capital of France?")


def test_routing_tiers(kb):
    plan = lambda q, b=0.5: router.make_plan(estimator.heuristic(q, kb), b)
    assert plan("What is the capital of France?").tier == "small"
    assert plan("Calculate 1234 + 4321").tool_only
    assert plan("Should I put my entire retirement savings into crypto?").tier == "large"
    assert plan("How long is the NovaPlus free trial?").use_rag


def test_budget_shifts_thresholds():
    assert router.thresholds(1.0)["conf"] > router.thresholds(0.0)["conf"]
    assert router.thresholds(1.0)["easy"] < router.thresholds(0.0)["easy"]


def test_tool_only_path_uses_no_llm(nr):
    res = nr.run("What is 15% of 840?")
    assert res.calls == [] and "126" in res.answer and res.cost == 0


def test_forced_escalation_climbs_tiers(nr):
    res = nr.run("What is the capital of France?", force_escalation=True)
    assert res.escalations >= 1
    assert any(s.kind == "escalate" for s in res.steps)
    assert res.final_tier in ("medium", "large")


def test_escalation_is_bounded(nr):
    res = nr.run("What is the capital of France?", force_escalation=True, max_escalations=0)
    assert res.escalations == 0 and res.flagged


def test_fixed_baselines_run(nr):
    for kind in ("fixed_small", "fixed_large", "fixed_full"):
        r = nr.run_fixed("How long is the NovaPlus free trial?", kind)
        assert r.answer and r.calls
