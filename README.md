# NeuroRoute: self-optimizing AI inference

Most AI systems run every request through the same fixed pipeline (`Input > Model > Output`).
NeuroRoute designs a **different computational path for each request**: a trivial question goes to a
small model, a private-knowledge question gets retrieval, arithmetic goes to a calculator, and a
high-stakes question gets the large model plus an independent verifier. If confidence is low, the
request **escalates** to a stronger tier automatically. Cost, latency and path are tracked per request.

```
Input > Complexity Estimator > Model/Tool Graph > Execution > Confidence Check > Escalate or Stop
          (rules + small LLM)   (router + budget)  (RAG/calc/LLM)  (verifier)       (bounded)
```

## What is in the box (maps to the challenge's expected output)

| Required | Where |
|---|---|
| At least 3 computational components/models | small, medium, large LLM tiers + TF-IDF retriever + calculator (`neuroroute/llm.py`, `tools.py`) |
| Dynamic routing | `estimator.py` (score) + `router.py` (plan, budget-aware) |
| Confidence estimation | `pipeline.py`: independent verifier prompt (0-100) + rule-based check for easy answers |
| Cost / latency tracking | `tracker.py`: per call tokens, cost, latency; JSONL log in `logs/` |
| Automatic escalation | `pipeline.py`: small > medium > large, bounded by max escalations and an optional cost cap |
| Measurable improvement over a fixed pipeline | `benchmark.py`: 40 queries vs 3 fixed baselines |

## Run it

```bash
pip install -r requirements.txt
cp .env.example .env        # set NR_PROVIDER, NR_API_KEY (and models for non-Anthropic providers)
streamlit run app.py        # demo UI
python -m neuroroute.benchmark --budget 0.5   # real numbers (needs a real provider)
pytest -q                   # unit tests
```

`NR_PROVIDER=mock` runs fully offline with a simulator. It exists for UI development and as a demo
fallback. Its tokens, latency and confidence are simulated, so **never quote mock benchmark numbers**.

## How the router decides

1. **Estimator.** Heuristic score from length, reasoning cues, quantitative word problems, high-stakes
   terms and knowledge-base similarity. Ambiguous scores (0.28-0.55) are refined by one small-LLM call.
2. **Plan.** Calculator-only for pure arithmetic (zero LLM calls). Otherwise easy > small, moderate >
   medium, high or high-stakes > large; retrieval is added when the knowledge base matches.
3. **Budget slider (0 cheap, 1 accurate)** moves the complexity cutoffs and the confidence needed to
   accept an answer (0.50 to 0.85).
4. **Verify.** A strict-grader prompt on the medium model scores the answer (or a rule-based check for
   easy, retrieval-free answers at low budgets).
5. **Escalate.** Below the threshold, move up one tier (and add retrieval if it was skipped). Stop at the
   large tier, at the escalation limit, or at the cost cap, and flag the answer for human review.

## Benchmark

Four pipelines on the same 40 queries (10 easy, 6 arithmetic, 12 private-knowledge, 8 multi-step, 4 high-risk):
always-small, always-large, always RAG+large+verify, and NeuroRoute. Run `python -m neuroroute.benchmark`
and paste the table it prints here:

<!-- RESULTS TABLE: paste output of the benchmark command -->

## Limitations (honest list)

- Accuracy is a keyword check, not a human or LLM judge. The high-risk queries check for cautious behaviour
  ("see a doctor", "back up first"), not full correctness.
- The estimator is a heuristic. Hard questions phrased like easy ones can be under-routed; the verifier is
  the safety net, and at budget 0.75+ every answer is LLM-verified.
- The verifier shares model families with the generator, so it can be overconfident.
- Costs use a price table in `config.py`; set `NR_PRICE_*` to your provider's real prices.
- The knowledge base is a small fictional company (NovaCart) so retrieval gains are measurable.
