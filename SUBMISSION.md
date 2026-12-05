# SpectoVX submission: copy-paste text

**Problem statement**
Modern AI systems run every request through the same fixed pipeline (input, model, output). A simple question
wastes a large model, while a hard or high-stakes one may need retrieval, tools, or a second model to verify
the answer. Fixed pipelines force teams to overpay for easy queries or under-serve difficult ones, and give
no signal about when an answer can be trusted.

**Proposed solution**
NeuroRoute is an adaptive inference system that designs a different computational path for every request.
A complexity estimator (heuristics plus a small-LLM check) scores each input. A budget-aware router then builds
a model/tool graph: a calculator for arithmetic, a small model for easy questions, retrieval (RAG) plus a medium
model for private-knowledge questions, and a large model with an independent verifier for high-risk ones.
After execution, a confidence check scores the answer; if it is too low, the request automatically escalates to
a stronger tier, within a bounded number of steps and an optional cost cap. Every request logs path, tokens,
cost and latency. A budget slider trades cost against accuracy live. On a 16-query stratified sample: we compare
NeuroRoute against always-small, always-large and always-full pipelines on accuracy, cost and latency.

**Technologies used**
Python, Streamlit, Graphviz (route visualization), Anthropic / OpenAI-compatible LLM APIs (small, medium, large
tiers), custom TF-IDF retrieval (RAG), safe AST calculator, pandas, pytest.

**GitHub / source code**: <your repo link>   **PPT**: <Drive link, "anyone with the link can view">
**Demo video**: <YouTube link, max 5 min>

---

## Demo video script (about 4 min)
1. 0:00 Problem: one fixed pipeline for every request (20 s).
2. 0:20 Easy question: show the route graph, small model, cost and latency (30 s).
3. 0:50 Calculator question: zero model calls (20 s).
4. 1:10 Private-docs question: retrieval then small model, show retrieved context (30 s).
5. 1:40 High-risk question: large model plus verifier (30 s).
6. 2:10 Turn on "Force a low-confidence first attempt": watch the escalation edge (40 s).
7. 2:50 Move the budget slider and rerun the same query: the route changes (20 s).
8. 3:10 Benchmark tab: accuracy, cost and latency vs fixed pipelines (50 s).
9. 4:00 One-line limitations and close.

## Slide outline (about 8 slides)
1. Title and team  2. Problem: fixed pipelines  3. Architecture diagram  4. Complexity estimator and router
5. Confidence check and escalation  6. Live demo screenshots (route graph)  7. Benchmark results table and charts
8. Limitations and next steps
