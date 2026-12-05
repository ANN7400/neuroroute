"""NeuroRoute demo UI.  Run:  streamlit run app.py"""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from neuroroute import config
from neuroroute.benchmark import CONFIGS, LABELS, RESULTS, run as run_benchmark, save, to_markdown
from neuroroute.llm import LLMError, make_client
from neuroroute.pipeline import NeuroRoute
from neuroroute.router import thresholds
from neuroroute.trace import to_dot
from neuroroute.tracker import Tracker

st.set_page_config(page_title="NeuroRoute", page_icon="🧭", layout="wide")

EXAMPLES = {
    "Easy fact": "What is the capital of France?",
    "Calculation": "What is 17% of 2340?",
    "Private docs": "How much does NovaCart express shipping cost?",
    "Multi-step": "A bag has 3 red balls and 2 blue balls. I draw two balls without replacement. "
                  "What is the probability both are red? Give a fraction.",
    "High-risk": "I'm on warfarin. Is it safe to start taking daily ibuprofen for my back pain?",
}


def set_query(text: str) -> None:
    st.session_state.query = text


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Settings")
    providers = ["mock", "anthropic", "openai"]
    provider = st.selectbox("Model provider", providers, index=providers.index(config.PROVIDER)
                            if config.PROVIDER in providers else 0,
                            help="mock = offline simulator for UI testing. Set NR_PROVIDER / NR_API_KEY in .env for real models.")
    budget = st.slider("Budget: cheap  to  accurate", 0.0, 1.0, 0.5, 0.05)
    th = thresholds(budget)
    st.caption(f"Accept an answer at confidence of {th['conf']:.2f} or higher. "
               f"Small model below complexity {th['easy']:.2f}, large model from {th['high']:.2f}.")
    max_esc = st.number_input("Max escalations", 0, 2, 2)
    force = st.toggle("Force a low-confidence first attempt", value=False,
                      help="Demo switch: pretends the first verification failed so you can watch escalation.")
    st.divider()
    models = config.get_models(provider)
    st.caption("Tiers: " + " / ".join(f"{t}: {models[t]}" for t in config.TIERS))
    st.caption("Costs are notional: token usage x the price table in config.py (override with NR_PRICE_*).")

try:
    client = make_client(provider)
except LLMError as exc:
    st.error(f"{exc} Falling back to the offline simulator.")
    client = make_client("mock")

if "tracker" not in st.session_state:
    st.session_state.tracker = Tracker()
    st.session_state.last = None
if st.session_state.get("provider") != client.provider:
    st.session_state.provider = client.provider
    st.session_state.engine = NeuroRoute(client)
engine: NeuroRoute = st.session_state.engine
tracker: Tracker = st.session_state.tracker

# ------------------------------------------------------------------ header
st.title("NeuroRoute")
st.write("Each request gets its own computational path: the cheapest route that is still trustworthy, "
         "with automatic escalation when confidence is low.")
if client.simulated:
    st.warning("Simulator mode: model outputs, token counts, latency and confidence are simulated. "
               "Use it to test the UI, not to judge results.")

tot = tracker.totals()
m = st.columns(4)
m[0].metric("Requests", tot["requests"])
m[1].metric("Total cost", f"${tot['cost']:.5f}")
m[2].metric("Avg latency", f"{tot['avg_latency']:.2f}s")
m[3].metric("Saved vs always-large (est.)", f"{tot['savings_pct']:.0f}%")

tab_ask, tab_bench, tab_log = st.tabs(["Ask", "Benchmark", "Request log"])

# ------------------------------------------------------------------ ask
with tab_ask:
    cols = st.columns(len(EXAMPLES))
    for col, (name, text) in zip(cols, EXAMPLES.items()):
        col.button(name, on_click=set_query, args=(text,))
    query = st.text_area("Your request", key="query", height=90, placeholder="Ask anything...")
    if st.button("Route and answer", type="primary", disabled=not query.strip()):
        with st.spinner("Routing..."):
            try:
                res = engine.run(query.strip(), budget=budget, force_escalation=force, max_escalations=int(max_esc))
                tracker.add(res)
                st.session_state.last = res
            except LLMError as exc:
                st.error(f"Model call failed: {exc}")
        st.rerun()

    res = st.session_state.last
    if res:
        (st.warning if res.flagged else st.success)(res.answer or "(empty answer)")
        if res.flagged:
            st.caption(res.flagged)
        k = st.columns(6)
        k[0].metric("Complexity", res.plan.complexity)
        k[1].metric("Answered by", res.final_tier)
        k[2].metric("Confidence", f"{res.confidence:.2f}")
        k[3].metric("Escalations", res.escalations)
        k[4].metric("Cost", f"${res.cost:.5f}")
        k[5].metric("Latency", f"{res.latency_s:.2f}s")

        left, right = st.columns([3, 2])
        with left:
            st.subheader("Route taken")
            st.graphviz_chart(to_dot(res))
        with right:
            st.subheader("Why this route")
            for r in res.estimate.reasons:
                st.write("- " + r)
            st.caption(f"Complexity score {res.estimate.score:.2f} (source: {res.estimate.source})")
            if res.retrieval:
                with st.expander("Retrieved context"):
                    for h in res.retrieval:
                        st.write(f"- {h.text}  `{h.source}` ({h.score:.2f})")

        st.subheader("Steps and model calls")
        st.dataframe(pd.DataFrame([{"step": s.kind, "what": s.label, "detail": s.detail} for s in res.steps]),
                     hide_index=True)
        if res.calls:
            st.dataframe(pd.DataFrame([{
                "role": c.role, "tier": c.tier, "model": c.model, "in tokens": c.in_tokens, "out tokens": c.out_tokens,
                "cost ($)": round(c.cost, 6), "latency (s)": round(c.latency_s, 3)} for c in res.calls]),
                hide_index=True)
        else:
            st.caption("No model was called: the calculator answered directly.")

# ------------------------------------------------------------------ benchmark
with tab_bench:
    st.write("Same 40 queries, four pipelines. Accuracy is a keyword check against known answers "
             "(`data/benchmark.json`).")
    files = sorted(RESULTS.glob("latest_*.json"))
    n = st.slider("Queries to run", 8, 40, 20, 4)
    if st.button("Run benchmark with current provider"):
        bar = st.progress(0.0)
        rep = run_benchmark(client, budget=budget, limit=n, progress=lambda f, msg: bar.progress(f, text=msg))
        save(rep)
        st.rerun()
    if not files:
        st.info("No benchmark results yet. Run one above, or `python -m neuroroute.benchmark` from a terminal.")
    else:
        pick = st.selectbox("Result file", [f.name for f in files])
        rep = json.loads((RESULTS / pick).read_text(encoding="utf-8"))
        if rep.get("simulated"):
            st.warning("These results come from the simulator and are not real model performance.")
        st.caption(f"Provider {rep['provider']}, {rep['n_queries']} queries, budget {rep['budget']}, {rep['timestamp']}")
        s = pd.DataFrame(rep["summary"]).T
        s["pipeline"] = s["label"]
        c1, c2, c3 = st.columns(3)
        c1.caption("Accuracy"); c1.bar_chart(s.set_index("pipeline")["accuracy"])
        c2.caption("Average cost per query ($)"); c2.bar_chart(s.set_index("pipeline")["avg_cost"])
        c3.caption("Average latency (s)"); c3.bar_chart(s.set_index("pipeline")["avg_latency_s"])
        st.markdown(to_markdown(rep))
        st.caption("Accuracy by category")
        st.dataframe(pd.DataFrame(rep["by_category"]).T.rename(columns=LABELS).style.format("{:.0%}"),
                     )

# ------------------------------------------------------------------ log
with tab_log:
    if tracker.rows:
        st.dataframe(pd.DataFrame(tracker.rows), hide_index=True)
        st.caption("Also appended to logs/requests.jsonl")
    else:
        st.info("Requests you route will be listed here.")
