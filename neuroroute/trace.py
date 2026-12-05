"""Graphviz DOT rendering of an executed route (for the Streamlit UI and README)."""
from __future__ import annotations

from .pipeline import Result

_COLORS = {
    "estimate": "#E8EEF6", "retrieve": "#E6F2EA", "tool": "#FFF3D6", "generate": "#DDEFEA",
    "verify": "#F1E8F5", "escalate": "#FADBD8", "answer": "#D5F0DD",
}


def to_dot(res: Result) -> str:
    out = ['digraph G { rankdir=LR; bgcolor="transparent"; '
           'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, color="#4B5A52"]; '
           'edge [color="#4B5A52", fontname="Helvetica", fontsize=9];']
    steps = [s for s in res.steps]
    out.append('start [label="query", shape=oval, fillcolor="#FFFFFF"];')
    prev = "start"
    for i, s in enumerate(steps):
        nid = f"n{i}"
        label = s.label.replace('"', "'")
        fill = _COLORS.get(s.kind, "#FFFFFF")
        if s.kind == "verify" and s.status == "low":
            fill = "#F9E4B7"
        out.append(f'{nid} [label="{label}", fillcolor="{fill}"];')
        style = ' [color="#B03A2E", style=dashed, penwidth=1.6]' if s.kind == "escalate" else ""
        out.append(f"{prev} -> {nid}{style};")
        prev = nid
    out.append("}")
    return "\n".join(out)
