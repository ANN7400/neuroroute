"""Tools: a safe calculator and a dependency-free TF-IDF retriever."""
from __future__ import annotations

import ast
import math
import operator
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from . import config

# ------------------------------------------------------------------ calculator
_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 64:
            raise ValueError("exponent too large")
        return _OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("unsupported expression")


@dataclass
class CalcResult:
    expression: str
    value: str
    leftover_words: int  # words in the query that are NOT part of the expression


_PCT = re.compile(r"(\d+(?:\.\d+)?)\s*%\s*of\s*\$?\s*(\d+(?:\.\d+)?)", re.I)
_RUN = re.compile(r"[\d\(\)\.\s\+\-\*/\^]+")
_HAS_OP = re.compile(r"\d\s*(?:\*\*|[+\-*/^])\s*[\d(]|\)\s*[+\-*/^]\s*[\d(]")
_CUES = ("calculate", "compute", "what is", "what's", "how much is", "evaluate")


def _fmt(v) -> str:
    if isinstance(v, float):
        if v.is_integer():
            return str(int(v))
        return f"{v:.6f}".rstrip("0").rstrip(".")
    return str(v)


def try_calculate(query: str) -> CalcResult | None:
    """Detect and evaluate an arithmetic expression inside a natural-language query."""
    q = re.sub(r"(?<=\d),(?=\d{3})", "", query)  # 2,340 -> 2340
    expr, rest = None, q
    m = _PCT.search(q)
    if m:
        expr = f"{m.group(1)} / 100 * {m.group(2)}"
        rest = q[: m.start()] + " " + q[m.end():]
    else:
        runs = [r.strip() for r in _RUN.findall(q) if _HAS_OP.search(r)]
        if runs:
            run = max(runs, key=len)
            expr = run.replace("^", "**")
            rest = q.replace(run, " ")
    if not expr:
        return None
    try:
        value = _eval(ast.parse(expr, mode="eval"))
    except Exception:
        return None
    leftover = len(re.findall(r"[A-Za-z]+", rest))
    if not (leftover <= 1 or any(c in q.lower() for c in _CUES)):
        return None
    return CalcResult(expr, _fmt(value), leftover)


# ------------------------------------------------------------------ retriever
_STOP = set(
    "a an the of to in on for and or is are was were be been what how much many does do did i my me you "
    "your it its at by with from as that this which when who why can will should would could there their "
    "about into than then if not no".split()
)


def _tok(text: str) -> list[str]:
    out = []
    for t in re.findall(r"[a-z0-9]+", text.lower()):
        if t in _STOP:
            continue
        if len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
            t = t[:-1]
        out.append(t)
    return out


@dataclass
class Hit:
    source: str
    text: str
    score: float


class Retriever:
    """Line-level TF-IDF retrieval over data/docs/*.md (no external deps)."""

    def __init__(self, docs_dir: str | Path | None = None):
        self.docs_dir = Path(docs_dir or config.ROOT / "data" / "docs")
        self.chunks: list[tuple[str, str, str]] = []  # (source, title, text)
        self._load()
        self._index()

    def _load(self) -> None:
        for p in sorted(self.docs_dir.glob("*.md")):
            lines = p.read_text(encoding="utf-8").splitlines()
            title = next((ln.lstrip("# ").strip() for ln in lines if ln.startswith("#")), p.stem)
            for ln in lines:
                ln = ln.strip()
                if ln and not ln.startswith("#"):
                    self.chunks.append((p.name, title, ln.lstrip("-* ").strip()))

    def _index(self) -> None:
        n = len(self.chunks) or 1
        df: Counter = Counter()
        counts = []
        for _, title, text in self.chunks:
            c = Counter(_tok(title + " " + text))
            counts.append(c)
            df.update(c.keys())
        self.idf = {w: math.log((n + 1) / (d + 1)) + 1 for w, d in df.items()}
        self._oov_idf = math.log(n + 1) + 1
        self.vecs = []
        for c in counts:
            v = {w: (1 + math.log(tf)) * self.idf[w] for w, tf in c.items()}
            norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
            self.vecs.append({w: x / norm for w, x in v.items()})
        # "brand" terms = words present in the titles of >= 3 documents (e.g. "novacart")
        title_sets = {t: set(_tok(t)) for _, t, _ in self.chunks}
        tc: Counter = Counter()
        for s in title_sets.values():
            tc.update(s)
        self.brand_terms = {w for w, c in tc.items() if c >= 3}

    def search(self, query: str, k: int = 3) -> list[Hit]:
        q = Counter(_tok(query))
        if not q:
            return []
        qv = {w: (1 + math.log(tf)) * self.idf.get(w, self._oov_idf) for w, tf in q.items()}
        qn = math.sqrt(sum(x * x for x in qv.values())) or 1.0
        scored = []
        for (src, _, text), v in zip(self.chunks, self.vecs):
            s = sum(qv[w] * v[w] for w in qv if w in v) / qn
            if s > 0:
                scored.append(Hit(src, text, round(s, 3)))
        scored.sort(key=lambda h: h.score, reverse=True)
        return scored[:k]

    def is_relevant(self, query: str, hits: list[Hit] | None = None) -> bool:
        hits = self.search(query) if hits is None else hits
        if set(_tok(query)) & self.brand_terms:
            return True
        return bool(hits) and hits[0].score >= config.RAG_THRESHOLD

    @staticmethod
    def format(hits: list[Hit]) -> str:
        return "\n".join(f"- {h.text} [{h.source}]" for h in hits)
