"""LLM clients: Anthropic, any OpenAI-compatible API, and an offline simulator."""
from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass

import requests

from . import config


@dataclass
class LLMResult:
    text: str
    in_tokens: int
    out_tokens: int
    latency_s: float
    model: str
    simulated: bool = False


class LLMError(RuntimeError):
    pass


def _post(url: str, headers: dict, payload: dict, timeout: int = 90, retries: int = 3) -> dict:
    last = None
    for i in range(retries):
        try:
            r = requests.post(url, headers=headers, json=payload, timeout=timeout)
            if r.status_code == 200:
                return r.json()
            last = f"HTTP {r.status_code}: {r.text[:300]}"
            if r.status_code not in (429, 500, 502, 503, 529):
                break
        except requests.RequestException as exc:
            last = str(exc)
        time.sleep(1.5 * (i + 1))
    raise LLMError(last or "unknown error")


class Client:
    simulated = False

    def __init__(self, provider: str):
        self.provider = provider
        self.models = config.get_models(provider)

    def complete(self, tier, system, prompt, max_tokens=400, meta=None) -> LLMResult:  # pragma: no cover
        raise NotImplementedError


class AnthropicClient(Client):
    def complete(self, tier, system, prompt, max_tokens=400, meta=None) -> LLMResult:
        model = self.models[tier]
        t0 = time.perf_counter()
        data = _post(
            "https://api.anthropic.com/v1/messages",
            {"x-api-key": config.API_KEY, "anthropic-version": "2023-06-01", "content-type": "application/json"},
            {"model": model, "max_tokens": max_tokens, "system": system,
             "messages": [{"role": "user", "content": prompt}]},
        )
        text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
        u = data.get("usage", {})
        return LLMResult(text.strip(), u.get("input_tokens", 0), u.get("output_tokens", 0),
                         time.perf_counter() - t0, model)


class OpenAICompatClient(Client):
    def complete(self, tier, system, prompt, max_tokens=400, meta=None) -> LLMResult:
        model = self.models[tier]
        t0 = time.perf_counter()
        data = _post(
            config.BASE_URL.rstrip("/") + "/chat/completions",
            {"Authorization": f"Bearer {config.API_KEY}", "Content-Type": "application/json"},
            {"model": model, "max_tokens": max_tokens, "temperature": 0,
             "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]},
        )
        try:
            text = data["choices"][0]["message"].get("content") or ""
        except (KeyError, IndexError) as exc:
            raise LLMError(f"unexpected response: {str(data)[:200]}") from exc
        u = data.get("usage", {})
        return LLMResult(text.strip(), u.get("prompt_tokens", 0), u.get("completion_tokens", 0),
                         time.perf_counter() - t0, model)


class MockClient(Client):
    """Offline simulator. Token counts, latency and confidence are SIMULATED.

    Use it to test the UI and plumbing. Never report its numbers as results.
    """

    simulated = True
    CAP = {"small": 0.55, "medium": 0.75, "large": 0.92}
    LAT = {"small": 0.12, "medium": 0.60, "large": 1.50}

    def _jitter(self, key: str) -> float:
        return (int(hashlib.md5(key.encode()).hexdigest()[:6], 16) / 0xFFFFFF - 0.5) * 0.16

    def complete(self, tier, system, prompt, max_tokens=400, meta=None) -> LLMResult:
        meta = meta or {}
        role = meta.get("role", "generate")
        diff = float(meta.get("difficulty", 0.4))
        jitter = self._jitter(prompt + tier)
        if role == "verify":
            conf = self.CAP[meta.get("gen_tier", tier)] + 0.30 - 0.55 * diff + jitter
            conf = max(0.05, min(0.98, conf))
            text = json.dumps({"confidence": round(conf * 100), "supported": conf > 0.5, "issue": "simulated"})
        elif role == "estimate":
            text = json.dumps({"complexity": "moderate", "needs_retrieval": False})
        else:
            text = self._answer(prompt, tier)
        out_t = max(1, len(text) // 4)
        in_t = max(1, (len(system) + len(prompt)) // 4)
        lat = self.LAT[tier] + 0.004 * out_t + abs(jitter) * 2
        return LLMResult(text, in_t, out_t, lat, self.models[tier], simulated=True)

    @staticmethod
    def _answer(prompt: str, tier: str) -> str:
        m = re.search(r"TOOL RESULT: (.+)", prompt)
        if m:
            return f"The result is {m.group(1).strip()}."
        ctx = re.search(r"CONTEXT:\n(.*?)\n\nQUESTION: (.*)", prompt, re.S)
        if ctx:
            q = set(re.findall(r"[a-z0-9]+", ctx.group(2).lower()))
            lines = [ln.lstrip("- ").strip() for ln in ctx.group(1).splitlines() if ln.strip()]
            best = max(lines, key=lambda ln: len(q & set(re.findall(r"[a-z0-9]+", ln.lower()))))
            return re.sub(r"\s*\[[^\]]*\]$", "", best)
        return f"[simulated {tier} model] Placeholder answer. Set NR_PROVIDER to a real provider for real output."


def make_client(provider: str | None = None) -> Client:
    provider = (provider or config.PROVIDER).lower()
    if provider == "mock":
        return MockClient(provider)
    if not config.API_KEY:
        raise LLMError("NR_API_KEY is not set (see .env.example).")
    if provider == "anthropic":
        return AnthropicClient(provider)
    if provider == "openai":
        return OpenAICompatClient(provider)
    raise LLMError(f"unknown provider '{provider}'")
