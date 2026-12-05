"""Central configuration. Everything is overridable via environment variables / .env."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
try:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except ImportError:  # python-dotenv is optional
    pass

TIERS = ["small", "medium", "large"]

PROVIDER = os.getenv("NR_PROVIDER", "mock").lower()
API_KEY = os.getenv("NR_API_KEY", "")
BASE_URL = os.getenv("NR_BASE_URL", "https://api.groq.com/openai/v1")
MAX_TOKENS = int(os.getenv("NR_MAX_TOKENS", "600"))

# Retrieval relevance threshold (cosine similarity). Tuned on data/docs.
RAG_THRESHOLD = float(os.getenv("NR_RAG_THRESHOLD", "0.22"))

_DEFAULT_MODELS = {
    "mock": {"small": "mock-small", "medium": "mock-medium", "large": "mock-large"},
    "anthropic": {
        "small": "claude-haiku-5-5",
        "medium": "claude-sonnet-5-5",
        "large": "claude-opus-5-5",
    },
    "openai": {
        "small": "llama-3.1-8b-instant",
        "medium": "llama-3.3-70b-versatile",
        "large": "openai/gpt-oss-120b",
    },
}


def get_models(provider: str | None = None) -> dict[str, str]:
    provider = provider or PROVIDER
    base = dict(_DEFAULT_MODELS.get(provider, _DEFAULT_MODELS["mock"]))
    if provider != "mock":
        for tier in TIERS:
            base[tier] = os.getenv(f"NR_MODEL_{tier.upper()}", base[tier])
    return base


# USD per 1M tokens (input, output). NOTIONAL placeholders - override with NR_PRICE_*.
_DEFAULT_PRICES = {"small": (1.0, 5.0), "medium": (3.0, 15.0), "large": (5.0, 25.0)}


def get_prices() -> dict[str, tuple[float, float]]:
    prices = dict(_DEFAULT_PRICES)
    for tier in TIERS:
        raw = os.getenv(f"NR_PRICE_{tier.upper()}")
        if raw:
            a, b = raw.split(",")
            prices[tier] = (float(a), float(b))
    return prices


def cost(tier: str, in_tokens: int, out_tokens: int) -> float:
    pin, pout = get_prices()[tier]
    return (in_tokens * pin + out_tokens * pout) / 1_000_000
