"""Shared LLM client + offline fallback plumbing, provider-agnostic.

CONFIG.llm_provider selects the backend ("ollama" by default, "huggingface"
or "anthropic" once billing/credits are set up for those); callers use
`chat()` with the same signature regardless, so comparing providers later
is a config change, not a code change.

If the backend is unreachable or a call fails, callers see
LLMUnavailableError and should fall back to whatever offline behavior is
appropriate for that call site.
"""
from __future__ import annotations

import logging
import time

import requests

from src.config import CONFIG

logger = logging.getLogger(__name__)

_warned_no_token = False

# The HF router load-balances "auto" model IDs across multiple providers;
# a provider with exhausted free credits returns 402 even though a retry
# moments later may land on a different, working provider. Retrying a
# couple of times measurably reduces spurious mock fallbacks for this
# reason (observed empirically: identical requests alternating 402/200).
_MAX_ATTEMPTS = 4
_RETRY_BACKOFF_SECONDS = 3.0  # doubled per attempt (3s, 6s, 12s)


class LLMUnavailableError(RuntimeError):
    """Raised (and caught by callers) when a live LLM call can't be made."""


def _chat_ollama(model: str, messages: list[dict], temperature: float, max_tokens: int) -> str:
    response = requests.post(
        f"{CONFIG.ollama_base_url}/api/chat",
        json={
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        },
        timeout=60,
    )
    response.raise_for_status()
    return response.json()["message"]["content"] or ""


def _chat_huggingface(model: str, messages: list[dict], temperature: float, max_tokens: int) -> str:
    if not CONFIG.hf_api_token:
        raise LLMUnavailableError("no HF_API_TOKEN configured")
    response = requests.post(
        CONFIG.hf_api_url,
        headers={"Authorization": f"Bearer {CONFIG.hf_api_token}"},
        json={"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens},
        timeout=30,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"] or ""


def _chat_anthropic(model: str, messages: list[dict], max_tokens: int) -> str:
    # No `temperature`: recent Claude models (Opus 5, Sonnet 5) reject
    # non-default sampling parameters with a 400; omitting it is valid on
    # every current model, so this stays correct across the models this
    # project might compare against later.
    import anthropic

    if not CONFIG.anthropic_api_key:
        raise LLMUnavailableError("no ANTHROPIC_API_KEY configured")
    client = anthropic.Anthropic(api_key=CONFIG.anthropic_api_key)
    response = client.messages.create(model=model, max_tokens=max_tokens, messages=messages)
    return next((block.text for block in response.content if block.type == "text"), "")


def chat(model: str, messages: list[dict], *, temperature: float = 0.2, max_tokens: int = 256) -> str:
    """Single chat completion call, routed by CONFIG.llm_provider. Raises LLMUnavailableError if all attempts fail."""
    global _warned_no_token

    last_exc: Exception | None = None
    for attempt in range(_MAX_ATTEMPTS):
        try:
            if CONFIG.llm_provider == "ollama":
                return _chat_ollama(model, messages, temperature, max_tokens)
            elif CONFIG.llm_provider == "huggingface":
                return _chat_huggingface(model, messages, temperature, max_tokens)
            elif CONFIG.llm_provider == "anthropic":
                return _chat_anthropic(model, messages, max_tokens)
            else:
                raise LLMUnavailableError(f"unknown LLM_PROVIDER {CONFIG.llm_provider!r}")
        except Exception as exc:  # noqa: BLE001 - external-API boundary; retry, then fall back rather than crash a run
            last_exc = exc
            if isinstance(exc, LLMUnavailableError):
                if not _warned_no_token:
                    logger.warning("%s — expansion generation will be unavailable.", exc)
                    _warned_no_token = True
                raise
            if attempt < _MAX_ATTEMPTS - 1:
                backoff = _RETRY_BACKOFF_SECONDS * (2**attempt)
                logger.warning(
                    "%s call failed (%s) — retrying in %.0fs (attempt %d/%d).",
                    CONFIG.llm_provider, exc, backoff, attempt + 2, _MAX_ATTEMPTS,
                )
                time.sleep(backoff)

    logger.warning("%s call failed after %d attempts (%s).", CONFIG.llm_provider, _MAX_ATTEMPTS, last_exc)
    raise LLMUnavailableError(str(last_exc)) from last_exc
