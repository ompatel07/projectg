"""
openai_compat_llm.py — Brain-side client for Together (and other
OpenAI Chat Completions API hosts).

The brain (reason, summarize, agentic, code, default, extract roles)
talks to Together via this module. vertex_llm.generate_text routes
slash-named models ("deepseek-ai/DeepSeek-V4-Pro",
"moonshotai/Kimi-K2.6", etc.) through here.

The visual engine does NOT go through this file — it's hardcoded to
Sonnet 4.6 via the Anthropic direct API (see
os_control/providers/anthropic_direct.py). Keeping the two paths apart
is the whole point of the 2026-05-30 config rationalization.

Credentials: TOGETHER_API_KEY from .env.
Base URL + model list: llm_backends.py.
"""

from __future__ import annotations

import json
import os
import random
import re
import time
from typing import Optional

from llm_backends import (
    active_api_key, active_base_url, active_config, active_headers,
)


_CLIENT = None

# Default HTTP timeout for brain calls. The OpenAI SDK default is 600s
# which is catastrophic — a single stalled OpenRouter response hangs
# G's whole turn for 10 minutes. 30s is generous for chat completions;
# per-call overrides below clamp it lower for short classifier calls.
_DEFAULT_HTTP_TIMEOUT_S = 30.0


def _client():
    """Cached OpenAI client pointed at the active OpenAI-compat backend."""
    global _CLIENT
    if _CLIENT is not None:
        return _CLIENT
    from openai import OpenAI
    key = active_api_key()
    if not key:
        cfg = active_config()
        env_name = cfg.get("api_key_env", "?")
        raise RuntimeError(
            f"{cfg.get('display_name', 'OpenAI-compat backend')}: "
            f"{env_name} missing from env. Check .env is loaded by "
            f"main.py before the first brain call."
        )
    _CLIENT = OpenAI(
        api_key=key,
        base_url=active_base_url(),
        default_headers=active_headers() or None,
        timeout=_DEFAULT_HTTP_TIMEOUT_S,
    )
    return _CLIENT


# ── Retry on 429 / 5xx / transient network ───────────────────
_RETRY_DELAYS = (1.0, 2.5, 5.0)


def _is_retryable(exc: Exception) -> bool:
    name = exc.__class__.__name__.lower()
    if "ratelimit" in name or "timeout" in name or "apiconnection" in name:
        return True
    status = getattr(exc, "status_code", None)
    if status in (408, 425, 429, 500, 502, 503, 504, 529):
        return True
    msg = (str(exc) or "").lower()
    return any(h in msg for h in (
        "rate limit", "429", "too many requests",
        "overloaded", "service unavailable", "internal server error",
        "503", "500", "502", "504",
        "connection reset", "connection abort", "timed out", "timeout",
        "eof", "ssl",
    ))


def _with_retry(call, label: str = "openai_compat"):
    last: Exception | None = None
    for attempt, base in enumerate(_RETRY_DELAYS, start=1):
        try:
            return call()
        except Exception as exc:
            last = exc
            if not _is_retryable(exc) or attempt == len(_RETRY_DELAYS):
                raise
            delay = base + random.uniform(0, 0.5)
            print(f"[{label}] retryable error "
                  f"({exc.__class__.__name__}: {str(exc)[:90]}) — "
                  f"retry {attempt}/{len(_RETRY_DELAYS)} in {delay:.1f}s")
            time.sleep(delay)
    if last is not None:
        raise last


# ── Tolerant JSON parse — same shape as vertex_llm._parse_json ─
def _parse_json(text: str) -> dict:
    t = (text or "").strip()
    t = re.sub(r"^```(?:json)?\s*", "", t, flags=re.IGNORECASE)
    t = re.sub(r"\s*```\s*$", "", t).strip()

    def _coerce(obj):
        if isinstance(obj, dict):
            return obj
        if isinstance(obj, list) and obj and isinstance(obj[0], dict):
            return obj[0]
        return {}

    try:
        return _coerce(json.loads(t))
    except Exception:
        m = re.search(r"\{.*\}", t, re.DOTALL)
        if m:
            try:
                return _coerce(json.loads(m.group(0)))
            except Exception:
                return {}
        return {}


# ── Public surface ───────────────────────────────────────────
def generate_text(model: str, system: str, user_text: str,
                  max_tokens: int = 200, temperature: float = 0.7,
                  timeout: Optional[float] = None) -> str:
    """Plain-text completion. Same signature as vertex_llm.generate_text.
    `timeout` (seconds) overrides the client-level default for THIS
    call only — used by short classifier calls that should fail fast
    rather than block the whole turn."""
    def _do() -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user_text or " "})
        kw = {
            "model":       model,
            "messages":    messages,
            "max_tokens":  int(max_tokens),
            "temperature": float(temperature),
        }
        if timeout is not None:
            kw["timeout"] = float(timeout)
        resp = _client().chat.completions.create(**kw)
        choice = resp.choices[0].message
        return (getattr(choice, "content", "") or "").strip()
    return _with_retry(_do, label=f"openai_compat:{model}:text")


def generate_json(model: str, system: str, user_text: str,
                  max_tokens: int = 300) -> dict:
    """JSON-only completion. We hint the model via the system prompt and
    parse tolerantly. Some Together models support response_format JSON
    natively but it varies — the tolerant parse covers both paths."""
    sys2 = (system or "") + (
        "\n\nRespond with ONLY valid JSON matching the requested schema. "
        "No prose, no markdown fences, no commentary."
    )
    raw = generate_text(model, sys2, user_text,
                         max_tokens=max_tokens, temperature=0.0)
    return _parse_json(raw)
