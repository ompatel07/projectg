"""
bedrock_llm.py — Amazon Bedrock brain backend (boto3 Converse API).

Exposes the same surface as openai_compat_llm so vertex_llm can route
to it without changes to any caller:
  generate_text(model, system, user_text, max_tokens, temperature, timeout)
  generate_json(model, system, user_text, max_tokens)

Credentials (set in .env, loaded by main.py before first call):
  AWS_ACCESS_KEY_ID
  AWS_SECRET_ACCESS_KEY
  AWS_DEFAULT_REGION   (default: us-east-1)

Spend guard:
  BEDROCK_SPEND_LIMIT_USD  — soft cap (default $110 of $120 credits).
  Token usage + estimated cost tracked in g_workspace/bedrock_usage.json.
  When cumulative estimated spend reaches the limit, calls raise
  BudgetExceeded so the caller gets an honest error instead of silently
  spending past the cap.

To switch back to OpenRouter: ACTIVE = OPENROUTER in llm_backends.py.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
import random
from typing import Optional, Tuple

# ── Spend tracking ────────────────────────────────────────────
_USAGE_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "g_workspace",
    "bedrock_usage.json",
)
_spend_lock = threading.Lock()

# Estimated pricing per 1K tokens (input, output) in USD.
# Update if AWS publishes different rates for these models.
_PRICING: dict = {
    "moonshotai.kimi-k2.5": (0.0006,  0.0030),
    "deepseek.v3.2":        (0.00028, 0.00042),
    "deepseek.r1-v1:0":     (0.00135, 0.0054),
    "zai.glm-5":            (0.0009,  0.0036),
    "zai.glm-4.7":          (0.0005,  0.0020),
    "zai.glm-4.7-flash":    (0.0001,  0.0004),
    # Amazon Nova (visual engine). Vision + tool-use via Converse.
    "amazon.nova-pro-v1:0":  (0.0008,  0.0032),
    "amazon.nova-lite-v1:0": (0.00006, 0.00024),
    "_default":             (0.0010,  0.0040),
}


class BudgetExceeded(RuntimeError):
    """Raised when cumulative estimated spend hits BEDROCK_SPEND_LIMIT_USD."""


def _spend_limit() -> float:
    return float(os.environ.get("BEDROCK_SPEND_LIMIT_USD", "110"))


def _load_usage() -> dict:
    try:
        with open(_USAGE_FILE, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {"total_input_tokens": 0, "total_output_tokens": 0,
                "estimated_usd": 0.0, "calls": 0}


def _save_usage(data: dict) -> None:
    try:
        os.makedirs(os.path.dirname(_USAGE_FILE), exist_ok=True)
        with open(_USAGE_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    except Exception as exc:
        print(f"[Bedrock] usage save failed: {exc}")


def _estimate_cost(model: str, input_tok: int, output_tok: int) -> float:
    p_in, p_out = _PRICING.get(model, _PRICING["_default"])
    return (input_tok / 1000) * p_in + (output_tok / 1000) * p_out


def _track_and_check(model: str, input_tok: int, output_tok: int) -> None:
    """Add tokens to usage file and raise BudgetExceeded if over limit."""
    cost = _estimate_cost(model, input_tok, output_tok)
    with _spend_lock:
        data = _load_usage()
        data["total_input_tokens"]  = data.get("total_input_tokens", 0)  + input_tok
        data["total_output_tokens"] = data.get("total_output_tokens", 0) + output_tok
        data["estimated_usd"]       = data.get("estimated_usd", 0.0)     + cost
        data["calls"]               = data.get("calls", 0)               + 1
        _save_usage(data)
        total = data["estimated_usd"]
        limit = _spend_limit()
        print(f"[Bedrock] usage: ${total:.4f} / ${limit:.2f}  "
              f"(+${cost:.5f} this call, {input_tok}in {output_tok}out, {model})")
        if total >= limit:
            raise BudgetExceeded(
                f"Bedrock spend limit reached: ${total:.2f} >= ${limit:.2f}. "
                f"Raise BEDROCK_SPEND_LIMIT_USD in .env to continue, or switch "
                f"back to OpenRouter (ACTIVE = OPENROUTER in llm_backends.py)."
            )


def bedrock_usage_summary() -> str:
    data = _load_usage()
    return (f"Bedrock: ${data.get('estimated_usd', 0):.4f} of "
            f"${_spend_limit():.2f} limit used "
            f"({data.get('calls', 0)} calls, "
            f"{data.get('total_input_tokens', 0):,}in "
            f"{data.get('total_output_tokens', 0):,}out tokens)")


# ── boto3 client ─────────────────────────────────────────────
_CLIENT = None
_CLIENT_LOCK = threading.Lock()


def _client():
    global _CLIENT
    with _CLIENT_LOCK:
        if _CLIENT is not None:
            return _CLIENT
        region = os.environ.get("AWS_DEFAULT_REGION", "us-east-1")
        _CLIENT = __import__("boto3").client(
            "bedrock-runtime",
            region_name=region,
            aws_access_key_id=os.environ.get("AWS_ACCESS_KEY_ID"),
            aws_secret_access_key=os.environ.get("AWS_SECRET_ACCESS_KEY"),
        )
        print(f"[Bedrock] client ready (region={region})")
        return _CLIENT


# ── Retry on throttling / transient errors ───────────────────
_RETRY_DELAYS = (1.5, 3.0, 6.0)


def _is_retryable(exc: Exception) -> bool:
    name = exc.__class__.__name__.lower()
    msg  = str(exc).lower()
    return any(k in name + msg for k in (
        "throttling", "throttled", "toomanyrequests", "serviceunavailable",
        "internalservererror", "timeout", "connectionerror", "connection",
    ))


def _with_retry(call, label: str = "bedrock"):
    last: Exception | None = None
    for attempt, base in enumerate(_RETRY_DELAYS, start=1):
        try:
            return call()
        except BudgetExceeded:
            raise   # never retry budget errors
        except Exception as exc:
            last = exc
            if not _is_retryable(exc) or attempt == len(_RETRY_DELAYS):
                raise
            delay = base + random.uniform(0, 0.5)
            print(f"[{label}] retryable ({exc.__class__.__name__}: "
                  f"{str(exc)[:80]}) — retry {attempt}/{len(_RETRY_DELAYS)} "
                  f"in {delay:.1f}s")
            time.sleep(delay)
    if last is not None:
        raise last


# ── Tolerant JSON parse (same as openai_compat_llm) ──────────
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


# ── Core Converse call ────────────────────────────────────────
def _converse(model: str, system: str, user_text: str,
              max_tokens: int, temperature: float,
              timeout: Optional[float]) -> Tuple[str, int, int]:
    """Returns (text, input_tokens, output_tokens)."""
    c = _client()
    kwargs: dict = {
        "modelId":  model,
        "messages": [
            {"role": "user", "content": [{"text": user_text or " "}]},
        ],
        "inferenceConfig": {
            "maxTokens":   int(max_tokens),
            "temperature": float(temperature),
        },
    }
    if system:
        kwargs["system"] = [{"text": system}]

    resp = c.converse(**kwargs)
    # Pick the first TEXT block — reasoning models (R1, MiniMax M2)
    # emit reasoningContent blocks first; content[0] would be empty.
    blocks = resp.get("output", {}).get("message", {}).get("content", []) or [{}]
    text = ""
    for b in blocks:
        if isinstance(b, dict) and b.get("text"):
            text = b["text"]
            break
    # Defensive: some models inline <think>…</think> in the text.
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    usage = resp.get("usage", {})
    in_tok  = int(usage.get("inputTokens",  0))
    out_tok = int(usage.get("outputTokens", 0))
    return text, in_tok, out_tok


# ── Public surface (mirrors openai_compat_llm) ────────────────
def generate_text(model: str, system: str, user_text: str,
                  max_tokens: int = 200, temperature: float = 0.7,
                  timeout: Optional[float] = None) -> str:
    def _do() -> str:
        text, in_tok, out_tok = _converse(
            model, system, user_text, max_tokens, temperature, timeout,
        )
        _track_and_check(model, in_tok, out_tok)
        return text
    return _with_retry(_do, label=f"bedrock:{model}:text")


def generate_json(model: str, system: str, user_text: str,
                  max_tokens: int = 300) -> dict:
    json_hint = (
        "\n\nRespond with valid JSON ONLY. "
        "No markdown fences, no prose before or after."
    )
    def _do() -> dict:
        text, in_tok, out_tok = _converse(
            model,
            (system or "") + json_hint,
            user_text,
            max_tokens,
            0.2,      # low temp for structured output
            None,
        )
        _track_and_check(model, in_tok, out_tok)
        return _parse_json(text)
    return _with_retry(_do, label=f"bedrock:{model}:json")
