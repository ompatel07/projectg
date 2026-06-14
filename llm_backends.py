"""
llm_backends.py — single source of truth for the BRAIN backend.

After the 2026-06-02 switch: OpenRouter is the active brain backend,
with DIFFERENT MODELS PER ROLE (the previous single-model setup gave
up reasoning quality on planning tasks while paying for it on chat).

  BRAIN (reason / summarize / agentic / code / default / extract)
    → OpenRouter via the OpenAI-compat Chat Completions API
    (openai_compat_llm.py is the HTTP client).

  ENGINE (os_control.cua_engine — the visual loop driving cua-driver)
    → role_model('engine') below. Currently disabled at the router
    layer (vision is off), but the slot is kept so re-enabling
    doesn't require another edit.

Role -> model map (set by the user on 2026-06-02):

    engine     = moonshotai/kimi-k2
    reason     = deepseek/deepseek-v4-pro      (deeper reasoning)
    code       = deepseek/deepseek-v4-pro      (deeper reasoning)
    agentic    = deepseek/deepseek-v4-pro      (planning — paired with reason)
    summarize  = deepseek/deepseek-v3.2        (lighter / faster)
    default    = deepseek/deepseek-v3.2        (lighter / faster)
    extract    = deepseek/deepseek-v3.2        (lighter / faster)

If you want to flip back to Together, the old config is below in a
commented block — just swap which dict ACTIVE points at.
"""

from __future__ import annotations

import os
from typing import Any, Dict


# ── The active backend ───────────────────────────────────────
# OpenRouter speaks OpenAI-compat Chat Completions at this URL.
# Auth is "Authorization: Bearer <key>" — openai_compat_llm.py
# constructs that header from active_api_key().
OPENROUTER: Dict[str, Any] = {
    "display_name": "OpenRouter",
    "base_url":     "https://openrouter.ai/api/v1",
    "api_key_env":  "OPENROUTER_API_KEY",
    # Optional but recommended by OpenRouter for analytics + routing.
    # No secrets here; safe to ship.
    "headers": {
        "HTTP-Referer": "https://github.com/local/project-g",
        "X-Title":      "Project G",
    },
    "models": {
        # Deeper-reasoning roles. v4-pro on planning / code / multi-
        # step where the cheaper tier visibly stumbles.
        "reason":    "deepseek/deepseek-v4-pro",
        "code":      "deepseek/deepseek-v4-pro",
        "agentic":   "deepseek/deepseek-v4-pro",
        # Light / fast roles. v3.2 for classifier-shaped work, casual
        # chat, summarisation, memory extraction.
        "summarize": "deepseek/deepseek-v3.2",
        "default":   "deepseek/deepseek-v3.2",
        "extract":   "deepseek/deepseek-v3.2",
        # The visual engine (currently disabled at the router layer).
        # Kept routed to Kimi-K2 because that's what the user asked
        # for — re-enabling vision will use this without another edit.
        "engine":    "moonshotai/kimi-k2",
    },
}


# Kept for fast rollback — not active. To switch back to Together,
# change ACTIVE = TOGETHER below.
TOGETHER: Dict[str, Any] = {
    "display_name": "Together AI",
    "base_url":     "https://api.together.xyz/v1",
    "api_key_env":  "TOGETHER_API_KEY",
    "headers":      {},
    "models": {
        "reason":    "moonshotai/Kimi-K2.6",
        "summarize": "moonshotai/Kimi-K2.6",
        "agentic":   "moonshotai/Kimi-K2.6",
        "code":      "moonshotai/Kimi-K2.6",
        "default":   "moonshotai/Kimi-K2.6",
        "extract":   "moonshotai/Kimi-K2.6",
        "engine":    "moonshotai/Kimi-K2.6",
    },
}


# ── Amazon Bedrock ───────────────────────────────────────────
# Credentials: AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY / AWS_DEFAULT_REGION
# in .env. Uses boto3 Converse API (bedrock_llm.py), NOT openai_compat_llm.
# Spend cap: BEDROCK_SPEND_LIMIT_USD (default $110 of $120 credits).
#
# 2026-06-13 switch: Kimi K2.5 for heavy roles (verified working on
# this account, clean text output, K2 family is tool-use tuned).
# DeepSeek R1 was a dead end — it needs the us. inference-profile ID
# AND returns reasoningContent blocks with empty text under normal
# token budgets, so the planner was receiving EMPTY responses.
# GLM-5 followed instructions too loosely.
#
# Model mapping:
#   Heavy roles  → moonshotai.kimi-k2.5  (best non-Anthropic agentic planner)
#   Chat default → deepseek.v3.2         (fast, clean instruction following)
#   Light roles  → zai.glm-4.7-flash     (cheapest, classifier-shaped)
BEDROCK: Dict[str, Any] = {
    "display_name": "Amazon Bedrock",
    "api_key_env":  "AWS_ACCESS_KEY_ID",
    "base_url":     "",
    "headers":      {},
    "models": {
        "reason":    "moonshotai.kimi-k2.5",
        "code":      "moonshotai.kimi-k2.5",
        "agentic":   "moonshotai.kimi-k2.5",
        # Visual engine — Amazon Nova Pro: VISION + tool-calling. The
        # engine drives the screen, so it MUST see screenshots to click
        # web-canvas elements (WhatsApp contacts, "Use here" buttons,
        # search results) that aren't in the UIA tree. kimi-k2.5 is
        # text-only and was blind-guessing pixel coords — Nova Pro sees
        # the actual layout. (Nova Lite is cheaper but fills tool args
        # less reliably; Pro is worth it for click accuracy.)
        "engine":    "amazon.nova-pro-v1:0",
        "default":   "deepseek.v3.2",
        "summarize": "zai.glm-4.7-flash",
        "extract":   "zai.glm-4.7-flash",
    },
}


# ── Flip this single line to switch backends ─────────────────
#   ACTIVE = OPENROUTER   ← back to OpenRouter
#   ACTIVE = BEDROCK      ← AWS Bedrock (GLM, current)
#   ACTIVE = TOGETHER     ← Together AI (legacy)
ACTIVE: Dict[str, Any] = BEDROCK


def active_backend_name() -> str:
    """e.g. 'openrouter' / 'together'. Used in the startup banner."""
    return str(ACTIVE.get("display_name", "")).lower().replace(" ", "_")


def active_config() -> Dict[str, Any]:
    return ACTIVE


def role_model(role: str) -> str:
    """Resolve a brain role to its model ID on the active backend.
    Returns empty string for unknown roles (callers handle that)."""
    return (ACTIVE.get("models") or {}).get(role, "")


def active_base_url() -> str:
    return str(ACTIVE.get("base_url", ""))


def active_api_key() -> str | None:
    return os.environ.get(str(ACTIVE.get("api_key_env", "")))


def active_headers() -> Dict[str, str]:
    return dict(ACTIVE.get("headers") or {})


def has_credentials() -> bool:
    return bool(active_api_key())
