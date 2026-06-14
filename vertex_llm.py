"""
vertex_llm.py — thin dispatch shim.

Routes to the active backend's client module:
  Amazon Bedrock → bedrock_llm.py   (boto3 Converse API)
  OpenRouter     → openai_compat_llm.py
  Together AI    → openai_compat_llm.py

All brain callers import this module — the backend switch in
llm_backends.py is fully transparent to them.
"""

from __future__ import annotations

import openai_compat_llm


def _use_bedrock() -> bool:
    try:
        from llm_backends import active_config
        return active_config().get("display_name") == "Amazon Bedrock"
    except Exception:
        return False


def generate_text(model: str, system: str, user_text: str,
                  max_tokens: int = 200, temperature: float = 0.7,
                  timeout=None) -> str:
    if _use_bedrock():
        import bedrock_llm
        return bedrock_llm.generate_text(
            model, system, user_text,
            max_tokens=max_tokens, temperature=temperature, timeout=timeout,
        )
    return openai_compat_llm.generate_text(
        model, system, user_text,
        max_tokens=max_tokens, temperature=temperature, timeout=timeout,
    )


def generate_json(model: str, system: str, user_text: str,
                  max_tokens: int = 300) -> dict:
    if _use_bedrock():
        import bedrock_llm
        return bedrock_llm.generate_json(
            model, system, user_text, max_tokens=max_tokens,
        )
    return openai_compat_llm.generate_json(
        model, system, user_text, max_tokens=max_tokens,
    )
