"""OpenAI-compatible engine client with tool calling.

Used by os_control.cua_engine to drive cua-driver via function-calling.
The brain side uses openai_compat_llm.py at the project root (no tool
calls there, just text/json). Two files because the engine needs the
full tool_use round-trip and ProviderPart bookkeeping, while the brain
just needs string in / string out.

Backend identity (Together / Fireworks / OpenAI itself / any
OpenAI-compat host) is supplied at construction. The Together subclass
is the only one shipping today; older Anthropic-direct and OpenRouter
providers were stripped 2026-05-30 when the user consolidated on
Kimi-K2.6 via Together.
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from typing import Any, Dict, List, Optional

from ..llm_client import LLMClient
from ..types import (
    ImagePart, LLMResponse, Message, ProviderPart, TextPart, ToolCall,
    ToolDescriptor, ToolResult, Usage,
)

_logger = logging.getLogger("os_control")


class OpenAICompatibleClient(LLMClient):
    """OpenAI Chat Completions client with tool-call round-trip."""

    def __init__(
        self,
        *,
        provider_name: str,
        base_url: str,
        api_key_env: str,
        default_model: str,
        api_key: Optional[str] = None,
        extra_headers: Optional[Dict[str, str]] = None,
        model: Optional[str] = None,
    ) -> None:
        from openai import OpenAI
        key = api_key or os.environ.get(api_key_env)
        if not key:
            raise RuntimeError(
                f"{provider_name}: {api_key_env} missing from env. "
                f"Check .env is loaded by main.py before the engine starts."
            )
        self._provider_name = provider_name
        self._client = OpenAI(
            api_key=key,
            base_url=base_url,
            default_headers=extra_headers or None,
        )
        self._model = model or default_model

    def get_model_name(self) -> str:
        return self._model

    def get_provider_name(self) -> str:
        return self._provider_name

    # ── DTO → OpenAI content mapping ─────────────────────────
    def _content_to_openai(self, content_parts) -> Any:
        out: List[Dict[str, Any]] = []
        has_image = False
        for p in content_parts:
            if isinstance(p, TextPart):
                if p.text:
                    out.append({"type": "text", "text": p.text})
            elif isinstance(p, ImagePart):
                has_image = True
                data_url = f"data:{p.media_type};base64,{p.data_base64}"
                out.append({"type": "image_url", "image_url": {"url": data_url}})
        if not out:
            return ""
        if not has_image and len(out) == 1:
            return out[0]["text"]
        return out

    def _to_openai_messages(self, messages: List[Message]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for m in messages:
            provider_blocks = [
                p for p in m.content
                if isinstance(p, ProviderPart) and p.provider == "openai_compat"
            ]
            non_provider = [
                p for p in m.content
                if not (isinstance(p, ProviderPart) and p.provider == "openai_compat")
            ]

            for pp in provider_blocks:
                sub = (pp.sub_type or "").lower()
                data = pp.data or {}
                if sub == "assistant_tool_calls":
                    msg: Dict[str, Any] = {"role": "assistant"}
                    msg["content"] = data.get("text") or None
                    msg["tool_calls"] = data.get("tool_calls") or []
                    out.append(msg)
                elif sub == "tool_result":
                    out.append({
                        "role": "tool",
                        "tool_call_id": str(data.get("tool_call_id", "")),
                        "content": str(data.get("content", "")),
                    })

            if non_provider:
                content = self._content_to_openai(non_provider)
                out.append({"role": m.role, "content": content})
        return out

    def _build_tools(self, tools: List[ToolDescriptor]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for t in tools:
            schema = t.params.get("input_schema") or t.params.get("parameters") or {
                "type": "object", "properties": {},
            }
            out.append({
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": str(t.params.get("description", "")),
                    "parameters": schema,
                },
            })
        return out

    # ── Retry on 429 / 5xx / transient network ───────────────
    _RETRY_DELAYS = (1.0, 2.5, 5.0)

    def _is_retryable(self, exc: Exception) -> bool:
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

    def _call_with_retry(self, **kwargs) -> Any:
        import random
        last: Exception | None = None
        for attempt, base in enumerate(self._RETRY_DELAYS, start=1):
            try:
                return self._client.chat.completions.create(**kwargs)
            except Exception as exc:
                last = exc
                if not self._is_retryable(exc) or attempt == len(self._RETRY_DELAYS):
                    raise
                delay = base + random.uniform(0, 0.5)
                _logger.warning("%s retry %d/%d after %s: %s",
                                self._provider_name, attempt,
                                len(self._RETRY_DELAYS),
                                exc.__class__.__name__, str(exc)[:90])
                time.sleep(delay)
        if last is not None:
            raise last
        return None

    # ── LLMClient interface ──────────────────────────────────
    def generate(
        self,
        messages: List[Message],
        tools: List[ToolDescriptor],
        system: Optional[str] = None,
        max_tokens: int = 1024,
        provider_context: Optional[Dict[str, Any]] = None,
    ) -> LLMResponse:
        openai_msgs: List[Dict[str, Any]] = []
        if system:
            openai_msgs.append({"role": "system", "content": system})
        openai_msgs.extend(self._to_openai_messages(messages))

        openai_tools = self._build_tools(tools)

        # Kimi K2.6 burns 500-2000 output tokens on hidden reasoning
        # before emitting the tool_call. Floor the cap so the actual
        # tool_call survives.
        effective_max = max(int(max_tokens), 2048)

        kwargs: Dict[str, Any] = {
            "model": self._model,
            "messages": openai_msgs,
            "max_tokens": effective_max,
            "temperature": 0.2,
        }
        if openai_tools:
            kwargs["tools"] = openai_tools
            # Kimi K2.6 historically ignores tool_choice="required" and
            # returns text-only at the token cap. Forcing a specific
            # function works when there's only one — but cua engine
            # exposes 9. Send "required" and accept the occasional
            # text-only turn (orchestrator treats it as no-progress).
            kwargs["tool_choice"] = "required"

        t0 = time.monotonic()
        resp = self._call_with_retry(**kwargs)
        _logger.debug("%s generate ok in %.2fs",
                      self._provider_name, time.monotonic() - t0)

        choice0 = resp.choices[0]
        msg = choice0.message
        text = (getattr(msg, "content", None) or "").strip()

        tool_calls: List[ToolCall] = []
        raw_tool_calls: List[Dict[str, Any]] = []
        for tc in (getattr(msg, "tool_calls", None) or []):
            tc_id   = getattr(tc, "id", None) or f"call_{uuid.uuid4().hex[:12]}"
            fn      = getattr(tc, "function", None)
            tc_name = getattr(fn, "name", "") if fn else ""
            tc_args = getattr(fn, "arguments", "") if fn else ""
            parsed_args: Dict[str, Any] = {}
            if isinstance(tc_args, str) and tc_args.strip():
                try:
                    parsed_args = json.loads(tc_args)
                except Exception:
                    import re
                    m = re.search(r"\{.*\}", tc_args, re.DOTALL)
                    if m:
                        try:
                            parsed_args = json.loads(m.group(0))
                        except Exception:
                            parsed_args = {}
            elif isinstance(tc_args, dict):
                parsed_args = tc_args
            tool_calls.append(ToolCall(id=tc_id, name=str(tc_name),
                                        args=dict(parsed_args)))
            raw_tool_calls.append({
                "id":   tc_id,
                "type": "function",
                "function": {
                    "name":      str(tc_name),
                    "arguments": json.dumps(parsed_args),
                },
            })

        assistant_parts: List[Any] = []
        if text:
            assistant_parts.append(TextPart(text=text))
        if raw_tool_calls:
            assistant_parts.append(ProviderPart(
                provider="openai_compat",
                sub_type="assistant_tool_calls",
                data={"text": text or None, "tool_calls": raw_tool_calls},
            ))
        assistant_msg = Message(
            role="assistant",
            content=assistant_parts or [TextPart(text="")],
        )

        in_tokens = 0
        out_tokens = 0
        try:
            usage = getattr(resp, "usage", None)
            if usage is not None:
                in_tokens  = int(getattr(usage, "prompt_tokens", 0) or 0)
                out_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        except Exception:
            pass

        return LLMResponse(
            messages=[assistant_msg],
            tool_calls=tool_calls,
            usage=Usage(input_tokens=in_tokens, output_tokens=out_tokens),
        )

    def format_tool_result(self, result: ToolResult) -> Message:
        """Pack a tool result for the next turn. OpenAI requires a
        'tool' role message with tool_call_id and STRING content. Any
        ImagePart in the result (the post-action screenshot) is
        appended as a SEPARATE user message — OpenAI's tool messages
        don't accept image content directly."""
        text_lines: List[str] = []
        image_parts: List[ImagePart] = []
        for p in result.content:
            if isinstance(p, TextPart):
                if p.text:
                    text_lines.append(p.text)
            elif isinstance(p, ImagePart):
                image_parts.append(p)

        tool_content = "\n".join(text_lines).strip() or "(no text)"
        # Tool-result message — text only.
        return Message(role="user", content=[
            ProviderPart(provider="openai_compat", sub_type="tool_result",
                         data={"tool_call_id": result.tool_call_id,
                               "content": tool_content[:8000]}),
            # Tack any returned images on as a user-message image block
            # so the model sees the post-action screenshot even though
            # OpenAI's tool role can't carry images directly.
            *[ImagePart(media_type=ip.media_type, data_base64=ip.data_base64)
              for ip in image_parts],
        ])
