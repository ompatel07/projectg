"""Amazon Bedrock engine client (Converse API + tool calling).

The visual engine (cua_engine) drives cua-driver through function calls.
Until now its only client was OpenAICompatibleClient, built from the
active backend's base_url. After the brain moved to Bedrock (which is
boto3, base_url=""), that produced an EMPTY base_url → every engine call
died with `httpx.UnsupportedProtocol` ("Request URL is missing a
protocol") surfaced as APIConnectionError. The visual engine was
completely dead.

This client speaks Bedrock's Converse API natively (same creds + spend
tracking as the brain's bedrock_llm.py) and implements the full tool-use
round-trip the engine needs: tool definitions → toolUse response →
toolResult follow-up.

Vision note: the default engine model (moonshotai.kimi-k2.5) is NOT
multimodal. Bedrock rejects image blocks for non-vision models, so we
STRIP screenshots and drive purely off the UIA accessibility tree (which
get_window_state returns as text with element indices — enough for the
search box / contact list / message field in WhatsApp, Gmail, etc.).
Set BEDROCK_ENGINE_VISION=1 only if you point the engine at a vision
model.
"""
from __future__ import annotations

import json
import logging
import os
import uuid
from typing import Any, Dict, List, Optional

from ..llm_client import LLMClient
from ..types import (
    ImagePart, LLMResponse, Message, ProviderPart, TextPart, ToolCall,
    ToolDescriptor, ToolResult, Usage,
)

_logger = logging.getLogger("os_control")

_PROVIDER = "bedrock"


class BedrockEngineClient(LLMClient):
    """Bedrock Converse client with tool-call round-trip for the engine."""

    # Bedrock model ids that accept image content blocks. The engine
    # sends screenshots every turn (som capture) — for these models we
    # pass them through so the model can SEE the screen and click web
    # elements precisely. Non-vision models (kimi, deepseek) get images
    # stripped (Bedrock rejects image blocks for them).
    _VISION_HINTS = ("nova-pro", "nova-lite", "nova-premier",
                     "claude", "glm-4.5v", "glm-4.6v", "pixtral",
                     "llama-3-2-11b", "llama-3-2-90b", "llama-4")

    def __init__(self, *, model: str) -> None:
        self._model = model
        env = os.environ.get("BEDROCK_ENGINE_VISION")
        if env is not None:
            self._vision = env == "1"
        else:
            # Auto-detect: enable vision when the engine model supports it.
            ml = model.lower()
            self._vision = any(h in ml for h in self._VISION_HINTS)
        print(f"[os_control] BedrockEngineClient model={model} "
              f"vision={'ON' if self._vision else 'off'}")

    def get_model_name(self) -> str:
        return self._model

    def get_provider_name(self) -> str:
        return _PROVIDER

    # ── DTO content -> Bedrock content blocks ────────────────
    def _parts_to_bedrock(self, parts) -> List[Dict[str, Any]]:
        blocks: List[Dict[str, Any]] = []
        for p in parts:
            if isinstance(p, TextPart):
                if p.text:
                    blocks.append({"text": p.text})
            elif isinstance(p, ImagePart):
                if not self._vision:
                    continue  # non-vision model — drop screenshots
                try:
                    import base64
                    raw = base64.b64decode(p.data_base64)
                    fmt = (p.media_type.split("/")[-1] or "png").lower()
                    if fmt == "jpg":
                        fmt = "jpeg"
                    blocks.append({"image": {"format": fmt,
                                             "source": {"bytes": raw}}})
                except Exception:
                    continue
        return blocks

    def _to_bedrock_messages(self, messages: List[Message]) -> List[Dict[str, Any]]:
        """Convert DTO messages to Bedrock Converse messages, expanding
        our own ProviderPart round-trip blocks (assistant toolUse /
        user toolResult). Merges consecutive same-role messages so
        Converse's strict user/assistant alternation holds."""
        out: List[Dict[str, Any]] = []

        def _append(role: str, content: List[Dict[str, Any]]):
            if not content:
                return
            if out and out[-1]["role"] == role:
                out[-1]["content"].extend(content)
            else:
                out.append({"role": role, "content": content})

        for m in messages:
            provider_blocks = [
                p for p in m.content
                if isinstance(p, ProviderPart) and p.provider == _PROVIDER
            ]
            non_provider = [
                p for p in m.content
                if not (isinstance(p, ProviderPart) and p.provider == _PROVIDER)
            ]

            for pp in provider_blocks:
                sub = (pp.sub_type or "").lower()
                data = pp.data or {}
                if sub == "assistant_tool_use":
                    blocks: List[Dict[str, Any]] = []
                    if data.get("text"):
                        blocks.append({"text": data["text"]})
                    for tu in data.get("tool_uses") or []:
                        blocks.append({"toolUse": {
                            "toolUseId": str(tu.get("toolUseId")),
                            "name": str(tu.get("name")),
                            "input": tu.get("input") or {},
                        }})
                    _append("assistant", blocks)
                elif sub == "tool_result":
                    content_blocks: List[Dict[str, Any]] = [
                        {"text": str(data.get("content", "") or "(no text)")}
                    ]
                    _append("user", [{"toolResult": {
                        "toolUseId": str(data.get("tool_call_id", "")),
                        "content": content_blocks,
                        "status": "error" if data.get("is_error") else "success",
                    }}])

            if non_provider:
                blocks = self._parts_to_bedrock(non_provider)
                if blocks:
                    # Bedrock has no 'tool'/'system' message role here;
                    # everything that isn't assistant is a user turn.
                    role = "assistant" if m.role == "assistant" else "user"
                    _append(role, blocks)
        return out

    def _build_tool_config(self, tools: List[ToolDescriptor]) -> Optional[Dict[str, Any]]:
        specs = []
        for t in tools:
            schema = t.params.get("input_schema") or t.params.get("parameters") or {
                "type": "object", "properties": {},
            }
            specs.append({"toolSpec": {
                "name": t.name,
                "description": str(t.params.get("description", "") or t.name),
                "inputSchema": {"json": schema},
            }})
        return {"tools": specs} if specs else None

    # ── LLMClient interface ──────────────────────────────────
    def generate(
        self,
        messages: List[Message],
        tools: List[ToolDescriptor],
        system: Optional[str] = None,
        max_tokens: int = 1024,
        provider_context: Optional[Dict[str, Any]] = None,
    ) -> LLMResponse:
        import bedrock_llm as _bl

        bedrock_msgs = self._to_bedrock_messages(messages)
        kwargs: Dict[str, Any] = {
            "modelId": self._model,
            "messages": bedrock_msgs,
            "inferenceConfig": {
                # Cap output tight: a tool call + brief reasoning fits in
                # ~1024. The old 2048 floor let Nova ramble to the cap on
                # uncertain steps — 18-19s per iter. 1024 halves the worst
                # case while leaving room for content (poems, messages).
                "maxTokens": min(max(int(max_tokens), 512), 1024),
                "temperature": 0.2,
            },
        }
        if system:
            kwargs["system"] = [{"text": system}]
        tool_config = self._build_tool_config(tools)
        if tool_config:
            kwargs["toolConfig"] = tool_config

        client = _bl._client()
        resp = _bl._with_retry(lambda: client.converse(**kwargs),
                               label=f"bedrock-engine:{self._model}")

        out_msg = (resp.get("output", {}) or {}).get("message", {}) or {}
        content_blocks = out_msg.get("content", []) or []

        text_chunks: List[str] = []
        tool_calls: List[ToolCall] = []
        raw_tool_uses: List[Dict[str, Any]] = []
        for b in content_blocks:
            if not isinstance(b, dict):
                continue
            if "text" in b and b["text"]:
                text_chunks.append(b["text"])
            elif "toolUse" in b:
                tu = b["toolUse"] or {}
                tc_id = str(tu.get("toolUseId") or f"call_{uuid.uuid4().hex[:12]}")
                name = str(tu.get("name") or "")
                args = tu.get("input") or {}
                if not isinstance(args, dict):
                    args = {}
                tool_calls.append(ToolCall(id=tc_id, name=name, args=dict(args)))
                raw_tool_uses.append({
                    "toolUseId": tc_id, "name": name, "input": args,
                })

        text = "\n".join(text_chunks).strip()

        # Spend tracking (mirror brain path).
        usage_raw = resp.get("usage", {}) or {}
        in_tok = int(usage_raw.get("inputTokens", 0) or 0)
        out_tok = int(usage_raw.get("outputTokens", 0) or 0)
        try:
            _bl._track_and_check(self._model, in_tok, out_tok)
        except Exception as exc:
            # Budget exceeded etc. — re-raise so the engine surfaces it.
            raise

        assistant_parts: List[Any] = []
        if text:
            assistant_parts.append(TextPart(text=text))
        if raw_tool_uses:
            assistant_parts.append(ProviderPart(
                provider=_PROVIDER,
                sub_type="assistant_tool_use",
                data={"text": text or None, "tool_uses": raw_tool_uses},
            ))
        assistant_msg = Message(
            role="assistant",
            content=assistant_parts or [TextPart(text="")],
        )

        return LLMResponse(
            messages=[assistant_msg],
            tool_calls=tool_calls,
            usage=Usage(input_tokens=in_tok, output_tokens=out_tok),
        )

    def format_tool_result(self, result: ToolResult) -> Message:
        """Pack a tool result as our ProviderPart round-trip block. Images
        are dropped for non-vision models; their textual content (the UIA
        tree from get_window_state) carries the signal."""
        text_lines: List[str] = []
        image_parts: List[ImagePart] = []
        for p in result.content:
            if isinstance(p, TextPart):
                if p.text:
                    text_lines.append(p.text)
            elif isinstance(p, ImagePart):
                image_parts.append(p)
        tool_content = "\n".join(text_lines).strip() or "(no text)"

        content: List[Any] = [
            ProviderPart(provider=_PROVIDER, sub_type="tool_result",
                         data={"tool_call_id": result.tool_call_id,
                               "content": tool_content[:8000],
                               "is_error": result.is_error}),
        ]
        if self._vision and image_parts:
            content.extend(
                ImagePart(media_type=ip.media_type, data_base64=ip.data_base64)
                for ip in image_parts
            )
        return Message(role="user", content=content)
