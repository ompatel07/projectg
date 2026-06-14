"""Tool dispatch — maps ToolCall.name → handler, normalizes the
Anthropic-style content-block list each handler returns into ContentPart
DTOs."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from .types import ImagePart, TextPart, ToolCall, ToolResult


class ToolRegistry:
    def __init__(self) -> None:
        self._handlers: Dict[str, Callable[..., List[Dict[str, Any]]]] = {}

    def register(self, name: str, handler: Callable[..., List[Dict[str, Any]]]) -> None:
        self._handlers[name] = handler

    def names(self) -> set[str]:
        return set(self._handlers)

    def execute(self, call: ToolCall, cancel_token: Optional[Any] = None) -> ToolResult:
        handler = self._handlers.get(call.name)
        if not handler:
            return ToolResult(
                tool_call_id=call.id,
                content=[TextPart(text=f"error: unknown tool '{call.name}'")],
                is_error=True,
            )

        merged = dict(call.args)
        if cancel_token is not None:
            merged["_cancel_token"] = cancel_token

        try:
            blocks = handler(merged)
        except Exception as exc:
            return ToolResult(
                tool_call_id=call.id,
                content=[TextPart(text=f"error: {exc}")],
                is_error=True,
            )

        parts = []
        for b in blocks or []:
            btype = b.get("type") if isinstance(b, dict) else None
            if btype == "text":
                parts.append(TextPart(text=str(b.get("text", ""))))
            elif btype == "image":
                src = b.get("source") if isinstance(b.get("source"), dict) else {}
                src = src or {}
                parts.append(ImagePart(
                    media_type=str(src.get("media_type", "image/png")),
                    data_base64=str(src.get("data", "")),
                ))
            else:
                parts.append(TextPart(text=str(b)))
        return ToolResult(tool_call_id=call.id, content=parts, is_error=False)
