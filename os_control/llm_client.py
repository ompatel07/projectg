"""LLMClient interface — implemented per provider (providers/gemini.py)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from .types import LLMResponse, Message, ToolDescriptor, ToolResult


class LLMClient(ABC):
    @abstractmethod
    def generate(
        self,
        messages: List[Message],
        tools: List[ToolDescriptor],
        system: Optional[str] = None,
        max_tokens: int = 1024,
        provider_context: Optional[Dict[str, Any]] = None,
    ) -> LLMResponse: ...

    @abstractmethod
    def format_tool_result(self, result: ToolResult) -> Message: ...

    def get_model_name(self) -> str:
        return "unknown"

    def get_provider_name(self) -> str:
        return "unknown"
