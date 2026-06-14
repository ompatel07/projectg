"""DTOs for the provider-agnostic LLM layer.

Mirrors os_ai_llm.types from the vendored engine so the orchestrator and
tool registry that came from there work unchanged. A provider adapter
(providers/gemini.py) maps its own SDK objects to/from these DTOs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional


@dataclass
class TextPart:
    type: Literal["text"] = "text"
    text: str = ""


@dataclass
class ImagePart:
    type: Literal["image"] = "image"
    media_type: str = "image/png"
    data_base64: str = ""


@dataclass
class ProviderPart:
    """Opaque provider-native content block (e.g. Gemini function_call /
    function_response) preserved across the round-trip via the adapter."""
    type: Literal["provider_native"] = "provider_native"
    provider: str = ""
    data: Any = None
    sub_type: str = ""


ContentPart = TextPart | ImagePart | ProviderPart


@dataclass
class Message:
    role: Literal["system", "user", "assistant", "tool"]
    content: List[ContentPart]


@dataclass
class ToolDescriptor:
    name: str
    kind: Literal["computer_use", "function"]
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolCall:
    id: str
    name: str
    args: Dict[str, Any]
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolResult:
    tool_call_id: str
    content: List[ContentPart]
    is_error: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    provider_raw: Any = None


@dataclass
class LLMResponse:
    messages: List[Message]
    tool_calls: List[ToolCall]
    usage: Usage
    provider_context: Optional[Dict[str, Any]] = None
