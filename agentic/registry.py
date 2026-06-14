"""
agentic/registry.py — G's tool registry.

A capability registers as a Tool: name, description, input schema, handler.
The router (agentic/router.py) shows the registered tools to the brain
LLM and routes an incoming task to whichever one fits — falling back to
the Cua vision engine when no tool matches.

This is the skeleton G's agentic backbone is built on. Connectors
(Drive, Gmail, Calendar, web search, etc.) plug in by registering
themselves; the router and brain wiring stay unchanged.

Tool handler contract:
  handler(args: dict) -> dict
  Returns a uniform envelope:
    {"success": bool, "result": <any>, "error": str | None, "summary": str}
  `summary` is the one-line voice line G says when the tool finishes.
  Other fields are for the orchestrator / logs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional


# Handler signature — takes the args dict the model produced, returns
# the result envelope. NEVER raises; handlers wrap their own errors so
# the router doesn't have to.
ToolHandler = Callable[[Dict[str, Any]], Dict[str, Any]]


@dataclass
class Tool:
    """One registered capability.

    name         — short identifier the LLM picks ('filesystem',
                   'drive', 'web_search', …). Lowercase, underscore-safe.
    description  — one-paragraph explanation the LLM reads while
                   deciding routing. Mention what kinds of tasks fit.
    input_schema — JSON Schema for the args dict. The LLM produces an
                   args dict; handler reads it.
    handler      — Python callable that does the work.

    post_process — when True, the router runs a UNIVERSAL post-
                   processing LLM pass over the handler's `result.text`
                   to produce a clean, in-character voice line that
                   replaces `summary`. Used by every MCP tool (raw
                   server output is never spoken directly). Native
                   tools (browser/filesystem/shell) already shape
                   their own summaries, so they default to False.
    """
    name: str
    description: str
    input_schema: Dict[str, Any]
    handler: ToolHandler
    post_process: bool = False
    # True when the tool was built at runtime by skill_gen and
    # persisted under g_workspace/skills/. The REASON system prompt
    # uses this to mark the LIBRARY G has accumulated, so the
    # planner reuses an existing skill (the compounding path)
    # before reaching for shell/browser one-offs.
    is_skill: bool = False


class ToolRegistry:
    """Module-level registry. Tools register at import time (see
    agentic/__init__.py). Look them up by name, dump them for the LLM,
    enumerate them for debugging."""

    def __init__(self) -> None:
        self._tools: Dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        """Add a tool. If a tool of the same name already exists, the
        new one replaces it (so a connector can override its earlier
        registration during development without a restart)."""
        if not isinstance(tool, Tool):
            raise TypeError(f"register expected Tool, got {type(tool).__name__}")
        if not tool.name or not tool.handler:
            raise ValueError(f"Tool needs both name and handler: {tool!r}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Optional[Tool]:
        return self._tools.get(name)

    def unregister(self, name: str) -> bool:
        """Remove a tool by name (used by the admin panel to delete a
        learned skill / web skill / MCP server's tools at runtime).
        Returns True if it was present."""
        return self._tools.pop(name, None) is not None

    def names(self) -> List[str]:
        return sorted(self._tools.keys())

    def all(self) -> List[Tool]:
        return [self._tools[n] for n in self.names()]

    def for_llm(self) -> List[Dict[str, Any]]:
        """Serialize the registry for the routing LLM. Compact shape —
        name + description + schema is what the model needs to decide."""
        return [
            {
                "name":         t.name,
                "description":  t.description,
                "input_schema": t.input_schema,
            }
            for t in self.all()
        ]


# Module-level singleton. The router reads from REGISTRY; connectors
# register into REGISTRY. Two functions short-circuit the access for
# external callers.
REGISTRY = ToolRegistry()


def register(tool: Tool) -> None:
    """Convenience wrapper around REGISTRY.register."""
    REGISTRY.register(tool)


def all_tools() -> List[Tool]:
    """All registered tools, in name order."""
    return REGISTRY.all()
