"""Sync wrappers around the official MCP (Model Context Protocol)
Python SDK so G's sync tool-handler architecture can talk to async
MCP servers.

Two transports supported (2026-06-09 refactor):
  - HTTP-streamable — remote MCP endpoints with their own auth
    (Apify, Bright Data, Composio, Exa direct, etc.). Pass a
    dict with {"transport": "http", "url": ..., "headers": ...}.
  - stdio (NEW) — local Node-based MCP servers launched via
    npx (Playwright, Firecrawl, Bright Data optional, Apify
    optional). Pass {"transport": "stdio", "command": ...,
    "args": [...], "env": {...}}.

Each call opens a fresh connection (HTTP) or spawns a fresh
subprocess (stdio). For stdio that's significantly more
expensive (~1-3s startup), so a per-call subprocess is only OK
for low-frequency tools — high-frequency stdio servers should
get a long-lived session in a future refactor.

Dependencies: pip install mcp  (installed 2026-06-04). Node.js
required on PATH for stdio servers (npx).
"""
from __future__ import annotations

import asyncio
from typing import Any, Dict, List, Optional


def _log(msg: str) -> None:
    print(f"[MCP] {msg}", flush=True)


def _import_http_sdk():
    """HTTP-streamable transport bits."""
    try:
        from mcp import ClientSession
        from mcp.client.streamable_http import streamablehttp_client
        return ClientSession, streamablehttp_client
    except Exception as exc:
        raise RuntimeError(
            f"MCP SDK not available (import failed: "
            f"{exc.__class__.__name__}: {exc}). "
            f"Install with `pip install mcp`."
        )


def _import_stdio_sdk():
    """Stdio transport bits — separate import so HTTP-only
    deployments don't hit the SDK's stdio module if it's
    missing for some reason."""
    try:
        from mcp import ClientSession
        from mcp.client.stdio import stdio_client, StdioServerParameters
        return ClientSession, stdio_client, StdioServerParameters
    except Exception as exc:
        raise RuntimeError(
            f"MCP stdio transport unavailable: "
            f"{exc.__class__.__name__}: {exc}. "
            f"Update SDK with `pip install -U mcp`."
        )


# ── HTTP-streamable async helpers ──────────────────────────────
async def _list_tools_http(url: str,
                            headers: Optional[Dict[str, str]]
                            ) -> List[Dict[str, Any]]:
    ClientSession, streamablehttp_client = _import_http_sdk()
    async with streamablehttp_client(url, headers=headers or None) as ctx:
        if len(ctx) == 3:
            read, write, _ = ctx
        else:
            read, write = ctx
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.list_tools()
            tools_out: List[Dict[str, Any]] = []
            for t in (result.tools or []):
                tools_out.append({
                    "name":         t.name,
                    "description":  (t.description or "").strip(),
                    "input_schema": dict(t.inputSchema or {"type": "object"}),
                })
            return tools_out


async def _call_tool_http(url: str,
                           headers: Optional[Dict[str, str]],
                           name: str,
                           args: Dict[str, Any]) -> Dict[str, Any]:
    ClientSession, streamablehttp_client = _import_http_sdk()
    async with streamablehttp_client(url, headers=headers or None) as ctx:
        if len(ctx) == 3:
            read, write, _ = ctx
        else:
            read, write = ctx
        async with ClientSession(read, write) as session:
            await session.initialize()
            return await _normalise_call(session, name, args)


# ── Windows command resolver ───────────────────────────────────
# On Windows, "npx"/"node"/"yarn" are .cmd shims — spawning the bare
# name raises FileNotFoundError [WinError 2] (this is why Firecrawl +
# Playwright MCP failed to start). Resolve to the real executable via
# PATH (.cmd/.exe) before spawning.
def _resolve_command(command: str) -> str:
    import sys, shutil
    if not command:
        return command
    found = shutil.which(command)
    if found:
        return found
    if sys.platform == "win32":
        for ext in (".cmd", ".exe", ".bat"):
            found = shutil.which(command + ext)
            if found:
                return found
    return command


# ── Stdio async helpers ────────────────────────────────────────
async def _list_tools_stdio(command: str,
                             args: List[str],
                             env: Optional[Dict[str, str]],
                             ) -> List[Dict[str, Any]]:
    ClientSession, stdio_client, StdioServerParameters = _import_stdio_sdk()
    import os
    # Merge process env so npx can find Node + global packages.
    merged_env = dict(os.environ)
    if env:
        merged_env.update({k: str(v) for k, v in env.items()})
    params = StdioServerParameters(
        command=_resolve_command(command), args=list(args or []),
        env=merged_env,
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.list_tools()
            tools_out: List[Dict[str, Any]] = []
            for t in (result.tools or []):
                tools_out.append({
                    "name":         t.name,
                    "description":  (t.description or "").strip(),
                    "input_schema": dict(t.inputSchema or {"type": "object"}),
                })
            return tools_out


async def _call_tool_stdio(command: str,
                            args: List[str],
                            env: Optional[Dict[str, str]],
                            tool_name: str,
                            tool_args: Dict[str, Any]) -> Dict[str, Any]:
    ClientSession, stdio_client, StdioServerParameters = _import_stdio_sdk()
    import os
    merged_env = dict(os.environ)
    if env:
        merged_env.update({k: str(v) for k, v in env.items()})
    params = StdioServerParameters(
        command=_resolve_command(command), args=list(args or []),
        env=merged_env,
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            return await _normalise_call(session, tool_name, tool_args)


# ── Shared content-normalisation (used by both transports) ─────
async def _normalise_call(session, name: str,
                          args: Dict[str, Any]) -> Dict[str, Any]:
    result = await session.call_tool(name, args)
    parts: List[Dict[str, Any]] = []
    for c in (result.content or []):
        if hasattr(c, "text") and c.text is not None:
            parts.append({"type": "text", "text": str(c.text)})
        elif hasattr(c, "data") and c.data is not None:
            parts.append({"type": "binary",
                           "mime": getattr(c, "mimeType", "")})
        elif hasattr(c, "resource"):
            parts.append({"type": "resource"})
        else:
            parts.append({"type": "other",
                           "repr": repr(c)[:200]})
    return {
        "content":  parts,
        "is_error": bool(getattr(result, "isError", False)),
    }


# ── Sync public surface ─────────────────────────────────────
def list_tools(server_cfg: Dict[str, Any],
                timeout: float = 90.0) -> List[Dict[str, Any]]:
    """Dispatch to the right transport based on the cfg's
    `transport` field. Defaults to 'http' for backwards
    compatibility (old callers passing url+headers).

    Returns a list of tool spec dicts. Raises on connection /
    protocol error; caller decides whether to surface or skip."""
    transport = (server_cfg.get("transport") or "http").lower()
    if transport == "http":
        url     = server_cfg["url"]
        headers = server_cfg.get("headers") or None
        return asyncio.run(asyncio.wait_for(
            _list_tools_http(url, headers), timeout=timeout,
        ))
    if transport == "stdio":
        command = server_cfg["command"]
        args    = server_cfg.get("args") or []
        env     = server_cfg.get("env") or None
        # stdio gets a longer ceiling — npx download + install
        # of a fresh MCP package on first run can take 20s+.
        return asyncio.run(asyncio.wait_for(
            _list_tools_stdio(command, args, env),
            timeout=max(timeout, 60.0),
        ))
    raise ValueError(f"unknown transport {transport!r}")


def call_tool(server_cfg: Dict[str, Any],
               name: str,
               args: Dict[str, Any],
               timeout: float = 240.0) -> Dict[str, Any]:
    """Connect, initialise, call one tool, return {content, is_error}.

    Wider timeout than list_tools — Apify Actor runs (Maps, LinkedIn,
    etc.) can legitimately take 2-3 minutes when their waitSecs is set
    high to collect a meaningful sample. Stdio servers add subprocess
    spawn overhead on top of that. Better one long wait than five
    short-timeout retries that each return 'still running'."""
    transport = (server_cfg.get("transport") or "http").lower()
    if transport == "http":
        url     = server_cfg["url"]
        headers = server_cfg.get("headers") or None
        return asyncio.run(asyncio.wait_for(
            _call_tool_http(url, headers, name, args), timeout=timeout,
        ))
    if transport == "stdio":
        command = server_cfg["command"]
        sargs   = server_cfg.get("args") or []
        env     = server_cfg.get("env") or None
        return asyncio.run(asyncio.wait_for(
            _call_tool_stdio(command, sargs, env, name, args),
            timeout=max(timeout, 90.0),
        ))
    raise ValueError(f"unknown transport {transport!r}")
