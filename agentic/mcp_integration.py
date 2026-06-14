"""Discover and register MCP server tools into G's agentic REGISTRY
at import time. Each MCP tool becomes a regular Tool whose handler
proxies the call through mcp_client.

Failure modes are isolated per-server: if one MCP server is down or
misconfigured, the rest still register. If the MCP SDK isn't
installed at all, we log and return — G keeps running with just its
native tools (browser / filesystem / shell).
"""
from __future__ import annotations

import re
from typing import Any, Dict, Optional

from .registry import Tool, register
from .mcp_servers import get_mcp_servers


def _log(msg: str) -> None:
    print(f"[MCP] {msg}", flush=True)


def _flatten_text(content_parts):
    """Pull only text blocks out of an MCP call's content list and
    join them with newlines. Binary / resource blocks are
    intentionally skipped here — they'd need richer handling per
    server. For now the router sees the text payload."""
    out = []
    for c in content_parts or []:
        if c.get("type") == "text":
            t = (c.get("text") or "").strip()
            if t:
                out.append(t)
    return "\n".join(out).strip()


def _make_tool_handler(server_cfg: Dict[str, Any], tool_name: str):
    """Return a closure that invokes `tool_name` on the configured
    MCP server. Shape matches G's standard tool envelope:
    {success, result, error, summary}."""
    from . import mcp_client
    server  = server_cfg.get("name") or "mcp"

    def _handler(args: Dict[str, Any]) -> Dict[str, Any]:
        # CONTROL_ENABLED gate — mirror the other tools.
        try:
            from config import CONTROL_ENABLED
        except Exception:
            CONTROL_ENABLED = True
        if not CONTROL_ENABLED:
            return {"success": False, "result": None,
                    "error":   "CONTROL_ENABLED is off",
                    "summary": "Control's off. Flip it on first."}

        _log(f"call {server}.{tool_name}  args_keys={list(args.keys())}")
        try:
            inv = mcp_client.call_tool(server_cfg, tool_name, args)
        except Exception as exc:
            # Unwrap any ExceptionGroup from the asyncio.TaskGroup
            # inside the MCP SDK so terminal logs show the real
            # root cause. summary stays None so brain falls through
            # to chat in-character (router._run_tool would null it
            # anyway, but doing it here keeps logs honest).
            try:
                from .router import _unwrap_exception
                err = _unwrap_exception(exc)
            except Exception:
                err = f"{exc.__class__.__name__}: {exc}"
            _log(f"call {server}.{tool_name} FAILED: {err}")
            return {"success": False, "result": None,
                    "error":   err,
                    "summary": None}

        text = _flatten_text(inv.get("content"))
        if inv.get("is_error"):
            return {"success": False,
                    "result":  {"text": text, "raw": inv},
                    "error":   text[:400] or "MCP tool returned is_error",
                    "summary": None}

        # Successful call. Voice-line head from the first line of
        # returned text, capped so it stays speakable.
        head = " ".join((text or "").split())[:240] or \
               f"Ran {server}.{tool_name}."
        return {"success": True,
                "result":  {"text": text, "raw": inv},
                "error":   None,
                "summary": head}

    return _handler


def register_one_server(cfg: Dict[str, Any]) -> tuple:
    """Discover + register all tools for ONE MCP server cfg. Returns
    (tools_registered, status_str). Never raises. Reused by startup
    AND by runtime install (G adding a server on its own)."""
    display = cfg.get("display") or cfg.get("name") or "?"
    prefix  = cfg.get("name_prefix") or ""
    whitelist = cfg.get("tool_filter")
    transport = (cfg.get("transport") or "http").lower()
    _log(f"discovering tools on {display!r} (transport={transport})")
    try:
        from . import mcp_client
        tools = mcp_client.list_tools(cfg)
    except Exception as exc:
        try:
            from .router import _unwrap_exception
            detail = _unwrap_exception(exc)
        except Exception:
            detail = f"{exc.__class__.__name__}: {exc}"
        _log(f"discovery failed for {display!r}: {detail} -- skipping server")
        return 0, f"FAILED: {detail[:60]}"
    _log(f"{display}: {len(tools)} tool(s) found")
    n = 0
    for spec in tools:
        tool_name = spec.get("name") or ""
        if not tool_name:
            continue
        if whitelist and tool_name not in whitelist:
            continue
        full_name = f"{prefix}{tool_name}"
        description = (spec.get("description") or
                       f"MCP tool {tool_name} on {display}.")
        input_schema = spec.get("input_schema") or {"type": "object"}
        handler = _make_tool_handler(cfg, tool_name)
        try:
            register(Tool(name=full_name, description=description,
                          input_schema=input_schema, handler=handler,
                          post_process=True))
            n += 1
            _log(f"  + {full_name}  (post_process=True)")
        except Exception as exc:
            _log(f"  ! register({full_name}) failed: {exc}")
    return n, "ok"


# ── Runtime MCP install (G extends itself with new servers) ────
from pathlib import Path as _Path
_RUNTIME_MCP_FILE = _Path(__file__).resolve().parent.parent / "g_workspace" / "mcp_runtime.json"


def load_runtime_mcp_servers() -> list:
    """Servers G installed itself in prior sessions (persisted)."""
    try:
        import json
        with open(_RUNTIME_MCP_FILE, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def add_mcp_server(name: str, *, transport: str = "stdio",
                   package: str = "", url: str = "",
                   command: str = "npx", args: Optional[list] = None,
                   env: Optional[Dict[str, str]] = None,
                   persist: bool = True) -> Dict[str, Any]:
    """Install a new MCP server at RUNTIME — discovers its tools and
    registers them live, then persists so it loads next boot. This is G
    extending its own capabilities by pulling in an MCP server on
    demand. For npx packages pass package='@scope/pkg'; for HTTP pass
    url=. Returns {ok, registered, error}."""
    name = (name or "").strip()
    if not name:
        return {"ok": False, "error": "name required"}
    prefix = re.sub(r"[^a-z0-9]+", "", name.lower())[:8] + "_" if name else "mcp_"
    cfg: Dict[str, Any] = {
        "name": name, "display": f"{name} (runtime)",
        "transport": transport, "name_prefix": prefix,
    }
    if transport == "stdio":
        cfg["command"] = command or "npx"
        cfg["args"] = args if args is not None else (
            ["-y", package] if package else [])
        if env:
            cfg["env"] = env
        if not package and args is None:
            return {"ok": False, "error": "stdio needs a package or args"}
    else:
        if not url:
            return {"ok": False, "error": "http transport needs a url"}
        cfg["url"] = url
        if env:
            cfg["env"] = env
    n, status = register_one_server(cfg)
    if status != "ok" or n == 0:
        return {"ok": False, "registered": n,
                "error": f"server added but no tools discovered ({status})"}
    if persist:
        try:
            import json
            servers = load_runtime_mcp_servers()
            servers = [s for s in servers if s.get("name") != name]
            servers.append(cfg)
            _RUNTIME_MCP_FILE.parent.mkdir(parents=True, exist_ok=True)
            with open(_RUNTIME_MCP_FILE, "w", encoding="utf-8") as f:
                json.dump(servers, f, indent=2)
        except Exception as exc:
            _log(f"runtime MCP persist failed: {exc}")
    return {"ok": True, "registered": n, "error": None}


def _install_mcp_handler(args: Dict[str, Any]) -> Dict[str, Any]:
    name = (args.get("name") or args.get("package") or "").strip()
    package = (args.get("package") or "").strip()
    url = (args.get("url") or "").strip()
    transport = (args.get("transport") or ("http" if url else "stdio")).strip()
    res = add_mcp_server(name or package, transport=transport,
                         package=package, url=url)
    if res.get("ok"):
        return {"success": True,
                "result": {"registered": res["registered"]},
                "error": None,
                "summary": (f"Installed MCP server {name!r} — "
                            f"{res['registered']} new tool(s) live now.")}
    return {"success": False, "result": None,
            "error": res.get("error"), "summary": None}


def register_install_mcp_tool() -> None:
    register(Tool(
        name="install_mcp_server",
        description=(
            "Install a NEW MCP server on demand to gain capabilities G "
            "doesn't have yet (a scraper, an API integration, etc.). "
            "For an npm MCP package pass package='@scope/name' "
            "(transport stdio via npx). For a hosted server pass url=. "
            "Discovers + registers its tools immediately and persists it "
            "for future sessions. Use when no existing tool fits and a "
            "known MCP server would."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Short name for the server."},
                "package": {"type": "string", "description": "npm MCP package, e.g. '@modelcontextprotocol/server-github'."},
                "url": {"type": "string", "description": "HTTP MCP server URL (alternative to package)."},
                "transport": {"type": "string", "enum": ["stdio", "http"]},
            },
            "required": ["name"],
        },
        handler=_install_mcp_handler,
        post_process=False,
    ))


def register_all_mcp_tools() -> int:
    """Discover tools on every configured MCP server, register each
    as a Tool in REGISTRY. Returns the count of tools registered.
    Never raises — server-level errors are logged + skipped."""
    # Register the self-extend tool so G can install MCP servers on
    # its own when it hits a capability gap.
    try:
        register_install_mcp_tool()
    except Exception as exc:
        _log(f"install_mcp_server tool registration failed: {exc}")

    try:
        servers = get_mcp_servers()
    except Exception as exc:
        _log(f"config error: {exc.__class__.__name__}: {exc}")
        servers = []
    # Merge in servers G installed itself in prior sessions.
    try:
        servers = list(servers) + load_runtime_mcp_servers()
    except Exception as exc:
        _log(f"runtime MCP load failed: {exc}")
    if not servers:
        _log("no MCP servers configured "
             "(set SMITHERY_API_KEY in .env to enable Exa)")
        return 0

    try:
        from . import mcp_client  # noqa: F401 — verifies SDK is loadable
    except Exception as exc:
        _log(f"SDK not loadable: {exc} — skipping MCP integration")
        return 0

    n_registered = 0
    server_summary: list = []   # (display, tool_count, status)
    for cfg in servers:
        cnt, status = register_one_server(cfg)
        display = cfg.get("display") or cfg.get("name") or "?"
        n_registered += cnt
        server_summary.append((display, cnt, status))

    # Clean summary banner so the user can see at a glance
    # which servers connected. No 401/400 spam — failed servers
    # are listed with their reason; ok servers show tool count.
    _log("-" * 60)
    _log(f"MCP summary  ({n_registered} tools across "
         f"{sum(1 for _, _, s in server_summary if s == 'ok')} "
         f"server(s)):")
    for display, n_tools, status in server_summary:
        _log(f"  {display:<42}  {n_tools:>3} tool(s)  {status}")
    _log("-" * 60)
    return n_registered
