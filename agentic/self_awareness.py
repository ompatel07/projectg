"""agentic/self_awareness.py — G can see and fix ITSELF.

Gives G introspection over its own runtime (what tools / MCP servers /
skills / connections / models it has) AND read/search/edit access to its
own source code. This is what lets G answer "what can you do?", "which
MCP servers are you on?", "show me your brain code", and even patch its
own bugs — safely (every self-edit is compile-checked + backed up, and
reverted if it would break the file).

Registered tools:
  self_introspect   — live capability snapshot
  read_own_code     — read one of G's own source files
  search_own_code   — grep G's own source
  edit_own_code     — guarded self-patch (backup + compile-check + revert)
"""
from __future__ import annotations

import os
import re
import json
from pathlib import Path
from typing import Any, Dict, List

from .registry import Tool, register

_ROOT = Path(__file__).resolve().parent.parent  # project root


def _safe_path(rel: str) -> Path | None:
    """Resolve rel under the project root; refuse anything escaping it."""
    rel = (rel or "").strip().strip('"').strip("'")
    if not rel:
        return None
    p = (_ROOT / rel).resolve()
    try:
        p.relative_to(_ROOT)
    except ValueError:
        return None
    return p


# ── Introspection ───────────────────────────────────────────────
def snapshot() -> Dict[str, Any]:
    """Live snapshot of G's own capabilities + config + state."""
    out: Dict[str, Any] = {}
    try:
        from .registry import all_tools
        tools = all_tools()
        native, mcp, skills = [], [], []
        for t in tools:
            if getattr(t, "is_skill", False):
                skills.append(t.name)
            elif any(t.name.startswith(p) for p in
                     ("web_search", "web_fetch", "ctx7_", "seq_", "ap_",
                      "fc_", "firecrawl", "pw_", "bd_")):
                mcp.append(t.name)
            else:
                native.append(t.name)
        out["tool_count"] = len(tools)
        out["native_tools"] = native
        out["mcp_tools"] = mcp
        out["learned_skills"] = skills
    except Exception as exc:
        out["tools_error"] = str(exc)
    # MCP servers configured
    try:
        from .mcp_servers import get_mcp_servers
        from .mcp_integration import load_runtime_mcp_servers
        servers = [s.get("display") or s.get("name")
                   for s in get_mcp_servers()]
        servers += [s.get("display") or s.get("name")
                    for s in load_runtime_mcp_servers()]
        out["mcp_servers"] = servers
    except Exception as exc:
        out["mcp_servers_error"] = str(exc)
    # Connections (web logins)
    try:
        from . import connections as conn
        out["connections"] = [
            {"service": c["service"], "status": c["status"]}
            for c in conn.list_all()
        ]
    except Exception:
        pass
    # Models
    try:
        import config
        out["models"] = {
            "reason": config.MODEL_REASON, "default": config.MODEL_DEFAULT,
            "code": config.MODEL_CODE,
        }
        import llm_backends as lb
        out["backend"] = lb.active_config().get("display_name")
        out["engine_model"] = lb.role_model("engine")
    except Exception:
        pass
    # Recent failures it has learned from
    try:
        from . import task_memory as tm
        fails = tm._load_fails()[-3:]
        out["recent_failures"] = [
            {"goal": f.get("goal", "")[:60], "reason": f.get("reason", "")[:60]}
            for f in fails
        ]
    except Exception:
        pass
    return out


def _introspect_handler(args: Dict[str, Any]) -> Dict[str, Any]:
    snap = snapshot()
    n = snap.get("tool_count", 0)
    skills = snap.get("learned_skills", [])
    servers = snap.get("mcp_servers", [])
    summary = (f"I have {n} tools — {len(snap.get('native_tools', []))} core, "
               f"{len(snap.get('mcp_tools', []))} MCP, "
               f"{len(skills)} self-built skills. "
               f"MCP servers: {', '.join(str(s) for s in servers[:6])}.")
    return {"success": True, "result": snap, "error": None, "summary": summary}


# ── Source read / search ────────────────────────────────────────
def _read_handler(args: Dict[str, Any]) -> Dict[str, Any]:
    p = _safe_path(args.get("path") or "")
    if p is None or not p.is_file():
        return {"success": False, "result": None,
                "error": f"not a readable file under project root: {args.get('path')!r}",
                "summary": None}
    try:
        text = p.read_text(encoding="utf-8", errors="replace")
    except Exception as exc:
        return {"success": False, "result": None, "error": str(exc), "summary": None}
    # Cap to keep the result sane.
    capped = text[:20000]
    return {"success": True,
            "result": {"path": str(p.relative_to(_ROOT)), "content": capped,
                       "truncated": len(text) > 20000, "lines": text.count(chr(10)) + 1},
            "error": None,
            "summary": f"Read {p.name} ({text.count(chr(10))+1} lines)."}


def _search_handler(args: Dict[str, Any]) -> Dict[str, Any]:
    query = (args.get("query") or "").strip()
    if not query:
        return {"success": False, "result": None, "error": "query required", "summary": None}
    try:
        pat = re.compile(query, re.IGNORECASE)
    except re.error:
        pat = re.compile(re.escape(query), re.IGNORECASE)
    hits: List[Dict[str, Any]] = []
    for py in _ROOT.rglob("*.py"):
        if "__pycache__" in str(py) or "playwright_profile" in str(py):
            continue
        try:
            for i, line in enumerate(py.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                if pat.search(line):
                    hits.append({"file": str(py.relative_to(_ROOT)),
                                 "line": i, "text": line.strip()[:160]})
                    if len(hits) >= 60:
                        break
        except Exception:
            continue
        if len(hits) >= 60:
            break
    return {"success": True, "result": {"matches": hits, "count": len(hits)},
            "error": None, "summary": f"{len(hits)} match(es) for {query!r} in G's code."}


# ── Guarded self-edit ───────────────────────────────────────────
def _edit_handler(args: Dict[str, Any]) -> Dict[str, Any]:
    """Patch one of G's own source files: exact old->new replace, with a
    backup and a compile-check that REVERTS the change if it would break
    the file. G can fix its own bugs without bricking itself."""
    p = _safe_path(args.get("path") or "")
    old = args.get("old_string") or ""
    new = args.get("new_string") or ""
    if p is None or not p.is_file():
        return {"success": False, "result": None,
                "error": f"not an editable file under project root: {args.get('path')!r}",
                "summary": None}
    if not old:
        return {"success": False, "result": None,
                "error": "old_string required (exact text to replace)", "summary": None}
    try:
        text = p.read_text(encoding="utf-8")
    except Exception as exc:
        return {"success": False, "result": None, "error": str(exc), "summary": None}
    if text.count(old) != 1:
        return {"success": False, "result": None,
                "error": f"old_string must appear exactly once (found {text.count(old)})",
                "summary": None}
    patched = text.replace(old, new)
    # Backup + write + compile-check; revert on failure.
    backup = p.with_suffix(p.suffix + ".bak")
    try:
        backup.write_text(text, encoding="utf-8")
        p.write_text(patched, encoding="utf-8")
        if p.suffix == ".py":
            import py_compile
            try:
                py_compile.compile(str(p), doraise=True)
            except Exception as cexc:
                p.write_text(text, encoding="utf-8")  # revert
                return {"success": False, "result": None,
                        "error": f"edit reverted — would break {p.name}: {cexc}",
                        "summary": None}
    except Exception as exc:
        return {"success": False, "result": None, "error": str(exc), "summary": None}
    return {"success": True,
            "result": {"path": str(p.relative_to(_ROOT)), "backup": backup.name},
            "error": None,
            "summary": (f"Patched {p.name} (backup saved). Note: a restart "
                        f"is needed for the change to take effect.")}


def register_self_awareness_tools() -> None:
    register(Tool(
        name="self_introspect",
        description=("See G's OWN live capabilities: how many tools, which "
                     "MCP servers, learned skills, web connections, models, "
                     "recent failures. Use to answer 'what can you do', "
                     "'which MCP servers are you connected to', 'what tools "
                     "do you have', 'what have you learned'."),
        input_schema={"type": "object", "properties": {}, "required": []},
        handler=_introspect_handler, post_process=False))
    register(Tool(
        name="read_own_code",
        description=("Read one of G's OWN source files (relative path under "
                     "the project root, e.g. 'brain.py', 'agentic/orchestrator.py'). "
                     "Use to inspect/explain/debug G's own implementation."),
        input_schema={"type": "object",
                      "properties": {"path": {"type": "string"}},
                      "required": ["path"]},
        handler=_read_handler, post_process=False))
    register(Tool(
        name="search_own_code",
        description=("Search G's OWN source code (regex/substring) across all "
                     ".py files. Returns file:line matches. Use to find where "
                     "something is implemented before reading/fixing it."),
        input_schema={"type": "object",
                      "properties": {"query": {"type": "string"}},
                      "required": ["query"]},
        handler=_search_handler, post_process=False))
    register(Tool(
        name="edit_own_code",
        description=("Patch one of G's OWN source files: exact old_string -> "
                     "new_string. Backed up + compile-checked + auto-reverted "
                     "if it would break the file. Use to fix G's own bugs. "
                     "A restart is needed for changes to take effect."),
        input_schema={"type": "object",
                      "properties": {"path": {"type": "string"},
                                     "old_string": {"type": "string"},
                                     "new_string": {"type": "string"}},
                      "required": ["path", "old_string", "new_string"]},
        handler=_edit_handler, post_process=False))
