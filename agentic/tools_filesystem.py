"""
agentic/tools_filesystem.py — filesystem capability registered as ONE tool.

Wraps the operations in tools.py (create_file / read_file /
list_directory / search_files / copy_file / move_file) behind a single
'filesystem' tool. The router picks 'filesystem' when the task is a
file op; the handler dispatches by `operation`.

Why one tool with operations rather than six individual tools?
  - Keeps the LLM's routing decision simple: it picks ONE capability
    family, then describes what within that family. Easier than
    distinguishing between create_file vs write_file vs save_file in
    every prompt.
  - Matches how API connectors will look later (drive, gmail, etc. —
    each will be ONE tool with operations).

This file is the prototype the rest of the agentic backbone follows.
"""

from __future__ import annotations

from typing import Any, Dict

import tools as _tools_module
from .registry import Tool, register


# JSON Schema for the filesystem tool's args. The LLM picks one of the
# operations and fills in the relevant fields. `operation` is required;
# the other fields' relevance depends on operation.
_INPUT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "required": ["operation"],
    "properties": {
        "operation": {
            "type": "string",
            "enum": [
                "create_file", "read_file", "list_directory",
                "search_files", "copy_file", "move_file",
            ],
            "description": (
                "Which filesystem op to perform. create_file writes "
                "text to a path (overwrites). read_file returns the "
                "text contents. list_directory lists entries. "
                "search_files finds files whose name contains the "
                "query. copy_file/move_file move or copy a file."
            ),
        },
        "path": {
            "type": "string",
            "description": (
                "Target path. Bare names resolve to the G workspace "
                "(the project's g_workspace folder). Common phrases work: "
                "'downloads', 'Desktop folder', 'my Documents'."
            ),
        },
        "content": {
            "type": "string",
            "description": "Text to write. Used only by create_file.",
        },
        "source": {
            "type": "string",
            "description": "Source path for copy_file / move_file.",
        },
        "destination": {
            "type": "string",
            "description": "Destination path for copy_file / move_file.",
        },
        "name": {
            "type": "string",
            "description": "Query string for search_files (matched case-insensitively).",
        },
        "root": {
            "type": "string",
            "description": (
                "Optional root for search_files. Empty defaults to the "
                "user's home folder."
            ),
        },
    },
}


def _short_summary(op: str, args: Dict[str, Any], result: Any) -> str:
    """One-line voice line for what just happened. The brain speaks this
    after the tool runs — keep it terse, no preamble, factual."""
    if op == "create_file":
        path = (result or {}).get("path", args.get("path", "the file"))
        return f"Created {path}."
    if op == "read_file":
        text = result if isinstance(result, str) else str(result)
        n = len(text)
        return f"Read {n} chars from {args.get('path')}."
    if op == "list_directory":
        info = result if isinstance(result, dict) else {}
        return f"Listed {info.get('count', '?')} entries in {info.get('path', args.get('path'))}."
    if op == "search_files":
        n = len(result) if isinstance(result, list) else 0
        return f"Found {n} match(es) for {args.get('name')!r}."
    if op == "copy_file":
        info = result if isinstance(result, dict) else {}
        return f"Copied to {info.get('destination', args.get('destination'))}."
    if op == "move_file":
        info = result if isinstance(result, dict) else {}
        return f"Moved to {info.get('destination', args.get('destination'))}."
    return "Done."


def _handle(args: Dict[str, Any]) -> Dict[str, Any]:
    """Dispatch a filesystem op. Never raises; wraps tools.py errors
    into the standard envelope so the router doesn't have to."""
    op = (args or {}).get("operation", "")
    fn = getattr(_tools_module, op, None)
    if not callable(fn):
        return {
            "success": False,
            "result":  None,
            "error":   f"unknown operation {op!r}",
            "summary": f"I don't know the filesystem op {op!r}.",
        }
    # Build the kwargs the underlying tools.* function expects. We
    # pass through only the fields it declares; extra fields in args
    # (the LLM sometimes hallucinates) are ignored.
    call_args: Dict[str, Any] = {}
    if op == "create_file":
        call_args = {"path": args.get("path", ""), "content": args.get("content", "")}
    elif op == "read_file":
        call_args = {"path": args.get("path", "")}
    elif op == "list_directory":
        call_args = {"path": args.get("path", "")}
    elif op == "search_files":
        call_args = {"name": args.get("name", ""), "root": args.get("root", "")}
    elif op in ("copy_file", "move_file"):
        call_args = {"source": args.get("source", ""),
                     "destination": args.get("destination", "")}

    try:
        result = fn(**call_args)
        return {
            "success": True,
            "result":  result,
            "error":   None,
            "summary": _short_summary(op, args, result),
        }
    except Exception as exc:
        return {
            "success": False,
            "result":  None,
            "error":   f"{exc.__class__.__name__}: {exc}",
            "summary": f"Couldn't {op.replace('_', ' ')} — {exc}",
        }


# ── Registration ──────────────────────────────────────────────
# Called from agentic/__init__.py at package import. Idempotent —
# re-registering replaces the existing entry.
def register_filesystem_tool() -> None:
    register(Tool(
        name="filesystem",
        description=(
            "Read, write, list, search, copy, or move LOCAL files on "
            "the user's machine. Use this for any task involving "
            "creating / opening / reading text files, listing folders, "
            "finding files by name, or moving / copying between "
            "folders. Common phrases the user says — 'create a file', "
            "'save this as', 'read the file at', 'what's in my "
            "downloads', 'find a file called', 'move X to Y' — all "
            "map here. NOT for opening apps (that's a different path) "
            "and NOT for cloud storage like Google Drive (a Drive "
            "tool will register later)."
        ),
        input_schema=_INPUT_SCHEMA,
        handler=_handle,
    ))
