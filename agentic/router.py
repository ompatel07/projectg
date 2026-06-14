"""
agentic/router.py — picks the execution tier for an objective.

Two tiers today:
  1. TOOL tier  — a registered tool (filesystem today; Drive, Gmail,
                  web-search later) handles the task programmatically.
                  Instant, deterministic, no vision loop.
  2. VISION tier — fallback to the Cua engine (os_control.execute_task).
                  For tasks that don't map to any registered tool —
                  driving native apps, clicking through GUIs, anything
                  the model needs to see to do.

The router asks the brain LLM (Kimi-K2.6 via Together) ONE question:
"Given these tools and this objective, pick the tool that fits, or
'none' to fall back to vision." Parses the response, dispatches.

Return shape:
    {
      "tier":    "tool" | "vision",
      "tool":    str | None,            # name of the picked tool, or None
      "args":    dict | None,           # args the LLM produced
      "success": bool,                  # did the action succeed?
      "result":  any,                   # raw tool/engine result
      "summary": str,                   # voice line for G to say
    }

`summary` is what the brain speaks. Other fields are for logs.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, Optional

from .registry import REGISTRY, Tool

# ── Routing prompt ─────────────────────────────────────────
# Kept compact — the registry is included as a JSON list and the LLM
# returns JSON. No conversation history, no memory; this is a
# one-shot classifier.
_ROUTER_SYSTEM = """You are the routing classifier for G's agentic backbone. You see ONE objective and a list of registered tools. Pick the single tool whose description fits the objective best, OR pick "none" — which means G has NO WAY TO DO THIS TASK AT ALL and will refuse to the user.

CRITICAL: "none" is not a refusal — it means "hand this to the visual engine." The visual engine (cua-driver UIA) will attempt any task that requires driving a native app, GUI, or screen. Reserve "none" ONLY for tasks where NEITHER a registered tool NOR visual GUI control could plausibly do the work (e.g. calling someone on the phone, recording audio hardware, accessing a physical device).

DEFAULT-TO-WEB rule: if an app the user mentions HAS a web version, route to the browser tool. The user does NOT have to say "WhatsApp Web" — bare "WhatsApp" → browser. Bare "YouTube" → browser. Bare "Gmail" / "Twitter" / "Discord" / "Spotify" / "Notion" / "Slack" → browser. Bare "play music" / "play <song>" / "search for X" / "look up Y" → browser (YouTube / Google). Bare "message <name>" / "text <name>" / "DM <name>" → browser (WhatsApp Web).

Output JSON only — no prose, no markdown fences:

{
  "tool": "<tool name from the list, or 'none'>",
  "args": { ... arguments matching the tool's input_schema ... }
}

Rules:
- If exactly one tool fits, pick it. Fill `args` per its input_schema.
- If multiple tools could fit, pick the most specific one. Don't refuse just because the match isn't perfect.
- Reserve "none" for tasks where no available tool can plausibly do the work (native desktop creative apps, hardware control, phone calls, etc.).
- Do NOT invent tools. The "tool" field must be from the registry list or the literal string "none".
- Be concrete with args — the user said exact things, type them as-is unless the schema asks otherwise.
"""


def _parse_routing_json(raw: str) -> Dict[str, Any]:
    """Tolerant JSON parse — strip code fences, recover from trailing
    prose. The classifier sometimes wraps JSON in ``` despite being
    told not to."""
    t = (raw or "").strip()
    t = re.sub(r"^```(?:json)?\s*", "", t, flags=re.IGNORECASE)
    t = re.sub(r"\s*```\s*$", "", t).strip()
    try:
        d = json.loads(t)
    except Exception:
        m = re.search(r"\{.*\}", t, re.DOTALL)
        if not m:
            return {}
        try:
            d = json.loads(m.group(0))
        except Exception:
            return {}
    return d if isinstance(d, dict) else {}


def _classify(objective: str) -> Dict[str, Any]:
    """Ask the brain LLM which tool fits the objective. Returns the
    parsed JSON dict — always has `tool` and `args` keys (with safe
    defaults if the LLM misbehaves).

    max_tokens floor of 4096: Kimi K2.6 is a thinking model that burns
    500-2000 hidden-reasoning tokens before emitting visible content.
    With a lower cap we saw it hit `finish_reason: length` and return
    empty content — making the router default to "none" for every
    web task (the bug that drove the 2026-05-30 bump). 4096 leaves
    Kimi's reasoning budget plus headroom for the routing JSON.
    """
    tool_list = json.dumps(REGISTRY.for_llm(), indent=2)
    system = f"{_ROUTER_SYSTEM}\n\nREGISTERED TOOLS:\n{tool_list}"
    user = f"Objective: {objective}"
    from vertex_llm import generate_text
    from config import MODEL_DEFAULT
    raw = generate_text(MODEL_DEFAULT, system, user,
                         max_tokens=4096, temperature=0.0)
    parsed = _parse_routing_json(raw)
    return {
        "tool": (parsed.get("tool") or "none").strip(),
        "args": parsed.get("args") if isinstance(parsed.get("args"), dict) else {},
    }


def _unwrap_exception(exc: BaseException) -> str:
    """Walk into ExceptionGroup.exceptions recursively to find the
    real root cause(s). Python 3.11+ asyncio.TaskGroup (used by
    the MCP SDK transport) wraps EVERY error inside an
    ExceptionGroup — the bare class name 'ExceptionGroup' tells us
    nothing about WHY discovery / a call failed. This helper
    flattens the tree into a readable single-line summary.

    Returns a semicolon-separated chain like
    'ConnectError: timeout connecting to server.smithery.ai;
     HTTPStatusError: 401 Unauthorized'."""
    leaves: list[str] = []

    def _walk(e: BaseException) -> None:
        children = getattr(e, "exceptions", None)
        if children and hasattr(children, "__iter__"):
            for child in children:
                _walk(child)
        else:
            msg = str(e).strip()
            cls = e.__class__.__name__
            leaves.append(f"{cls}: {msg}" if msg else cls)

    try:
        _walk(exc)
    except Exception:  # defensive — never raise from the unwrapper
        leaves.append(f"{exc.__class__.__name__}: {exc}")
    # De-dupe while preserving order (transports often double-wrap
    # the same error at multiple TaskGroup levels).
    seen: set[str] = set()
    unique = [x for x in leaves if not (x in seen or seen.add(x))]
    return "; ".join(unique) if unique else f"{exc.__class__.__name__}: {exc}"


def _run_tool(tool: Tool, args: Dict[str, Any],
               objective: str = "") -> Dict[str, Any]:
    """Dispatch a tool's handler and shape the router result. Handlers
    return the standard envelope {success, result, error, summary} —
    we forward those fields plus tier metadata.

    CRASH GUARD: the handler runs inside an outer try/except so ANY
    uncaught exception in a tool turns into a structured failure
    envelope instead of propagating up to brain.py and killing the
    turn.

    SOUL PROTECTION (2026-06-08): tool failures NEVER produce a
    spoken summary. The `summary` field is set to None on any
    failure path — brain.py's short-circuit then falls through to
    the chat path, so G responds in character to the user's
    original input instead of saying "the X tool blew up:
    ExceptionGroup ...". The real error is still logged loudly to
    the terminal for diagnosis, with ExceptionGroup unwrapped to
    the actual root cause.

    POST-PROCESSING LAYER (2026-06-04): when `tool.post_process` is
    True AND the handler succeeded, we route the raw text result
    through G's brain to produce a clean, in-character voice line
    that REPLACES the handler's raw summary. This is how every MCP
    tool's API-shaped output becomes a natural conversational
    answer — no per-tool code needed. Native tools (browser /
    filesystem / shell) keep post_process=False and use their own
    pre-shaped summaries.
    """
    try:
        envelope = tool.handler(args)
    except Exception as exc:
        # Universal safety net — never lets a tool exception escape.
        # Log the REAL root cause (unwrapped from any ExceptionGroup)
        # so the terminal tells us what's actually broken, but set
        # summary=None so G's voice never speaks the raw error.
        root = _unwrap_exception(exc)
        print(f"[Router] tool {tool.name!r} crashed -> {root}")
        envelope = {
            "success": False,
            "result":  None,
            "error":   root,
            "summary": None,  # ← brain falls through to chat
        }
    if not isinstance(envelope, dict):
        print(f"[Router] tool {tool.name!r} returned non-dict "
              f"{type(envelope).__name__} — treating as failure")
        envelope = {
            "success": False,
            "result":  None,
            "error":   f"handler returned {type(envelope).__name__}",
            "summary": None,  # ← brain falls through to chat
        }

    # Failed envelopes (handler ran but reported success=False):
    # null out any technical summary the handler put there. Same
    # soul protection — chat-fall-through instead of speaking raw
    # API error text. The REAL error stays in envelope['error']
    # for logging.
    if not envelope.get("success"):
        raw_sum = envelope.get("summary")
        if raw_sum:
            print(f"[Router] tool {tool.name!r} failed cleanly: "
                  f"{envelope.get('error') or raw_sum} "
                  f"(suppressed summary, falling through to chat)")
        envelope["summary"] = None

    # Universal post-processing for flagged tools (MCP). Only on
    # success — failures route through chat-fall-through above.
    if getattr(tool, "post_process", False) and envelope.get("success"):
        try:
            from .result_processor import process_mcp_result
            raw_text = ""
            res = envelope.get("result")
            if isinstance(res, dict):
                raw_text = res.get("text") or ""
            processed = process_mcp_result(
                objective=objective,
                tool_name=tool.name,
                raw_text=raw_text,
            )
            if processed:
                # Stash both — `summary` is what G says, but the raw
                # head stays in `result.processed_summary` for logs.
                if isinstance(envelope.get("result"), dict):
                    envelope["result"]["raw_summary"] = envelope.get("summary")
                    envelope["result"]["processed_summary"] = processed
                envelope["summary"] = processed
        except Exception as exc:
            print(f"[Router] post-process for {tool.name!r} failed: "
                  f"{exc.__class__.__name__}: {exc} — keeping raw summary")

    # Final summary policy:
    #   - success + has summary  → speak the summary (the post-
    #     processed in-character line)
    #   - success + no summary   → "Done." (rare; native tools that
    #     completed silently)
    #   - failure                → None → brain falls through to chat
    success = bool(envelope.get("success"))
    raw_sum = envelope.get("summary")
    if success:
        final_summary = raw_sum or "Done."
    else:
        final_summary = None
    return {
        "tier":    "tool",
        "tool":    tool.name,
        "args":    args,
        "success": success,
        "result":  envelope.get("result"),
        "error":   envelope.get("error"),
        "summary": final_summary,
    }


# ── Vision feature flag (default ON as of 2026-06-12) ──────
# 2026-05-30: was disabled; re-enabled 2026-06-12 now that
# cua_engine.py and control.execute_visual_objective() are wired up.
# When no registered tool matches, the router falls through to
# control.execute_visual_objective() which drives the cua-driver UIA
# engine. To disable (e.g. for debugging tool-path issues), set
#   AGENTIC_VISION_ENABLED=0 in env
import os as _os
_VISION_ENABLED = bool(int(
    _os.environ.get("AGENTIC_VISION_ENABLED", "1") or "1"
))


def _run_no_tool(objective: str) -> Dict[str, Any]:
    """Returned when no registered tool fits the objective.

    Vision is ON by default (2026-06-12). When _VISION_ENABLED is True,
    control.execute_visual_objective() takes the turn — the cua-driver
    UIA engine drives the app directly. If it returns an empty string
    (refusal or crash), the summary stays None and brain falls through
    to in-character chat.

    If AGENTIC_VISION_ENABLED=0, no registered tool AND no vision means
    summary=None — brain falls through to chat in-character.
    """
    if _VISION_ENABLED:
        try:
            import control
            reply = control.execute_visual_objective(objective)
        except Exception as exc:
            return {
                "tier":    "vision",
                "tool":    None,
                "args":    None,
                "success": False,
                "result":  None,
                "error":   f"visual engine error: {exc}",
                "summary": f"Visual engine failed: {exc}",
            }
        return {
            "tier":    "vision",
            "tool":    None,
            "args":    None,
            "success": True,
            "result":  None,
            "error":   None,
            "summary": reply or "Done.",
        }

    # Vision disabled — no robotic string. Fall through to chat.
    return {
        "tier":    "no_tool",
        "tool":    None,
        "args":    None,
        "success": False,
        "result":  None,
        "error":   "no registered tool fits this objective",
        # summary=None is load-bearing — see docstring above. The
        # brain's `if _r.get("summary")` check falls through to chat,
        # so G responds in-character instead of speaking a robotic
        # "I don't have a way to do that yet" line.
        "summary": None,
    }


# ── Public surface ─────────────────────────────────────────
def route(objective: str) -> Dict[str, Any]:
    """Pick a tier for `objective`, dispatch, return the result.

    Used by brain.py for action-shaped user turns. Returns a dict
    with `tier`, `tool`, `args`, `success`, `result`, `error`,
    `summary`. The `summary` field is what G says.

    Never raises. If no tool fits, falls through to the visual engine
    (control.execute_visual_objective → cua_engine) when _VISION_ENABLED
    is True (default). If vision is also off or returns empty, summary is
    None and brain falls through to chat in-character.
    """
    objective = (objective or "").strip()
    if not objective:
        return {
            "tier": "tool", "tool": None, "args": None,
            "success": False, "result": None,
            "error": "empty objective",
            "summary": "Tell me what to do.",
        }

    # Step 1: ask the brain LLM which tool fits.
    try:
        choice = _classify(objective)
    except Exception as exc:
        print(f"[Router] classifier error: {exc} — falling through to visual engine")
        return _run_no_tool(objective)

    pick = choice.get("tool") or "none"
    args = choice.get("args") or {}

    # Step 2: dispatch.
    if pick != "none":
        tool = REGISTRY.get(pick)
        if tool is None:
            # Model hallucinated a tool name not in the registry.
            # Don't pretend; refuse cleanly.
            print(f"[Router] LLM picked unknown tool {pick!r} — refusing")
            return _run_no_tool(objective)
        print(f"[Router] tool tier: {tool.name}  args={args}")
        return _run_tool(tool, args, objective=objective)

    print(f"[Router] no_tool tier: no registered tool matched")
    return _run_no_tool(objective)
