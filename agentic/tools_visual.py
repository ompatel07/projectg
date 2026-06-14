"""agentic/tools_visual.py — visual screen control as an orchestrator tool.

Until now the cua-driver UIA engine (control.execute_visual_objective →
os_control.cua_engine) was only reachable from the OLD single-shot
router.route() as a no-tool fallback. The multi-step orchestrator — the
path brain.py actually uses — could NOT pick it. So when a follow-up
needed to act on an ALREADY-OPEN real window (e.g. "message Shiv" right
after "open WhatsApp"), the planner's only options were `browser`
(Playwright's separate Chrome) or `chrome_profile` (launches real Chrome
but can't automate it) — which is exactly why it spawned a second
browser.

This registers `visual_control`, a thin wrapper over the same engine, so
REASON can choose it. It drives the REAL windows the user sees (the
logged-in Chrome, any native app) via the Windows UIA tree + screenshots:
see the screen, click, type, scroll. This is the tool for "do something
in what's already open on screen".
"""
from __future__ import annotations

from typing import Any, Dict

from .registry import Tool, register


def _handle(args: Dict[str, Any]) -> Dict[str, Any]:
    objective = (args.get("objective") or args.get("task") or "").strip()
    if not objective:
        return {
            "success": False,
            "result": None,
            "error": "visual_control needs an 'objective' describing what to do.",
            "summary": None,
        }
    try:
        import control
    except Exception as exc:
        return {
            "success": False,
            "result": None,
            "error": f"control module unavailable: {exc}",
            "summary": None,
        }
    try:
        # confirm_high_stakes=False: the user already gave an explicit,
        # fully-specified command through the agent (e.g. "message Shiv
        # 'hello'"). Blocking on a send/delete confirmation here makes the
        # orchestrator loop (it can't answer the confirm) and fall back to
        # opening a second browser. Explicit command = consent.
        reply = control.execute_visual_objective(
            objective, confirm_high_stakes=False,
        )
    except Exception as exc:
        return {
            "success": False,
            "result": None,
            "error": f"visual engine error: {exc}",
            "summary": None,
        }
    # execute_visual_objective returns the engine's spoken summary, or ""
    # when it refused / fell through (binary missing, empty result). Empty
    # string → treat as a non-fatal failure so the orchestrator can adapt
    # (and summary stays None so brain falls through to chat in-character).
    if not reply:
        return {
            "success": False,
            "result": None,
            "error": "visual engine returned no result",
            "summary": None,
        }
    # CRITICAL: the engine reports some failures AS a spoken string
    # (e.g. "Model errored mid-task: Connection error.", "hit the step
    # limit"). Treating those as success made the orchestrator believe
    # the action landed and loop forever re-trying. Detect the known
    # failure shapes and report them as a real failure so REASON adapts
    # (and the anti-loop guard can fire) instead of spinning.
    low = reply.lower()
    _FAILURE_MARKERS = (
        "model errored mid-task", "connection error", "hit the step limit",
        "ran out of time", "loop ended", "couldn't take the wheel",
        "something blew up in the visual loop", "i didn't actually do that",
        "visual engine failed", "couldn't find", "no such window",
        # Honest stall reply from the engine (model stopped acting without
        # calling done) — must count as a failure so REASON retries/reports
        # instead of persisting a fake success.
        "couldn't confirm i finished", "got partway",
        "stopped — you hit esc",
        "couldn't actually drive", "blocked the focus",
    )
    if any(m in low for m in _FAILURE_MARKERS):
        return {
            "success": False,
            "result": None,
            "error": f"visual engine reported failure: {reply[:120]}",
            "summary": None,
        }
    return {
        "success": True,
        "result": {"text": reply},
        "error": None,
        "summary": reply,
    }


def register_visual_tool() -> None:
    register(Tool(
        name="visual_control",
        description=(
            "Control NATIVE DESKTOP apps and the OS by sight — click, "
            "type, scroll, navigate menus in Notepad, Settings, File "
            "Explorer, Calculator, native .exe apps, the taskbar/desktop, "
            "via the Windows UIA tree + screenshots. Use this for anything "
            "that is NOT a web page. "
            "DO NOT use this for browsers or web apps (WhatsApp Web, "
            "Gmail, Twitter, YouTube, any website) — web content is not in "
            "the accessibility tree, so this tool ends up guessing pixels "
            "and typing into the wrong field. For ALL web/browser tasks "
            "use the 'browser' tool instead (it drives the real DOM). "
            "Give a complete plain-English objective naming the native app."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "objective": {
                    "type": "string",
                    "description": (
                        "Full plain-English description of what to do on "
                        "screen, naming the target window if relevant. "
                        "E.g. 'In the open WhatsApp Web window, search for "
                        "the chat \"Shiv\", open it, type \"on my way\" and "
                        "send it.'"
                    ),
                },
            },
            "required": ["objective"],
        },
        handler=_handle,
        post_process=False,
    ))
