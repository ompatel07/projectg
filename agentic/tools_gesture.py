"""
agentic/tools_gesture.py — voice/chat on-off switch for gesture control.

Registered as 'gesture_control'. Handles user commands like:
  "enable gesture control"
  "disable gesture control"
  "turn off gesture control"
  "is gesture control on?"
  "gesture status"

Routes directly to gesture_control.py's public API — no side effects on
any other feature. The tool never starts/stops the background thread;
it only arms/disarms mouse event firing (enable/disable). The engine
keeps running silently when disabled so re-enabling is instant.

Actions:
  enable   — arm mouse events (gesture moves/clicks the cursor)
  disable  — disarm mouse events (engine keeps running, no OS events)
  status   — report current state (active / disabled / paused / stopped)
"""

from __future__ import annotations

from typing import Any, Dict

from .registry import Tool, register

_INPUT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "action": {
            "type": "string",
            "enum": ["enable", "disable", "status"],
            "description": (
                "What to do: 'enable' arms gesture-to-mouse control, "
                "'disable' disarms it (engine keeps running), "
                "'status' reports the current state."
            ),
        },
    },
    "required": ["action"],
}


def _handle(args: Dict[str, Any]) -> Dict[str, Any]:
    action = (args.get("action") or "status").strip().lower()

    try:
        import gesture_control as _gc
    except ImportError:
        return {
            "success": False,
            "result":  None,
            "error":   "gesture_control module not found",
            "summary": "Gesture control module isn't available.",
        }

    if action == "enable":
        if not _gc.is_active():
            # Engine was stopped (e.g. no camera on startup) — try a fresh start
            try:
                _gc.start()
                import time; time.sleep(0.3)
            except Exception as exc:
                return {
                    "success": False,
                    "result":  None,
                    "error":   str(exc),
                    "summary": f"Couldn't start gesture control: {exc}",
                }
        _gc.enable()
        st = _gc.status()
        # Emit vision_state so the camera preview widget shows up in the UI
        try:
            from shell import _bridge_instance
            if _bridge_instance is not None:
                _bridge_instance.vision_state.emit("tracking")
        except Exception:
            pass
        return {
            "success": True,
            "result":  {"status": st},
            "error":   None,
            "summary": f"Gesture control enabled. Status: {st}.",
        }

    elif action == "disable":
        _gc.disable()
        st = _gc.status()
        return {
            "success": True,
            "result":  {"status": st},
            "error":   None,
            "summary": "Gesture control disabled. I won't move your cursor anymore.",
        }

    else:  # status
        st = _gc.status()
        msgs = {
            "active":                    "Gesture control is active — I'm watching your hand.",
            "disabled":                  "Gesture control is running but disabled — "
                                         "say 'enable gesture control' to arm it.",
            "paused (open palm to resume)": "Gesture control is paused — "
                                             "hold your palm open to resume.",
            "stopped":                   "Gesture control is stopped. "
                                         "Say 'enable gesture control' to start it.",
        }
        summary = msgs.get(st, f"Gesture control status: {st}.")
        return {
            "success": True,
            "result":  {"status": st},
            "error":   None,
            "summary": summary,
        }


def register_gesture_tool() -> None:
    register(Tool(
        name="gesture_control",
        description=(
            "Enable, disable, or check the status of hand-gesture mouse control. "
            "Use this when the user says: 'enable gesture control', "
            "'disable gesture control', 'turn gesture on/off', "
            "'is gesture control on', 'gesture status', "
            "'stop tracking my hand', 'start hand tracking'. "
            "Actions: enable (arm cursor control), disable (disarm, engine keeps running), "
            "status (report current state). "
            "Does NOT affect any other G feature."
        ),
        input_schema=_INPUT_SCHEMA,
        handler=_handle,
    ))
