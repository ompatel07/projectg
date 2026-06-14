"""agentic/skill_calculator.py — deterministic Windows Calculator skill.

Calculator is a XAML/UWP app: its display is NOT an editable text field,
so type_text (which routes through UIA ValuePattern for XAML hosts) can't
enter digits — the LLM engine kept typing into nothing and only clicking
the ×/= buttons, leaving "0 × 0 =". The reliable way is to CLICK the
digit/operator buttons (UIA InvokePattern works on them in the
background) and READ the result from the display element.

This drives cua-driver directly (no LLM loop) by the buttons' stable
automation ids (num1Button, multiplyButton, equalButton, ...), then
reads "Display is N" to return the exact result. Registered as the
`calculator` tool; the orchestrator routes "open calculator and do X" /
"calculate X" here.
"""
from __future__ import annotations

import re
import time
from typing import Any, Dict, Optional

from .registry import Tool, register

_CALC_AUMID = "Microsoft.WindowsCalculator_8wekyb3d8bbwe!App"

# expression char -> button automation id
_CHAR_TO_ID = {
    "0": "num0Button", "1": "num1Button", "2": "num2Button",
    "3": "num3Button", "4": "num4Button", "5": "num5Button",
    "6": "num6Button", "7": "num7Button", "8": "num8Button",
    "9": "num9Button",
    "+": "plusButton", "-": "minusButton",
    "*": "multiplyButton", "x": "multiplyButton", "×": "multiplyButton",
    "/": "divideButton", "÷": "divideButton",
    ".": "decimalSeparatorButton",
}

_ELEM_RE = re.compile(r'\[(\d+)\]\s+\w+\s+"[^"]*"\s+\[id=(\w+)')
_DISPLAY_RE = re.compile(r'Display is\s+([0-9.,\-+eE ]+)')


def _cua():
    from os_control.cua_driver import CuaDriverClient
    c = CuaDriverClient()
    c.ensure_ready()
    return c


def _find_calc(cua) -> Optional[Dict[str, Any]]:
    try:
        r = cua.call("list_windows", {"on_screen_only": True})
    except Exception:
        return None
    for w in (r.get("windows") or []):
        blob = ((w.get("title") or "") + "|" + (w.get("app_name") or "")).lower()
        if "calc" in blob and w.get("title", "").lower().startswith("calc"):
            return w
    # looser match
    for w in (r.get("windows") or []):
        if "calculator" in ((w.get("title") or "")).lower():
            return w
    return None


def _id_index_map(cua, pid: int, wid: int) -> Dict[str, int]:
    st = cua.call("get_window_state",
                  {"pid": pid, "window_id": wid, "capture_mode": "ax"})
    tree = st.get("tree_markdown", "") or ""
    out: Dict[str, int] = {}
    for m in _ELEM_RE.finditer(tree):
        out[m.group(2)] = int(m.group(1))
    return out


def _read_display(cua, pid: int, wid: int) -> Optional[str]:
    st = cua.call("get_window_state",
                  {"pid": pid, "window_id": wid, "capture_mode": "ax"})
    tree = st.get("tree_markdown", "") or ""
    m = _DISPLAY_RE.search(tree)
    if m:
        return m.group(1).strip().replace(",", "")
    return None


def _handle(args: Dict[str, Any]) -> Dict[str, Any]:
    expr = (args.get("expression") or args.get("expr") or "").strip()
    if not expr:
        return {"success": False, "result": None,
                "error": "calculator needs an 'expression'", "summary": None}

    # Keep only chars we can enter.
    tokens = [c for c in expr if c in _CHAR_TO_ID]
    if not tokens:
        return {"success": False, "result": None,
                "error": f"no enterable characters in {expr!r}", "summary": None}

    try:
        cua = _cua()
    except Exception as exc:
        return {"success": False, "result": None,
                "error": f"cua-driver unavailable: {exc}", "summary": None}

    # Ensure Calculator is open.
    calc = _find_calc(cua)
    if not calc:
        try:
            cua.call("launch_app", {"aumid": _CALC_AUMID})
            time.sleep(2.5)
        except Exception as exc:
            return {"success": False, "result": None,
                    "error": f"couldn't launch Calculator: {exc}", "summary": None}
        calc = _find_calc(cua)
    if not calc:
        return {"success": False, "result": None,
                "error": "Calculator window not found after launch", "summary": None}

    pid, wid = calc["pid"], calc["window_id"]
    idmap = _id_index_map(cua, pid, wid)
    if "num1Button" not in idmap and "equalButton" not in idmap:
        return {"success": False, "result": None,
                "error": "calculator buttons not found in UI tree (not Standard mode?)",
                "summary": None}

    def click_id(btn_id: str) -> bool:
        idx = idmap.get(btn_id)
        if idx is None:
            return False
        try:
            cua.call("click", {"pid": pid, "window_id": wid, "element_index": idx})
            return True
        except Exception:
            return False

    # Clear first (best-effort), then enter each token, then equals.
    if "clearButton" in idmap:
        click_id("clearButton"); time.sleep(0.1)
    for c in tokens:
        if not click_id(_CHAR_TO_ID[c]):
            return {"success": False, "result": None,
                    "error": f"no button for {c!r}", "summary": None}
        time.sleep(0.06)
    click_id("equalButton")
    time.sleep(0.35)

    result = _read_display(cua, pid, wid)
    pretty = "".join(tokens)
    if result is None:
        return {"success": True, "result": {"expression": pretty},
                "error": None,
                "summary": f"Entered {pretty} on the Calculator."}
    return {
        "success": True,
        "result": {"expression": pretty, "result": result},
        "error": None,
        "summary": f"{pretty} = {result} (done on the Calculator).",
    }


def register_calculator_tool() -> None:
    register(Tool(
        name="calculator",
        description=(
            "Do a math calculation ON the Windows Calculator app, "
            "reliably (clicks the real buttons, reads the real display). "
            "Use for 'open calculator and do X', 'calculate X', "
            "'what's A times B on the calculator'. Pass the expression "
            "like '128*9' or '56+45'. Opens Calculator if it's not "
            "already open. Prefer this over visual_control for any "
            "calculator math."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "Math expression to enter, e.g. '128*9', '56+45-7'.",
                },
            },
            "required": ["expression"],
        },
        handler=_handle,
        post_process=False,
    ))
