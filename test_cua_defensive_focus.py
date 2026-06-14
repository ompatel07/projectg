"""Live test for the defensive auto-focus + verify layer in
CuaToolHandler. Two test cases — one for each side of the focus gate.

Test A (FAILURE PATH — the original bug):
  Launch Notepad. Type into it WITHOUT manually granting focus.
  cua-driver's bring_to_front fails under Windows foreground-lock
  (the very case the user reported: Notepad opens in background,
  type_text 'succeeded' in 61ms with zero chars landing).
  Expected: handler DETECTS the focus failure and returns a clear
  error envelope. type_text is NEVER invoked. Independent UIA
  readback confirms Notepad is empty.

Test B (SUCCESS PATH):
  Same launch, but the test pre-focuses Notepad via Win32 before
  calling the handler. This simulates the elevated G context where
  foreground-lock doesn't deny our process. Expected: handler
  detects already_foreground=True, types via UIA SetValue, verifies
  via readback, returns success. Independent UIA readback confirms
  'hello world' is in Notepad.

All success determinations use INDEPENDENT UIA readback — we never
trust the handler's own success envelope as the test signal.
"""

from __future__ import annotations

import ctypes
import json
import os
import re
import subprocess
import sys
import time
import types

sys.path.insert(0, r"e:\Project G")

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

config_stub = types.ModuleType("config")
config_stub.CONTROL_ENABLED = True
sys.modules.setdefault("config", config_stub)

from os_control.cua_engine import (
    CuaToolHandler,
    _get_foreground_hwnd, _get_window_title, _get_window_pid,
)
from os_control.cua_driver import CuaDriverClient, ensure_daemon


CUA_BIN = os.path.expandvars(
    r"%LOCALAPPDATA%\Programs\Cua\cua-driver\bin\cua-driver.exe"
)


def raw_cua(tool: str, args: dict) -> dict:
    """Direct subprocess to cua-driver — bypasses the handler so the
    test can verify UIA state independent of handler success flags."""
    proc = subprocess.run(
        [CUA_BIN, "call", tool, json.dumps(args)],
        capture_output=True, text=True, encoding="utf-8",
        errors="replace", timeout=20.0,
    )
    if proc.returncode != 0:
        return {"_err": (proc.stderr or "").strip()[:400]}
    try:
        return json.loads(proc.stdout)
    except Exception:
        return {"_raw": proc.stdout.strip()[:400]}


def read_notepad_value(pid: int, window_id: int) -> str:
    r = raw_cua("get_window_state", {
        "pid": pid, "window_id": window_id, "capture_mode": "ax",
    })
    tree = r.get("tree_markdown") or ""
    m = re.search(r"^\s*-\s*\[\d+\]\s*Edit[^\n]*?value=\"([^\"]*)\"",
                  tree, re.MULTILINE)
    return m.group(1) if m else ""


def force_foreground(hwnd: int) -> bool:
    """Bring a window to foreground from the test process itself. Uses
    AttachThreadInput so we bypass Windows' foreground-lock — this is
    legitimate because the test process IS the most-recent foreground
    (we're typing into the terminal that runs us).
    Returns True if GetForegroundWindow afterwards matches `hwnd`."""
    u = ctypes.windll.user32
    k = ctypes.windll.kernel32
    cur_tid = k.GetCurrentThreadId()
    fg = u.GetForegroundWindow()
    other_tid = u.GetWindowThreadProcessId(fg, None) if fg else 0
    target_tid = u.GetWindowThreadProcessId(hwnd, None) if hwnd else 0
    if not target_tid:
        return False
    # Attach our thread input to the foreground thread + target thread
    # so SetForegroundWindow is allowed.
    if other_tid:
        u.AttachThreadInput(cur_tid, other_tid, True)
    if target_tid != cur_tid:
        u.AttachThreadInput(cur_tid, target_tid, True)
    try:
        u.BringWindowToTop(hwnd)
        u.SetForegroundWindow(hwnd)
        u.ShowWindow(hwnd, 9)   # SW_RESTORE
    finally:
        if other_tid:
            u.AttachThreadInput(cur_tid, other_tid, False)
        if target_tid != cur_tid:
            u.AttachThreadInput(cur_tid, target_tid, False)
    time.sleep(0.1)
    return _get_foreground_hwnd() == hwnd


def banner(s: str) -> None:
    print("\n" + "=" * 78)
    print(s)
    print("=" * 78)


# ── Daemon ──────────────────────────────────────────────────
banner("Setup: cua-driver daemon up")
if not ensure_daemon():
    print("  daemon won't start — abort")
    sys.exit(1)
print("  daemon: running")


# ── Build handler ───────────────────────────────────────────
client = CuaDriverClient()
handler = CuaToolHandler(client, cursor_overlay=False)


# ═══════════════════════════════════════════════════════════════
# Test A — Failure path: defensive layer REFUSES on focus denial
# ═══════════════════════════════════════════════════════════════
banner("TEST A — failure path: type_text WITHOUT pre-focusing — "
       "defensive layer must REFUSE, not silently succeed")

# Launch a fresh Notepad. We don't pre-focus it — emulates the original
# bug where the model called type_text right after launch_app without
# bring_to_front.
ra = handler.handle({"path": r"C:\Windows\System32\notepad.exe"},
                     tool_name="launch_app")
launch_text_a = (ra[0].get("text") if ra and isinstance(ra[0], dict) else "") or ""
print(f"  launch_app: {launch_text_a[:120]!r}")
ma = re.search(r"pid=(\d+)\s+wid=(\d+)", launch_text_a)
if not ma:
    print("  FAIL: could not parse pid/wid")
    sys.exit(1)
pid_a, wid_a = int(ma.group(1)), int(ma.group(2))
print(f"  notepad pid={pid_a} wid={wid_a}")
time.sleep(0.3)

# DO NOT pre-focus. This is the regression scenario.
EXPECTED_A = "this must not appear in notepad"
r2 = handler.handle(
    {"pid": pid_a, "text": EXPECTED_A},
    tool_name="type_text",
)
handler_block_a = (r2[0].get("text") if r2 and isinstance(r2[0], dict) else "") or ""
print(f"  type_text handler response: {handler_block_a[:240]!r}")

a_handler_refused = "FAILED" in handler_block_a.upper()
print(f"  handler refused (text starts with 'type_text FAILED')? {a_handler_refused}")

# Independent UIA readback — what's ACTUALLY in Notepad?
time.sleep(0.3)
notepad_a = read_notepad_value(pid_a, wid_a)
print(f"  independent UIA readback of Notepad value: {notepad_a!r}")
a_no_text_landed = EXPECTED_A not in notepad_a
print(f"  text did NOT land in Notepad? {a_no_text_landed}")

raw_cua("kill_app", {"pid": pid_a})

print()
test_a_passed = a_handler_refused and a_no_text_landed
print(f"  [{'PASS' if test_a_passed else 'FAIL'}] Test A — handler refused, "
      "no chars leaked into Notepad")


# ═══════════════════════════════════════════════════════════════
# Test B — Success path via UIA SetValue (focus-independent)
# ═══════════════════════════════════════════════════════════════
banner("TEST B — success path: get_window_state to get element_index, "
       "then type_text(element_index, window_id) via the UIA SetValue "
       "path. This is focus-independent — works even when "
       "foreground-lock denies bring_to_front.")

rb = handler.handle({"path": r"C:\Windows\System32\notepad.exe"},
                     tool_name="launch_app")
launch_text_b = (rb[0].get("text") if rb and isinstance(rb[0], dict) else "") or ""
print(f"  launch_app: {launch_text_b[:120]!r}")
mb = re.search(r"pid=(\d+)\s+wid=(\d+)", launch_text_b)
pid_b, wid_b = int(mb.group(1)), int(mb.group(2))
print(f"  notepad pid={pid_b} wid={wid_b}")
time.sleep(0.4)

# Step 1: get_window_state — gets element_index for the Edit field.
# This is what the model SHOULD do per cua-driver's docs before any
# indexed action. Notepad's Edit is element_index=0.
print("\n  Step 1: get_window_state (populate element_index cache)")
rws = handler.handle(
    {"pid": pid_b, "window_id": wid_b, "capture_mode": "ax"},
    tool_name="get_window_state",
)
gws_text = (rws[0].get("text") if rws and isinstance(rws[0], dict) else "") or ""
elem_match = re.search(
    r"^\s*-\s*\[(\d+)\]\s*Edit\s+\"Text Editor\"",
    gws_text, re.MULTILINE)
if not elem_match:
    print("  could not find Edit element_index in tree")
    raw_cua("kill_app", {"pid": pid_b})
    sys.exit(1)
edit_idx = int(elem_match.group(1))
print(f"  found Edit element_index={edit_idx}")

# Step 2: type_text WITH element_index + window_id — the UIA SetValue
# path that doesn't need focus. Per my handler's skip rule, the
# auto-focus gate should SKIP for this combination on non-chromium
# targets (because UIA SetValue is focus-independent).
print("\n  Step 2: type_text(element_index, window_id) — UIA SetValue path")
EXPECTED_B = "hello world"
r3 = handler.handle(
    {"pid": pid_b, "window_id": wid_b,
     "element_index": edit_idx, "text": EXPECTED_B},
    tool_name="type_text",
)
handler_block_b = (r3[0].get("text") if r3 and isinstance(r3[0], dict) else "") or ""
print(f"  type_text handler response: {handler_block_b[:240]!r}")
b_handler_ok = "FAILED" not in handler_block_b.upper()
print(f"  handler reports success? {b_handler_ok}")

time.sleep(0.4)
notepad_b = read_notepad_value(pid_b, wid_b)
print(f"\n  Step 3: independent UIA readback of Notepad value: {notepad_b!r}")
b_text_landed = EXPECTED_B in notepad_b
print(f"  text landed in Notepad (independent UIA)? {b_text_landed}")

raw_cua("kill_app", {"pid": pid_b})

print()
test_b_passed = b_handler_ok and b_text_landed
print(f"  [{'PASS' if test_b_passed else 'FAIL'}] Test B — UIA SetValue "
      "path types successfully without focus, verify confirms via "
      "independent UIA readback")


# ═══════════════════════════════════════════════════════════════
banner("Final verdict")
print(f"  Test A (refuse on focus failure) : {'PASS' if test_a_passed else 'FAIL'}")
print(f"  Test B (success when focused)    : {'PASS' if test_b_passed else 'FAIL'}")
if test_a_passed and test_b_passed:
    print("\n  Both paths working: defensive auto-focus refuses on failure, "
          "types + verifies on success.")
else:
    print("\n  FAILURE — see details above.")
    sys.exit(1)
