"""Definitive background-control test.

We launch Notepad (which WILL grab foreground initially — accepted),
then bring another window back to front, THEN drive Notepad's UI while
it's BEHIND the other window. If type/press_key/click pull Notepad
forward, the no-hijack contract is broken.
"""

from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
import time
from ctypes import wintypes

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

CUA = os.path.expandvars(r"%LOCALAPPDATA%\Programs\Cua\cua-driver\bin\cua-driver.exe")
user32 = ctypes.windll.user32


def call(tool: str, args: dict | None = None, timeout: float = 15.0) -> dict:
    proc = subprocess.run(
        [CUA, "call", tool, json.dumps(args or {})],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=timeout,
    )
    if proc.returncode != 0:
        return {"_error": True, "_stderr": proc.stderr.strip()[:300]}
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError:
        return {"_raw": proc.stdout.strip()}


def fg_title() -> str:
    hwnd = user32.GetForegroundWindow()
    if not hwnd:
        return ""
    n = user32.GetWindowTextLengthW(hwnd)
    buf = ctypes.create_unicode_buffer(n + 1)
    user32.GetWindowTextW(hwnd, buf, n + 1)
    return buf.value


def cursor_xy() -> tuple[int, int]:
    pt = wintypes.POINT()
    user32.GetCursorPos(ctypes.byref(pt))
    return pt.x, pt.y


# ── Find any non-Notepad on-screen window to use as the "anchor"
# (we'll force it to the foreground after launching Notepad).
all_w = call("list_windows", {"on_screen_only": True})
anchor = None
for w in all_w.get("windows") or []:
    b = w.get("bounds", {})
    title = (w.get("title") or "").lower()
    if (b.get("width", 0) > 400 and b.get("height", 0) > 300
            and "cua" not in (w.get("app_name") or "").lower()
            and "notepad" not in title):
        anchor = w
        break

if not anchor:
    print("no anchor window — exit")
    sys.exit(1)

print(f"anchor: pid={anchor['pid']} wid={anchor['window_id']} "
      f"title={anchor.get('title')!r}")

# ── Launch Notepad (focus WILL change to it briefly — accepted)
launched = call("launch_app", {"path": r"C:\Windows\System32\notepad.exe"})
npid = launched.get("pid")
nwid = (launched.get("windows") or [{}])[0].get("window_id")
print(f"notepad pid={npid} wid={nwid}")
time.sleep(0.8)

# ── Force anchor back to front, so Notepad goes BEHIND
print(f"forcing anchor to foreground...")
call("bring_to_front", {"pid": anchor["pid"], "window_id": anchor["window_id"]})
time.sleep(0.6)

print("\n=== BEFORE driving Notepad ===")
fg_before = fg_title()
xy_before = cursor_xy()
print(f"  foreground: {fg_before!r}")
print(f"  cursor:     {xy_before}")

# ── Drive Notepad while it's behind anchor
state = call("get_window_state", {"pid": npid, "window_id": nwid, "capture_mode": "ax"})
tree = state.get("tree_markdown") or ""
import re
m = re.search(r"^\s*-\s*\[(\d+)\]\s+(Edit|Document|RichEdit)\b", tree, re.MULTILINE)
edit_idx = int(m.group(1)) if m else None
print(f"  notepad edit element_index={edit_idx}")

t = call("type_text", {"pid": npid, "window_id": nwid,
                       "element_index": edit_idx,
                       "text": "typed while behind another window\nline 2"})
print(f"  type_text -> {'OK' if '_error' not in t else t}")

p = call("press_key", {"pid": npid, "key": "home"})
print(f"  press_key(home) -> {'OK' if '_error' not in p else p}")

# Settle: foreground briefly goes '' during subprocess spawning while the
# system juggles the taskbar/IME. We want the steady-state foreground —
# wait for it to re-stabilize before measuring.
time.sleep(0.4)

print("\n=== AFTER driving Notepad ===")
fg_after = fg_title()
xy_after = cursor_xy()
print(f"  foreground: {fg_after!r}")
print(f"  cursor:     {xy_after}")

# ── Verify the typed text actually landed
verify = call("get_window_state", {"pid": npid, "window_id": nwid,
                                   "capture_mode": "ax", "query": "behind"})
v_tree = verify.get("tree_markdown") or ""
typed_landed = "behind" in v_tree.lower()
print(f"  text actually landed in Notepad? {typed_landed}")

print("\n=== VERDICT ===")
focus_held = (fg_before == fg_after)
cursor_held = (xy_before == xy_after)
print(f"  anchor kept foreground? {focus_held}  ({fg_before!r} -> {fg_after!r})")
print(f"  cursor stayed put?      {cursor_held}  ({xy_before} -> {xy_after})")
print(f"  typing landed?          {typed_landed}")

if focus_held and cursor_held and typed_landed:
    print("\n  [PASS] cua-driver drove Notepad without stealing focus or moving cursor")
else:
    print("\n  [FAIL] one of the three conditions broke — see above")

# Cleanup
call("kill_app", {"pid": npid})
