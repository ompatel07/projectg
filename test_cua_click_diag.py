"""Diagnose whether cua-driver's foreground click fires a REAL OS mouse
event at the screen pixel we asked for, or routes through UIA Invoke
(which doesn't fire React onClick — the bug the user keeps hitting).

Independent verification: we measure cursor position via Win32
GetCursorPos before and after each click. If the cursor moves to the
exact screen coord we computed, SendInput fired. If it doesn't move,
cua-driver took the UIA path despite dispatch:'foreground' — or the
coordinate space is wrong.

Tests:
  1. find first on-screen Chrome window
  2. compute the screen pixel for the window's CENTER
  3. click via:
       (a) x, y + dispatch="foreground"     — should move cursor
       (b) x, y + dispatch="background"     — UIA path, NO cursor move
       (c) element_index + dispatch="foreground" — UIA path, NO cursor move
  4. report cursor position deltas for each

Result tells us:
  - Did (a) move the cursor to the expected screen pixel? Y/N
  - Did (b) leave the cursor where it was? Y/N
  - Did (c) leave the cursor where it was, even with dispatch=foreground? Y/N

If (a) lands on the expected pixel: foreground+pixel path is real mouse
events, coord space is right, and the fix is "force chromium clicks
through pixel+foreground only" (strip element_index).

If (a) doesn't land: the bug is in cua-driver itself or in the
coordinate transform. The screen coord we computed vs where the cursor
ended up will tell us what's broken.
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


def cursor_xy() -> tuple[int, int]:
    """Real cursor position via Win32, independent of cua-driver."""
    pt = wintypes.POINT()
    user32.GetCursorPos(ctypes.byref(pt))
    return pt.x, pt.y


def call(tool: str, args: dict, timeout: float = 20.0) -> dict:
    proc = subprocess.run(
        [CUA, "call", tool, json.dumps(args)],
        capture_output=True, text=True, encoding="utf-8",
        errors="replace", timeout=timeout,
    )
    if proc.returncode != 0:
        return {"_error": True,
                "_stderr": (proc.stderr or "").strip()[:600]}
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError:
        return {"_raw": (proc.stdout or "").strip()[:400]}


def banner(s: str) -> None:
    print("\n" + "=" * 70)
    print(s)
    print("=" * 70)


# ── 1. Find an on-screen Chrome window ──────────────────────
banner("1. Find an on-screen Chrome window")
wins = call("list_windows", {"on_screen_only": True})
chrome_wins = []
for w in wins.get("windows") or []:
    app = (w.get("app_name") or "").lower()
    b = w.get("bounds") or {}
    if (app == "chrome.exe"
            and b.get("width", 0) > 400
            and b.get("height", 0) > 300
            and b.get("x", 0) > -10000):
        chrome_wins.append(w)

if not chrome_wins:
    print("  NO on-screen Chrome window found. Open Chrome first.")
    sys.exit(1)

target = chrome_wins[0]
b = target["bounds"]
print(f"  pid       = {target['pid']}")
print(f"  wid       = {target['window_id']}")
print(f"  title     = {target['title'][:70]!r}")
print(f"  bounds    = x={b['x']} y={b['y']} w={b['width']} h={b['height']}")


# ── 2. Pick a window-local pixel + compute expected screen coord ──
banner("2. Compute click target")
# Center of the window.
local_x = b["width"] // 2
local_y = b["height"] // 2
# Expected screen coord = window's screen origin + local offset.
expected_screen_x = b["x"] + local_x
expected_screen_y = b["y"] + local_y
print(f"  window-local pixel    : ({local_x}, {local_y})")
print(f"  expected screen pixel : ({expected_screen_x}, {expected_screen_y})")


# ── 3. (a) pixel click + dispatch:foreground ─────────────────
banner("3. (a) click(x,y) + dispatch='foreground'  — should move cursor + fire real OS click")
before = cursor_xy()
print(f"  cursor BEFORE : {before}")
t0 = time.monotonic()
r = call("click", {
    "pid": target["pid"], "window_id": target["window_id"],
    "x": local_x, "y": local_y, "dispatch": "foreground",
})
elapsed_ms = int((time.monotonic() - t0) * 1000)
time.sleep(0.4)   # let cursor settle
after = cursor_xy()
print(f"  cursor AFTER  : {after}")
print(f"  delta         : ({after[0] - before[0]}, {after[1] - before[1]})")
print(f"  elapsed       : {elapsed_ms}ms")
print(f"  cua response  : {json.dumps({k: v for k, v in r.items() if k != '_raw'})[:300]}"
      if not r.get("_error")
      else f"  cua ERROR     : {r.get('_stderr')}")
ax_dx = abs(after[0] - expected_screen_x)
ax_dy = abs(after[1] - expected_screen_y)
print(f"  distance from expected ({expected_screen_x}, {expected_screen_y}) : "
      f"dx={after[0] - expected_screen_x} dy={after[1] - expected_screen_y}  "
      f"({'WITHIN 5px — real mouse event' if (ax_dx <= 5 and ax_dy <= 5) else 'NOT at expected screen pixel'})")


# ── 4. (b) pixel click + dispatch:background ─────────────────
banner("4. (b) click(x,y) + dispatch='background'  — UIA path, should NOT move cursor")
before = cursor_xy()
print(f"  cursor BEFORE : {before}")
t0 = time.monotonic()
r = call("click", {
    "pid": target["pid"], "window_id": target["window_id"],
    "x": local_x, "y": local_y, "dispatch": "background",
})
elapsed_ms = int((time.monotonic() - t0) * 1000)
time.sleep(0.4)
after = cursor_xy()
print(f"  cursor AFTER  : {after}")
print(f"  delta         : ({after[0] - before[0]}, {after[1] - before[1]})")
print(f"  elapsed       : {elapsed_ms}ms")
print(f"  cua response  : {json.dumps({k: v for k, v in r.items() if k != '_raw'})[:300]}"
      if not r.get("_error")
      else f"  cua ERROR     : {r.get('_stderr')}")
moved = before != after
print(f"  cursor moved? {moved}  ({'BAD - background should not move cursor' if moved else 'GOOD - background = no real input'})")


# ── 5. (c) element_index + dispatch:foreground ───────────────
# We need an element_index. Take a fresh window state, grab the FIRST
# invokable element from the tree, click it.
banner("5. (c) click(element_index) + dispatch='foreground'  — does it fire real input?")
state = call("get_window_state", {
    "pid": target["pid"], "window_id": target["window_id"],
    "capture_mode": "ax",
})
tree = state.get("tree_markdown") or ""
# Find first element with an `invoke` action.
import re
m = re.search(r"\[(\d+)\][^\n]*actions=\[[^\]]*invoke", tree)
if not m:
    print("  no invokable element_index found in tree — skipping (c)")
else:
    idx = int(m.group(1))
    line = m.group(0)
    print(f"  picked element_index={idx} from line: {line[:120]!r}")
    before = cursor_xy()
    print(f"  cursor BEFORE : {before}")
    t0 = time.monotonic()
    r = call("click", {
        "pid": target["pid"], "window_id": target["window_id"],
        "element_index": idx, "dispatch": "foreground",
    })
    elapsed_ms = int((time.monotonic() - t0) * 1000)
    time.sleep(0.4)
    after = cursor_xy()
    print(f"  cursor AFTER  : {after}")
    print(f"  delta         : ({after[0] - before[0]}, {after[1] - before[1]})")
    print(f"  elapsed       : {elapsed_ms}ms")
    print(f"  cua response  : {json.dumps({k: v for k, v in r.items() if k != '_raw'})[:300]}"
          if not r.get("_error")
          else f"  cua ERROR     : {r.get('_stderr')}")
    moved = before != after
    print(f"  cursor moved? {moved}")
    verdict_c = ("(c) actually fired SendInput — element_index does use real mouse when dispatch=foreground"
                 if moved else
                 "(c) is the UIA-Invoke path — NO real mouse event regardless of dispatch")
    print(f"  verdict       : {verdict_c}")


banner("INTERPRETATION")
print("""
- If (a) moved the cursor to the expected screen pixel:
    → foreground+pixel = REAL OS mouse event. Fix is at our handler:
       strip element_index when target is chromium, force x/y only.
       The model will pick pixel coords from the screenshot.

- If (a) didn't move the cursor / landed elsewhere:
    → cua-driver itself is broken on this machine, or the coordinate
       conversion (window-local → screen) is wrong. Surface the dx/dy
       above to the user — that's the actual cua-driver bug to chase.

- If (c) moved the cursor:
    → element_index + foreground IS a real input path. Then our
       routing only needs to force dispatch=foreground, not strip
       element_index.

- If (c) didn't move:
    → element_index is UIA-only regardless of dispatch. Confirms we
       MUST strip element_index for chromium clicks.
""")
