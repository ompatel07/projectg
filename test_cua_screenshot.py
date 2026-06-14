"""Isolate the empty-screenshot finding from the smoke test.

Tries get_window_state(capture_mode=vision) on a known-good window (this
PowerShell terminal) so we can tell whether the empty-PNG bug is:
  (a) global — daemon can't capture anything, in which case we have a
      blocker for Phase 2 and need to dig into permissions / DWM
  (b) Notepad-specific — the new XAML host hides its surface from
      regular PrintWindow / BitBlt and we need a different path

Also re-runs Notepad with a longer settle delay to rule out "the window
was launched but hadn't painted yet".
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

CUA = os.path.expandvars(r"%LOCALAPPDATA%\Programs\Cua\cua-driver\bin\cua-driver.exe")


def call(tool: str, args: dict | None = None, timeout: float = 15.0) -> dict:
    proc = subprocess.run(
        [CUA, "call", tool, json.dumps(args or {})],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=timeout,
    )
    if proc.returncode != 0:
        return {"_error": True, "_stderr": proc.stderr.strip()[:500],
                "_stdout": proc.stdout.strip()[:500]}
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError:
        return {"_raw": proc.stdout.strip()[:500]}


def shape(d: dict) -> str:
    return ", ".join(f"{k}={type(v).__name__}({len(v) if hasattr(v,'__len__') else v})"
                     for k, v in d.items() if not k.startswith("_"))


# ── Find some windows; pick the one with the largest visible area
all_w = call("list_windows", {"on_screen_only": True})
wins = all_w.get("windows") or []
print(f"on-screen windows: {len(wins)}")
for w in wins[:15]:
    b = w.get("bounds", {})
    print(f"  pid={w.get('pid'):>6}  wid={w.get('window_id'):>10}  "
          f"app={w.get('app_name','?'):20}  "
          f"bounds=({b.get('x')},{b.get('y')}) {b.get('width')}x{b.get('height')}  "
          f"title={w.get('title','')[:50]!r}")

# Pick the first visible window with non-zero area, NOT zero pid
target = None
for w in wins:
    b = w.get("bounds", {})
    if (b.get("width", 0) > 100 and b.get("height", 0) > 100
            and w.get("pid") and w.get("is_on_screen", True)):
        target = w
        break

if not target:
    print("no suitable window — exit")
    sys.exit(1)

print(f"\nUsing target: pid={target['pid']} wid={target['window_id']} "
      f"app={target.get('app_name')} title={target.get('title')!r}")

# ── vision mode on the target window
v = call("get_window_state",
         {"pid": target["pid"], "window_id": target["window_id"],
          "capture_mode": "vision"})
b64 = v.get("screenshot_png_b64") or ""
print(f"\nvision: keys={list(v.keys())}  png_b64_len={len(b64)}  "
      f"mime={v.get('screenshot_mime_type')}  "
      f"{v.get('screenshot_width')}x{v.get('screenshot_height')}")
if "_error" in v:
    print(f"  ERROR stderr: {v.get('_stderr')}")
if b64:
    import base64
    out = r"e:\Project G\_cua_terminal_shot.png"
    open(out, "wb").write(base64.b64decode(b64))
    print(f"  saved → {out}")
else:
    print("  empty png — global capture fails")

# ── som mode on the target window (does ax+screenshot)
s = call("get_window_state",
         {"pid": target["pid"], "window_id": target["window_id"],
          "capture_mode": "som"})
b64s = s.get("screenshot_png_b64") or ""
print(f"\nsom: keys={list(s.keys())[:12]}  png_b64_len={len(b64s)}")

# ── launch Notepad, wait longer, vision again
print("\n--- Notepad with 1.5s settle ---")
launched = call("launch_app", {"path": r"C:\Windows\System32\notepad.exe"})
npid = launched.get("pid"); nwid = (launched.get("windows") or [{}])[0].get("window_id")
print(f"  notepad pid={npid} wid={nwid}")
time.sleep(1.5)
nv = call("get_window_state",
          {"pid": npid, "window_id": nwid, "capture_mode": "vision"})
nb64 = nv.get("screenshot_png_b64") or ""
print(f"  vision: png_b64_len={len(nb64)} "
      f"{nv.get('screenshot_width')}x{nv.get('screenshot_height')}")
if nb64:
    import base64
    out = r"e:\Project G\_cua_notepad_shot.png"
    open(out, "wb").write(base64.b64decode(nb64))
    print(f"  saved → {out}")

# Bring Notepad to front and try again — does that change anything?
print("\n--- bring_to_front, then vision ---")
call("bring_to_front", {"pid": npid})
time.sleep(0.5)
nv2 = call("get_window_state",
           {"pid": npid, "window_id": nwid, "capture_mode": "vision"})
nb642 = nv2.get("screenshot_png_b64") or ""
print(f"  vision after bring_to_front: png_b64_len={len(nb642)} "
      f"{nv2.get('screenshot_width')}x{nv2.get('screenshot_height')}")
if nb642:
    import base64
    out = r"e:\Project G\_cua_notepad_front_shot.png"
    open(out, "wb").write(base64.b64decode(nb642))
    print(f"  saved → {out}")

# Cleanup
call("kill_app", {"pid": npid})
