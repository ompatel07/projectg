"""Isolate the type_text failure seen in the engine smoke test.

Repros the exact sequence the engine ran:
  launch_app → get_window_state → type_text(element_index=0)

If this works here but fails in the engine, the bug is in my handler
(maybe args mangling or stripping element_index). If it ALSO fails here,
the bug is in cua-driver or the daemon — investigate that.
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


def call(tool: str, args: dict) -> dict:
    proc = subprocess.run(
        [CUA, "call", tool, json.dumps(args)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=30.0,
    )
    if proc.returncode != 0:
        return {"_error": True, "_stderr": proc.stderr.strip()[:500]}
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError:
        return {"_raw": proc.stdout.strip()}


# 1. launch
print("=== launch_app legacy notepad.exe ===")
r = call("launch_app", {"path": r"C:\Windows\System32\notepad.exe"})
print(json.dumps(r, indent=2)[:600])
pid = r.get("pid")
wid = (r.get("windows") or [{}])[0].get("window_id")
print(f"pid={pid} wid={wid}\n")

time.sleep(1.0)

# 2. get_window_state
print("=== get_window_state SOM ===")
r = call("get_window_state", {"pid": pid, "window_id": wid, "capture_mode": "som"})
err = r.get("_error")
if err:
    print(f"ERROR: {r.get('_stderr')}")
    sys.exit(1)
print(f"element_count={r.get('element_count')} keys={list(r.keys())[:10]}")
tree = (r.get("tree_markdown") or "")[:500]
print(f"tree head:\n{tree}\n")

# 3. type_text via element_index=0
print("=== type_text element_index=0 ===")
r = call("type_text", {
    "pid": pid, "window_id": wid, "element_index": 0,
    "text": "hello from cua repro",
})
print(json.dumps(r, indent=2)[:600])

time.sleep(0.3)

# 4. verify
print("\n=== get_window_state AX (verify) ===")
r = call("get_window_state", {"pid": pid, "window_id": wid,
                               "capture_mode": "ax", "query": "hello"})
tree = (r.get("tree_markdown") or "")
print(f"tree (filtered to 'hello'):\n{tree[:500]}")

# 5. cleanup
call("kill_app", {"pid": pid})
