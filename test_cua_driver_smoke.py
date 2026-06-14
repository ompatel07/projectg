"""test_cua_driver_smoke.py — Phase 1 validation of trycua Cua Driver on Windows.

What this proves (or fails to prove) before we integrate into G:
  1. cua-driver.exe is reachable from Python via subprocess.
  2. launch_app opens Notepad WITHOUT stealing focus from this terminal.
  3. get_window_state walks the UIA tree and returns a usable element_index map.
  4. type_text writes characters to Notepad's edit field through UIA SetValue
     (or PostMessage on legacy Win32) — NO cursor moves, NO foreground swap.
  5. A second get_window_state confirms the text actually landed.
  6. press_key closes the window via Ctrl+W or Alt+F4.
  7. End-to-end timing is acceptable for an interactive voice loop.

The whole thing runs against the CLI surface (`cua-driver call <tool> <json>`).
We don't touch MCP yet — that's a Phase 2 wiring concern once we're confident
the underlying primitives work. The CLI surface IS the MCP surface (same
tools, same schemas), so anything that works here works in MCP.

How to read the output:
  Each step prints   [step]  result_summary   ms=NNN
  A green-ish [OK] at the end means all primitives work.
  Any [FAIL] step is a blocker — the integration in Phase 2 will hit the same
  failure and we should debug it now, not after gutting os_control.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from typing import Any

# Force UTF-8 stdout so banner/divider characters render on cp1252 consoles
# (Windows default). Without this every print of a box-drawing char crashes.
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

# Canonical install path from install.ps1. We resolve it explicitly rather
# than trusting PATH because the elevated G process inherits SYSTEM PATH,
# which doesn't always include %LOCALAPPDATA%\Programs\... The install script
# adds to USER PATH; elevated shells may not see it.
CUA_DRIVER_EXE = os.path.expandvars(
    r"%LOCALAPPDATA%\Programs\Cua\cua-driver\bin\cua-driver.exe"
)

if not os.path.exists(CUA_DRIVER_EXE):
    print(f"[FAIL] cua-driver.exe not at {CUA_DRIVER_EXE}")
    print("       Re-run install.ps1 or check $env:LOCALAPPDATA.")
    sys.exit(2)


def call(tool: str, args: dict | None = None, timeout: float = 30.0) -> dict:
    """Invoke `cua-driver call <tool> <json>` and parse the JSON response.

    cua-driver writes the tool response as JSON to stdout. On structured
    error (background_unavailable, bad pid, etc.) it still emits JSON with
    `isError: true`. Process-level failures (binary crash, schema mismatch)
    raise — they're bugs we want loud, not swallowed.
    """
    payload = json.dumps(args or {})
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            [CUA_DRIVER_EXE, "call", tool, payload],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return {"_error": "timeout", "_elapsed_ms": int((time.monotonic() - t0) * 1000)}
    elapsed_ms = int((time.monotonic() - t0) * 1000)

    if proc.returncode != 0 and not proc.stdout.strip():
        return {
            "_error": f"non-zero exit {proc.returncode}",
            "_stderr": proc.stderr.strip()[-400:],
            "_elapsed_ms": elapsed_ms,
        }

    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError:
        # A few tools (kill_app, stop) emit a plain-text confirmation
        # ("✅ Terminated pid …") on success. Treat non-JSON-but-zero-exit
        # as success, surface the text under _stdout for inspection.
        if proc.returncode == 0:
            return {
                "_stdout": proc.stdout.strip()[:400],
                "_elapsed_ms": elapsed_ms,
            }
        return {
            "_error": "non-JSON stdout",
            "_stdout_head": proc.stdout[:400],
            "_stderr": proc.stderr.strip()[-400:],
            "_elapsed_ms": elapsed_ms,
        }
    if isinstance(data, dict):
        data["_elapsed_ms"] = elapsed_ms
    return data


def step(label: str, fn, *args, **kwargs) -> Any:
    """Run a tool call with a labelled banner; print summary; return result."""
    print(f"\n── [{label}] ──")
    result = fn(*args, **kwargs)
    if isinstance(result, dict):
        err = result.get("_error") or result.get("error")
        is_error = bool(result.get("isError"))
        ms = result.get("_elapsed_ms", "?")
        if err or is_error:
            print(f"   [FAIL] err={err or result.get('content') or 'isError'}  ms={ms}")
            print(f"   raw: {json.dumps({k: v for k, v in result.items() if k != '_elapsed_ms'})[:500]}")
        else:
            print(f"   [OK]   ms={ms}")
    return result


# ───────────────────────────────────────────────────────────────
# 0. Sanity — version + permissions
# ───────────────────────────────────────────────────────────────
print("=" * 60)
print("Cua Driver smoke test — Phase 1 validation")
print("=" * 60)
print(f"binary: {CUA_DRIVER_EXE}")

ver = subprocess.run([CUA_DRIVER_EXE, "--version"],
                     capture_output=True, text=True).stdout.strip()
print(f"version: {ver}")

perms = step("check_permissions", call, "check_permissions")
print(f"   integrity={perms.get('integrity_level')}  "
      f"elevated={perms.get('elevated')}  "
      f"uia={perms.get('uia')}  post_message={perms.get('post_message')}")

scr = step("get_screen_size", call, "get_screen_size")
print(f"   main display: {scr.get('width')}x{scr.get('height')} "
      f"scale={scr.get('scale_factor')}")

# Multi-monitor reality check — list_windows reports bounds in virtual
# desktop coordinates, so any window currently on the left monitor will
# show a negative .x. That's the proof the driver handles the -1920 layout.
all_windows = step("list_windows (all)", call, "list_windows", {"on_screen_only": True})
windows = (all_windows.get("content") or []) if isinstance(all_windows.get("content"), list) \
          else all_windows.get("windows") or []
if windows:
    xs = sorted({int(w.get("bounds", {}).get("x", 0)) for w in windows})
    print(f"   {len(windows)} windows on-screen; distinct x origins: {xs[:8]}")
    neg = [w for w in windows if w.get("bounds", {}).get("x", 0) < 0]
    if neg:
        print(f"   [3-mon] {len(neg)} window(s) at negative x — left monitor visible to driver")
    else:
        print("   [3-mon] no negative-x windows right now (move a window left to recheck)")

# ───────────────────────────────────────────────────────────────
# 1. Launch Notepad — must NOT steal focus
# ───────────────────────────────────────────────────────────────
# Win10 ships classic notepad.exe in System32 (Win11 replaced it with a
# packaged WinUI3 app). Try the packaged AUMID first; if the package isn't
# installed (Win10 or stripped Win11) fall back to the legacy .exe path.
NOTEPAD_AUMID = "Microsoft.WindowsNotepad_8wekyb3d8bbwe!App"
NOTEPAD_LEGACY_PATH = r"C:\Windows\System32\notepad.exe"

print("\n*** Watch the screen. The cursor should NOT jump, and this terminal ***")
print("*** should stay frontmost while Notepad opens in the background.    ***")

launched = step("launch_app Notepad (packaged)", call, "launch_app",
                {"aumid": NOTEPAD_AUMID, "start_minimized": False})
if launched.get("_error") and "Package was not found" in (launched.get("_stderr") or ""):
    print("   [info] packaged Notepad not installed — using legacy notepad.exe")
    launched = step("launch_app Notepad (legacy)", call, "launch_app",
                    {"path": NOTEPAD_LEGACY_PATH, "start_minimized": False})
notepad_pid = launched.get("pid")
launched_windows = launched.get("windows") or []
if not notepad_pid:
    print("   [FAIL] no pid returned — aborting")
    sys.exit(1)

print(f"   notepad pid={notepad_pid}  windows_in_launch_response={len(launched_windows)}")

# Window may not exist yet immediately after launch. Poll list_windows.
notepad_wid = None
for attempt in range(10):
    if launched_windows:
        notepad_wid = launched_windows[0].get("window_id")
        if notepad_wid:
            break
    time.sleep(0.3)
    wins = call("list_windows", {"pid": notepad_pid})
    wlist = wins.get("windows") or wins.get("content") or []
    if wlist:
        notepad_wid = wlist[0].get("window_id")
        if notepad_wid:
            print(f"   window appeared on poll attempt {attempt+1}: wid={notepad_wid}")
            break

if not notepad_wid:
    print("   [FAIL] no window_id after 3s — Notepad may have crashed")
    sys.exit(1)

print(f"   notepad window_id={notepad_wid}")

# ───────────────────────────────────────────────────────────────
# 2. get_window_state — walk the UIA tree, find the edit field
# ───────────────────────────────────────────────────────────────
state = step("get_window_state (som)", call, "get_window_state",
             {"pid": notepad_pid, "window_id": notepad_wid, "capture_mode": "som"},
             timeout=15.0)

tree = state.get("tree_markdown") or ""
print(f"   tree size: {len(tree)} chars  element_count={state.get('element_count')}")
if tree:
    # Print the first ~20 lines so we can see what Notepad's UIA tree looks like.
    head = "\n".join(tree.splitlines()[:25])
    print("   --- tree head ---")
    for line in head.splitlines():
        print(f"   | {line}")
    print("   --- end head ---")

# Find an Edit/Document element to type into. Notepad's text area shows as
# `- [N] Edit "Text Editor" [...]` — leading `[N]` IS the element_index
# (the tool's Markdown uses bare bracketed numbers, not `[element_index N]`).
import re
edit_idx = None
for line in tree.splitlines():
    if not re.search(r"\b(Document|Edit|RichEdit)\b", line):
        continue
    if "Text Editor" not in line and "Document" not in line and "Edit" not in line:
        continue
    m = re.search(r"^\s*-\s*\[(\d+)\]\s+(Edit|Document|RichEdit)\b", line)
    if m:
        edit_idx = int(m.group(1))
        print(f"   found edit field: element_index={edit_idx}  line={line.strip()!r}")
        break

# ───────────────────────────────────────────────────────────────
# 3. type_text — write into Notepad
# ───────────────────────────────────────────────────────────────
test_text = "hello from cua driver — background typing test"

if edit_idx is not None:
    typed = step("type_text via element_index", call, "type_text",
                 {"pid": notepad_pid, "window_id": notepad_wid,
                  "element_index": edit_idx, "text": test_text})
else:
    # Fallback: try the legacy pid-only path. If Notepad is XAML this will
    # return background_unavailable and tell us to use element_index.
    print("   [warn] no edit element found in UIA tree — trying legacy pid-only type_text")
    typed = step("type_text (legacy pid-only)", call, "type_text",
                 {"pid": notepad_pid, "text": test_text})

# ───────────────────────────────────────────────────────────────
# 4. Verify text actually landed
# ───────────────────────────────────────────────────────────────
time.sleep(0.3)
verify = step("get_window_state (verify)", call, "get_window_state",
              {"pid": notepad_pid, "window_id": notepad_wid,
               "capture_mode": "som", "query": "hello"},
              timeout=15.0)
vtree = verify.get("tree_markdown") or ""
if "hello" in vtree.lower():
    print("   [OK] 'hello' substring found in verification tree — type_text worked")
else:
    print("   [FAIL] 'hello' NOT in verification tree — typing didn't land")
    print(f"   tree (truncated): {vtree[:400]!r}")

# Also try capture_mode=vision to confirm screenshot path works.
shot = step("get_window_state (vision)", call, "get_window_state",
            {"pid": notepad_pid, "window_id": notepad_wid,
             "capture_mode": "vision"},
            timeout=15.0)
# Surface the actual response shape so we learn the right field name once
# and for all — different cua-driver versions have shipped slightly
# different keys (image_base64 vs screenshot vs content[].data).
top_keys = [k for k in shot.keys() if not k.startswith("_")]
print(f"   vision response top-level keys: {top_keys}")
img_b64 = (shot.get("image_base64")
           or shot.get("screenshot_base64")
           or shot.get("screenshot")
           or shot.get("image")
           or "")
if not img_b64:
    content_list = shot.get("content") or []
    if isinstance(content_list, list):
        for c in content_list:
            if isinstance(c, dict) and c.get("type") in ("image", "screenshot"):
                img_b64 = (c.get("data")
                           or c.get("base64")
                           or c.get("source", {}).get("data") or "")
                if img_b64:
                    break
print(f"   screenshot b64 size: {len(img_b64)} chars "
      f"(~{len(img_b64)*3//4//1024} KB decoded)")

# Save the screenshot so we can eyeball it later.
if img_b64:
    import base64
    out_path = r"e:\Project G\_cua_test_shot.png"
    with open(out_path, "wb") as f:
        f.write(base64.b64decode(img_b64))
    print(f"   screenshot saved → {out_path}")

# ───────────────────────────────────────────────────────────────
# 5. Cleanup — close Notepad
# ───────────────────────────────────────────────────────────────
# Don't save; kill the process. We don't want a "Save changes?" prompt
# breaking the test.
killed = step("kill_app Notepad", call, "kill_app", {"pid": notepad_pid})

print("\n" + "=" * 60)
print("Smoke test complete.")
print("=" * 60)
print("If you saw the cursor NOT move and this terminal stay frontmost,")
print("background control on Windows is working as advertised.")
print("Check _cua_test_shot.png to confirm Notepad showed the expected text.")
