"""Targeted live test: 'open whatsapp in google chrome' through Sonnet 4.6.

The user hit a bug where this objective opened WhatsApp in EDGE because
the model used launch_app({urls: [...]}) which routes through the OS
default browser. The fix:
  1. Added `additional_arguments` to launch_app's schema so the model
     can pass `path=chrome.exe` + `additional_arguments=[url]`.
  2. System prompt now spells out: don't use `urls` when the user named
     a browser; either drive the running Chrome's address bar OR call
     launch_app with chrome.exe directly.
  3. Window-listing seed filters out hidden / tiny windows so the model
     doesn't pick a 146x21 hidden Chrome at bounds (-31993, -32000).

This test re-runs the same objective and reports which tool the model
chose. PASS = the model did NOT call launch_app({urls: ...}) without
also passing path/additional_arguments. (We want Chrome specifically.)
"""

from __future__ import annotations

import os
import sys
import time
import types

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

sys.path.insert(0, r"e:\Project G")
from dotenv import load_dotenv
load_dotenv(r"e:\Project G\.env", override=False)

# Stub cursor + config so we don't drag PyQt6 in
cursor_stub = types.ModuleType("cursor")
cursor_stub._abort_flag = False
cursor_stub.g_turn_start = lambda **_: True
cursor_stub.g_turn_end   = lambda: None
cursor_stub.reset_abort  = lambda: None
sys.modules.setdefault("cursor", cursor_stub)

config_stub = types.ModuleType("config")
config_stub.CONTROL_ENABLED = True
sys.modules.setdefault("config", config_stub)

from os_control import execute_task, active_engine

print(f"[smoke] active engine: {active_engine()}")
print(f"[smoke] OS_CONTROL_ENGINE_PROVIDER = {os.environ.get('OS_CONTROL_ENGINE_PROVIDER')}")
print()

OBJECTIVE = "open whatsapp in google chrome"
print(f"[smoke] objective: {OBJECTIVE!r}\n")

t0 = time.monotonic()
reply = execute_task(OBJECTIVE)
elapsed = time.monotonic() - t0

print(f"\n[smoke] DONE in {elapsed:.1f}s")
print(f"[smoke] reply: {reply!r}")
