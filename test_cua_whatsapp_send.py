"""Live engine run: 'open whatsapp on chrome and text parekh om "hello from G again"'.

The point: verify the engine-level Chromium auto-routing actually makes
the message send end-to-end. Trace should show:
  - `[Cua] auto-foreground for click (target 'chrome.exe')` on every click
  - `[Cua] auto-foreground for type_text (target 'chrome.exe')` on the message
  - `[Cua] auto-foreground for press_key (target 'chrome.exe')` on Enter

Stubs cursor + config so PyQt6 doesn't load. .env brings in the
ANTHROPIC_API_KEY + provider toggle.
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

print(f"[smoke] engine={active_engine()}  "
      f"provider={os.environ.get('OS_CONTROL_ENGINE_PROVIDER')}")
print()

OBJECTIVE = 'open whatsapp on chrome and text parekh om "hello from G again"'
print(f"[smoke] objective: {OBJECTIVE}")
print()

t0 = time.monotonic()
reply = execute_task(OBJECTIVE)
elapsed = time.monotonic() - t0

print()
print(f"[smoke] DONE in {elapsed:.1f}s")
print(f"[smoke] reply: {reply!r}")
