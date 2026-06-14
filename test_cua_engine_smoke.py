"""End-to-end smoke test of os_control.cua_engine.execute_task.

Drives a real LLM call (Kimi via OpenRouter) → cua-driver → Notepad.
This is the Phase 2 "open notepad and type hello" milestone the
integration plan calls out — if this passes, the engine is wired
correctly and we can move to Phase 3 (strip os_ai).

Pre-reqs (handled by execute_task itself or already in place):
  - cua-driver daemon running (will be auto-started if not)
  - OPENROUTER_API_KEY in env (loaded from .env at G startup)
  - cursor.py importable (we stub g_turn_start/end so PyQt6 doesn't have
    to actually run for this test)

The PyQt6 cursor overlay is heavy and the test runs without a
display-attached session here; we stub the turn-lifecycle hooks so we
exercise the orchestrator + cua-driver path without dragging Qt in.
"""

from __future__ import annotations

import os
import sys
import time

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# Load .env BEFORE the engine import so OPENROUTER_API_KEY is in env
# when llm_backends / the openrouter provider reads it.
sys.path.insert(0, r"e:\Project G")
try:
    from dotenv import load_dotenv
    load_dotenv(r"e:\Project G\.env", override=False)
    print("[smoke] .env loaded")
except ImportError:
    print("[smoke] python-dotenv missing — assuming env already set")

print(f"[smoke] OPENROUTER_API_KEY set? {bool(os.environ.get('OPENROUTER_API_KEY'))}")

# Stub cursor.py to avoid pulling in PyQt6 + ESC listener for the test.
# Real G startup imports cursor normally; this is just to keep the
# smoke test self-contained on a console without a Qt display.
import types as _types
cursor_stub = _types.ModuleType("cursor")
cursor_stub._abort_flag = False
cursor_stub.g_turn_start = lambda **_: True
cursor_stub.g_turn_end   = lambda: None
cursor_stub.reset_abort  = lambda: None
sys.modules.setdefault("cursor", cursor_stub)

# Also stub config.CONTROL_ENABLED to True so the engine doesn't refuse.
# Real config.py needs llm_backends which needs Together creds; the stub
# keeps the test focused on the cua_engine path.
config_stub = _types.ModuleType("config")
config_stub.CONTROL_ENABLED = True
sys.modules.setdefault("config", config_stub)

# Now import the engine.
from os_control import execute_task, active_engine

print(f"[smoke] active engine: {active_engine()}")
print()

# ── The actual test: open Notepad, type a short line, finish ──
OBJECTIVE = (
    "Open Notepad and type 'hello from cua engine'. "
    "Then call done with a one-line summary."
)

print(f"[smoke] objective: {OBJECTIVE}")
print(f"[smoke] starting execute_task...\n")

t0 = time.monotonic()
reply = execute_task(OBJECTIVE)
elapsed = time.monotonic() - t0

print(f"\n[smoke] DONE in {elapsed:.1f}s")
print(f"[smoke] reply: {reply!r}")
