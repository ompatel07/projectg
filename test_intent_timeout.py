"""Verify the three-layer protection on _classify_action_intent:

  1. Slow LLM call -> classifier returns False (conversation) within
     the wall-clock cap. Real bug fixed 2026-06-02: an OpenRouter
     stall was hanging brain turns for tens of seconds and the user
     would think the message was dropped.

  2. Exception in the LLM call -> classifier returns False fast.

  3. Empty / very short input -> skips the LLM entirely (instant).

Run: python test_intent_timeout.py
"""
from __future__ import annotations

import sys
import time
import types as _types


# Stub Qt + audio stuff brain.py pulls in.
class _Dummy:
    def __getattr__(self, _): return _Dummy()
    def __call__(self, *a, **kw): return _Dummy()
    def __bool__(self): return False
for m in ("PySide6", "PySide6.QtCore", "PySide6.QtGui",
          "PySide6.QtWidgets", "pyautogui",
          "pynput", "pynput.keyboard"):
    sys.modules.setdefault(m, _Dummy())


def _g(s): return f"\033[32m{s}\033[0m"
def _r(s): return f"\033[31m{s}\033[0m"


passes, fails = [], []


def install_llm(fn):
    """Replace vertex_llm.generate_text with a scripted callable.
    Also stubs generate_json so intent.py's import succeeds."""
    fake = _types.ModuleType("vertex_llm")
    fake.generate_text = fn
    fake.generate_json = lambda *a, **kw: {}
    sys.modules["vertex_llm"] = fake


# Important: load AFTER stubs are in place + with a clean LLM module.
install_llm(lambda *a, **kw: "conversation")
from brain import _classify_action_intent
import brain as _brain


# ── T1: slow LLM -> timeout fires, fast return ─────────────────
print("\n[T1] Slow LLM (5s) hits the 3s wall-clock cap and returns "
      "conversation fast")
def _slow_llm(*a, **kw):
    # Honor the timeout kwarg if the call passes it (OpenAI SDK would);
    # the timeout WE rely on is the future.result(timeout=...) outside.
    time.sleep(5.0)
    return "action"
install_llm(_slow_llm)
t0 = time.monotonic()
got = _classify_action_intent("play despacito on youtube")
elapsed = time.monotonic() - t0
# Wall-clock cap is 3.0s; allow modest overhead but flag if we ever
# get close to the underlying 5s sleep.
assert elapsed < 4.0, f"too slow ({elapsed:.2f}s) — timeout not firing"
assert got is False, f"slow LLM should default to conversation, got {got}"
print(_g(f"  PASS — returned in {elapsed:.2f}s with verdict=conversation "
         f"(default-on-timeout)"))
passes.append("T1")


# ── T2: LLM raises -> conversation fast ────────────────────────
print("\n[T2] LLM raises -> conversation fast, no propagation")
def _raises(*a, **kw):
    raise RuntimeError("simulated network drop")
install_llm(_raises)
t0 = time.monotonic()
got = _classify_action_intent("open whatsapp")
elapsed = time.monotonic() - t0
assert elapsed < 1.0, f"exception path should be near-instant ({elapsed:.2f}s)"
assert got is False, f"exception should default to conversation, got {got}"
print(_g(f"  PASS — returned in {elapsed:.2f}s with verdict=conversation"))
passes.append("T2")


# ── T3: tiny input -> skips LLM, near-instant ─────────────────
print("\n[T3] Short input (<=2 chars) skips the LLM call entirely")
called = {"count": 0}
def _counting(*a, **kw):
    called["count"] += 1
    return "action"
install_llm(_counting)
t0 = time.monotonic()
got = _classify_action_intent("?")
elapsed = time.monotonic() - t0
assert got is False
assert called["count"] == 0, f"LLM was called for short input: {called}"
assert elapsed < 0.05, f"short-path should be instant ({elapsed:.3f}s)"
print(_g(f"  PASS — '?' returned in {elapsed*1000:.1f}ms, no LLM call"))
passes.append("T3")


# ── T4: happy path still works ────────────────────────────────
print("\n[T4] Fast LLM with 'action' verdict still works (regression "
      "guard)")
def _fast_action(*a, **kw):
    return "action"
install_llm(_fast_action)
got = _classify_action_intent("open whatsapp message Om hi")
assert got is True, f"fast action should classify as ACTION, got {got}"
print(_g(f"  PASS — fast 'action' verdict still propagates"))
passes.append("T4")


print("\n" + "=" * 60)
print(f"Results: {len(passes)} pass / {len(fails)} fail")
if fails:
    sys.exit(1)
print(_g("ALL PASS"))
