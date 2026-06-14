"""Regression test for the resilience pass added 2026-05-31 round 5.

Coverage:
  T1. Router crash guard — when a tool handler raises, the router
      returns a structured envelope with success=False and an honest
      "X tool blew up" summary. The exception NEVER escapes route().
  T2. Browser handler crash guard — _handle catches ANY exception in
      _handle_inner (including before the worker is reached) and
      returns a structured envelope.
  T3. Browser handler shape guard — if _handle_inner returns a
      non-dict (handler bug), _handle still returns a valid envelope.
  T4. Action-bias heuristic — after 2 exploratory (read/discover)
      actions in the last 3, the next user prompt carries the
      ACTION-BIAS NUDGE asking the model to commit.
  T5. Action-bias heuristic — after 2 failed actions in the last 3,
      the prompt carries the nudge asking to pick a different
      element or give up.

Run: python test_browser_resilience.py. Exits 0 on full pass.
"""
from __future__ import annotations

import sys
import types as _types


class _Dummy:
    def __getattr__(self, _): return _Dummy()
    def __call__(self, *a, **kw): return _Dummy()
    def __bool__(self): return False
sys.modules.setdefault("playwright", _Dummy())
sys.modules.setdefault("playwright.sync_api", _Dummy())


def _green(s): return f"\033[32m{s}\033[0m"
def _red(s):   return f"\033[31m{s}\033[0m"


passes, fails = [], []


from agentic.tools_browser import _action_bias_hint, _decide_next_action
from agentic.registry import REGISTRY, Tool, register
import agentic.tools_browser as tb
import agentic.router as router


# ── T1: Router crash guard ────────────────────────────────────
print("\n[T1] Router crash guard: a tool that raises returns an "
      "honest envelope, never propagates")


def _exploding_handler(args):
    raise RuntimeError("simulated tool bug: KABOOM")


# Register a one-off exploding tool
explode_tool = Tool(
    name="explode",
    description="Test tool that always raises.",
    input_schema={"type": "object"},
    handler=_exploding_handler,
)
try:
    register(explode_tool)
except Exception:
    pass

# Run via router._run_tool (the universal crash guard wraps it)
out = router._run_tool(explode_tool, {})
assert out["success"] is False
assert "explode" in (out["error"] or "").lower()
assert "blew up" in (out["summary"] or "").lower()
assert "KABOOM" in (out["error"] or "") or "KABOOM" in (out["summary"] or "")
print(_green(f"  PASS — exception caught, envelope: success=False, "
             f"summary={out['summary'][:60]!r}"))
passes.append("T1")


# ── T2: Browser handler crash guard ──────────────────────────
print("\n[T2] Browser handler crash guard: _handle catches exceptions "
      "in _handle_inner")

orig_inner = tb._handle_inner
def _inner_raises(args):
    raise RuntimeError("simulated worker bringup failure")
tb._handle_inner = _inner_raises

try:
    out = tb._handle({"objective": "test"})
finally:
    tb._handle_inner = orig_inner

assert out["success"] is False
assert "uncaught" in (out["error"] or "").lower() \
    or "RuntimeError" in (out["error"] or "")
assert "Try again" in out["summary"] \
    or "unexpected" in out["summary"].lower()
print(_green(f"  PASS — _handle returned envelope: {out['summary']!r}"))
passes.append("T2")


# ── T3: Browser handler shape guard ─────────────────────────
print("\n[T3] Browser handler shape guard: non-dict return value "
      "becomes a structured envelope")

def _inner_returns_none(args):
    return None
tb._handle_inner = _inner_returns_none
try:
    out = tb._handle({"objective": "test"})
finally:
    tb._handle_inner = orig_inner
assert out["success"] is False
assert "unexpected shape" in (out["summary"] or "").lower() \
    or "NoneType" in (out["error"] or "")
print(_green(f"  PASS — non-dict return rewritten to safe envelope"))
passes.append("T3")


# ── T4: Action-bias hint after exploratory actions ────────────
print("\n[T4] _action_bias_hint nudges after 2 exploratory actions in "
      "the last 3")

# Two reads + one click -> nudge fires (2 of last 3 exploratory)
history = [
    {"action": "navigate", "ok": True},
    {"action": "read", "ok": True},
    {"action": "discover", "ok": True},
]
hint = _action_bias_hint(history)
assert "ACTION-BIAS NUDGE" in hint, f"no nudge: {hint!r}"
assert "STOP reading" in hint or "pick a target" in hint, \
    f"wrong nudge content: {hint!r}"
print(_green(f"  PASS (a) — exploratory tail triggers nudge"))

# All clicks -> no nudge
history2 = [
    {"action": "navigate", "ok": True},
    {"action": "type", "ok": True},
    {"action": "click", "ok": True},
]
hint = _action_bias_hint(history2)
assert hint == "", f"unexpected nudge: {hint!r}"
print(_green(f"  PASS (b) — clean action history -> no nudge"))
passes.append("T4")


# ── T5: Action-bias hint after consecutive failures ───────────
print("\n[T5] _action_bias_hint nudges after 2 failed actions in the "
      "last 3")

history3 = [
    {"action": "click", "ok": True},
    {"action": "click", "ok": False, "error": "no match"},
    {"action": "click", "ok": False, "error": "no match"},
]
hint = _action_bias_hint(history3)
assert "ACTION-BIAS NUDGE" in hint
assert "different element" in hint.lower() \
    or "give_up" in hint or "give up" in hint.lower()
print(_green(f"  PASS — repeated failures trigger 'pick a different "
             f"target' nudge"))
passes.append("T5")


# ── T6: Bias nudge surfaces in the actual LLM prompt ──────────
print("\n[T6] _decide_next_action embeds the bias hint in the user "
      "prompt when conditions trigger")

# Install a recording fake LLM
recorded = []
fake_vl = _types.ModuleType("vertex_llm")
def fake_gen(model, system, user, **kw):
    recorded.append(user)
    return '{"action": "click", "index": 1}'
fake_vl.generate_text = fake_gen
sys.modules["vertex_llm"] = fake_vl

# History with 2 exploratory tail
state = {"url": "https://x.com", "title": "X",
         "inventory": {"elements": [
             {"index": 1, "tag": "button", "text": "Click me",
              "aria_label": "", "placeholder": ""}
         ]},
         "visible_text_head": ""}
_decide_next_action(
    "do the thing",
    history=[
        {"action": "read", "ok": True},
        {"action": "discover", "ok": True},
    ],
    state=state,
)
assert recorded, "LLM wasn't called"
assert "ACTION-BIAS NUDGE" in recorded[-1], \
    f"nudge missing from prompt:\n{recorded[-1][-400:]}"
print(_green("  PASS — bias nudge surfaces in the user prompt"))
passes.append("T6")


print("\n" + "=" * 60)
print(f"Results: {len(passes)} pass / {len(fails)} fail")
if fails:
    for t, e in fails:
        print(_red(f"  {t}: {e}"))
    sys.exit(1)
print(_green("ALL PASS"))
sys.exit(0)
