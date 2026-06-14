"""Test the brain.py short-circuit fix for the double-processing bug.

What the bug looked like in production:

    [Router] vision tier: no tool matched
    [Engine] ... iter 4 call: done({'summary': 'Opened Notepad and wrote a poem on love.'})
    [Cursor] G turn END
    [INTENT] type=chat action_type=None confidence=0.00
    G: I didn't actually do that.

Root cause: brain.py's agentic gate only short-circuited on tier='tool'.
For tier='vision' it FELL THROUGH to the legacy intent classifier, which
re-classified the same input as chat and produced a fallback that lied
about the engine's actual success.

The test:
  1. Stub agentic.router.route to return tier='vision' with a successful
     summary (mimicking what happens after a Cua engine done call).
  2. Stub classify_intent so we can ASSERT it was never called (proves
     no double-processing).
  3. Run brain.think(user_input).
  4. Assert the returned reply IS the router's summary, exactly.
  5. Assert classify_intent was not called.
  6. Run again with tier='tool' to confirm the existing tool-tier path
     still works.
"""

from __future__ import annotations

import sys
import types

sys.path.insert(0, r"e:\Project G")

# Force UTF-8 stdout for Windows console.
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def banner(s: str) -> None:
    print("\n" + "=" * 78)
    print(s)
    print("=" * 78)


# ── Stub the heavy modules brain.py touches so we don't need to ─
# spin up real LLM / memory / control infrastructure for this test.
# We're verifying the CONTROL FLOW of brain.think, not any of its
# downstream behavior.

# config stub
# Use the real config — brain's import chain (agent → memory → tools)
# touches many fields and stubbing them all is more brittle than just
# letting the real config load. config.py is pure constants + a tiny
# import of llm_backends; both are cheap and harmless at import time.
import config as _real_config
_real_config.CONTROL_ENABLED = True  # ensure on for the test


import brain
import agentic.router


# Track how many times each gate ran so we can assert no double-processing.
_classify_intent_calls: list[str] = []
_router_calls:          list[str] = []


def _stub_classify_intent(text: str) -> dict:
    """If THIS gets called after the agentic router returned a summary,
    the bug is back."""
    _classify_intent_calls.append(text)
    return {"type": "chat", "action_type": None, "confidence": 0.0}


# Replace the intent classifier in brain's namespace.
import intent as _intent_module
_intent_module.classify_intent = _stub_classify_intent
brain.classify_intent          = _stub_classify_intent


# Stub the memory layer so brain.think doesn't try to actually save.
brain.save_memory_fast      = lambda *a, **k: 1
brain.queue_for_extraction  = lambda *a, **k: None
brain._persist_g_reply      = lambda r: None
brain.control.has_pending   = lambda: False


# Stub agent.py side so brain.think doesn't try to run real agentic
# action flow against the LLM.
brain.has_active_action     = lambda: False
brain.should_handle_as_action = lambda text: False


# Stub the deterministic open-app fast path so it doesn't match.
brain._looks_like_open_app  = lambda text: False


# Make _has_control_hint always True so we always enter the agentic gate.
brain._has_control_hint = lambda text: True


# Stub _quick so it doesn't intercept.
brain._quick = lambda text: None


# ── Test 1: vision tier success — the regression case ────────
banner("Test 1: agentic router returns tier='vision' with summary "
       "→ brain MUST short-circuit, NOT call classify_intent")

def _stub_route_vision(objective: str) -> dict:
    _router_calls.append(objective)
    return {
        "tier":    "vision",
        "tool":    None,
        "args":    None,
        "success": True,
        "result":  None,
        "error":   None,
        "summary": "Opened Notepad and wrote a poem on love.",
    }

agentic.router.route = _stub_route_vision

# Reset counters.
_classify_intent_calls.clear()
_router_calls.clear()

reply = brain.think("open notepad and write a poem on love")

print(f"  router called?         {len(_router_calls) == 1}  ({_router_calls})")
print(f"  classify_intent called? {len(_classify_intent_calls) > 0}  ({_classify_intent_calls})")
print(f"  reply                  : {reply!r}")
print(f"  expected               : 'Opened Notepad and wrote a poem on love.'")

passed_1 = (
    reply == "Opened Notepad and wrote a poem on love."
    and len(_router_calls) == 1
    and len(_classify_intent_calls) == 0
)
print(f"  [{'PASS' if passed_1 else 'FAIL'}] vision tier short-circuits, no classify_intent")


# ── Test 2: tool tier success — confirm the original path still works ─
banner("Test 2: tier='tool' with summary → also short-circuits "
       "(regression check on the original path)")

def _stub_route_tool(objective: str) -> dict:
    _router_calls.append(objective)
    return {
        "tier":    "tool",
        "tool":    "filesystem",
        "args":    {"operation": "create_file"},
        "success": True,
        "result":  None,
        "error":   None,
        "summary": "Created E:\\Project G\\g_workspace\\test.txt.",
    }

agentic.router.route = _stub_route_tool

_classify_intent_calls.clear()
_router_calls.clear()

reply = brain.think("create a file called test.txt with hello")
print(f"  router called?         {len(_router_calls) == 1}")
print(f"  classify_intent called? {len(_classify_intent_calls) > 0}")
print(f"  reply                  : {reply!r}")

passed_2 = (
    reply == "Created E:\\Project G\\g_workspace\\test.txt."
    and len(_router_calls) == 1
    and len(_classify_intent_calls) == 0
)
print(f"  [{'PASS' if passed_2 else 'FAIL'}] tool tier short-circuits, no classify_intent")


# ── Test 3: vision tier FAILURE — should still short-circuit ────
banner("Test 3: tier='vision' with failure summary "
       "(e.g. 'Control's off') → still short-circuits — don't lie with chat")

def _stub_route_vision_fail(objective: str) -> dict:
    _router_calls.append(objective)
    return {
        "tier":    "vision",
        "tool":    None,
        "args":    None,
        "success": False,
        "result":  None,
        "error":   "control off",
        "summary": "Control's off. Flip it on first.",
    }

agentic.router.route = _stub_route_vision_fail

_classify_intent_calls.clear()
_router_calls.clear()

reply = brain.think("open notepad and write a poem")
print(f"  router called?         {len(_router_calls) == 1}")
print(f"  classify_intent called? {len(_classify_intent_calls) > 0}  "
      f"({_classify_intent_calls})")
print(f"  reply                  : {reply!r}")

passed_3 = (
    reply == "Control's off. Flip it on first."
    and len(_router_calls) == 1
    and len(_classify_intent_calls) == 0
)
print(f"  [{'PASS' if passed_3 else 'FAIL'}] vision failure short-circuits, "
      "no chat fallback")


# ── Test 4: router raises — fall-through STILL works (legacy safety net) ──
banner("Test 4: router raises mid-call → fall-through to legacy is the ONLY "
       "case where classify_intent runs")

def _stub_route_raise(objective: str) -> dict:
    _router_calls.append(objective)
    raise RuntimeError("simulated router blowup")

agentic.router.route = _stub_route_raise

_classify_intent_calls.clear()
_router_calls.clear()

# This will fall through to the legacy path. classify_intent stub returns
# action_type=None, so it'll fall further through to chat. Chat fallback
# requires LLM infra we haven't stubbed — that'll raise, which is fine,
# we're just checking the fall-through fires.
try:
    reply = brain.think("open notepad and write a poem")
except Exception as exc:
    reply = f"<raised: {type(exc).__name__}>"

print(f"  router called?         {len(_router_calls) == 1}")
print(f"  classify_intent called? {len(_classify_intent_calls) > 0}  "
      f"({_classify_intent_calls})")
print(f"  reply                  : {reply!r}")

passed_4 = (
    len(_router_calls) == 1
    and len(_classify_intent_calls) >= 1
)
print(f"  [{'PASS' if passed_4 else 'FAIL'}] router raise → legacy classifier "
      "IS the fall-through (single classify_intent call)")


# ── Summary ──────────────────────────────────────────────────
banner("Summary")
results = {
    "Test 1 — vision tier short-circuits, no double-processing":  passed_1,
    "Test 2 — tool tier still short-circuits (no regression)":    passed_2,
    "Test 3 — vision failure short-circuits, no chat fallback":   passed_3,
    "Test 4 — router raise → legacy is the only fall-through":    passed_4,
}
for label, ok in results.items():
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}")

if all(results.values()):
    print("\n  Double-processing bug fixed: agentic results are terminal "
          "for this turn.")
else:
    print("\n  FAILURE — see details above.")
    sys.exit(1)
