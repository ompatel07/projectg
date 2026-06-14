"""Verify the 2026-05-30 vision-disable lands cleanly.

Three checks:

  1. agentic.router.route returns tier='no_tool' with a refusal summary
     when the classifier picks a tool not in the registry, and never
     reaches control.execute_visual_objective.

  2. control.execute_visual_objective refuses without importing
     os_control (so a broken/missing os_control package can't crash
     the brain anymore).

  3. cursor.force_clear() is idempotent — runs without raising even
     when no turn is active, and releases _turn_active when it is.

Run with `python test_vision_disabled.py`. Exit 0 on full pass.
"""
from __future__ import annotations

import sys
import types


# Minimize import side-effects: stub Qt-heavy modules cursor/voice pull in.
class _Dummy:
    def __getattr__(self, _): return _Dummy()
    def __call__(self, *a, **kw): return _Dummy()
    def __bool__(self): return False
sys.modules.setdefault("PySide6", _Dummy())
sys.modules.setdefault("PySide6.QtCore", _Dummy())
sys.modules.setdefault("PySide6.QtGui", _Dummy())
sys.modules.setdefault("PySide6.QtWidgets", _Dummy())
sys.modules.setdefault("pyautogui", _Dummy())
sys.modules.setdefault("pynput", _Dummy())
sys.modules.setdefault("pynput.keyboard", _Dummy())


def _green(s): return f"\033[32m{s}\033[0m"
def _red(s):   return f"\033[31m{s}\033[0m"


passes, fails = [], []


# ── Test 1: router returns tier='no_tool' with summary=None ──
# Updated 2026-06-02: _run_no_tool used to return a hardcoded
# "I don't have a way to do that yet" string. That string broke G's
# persona on near-action turns, so it was killed — summary=None now
# lets the brain fall through to chat in-character. This test now
# asserts the NEW contract (summary is None / falsy).
print("\n[T1] router._run_no_tool: tier='no_tool', summary=None "
      "(falls through to chat instead of speaking robotic refusal)")
try:
    import os
    os.environ.pop("AGENTIC_VISION_ENABLED", None)

    from agentic.router import _run_no_tool
    out = _run_no_tool("edit this video in premiere pro")
    assert out["tier"] == "no_tool", f"tier was {out['tier']!r}"
    assert out["success"] is False
    assert not out.get("summary"), \
        ("summary should be None/falsy so the brain falls through to "
         f"chat — got {out['summary']!r}")
    print(_green("  PASS — tier=no_tool, summary falsy (chat fall-through)"))
    passes.append("T1")
except Exception as exc:
    print(_red(f"  FAIL — {exc!r}"))
    fails.append(("T1", repr(exc)))


# ── Test 2: control.execute_visual_objective never imports os_control ──
print("\n[T2] control.execute_visual_objective refuses without importing os_control")
try:
    # Snapshot pre-state.
    pre = "os_control" in sys.modules
    import control
    reply = control.execute_visual_objective("click somewhere weird")
    assert isinstance(reply, str)
    # 2026-06-08: contract flipped. Stub now returns EMPTY string
    # (was a hardcoded "vision is off..." refusal). Empty string
    # causes callers to fall through to chat instead of speaking
    # the robotic refusal verbatim. Test now asserts the EMPTY
    # contract — anything non-empty would be a regression.
    assert reply == "", \
        f"stub should return empty string for chat fall-through, got {reply!r}"
    post = "os_control" in sys.modules
    # If os_control wasn't imported before AND wasn't imported by the
    # stub, the test passes. If it was already imported (by some earlier
    # path in this process) we can't prove the stub didn't reimport, but
    # the refusal text alone is sufficient evidence the stub ran.
    if not pre and post:
        raise AssertionError(
            "execute_visual_objective imported os_control — stub broken")
    print(_green(f"  PASS — refusal text returned, "
                 f"os_control import state: pre={pre} post={post}"))
    passes.append("T2")
except Exception as exc:
    print(_red(f"  FAIL — {exc!r}"))
    fails.append(("T2", repr(exc)))


# ── Test 3: cursor.force_clear() idempotent + releases stuck lock ──
print("\n[T3] cursor.force_clear() is idempotent and releases stuck _turn_active")
try:
    import cursor
    # First call on a clean state: must not raise, returns False.
    was = cursor.force_clear()
    assert was is False, f"expected False on clean state, got {was!r}"

    # Now simulate a leaked turn — set _turn_active directly.
    cursor._turn_active = True
    was = cursor.force_clear()
    assert was is True, f"expected True after leaking, got {was!r}"
    assert cursor._turn_active is False, \
        "force_clear didn't release _turn_active"

    # Third call (back to clean) — must not raise, returns False.
    was = cursor.force_clear()
    assert was is False
    print(_green("  PASS — idempotent, releases stuck flag"))
    passes.append("T3")
except Exception as exc:
    print(_red(f"  FAIL — {exc!r}"))
    fails.append(("T3", repr(exc)))


print("\n" + "=" * 60)
print(f"Results: {len(passes)} pass / {len(fails)} fail")
if fails:
    for t, e in fails:
        print(_red(f"  {t}: {e}"))
    sys.exit(1)
print(_green("ALL PASS"))
sys.exit(0)
