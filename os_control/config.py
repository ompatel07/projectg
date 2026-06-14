"""Tunables for the cua-driven visual execution engine.

Pared down after the legacy os_ai engine was stripped (Phase 3 of the
trycua cutover). The pyautogui-driver knobs (coordinate calibration,
post-move verify, screenshot pipeline, mouse motion speed) lived here
for the old SoM loop — they don't apply when cua-driver handles input
through UIA InvokePattern / ValuePattern.

What's left is the budget shell that wraps every execute_task call:
how many model iterations, how long the wall-clock budget is, and which
LLM provider the engine talks to for action selection.
"""

# ── Orchestrator budgets ─────────────────────────────────────
# Sized for REAL tasks. Voice loop still aborts instantly on ESC, so
# killing a runaway is the user's call, not a watchdog cliff. The matching
# ceiling on the cursor.py side is _TURN_TIMEOUT_S.
MAX_ITERATIONS      = 50      # max model turns per execute_task call
PER_ITER_TIMEOUT_S  = 120.0   # network timeout for one LLM call
OVERALL_BUDGET_S    = 300.0   # hard cap on a full task (5 min)

# ── Engine LLM ────────────────────────────────────────────────
# After the 2026-05-30 strip: Claude Sonnet 4.6 via the direct Anthropic
# API. No provider toggle, no model override. If you want a different
# model in the future, restore the old _make_client / llm_backends from
# git rather than papering more env switches onto this file.
