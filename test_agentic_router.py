"""Test G's agentic skeleton:

(a) A filesystem task — "create a file called test.txt with 'hello'" —
    must route to the registered `filesystem` tool, run instantly via
    tools.create_file, and the file must actually exist on disk
    afterwards.

(b) A vision task — "open whatsapp in google chrome" — must NOT match
    any registered tool; the router falls back to the Cua engine. We
    stub os_control.execute_task so the test doesn't fire a real
    visual loop (slow + flaky against an actual browser), but we
    verify the router chose `tier='vision'` and called the stub with
    the original objective.

Both tests bypass the brain's voice loop and call agentic.router.route
directly so we see the routing decision unambiguously.
"""

from __future__ import annotations

import os
import sys
import tempfile

sys.path.insert(0, r"e:\Project G")
from dotenv import load_dotenv
load_dotenv(r"e:\Project G\.env", override=False)


def banner(s: str) -> None:
    print("\n" + "=" * 70)
    print(s)
    print("=" * 70)


# ── Registry sanity ────────────────────────────────────────
banner("Registry contents")
from agentic import REGISTRY, all_tools
for t in all_tools():
    print(f"  {t.name}: {t.description[:80]}…")


# ── Test (a) — filesystem path ──────────────────────────────
banner("Test (a): 'create a file called router_test.txt with hello'")
from agentic.router import route

# Clear any prior copy.
test_path = r"E:\Project G\g_workspace\router_test.txt"
if os.path.exists(test_path):
    os.remove(test_path)

t0_objective = 'create a file called router_test.txt with content "hello from the router"'
print(f"  objective: {t0_objective!r}")

import time
t0 = time.monotonic()
result_a = route(t0_objective)
elapsed_a = time.monotonic() - t0
print(f"  elapsed   : {elapsed_a:.1f}s")
print(f"  tier      : {result_a.get('tier')}")
print(f"  tool      : {result_a.get('tool')}")
print(f"  args      : {result_a.get('args')}")
print(f"  success   : {result_a.get('success')}")
print(f"  summary   : {result_a.get('summary')!r}")
print(f"  file on disk? {os.path.exists(test_path)}")
if os.path.exists(test_path):
    print(f"  contents  : {open(test_path).read()!r}")
print()
passed_a = (
    result_a.get("tier") == "tool"
    and result_a.get("tool") == "filesystem"
    and result_a.get("success") is True
    and os.path.exists(test_path)
)
print(f"  [{'PASS' if passed_a else 'FAIL'}] (a) filesystem path")


# ── Test (b) — vision fallback ──────────────────────────────
banner("Test (b): 'open whatsapp in google chrome' (must fall back to vision)")

# Stub os_control.execute_task so we don't fire a real visual loop.
# We replace it before route() runs; the router imports it lazily
# inside _run_vision, so the stub replaces the symbol at call time.
import os_control
_original = os_control.execute_task
_captured: dict = {}

def _stub_execute_task(objective: str) -> str:
    _captured["called_with"] = objective
    return "(stub) Cua engine would handle this — not actually run in test."

os_control.execute_task = _stub_execute_task

try:
    t0 = time.monotonic()
    result_b = route("open whatsapp in google chrome")
    elapsed_b = time.monotonic() - t0
finally:
    os_control.execute_task = _original

print(f"  elapsed   : {elapsed_b:.1f}s")
print(f"  tier      : {result_b.get('tier')}")
print(f"  tool      : {result_b.get('tool')}")
print(f"  success   : {result_b.get('success')}")
print(f"  summary   : {result_b.get('summary')!r}")
print(f"  Cua stub called with : {_captured.get('called_with')!r}")
print()
passed_b = (
    result_b.get("tier") == "vision"
    and result_b.get("tool") is None
    and _captured.get("called_with") == "open whatsapp in google chrome"
)
print(f"  [{'PASS' if passed_b else 'FAIL'}] (b) vision fallback")


# ── Engine model unchanged ──────────────────────────────────
banner("Engine model — confirming unchanged from Change 1")
from os_control.providers.together import TogetherClient
print(f"  Engine model = {TogetherClient.DEFAULT_MODEL} (provider: together)")
print(f"  Brain models (config.MODEL_DEFAULT) = ", end="")
from config import MODEL_DEFAULT
print(MODEL_DEFAULT)


# ── Summary ──────────────────────────────────────────────────
banner("Summary")
print(f"  (a) filesystem path PASSED?  {passed_a}")
print(f"  (b) vision fallback PASSED?  {passed_b}")
if passed_a and passed_b:
    print("\n  Skeleton is wired correctly.")
else:
    print("\n  FAILURE — see test details above.")
    sys.exit(1)
