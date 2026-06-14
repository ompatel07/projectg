"""Regression test for the discover op + semantic locator chain.

Mocks Playwright's page so we can verify:

  T1. _locator_candidates builds the right ordered chain from:
      selector, selectors[], role+name, aria_label, placeholder.

  T2. _try_each_locator iterates and returns the first successful
      candidate, otherwise raises the last exception.

  T3. The discover op routes through _run_op, calls page.evaluate
      with the discovery JS, and returns the inventory.

  T4. _run_steps_on_worker auto-attaches a discover inventory to the
      step's failure result AND surfaces it at the multi-op result
      level, so the model sees it on the next user turn.

  T5. Schema enums + steps items accept the new fields.

Run: python test_browser_discover.py. Exits 0 on full pass.
"""
from __future__ import annotations

import sys
import types


# Stub Playwright imports — we never actually load it.
class _Dummy:
    def __getattr__(self, _): return _Dummy()
    def __call__(self, *a, **kw): return _Dummy()
    def __bool__(self): return False
sys.modules.setdefault("playwright", _Dummy())
sys.modules.setdefault("playwright.sync_api", _Dummy())


def _green(s): return f"\033[32m{s}\033[0m"
def _red(s):   return f"\033[31m{s}\033[0m"


passes, fails = [], []


# ── Page mock that records the calls it received ────────────
class FakeLocator:
    """Records every method call. attempt(loc) decides success."""
    def __init__(self, label):
        self.label = label
        self.calls = []
    @property
    def first(self):
        return self
    def click(self, **kw):    self.calls.append(("click", kw))
    def fill(self, t, **kw):  self.calls.append(("fill", t, kw))
    def wait_for(self, **kw): self.calls.append(("wait_for", kw))
    def inner_text(self, **kw):
        self.calls.append(("inner_text", kw))
        return f"INNER:{self.label}"


class FakePage:
    def __init__(self, *, eval_return=None,
                 succeed_on=None, raise_on=None):
        self.eval_return = eval_return
        self.succeed_on  = succeed_on or set()
        self.raise_on    = raise_on or set()
        self.locator_calls = []
        self.get_by_role_calls = []
        self.get_by_placeholder_calls = []
        self.eval_calls = []
        self.url = "https://example.com"

    def title(self):
        return "Example"

    def locator(self, sel):
        self.locator_calls.append(sel)
        return FakeLocator(f"css:{sel}")

    def get_by_role(self, role, name=None):
        self.get_by_role_calls.append((role, name))
        return FakeLocator(
            f"role:{role}" + (f"/name:{name}" if name else "")
        )

    def get_by_placeholder(self, text):
        self.get_by_placeholder_calls.append(text)
        return FakeLocator(f"placeholder:{text}")

    def get_by_text(self, text, exact=False):
        return FakeLocator(f"text:{text}")

    def evaluate(self, js, args=None):
        self.eval_calls.append((js, args))
        return self.eval_return

    def goto(self, *a, **kw): pass
    def keyboard(self): pass

    @property
    def keyboard(self):
        class K:
            def press(self, key): pass
            def type(self, text): pass
        return K()


from agentic.tools_browser import (
    _locator_candidates,
    _try_each_locator,
    _run_op,
    _DISCOVER_JS,
    _discover_interactive_elements,
)


# ── T1: locator candidates assembled in the right order ────
print("\n[T1] _locator_candidates: order = selector, selectors[], "
      "role+name, aria_label, placeholder")
page = FakePage()
candidates = _locator_candidates(page, {
    "selector":    "#primary",
    "selectors":   ["#alt", "#primary"],   # dup of primary, dedup
    "role":        "textbox",
    "name":        "Search",
    "aria_label":  "Type a message",
    "placeholder": "Search...",
})
labels = [lbl for lbl, _ in candidates]
expected_order = [
    "css:#primary",
    "css:#alt",
    "role='textbox' name='Search'",
    "aria-label*='Type a message'",
    "placeholder~='Search...'",
]
if labels == expected_order:
    print(_green("  PASS — order correct, dedup honored"))
    passes.append("T1")
else:
    print(_red(f"  FAIL — got {labels}, wanted {expected_order}"))
    fails.append(("T1", f"got {labels}"))


# ── T2: _try_each_locator iterates, returns first success ──
print("\n[T2] _try_each_locator falls through on exception, returns "
      "first success, raises last on all-failure")

# Build three candidates: first raises, second succeeds, third never tried.
class _Boom(Exception): pass
def _attempt_first_succeeds(loc):
    if loc.label.startswith("css:bad"):
        raise _Boom("nope")
    return loc.label

cands = [
    ("css:bad1", FakeLocator("css:bad1")),
    ("css:good", FakeLocator("css:good")),
    ("css:bad2", FakeLocator("css:bad2")),  # never reached
]
used, ret = _try_each_locator(cands, _attempt_first_succeeds)
assert used == "css:good", f"expected good, got {used}"
assert ret == "css:good"
print(_green("  PASS (a) — first success wins"))

# All-fail: last exception should propagate.
cands_fail = [
    ("css:bad1", FakeLocator("css:bad1")),
    ("css:bad2", FakeLocator("css:bad2")),
]
try:
    _try_each_locator(cands_fail, _attempt_first_succeeds)
    print(_red("  FAIL (b) — expected exception, got none"))
    fails.append(("T2b", "no exception"))
except _Boom:
    print(_green("  PASS (b) — last exception propagates"))
    passes.append("T2")


# ── T3: discover op routes through page.evaluate ────────────
print("\n[T3] discover op calls page.evaluate with the discovery JS")
INVENTORY = {
    "error": None,
    "region": "body",
    "truncated": False,
    "elements": [
        {"tag": "div", "role": "textbox", "contenteditable": True,
         "aria_label": "Search input textbox",
         "placeholder": "", "text": "",
         "candidate_selectors": [
             "[aria-label*=\"Search input textbox\"]",
             "[role=\"textbox\"]",
             "[contenteditable=\"true\"]",
         ]},
        {"tag": "div", "role": "textbox", "contenteditable": True,
         "aria_label": "Type a message",
         "placeholder": "", "text": "",
         "candidate_selectors": [
             "[aria-label*=\"Type a message\"]",
             "[contenteditable=\"true\"][data-tab=\"10\"]",
         ],
         "data_tab": "10"},
    ],
}
page = FakePage(eval_return=INVENTORY)
out = _run_op(page, {"operation": "discover", "limit": 30})
assert out["discovered"] is INVENTORY, "discover op didn't return inventory"
assert len(page.eval_calls) == 1, "expected 1 page.evaluate call"
js, args = page.eval_calls[0]
assert "createTreeWalker" in js, "discover JS missing tree walker"
assert args == {"region": None, "limit": 30}, f"args wrong: {args}"
print(_green("  PASS — page.evaluate(discover_js, ...) called once with "
             f"limit=30, returned {len(INVENTORY['elements'])} elements"))
passes.append("T3")


# ── T4: per-step failure auto-attaches inventory ───────────
print("\n[T4] _run_steps_on_worker auto-attaches discover inventory on "
      "step failure")

# We need to mock _bring_up_on_worker to return our FakePage, and let
# _run_op naturally raise on a missing selector. Easiest: patch the
# function inside the module.
import agentic.tools_browser as tb

class FailingPage(FakePage):
    def __init__(self, eval_return):
        super().__init__(eval_return=eval_return)
    def locator(self, sel):
        # The test step uses operation=click selector=#dead — the call
        # chain hits .first.click() which raises.
        loc = FakeLocator(f"css:{sel}")
        def boom(**kw):
            raise RuntimeError(f"selector {sel!r} never resolved")
        loc.click = boom
        return loc

fake_page = FailingPage(eval_return=INVENTORY)

class FakeWorker:
    connection_path = "stub"

orig_bringup = tb._bring_up_on_worker
tb._bring_up_on_worker = lambda w: fake_page
try:
    inner = tb._run_steps_on_worker(FakeWorker(), [
        {"operation": "click", "selector": "#dead"},
    ])
finally:
    tb._bring_up_on_worker = orig_bringup

assert inner["_ok"] is False, "expected failure"
assert inner["discovered_on_failure"] is INVENTORY, \
    "inventory not surfaced at top level"
last_result = inner["results"][-1]
assert last_result["discovered_on_failure"] is INVENTORY, \
    "inventory not attached to per-step result"
print(_green(f"  PASS — failure carries inventory with "
             f"{len(INVENTORY['elements'])} elements (top + per-step)"))
passes.append("T4")


# ── T5: schema additions ───────────────────────────────────
print("\n[T5] Schema has discover op + new locator fields (top-level + "
      "in steps items)")
from agentic.tools_browser import _INPUT_SCHEMA
ops = _INPUT_SCHEMA["properties"]["operation"]["enum"]
assert "discover" in ops, f"missing 'discover' in enum: {ops}"

top_props = _INPUT_SCHEMA["properties"]
for f in ("role", "name", "aria_label", "placeholder",
          "region_selector", "limit"):
    assert f in top_props, f"missing {f} at top level"

step_props = _INPUT_SCHEMA["properties"]["steps"]["items"]["properties"]
for f in ("role", "name", "aria_label", "placeholder",
          "region_selector", "limit", "selectors"):
    assert f in step_props, f"missing {f} in steps items"

print(_green("  PASS — schema enum + top + steps items all wired"))
passes.append("T5")


print("\n" + "=" * 60)
print(f"Results: {len(passes)} pass / {len(fails)} fail")
if fails:
    for t, e in fails:
        print(_red(f"  {t}: {e}"))
    sys.exit(1)
print(_green("ALL PASS"))
sys.exit(0)
