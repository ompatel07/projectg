"""Regression test for the in-tool recovery loop added 2026-05-31.

When a step in a multi-op chain fails, the tool should:
  1. Snapshot the live DOM (already covered by test_browser_discover.py
     T4).
  2. Extract the intent text from the failed step.
  3. Find the matching element in the inventory.
  4. RETRY the failed step ONCE with the matched element's real
     candidate_selectors.
  5. If retry succeeds, continue the chain. If retry fails, surface
     the original failure with the inventory attached.

This file covers (2)-(5). Coverage:
  T1. _extract_intent_text: pulls intent from text-on-step, prior type
      step, quoted attrs, has-text, aria_label/placeholder/name.
  T2. _find_inventory_match: prefers role-listitem, text matches over
      aria, demotes contenteditable composers.
  T3. _build_retry_args: preserves op + adds candidate_selectors +
      text fallback. For `type`, preserves text-to-type value.
  T4. End-to-end: failed wait_for triggers inventory + retry; retry
      succeeds -> step recovered, chain continues.
  T5. End-to-end: failed step with NO matching inventory element ->
      original failure surfaces with inventory attached.

Run: python test_browser_recovery_loop.py. Exits 0 on full pass.
"""
from __future__ import annotations

import sys


class _Dummy:
    def __getattr__(self, _): return _Dummy()
    def __call__(self, *a, **kw): return _Dummy()
    def __bool__(self): return False
sys.modules.setdefault("playwright", _Dummy())
sys.modules.setdefault("playwright.sync_api", _Dummy())


def _green(s): return f"\033[32m{s}\033[0m"
def _red(s):   return f"\033[31m{s}\033[0m"


passes, fails = [], []


from agentic.tools_browser import (
    _extract_intent_text,
    _find_inventory_match,
    _build_retry_args,
)
import agentic.tools_browser as tb


# ── T1: _extract_intent_text covers each source ───────────────
print("\n[T1] _extract_intent_text recovers intent from multiple sources")

# Source 1: explicit text on a non-type op
got = _extract_intent_text(
    {"operation": "click", "text": "Om Parekh"},
    prior_steps=[],
)
assert got == "Om Parekh", f"explicit text on click: got {got!r}"

# Source 2: last preceding `type` step is the search query
got = _extract_intent_text(
    {"operation": "wait_for", "selector": "[title*='Whatever']"},
    prior_steps=[
        {"operation": "navigate", "url": "https://web.whatsapp.com"},
        {"operation": "type", "selector": "...", "text": "Om Parekh"},
    ],
)
assert got == "Om Parekh", f"prior type wins: got {got!r}"

# Source 3a: quoted attribute (title/aria-label/etc) when no prior type
got = _extract_intent_text(
    {"operation": "wait_for", "selector": "[title*='Quoted Name']"},
    prior_steps=[],
)
assert got == "Quoted Name", f"title quoted: got {got!r}"

# Source 3b: :has-text quoted form
got = _extract_intent_text(
    {"operation": "click",
     "selector": "div[role='listitem']:has-text('Inside Has Text')"},
    prior_steps=[],
)
assert got == "Inside Has Text", f"has-text: got {got!r}"

# Source 3c: data-testid should NOT be extracted as intent
got = _extract_intent_text(
    {"operation": "wait_for", "selector": "[data-testid='chat-list-search']"},
    prior_steps=[],
)
assert got is None, f"data-testid should NOT be intent: got {got!r}"

# Source 4: aria_label / placeholder / name on the failed step
got = _extract_intent_text(
    {"operation": "click", "aria_label": "Aria Fallback"},
    prior_steps=[],
)
assert got == "Aria Fallback", f"aria_label fallback: got {got!r}"

# For type op, the step's `text` is the VALUE (not intent). Prior type
# is also skipped because we ARE the type step. Should be None.
got = _extract_intent_text(
    {"operation": "type", "text": "Om Parekh", "selector": "[data-testid='X']"},
    prior_steps=[],
)
assert got is None, f"type op's text is value, not intent: got {got!r}"

print(_green("  PASS — all 6 intent-extraction sources"))
passes.append("T1")


# ── T2: _find_inventory_match scoring ─────────────────────────
print("\n[T2] _find_inventory_match prefers role-listitem with text match")

# Inventory mimicking WhatsApp Web after typing 'Om Parekh' in search.
INVENTORY_WA = [
    # Search input (contenteditable, has 'Om Parekh' currently as draft)
    {"tag": "div", "role": "textbox", "contenteditable": True,
     "aria_label": "Search input textbox", "placeholder": "",
     "text": "Om Parekh",
     "candidate_selectors": ["[role='textbox']", "[contenteditable='true']"]},
    # Random unrelated row
    {"tag": "div", "role": "listitem", "contenteditable": False,
     "aria_label": "", "placeholder": "",
     "text": "Other Person",
     "candidate_selectors": ["[role='listitem']"]},
    # The contact row we want
    {"tag": "div", "role": "listitem", "contenteditable": False,
     "aria_label": "Om Parekh", "placeholder": "",
     "text": "Om Parekh\nLast seen yesterday",
     "candidate_selectors": [
         "[aria-label*=\"Om Parekh\"]",
         "[role='listitem']",
     ]},
]

match = _find_inventory_match(INVENTORY_WA, "Om Parekh")
assert match is not None
# We want the listitem (idx 2), NOT the composer (idx 0).
assert match["role"] == "listitem", \
    f"matched the composer not the contact row: {match!r}"
assert "Om Parekh" in (match.get("aria_label") or ""), \
    f"matched the wrong row: {match!r}"
print(_green(f"  PASS (a) — picked listitem over composer for "
             f"'Om Parekh'"))

# No match at all
match = _find_inventory_match(INVENTORY_WA, "Not present anywhere")
assert match is None, f"expected no match, got {match!r}"
print(_green("  PASS (b) — no match returns None"))

# Empty inventory
match = _find_inventory_match([], "Om Parekh")
assert match is None
print(_green("  PASS (c) — empty inventory returns None"))

passes.append("T2")


# ── T3: _build_retry_args structure ───────────────────────────
print("\n[T3] _build_retry_args preserves op + adds selectors + text")

# Non-type retry — text becomes the intent as a locator fallback
retry = _build_retry_args(
    {"operation": "wait_for", "selector": "[title*='Om Parekh']",
     "timeout_ms": 8000},
    INVENTORY_WA[2],
    "Om Parekh",
)
assert retry["operation"] == "wait_for"
assert retry["timeout_ms"] == 8000
assert retry["text"] == "Om Parekh"  # text becomes a locator fallback
assert retry["selectors"] == INVENTORY_WA[2]["candidate_selectors"], \
    f"selectors not from match: {retry['selectors']}"
print(_green("  PASS (a) — non-type retry: op + selectors + text fallback"))

# Type retry — preserve text-to-type, do NOT overwrite with intent
type_match = {
    "tag": "div", "role": "textbox",
    "candidate_selectors": ["[role='textbox']"],
}
retry = _build_retry_args(
    {"operation": "type", "selector": "[data-testid='X']",
     "text": "hello world"},
    type_match,
    "would-be-intent",
)
assert retry["operation"] == "type"
assert retry["text"] == "hello world", \
    f"type retry must preserve text-to-type: {retry['text']!r}"
assert retry["selectors"] == ["[role='textbox']"]
print(_green("  PASS (b) — type retry: text-to-type preserved"))

passes.append("T3")


# ── T4: End-to-end retry succeeds -> chain continues ──────────
print("\n[T4] End-to-end: failed step retries with inventory match, "
      "chain continues")


class FakeLocator:
    def __init__(self, label, *, raise_on=None):
        self.label = label
        self.raise_on = raise_on or set()
    @property
    def first(self):
        return self
    def click(self, **kw):
        if "click" in self.raise_on:
            raise RuntimeError(f"locator {self.label} click failed")
    def fill(self, t, **kw): pass
    def wait_for(self, **kw):
        if "wait_for" in self.raise_on:
            raise RuntimeError(f"locator {self.label} wait_for failed")
    def inner_text(self, **kw):
        if "inner_text" in self.raise_on:
            raise RuntimeError(f"locator {self.label} inner_text failed")
        return f"INNER:{self.label}"


class FakePage:
    """Fakes Playwright. The locator factories return locators that
    raise on `bad_*` selectors and succeed on others. evaluate()
    returns INVENTORY_WA (the live DOM snapshot)."""
    def __init__(self):
        self.url = "https://web.whatsapp.com"
        self.calls = []

    def title(self):
        return "WhatsApp"

    def locator(self, sel):
        self.calls.append(("locator", sel))
        bad = "bad_" in sel or sel.startswith("[title*=")
        raise_on = {"wait_for", "click", "inner_text"} if bad else set()
        return FakeLocator(f"css:{sel}", raise_on=raise_on)

    def get_by_role(self, role, name=None):
        self.calls.append(("get_by_role", role, name))
        return FakeLocator(f"role:{role}/name:{name}")

    def get_by_placeholder(self, text):
        self.calls.append(("get_by_placeholder", text))
        return FakeLocator(f"placeholder:{text}")

    def get_by_text(self, text, exact=False):
        self.calls.append(("get_by_text", text))
        return FakeLocator(f"text:{text}")

    def evaluate(self, js, args=None):
        self.calls.append(("evaluate", args))
        # Return the inventory as the recovery snapshot.
        return {"error": None, "region": "body",
                "truncated": False, "elements": INVENTORY_WA}

    def goto(self, *a, **kw): pass

    @property
    def keyboard(self):
        class K:
            def press(self, key): pass
            def type(self, text): pass
        return K()


fake_page = FakePage()


class FakeWorker:
    connection_path = "stub"


orig_bringup = tb._bring_up_on_worker
tb._bring_up_on_worker = lambda w: fake_page
try:
    inner = tb._run_steps_on_worker(FakeWorker(), [
        {"operation": "navigate", "url": "https://web.whatsapp.com"},
        {"operation": "type", "selector": "[role='textbox']",
         "text": "Om Parekh"},
        # This selector fails. Recovery should kick in, find the
        # 'Om Parekh' listitem in INVENTORY_WA, and retry with its
        # candidate_selectors + text fallback.
        {"operation": "wait_for",
         "selector": "[title*='Om Parekh']"},
        # If retry succeeded, this should run too.
        {"operation": "press", "key": "Enter"},
    ])
finally:
    tb._bring_up_on_worker = orig_bringup

assert inner["_ok"] is True, \
    f"expected success after recovery, got {inner.get('error')!r}"
assert inner["steps_run"] == 4, f"steps_run={inner['steps_run']}"
recovered_step = inner["results"][2]
assert recovered_step["recovered"] is True, \
    f"step 2 should be marked recovered: {recovered_step}"
assert recovered_step["ok"] is True
assert "Om Parekh" in (recovered_step.get("recovery_match") or "")
print(_green(f"  PASS — failed wait_for recovered via inventory; "
             f"chain continued through 4 steps"))
print(f"    recovery_intent: {recovered_step['recovery_intent']!r}")
print(f"    recovery_match:  {recovered_step['recovery_match']}")
passes.append("T4")


# ── T5: Retry has no match -> original failure surfaces ────────
print("\n[T5] End-to-end: no inventory match -> failure surfaces with "
      "inventory attached")


class FakePageNoMatch(FakePage):
    """Same as FakePage but the inventory contains no 'Mystery Name'."""
    def evaluate(self, js, args=None):
        self.calls.append(("evaluate", args))
        return {"error": None, "region": "body", "truncated": False,
                "elements": [
                    {"tag": "div", "role": "listitem", "text": "Someone Else",
                     "aria_label": "Someone Else", "placeholder": "",
                     "candidate_selectors": ["[aria-label*='Someone Else']"]},
                ]}


fake_page2 = FakePageNoMatch()
tb._bring_up_on_worker = lambda w: fake_page2
try:
    inner = tb._run_steps_on_worker(FakeWorker(), [
        {"operation": "navigate", "url": "https://web.whatsapp.com"},
        {"operation": "type", "selector": "[role='textbox']",
         "text": "Mystery Name"},
        {"operation": "wait_for", "selector": "[title*='Mystery Name']"},
    ])
finally:
    tb._bring_up_on_worker = orig_bringup

assert inner["_ok"] is False, "expected failure, got success"
assert inner["discovered_on_failure"] is not None
assert len(inner["discovered_on_failure"]["elements"]) == 1
last = inner["results"][-1]
assert last["ok"] is False
assert last.get("recovered") is None or last["recovered"] is False
print(_green(f"  PASS — no match, original failure surfaced with "
             f"1-element inventory for next turn"))
passes.append("T5")


print("\n" + "=" * 60)
print(f"Results: {len(passes)} pass / {len(fails)} fail")
if fails:
    for t, e in fails:
        print(_red(f"  {t}: {e}"))
    sys.exit(1)
print(_green("ALL PASS"))
sys.exit(0)
