"""Regression test for the OpenClaw-style indexed-element approach
added 2026-05-31 round 4.

The tool now:
  1. Stamps each discovered element with data-g-idx="N" on every
     snapshot (cleared first so indices reset cleanly).
  2. Presents the inventory to the model as a NUMBERED list:
         [1] textbox "Search"
         [2] link "Despacito - Luis Fonsi"
  3. The model picks elements BY INDEX, never writes selectors.
  4. The framework resolves [N] -> [data-g-idx="N"] on the live DOM.

Coverage:
  T1. _DISCOVER_JS source contains the stamping logic.
  T2. _kind_for_element / _label_for_element render the right kind
      + label for textbox / button / link / listitem / etc.
  T3. _format_inventory_for_llm prints the [N] kind "label" format
      from the user's spec.
  T4. _locator_candidates: when `index` is present, the first
      candidate is page.locator('[data-g-idx="N"]').first.
  T5. End-to-end agentic loop: model emits index-based clicks/types;
      framework dispatches via data-g-idx; chain completes through
      a verified done.
  T6. End-to-end: wrong index (out of range / stale) fails the
      action, model sees fresh list next turn, picks the right
      index, completes.

Run: python test_browser_indexed.py. Exits 0 on full pass.
"""
from __future__ import annotations

import json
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


from agentic.tools_browser import (
    _DISCOVER_JS,
    _kind_for_element,
    _label_for_element,
    _format_inventory_for_llm,
    _locator_candidates,
)
import agentic.tools_browser as tb


# ── T1: _DISCOVER_JS stamps elements with data-g-idx ─────────
print("\n[T1] _DISCOVER_JS source contains the stamping logic")
required = [
    "data-g-idx",
    "removeAttribute('data-g-idx')",
    "setAttribute('data-g-idx'",
    "index: idx",
]
missing = [s for s in required if s not in _DISCOVER_JS]
assert not missing, f"stamping logic missing: {missing}"
print(_green("  PASS — clears prior stamps + assigns + returns index"))
passes.append("T1")


# ── T2: _kind_for_element / _label_for_element ────────────────
print("\n[T2] _kind_for_element / _label_for_element render correctly")

CASES = [
    # (input, kind, label)
    ({"tag": "input", "role": "", "text": "",
      "aria_label": "", "placeholder": "Search"},
     "textbox", "Search"),
    ({"tag": "a", "role": "", "text": "Despacito - Luis Fonsi",
      "aria_label": "", "placeholder": ""},
     "link", "Despacito - Luis Fonsi"),
    ({"tag": "button", "role": "", "text": "Filters",
      "aria_label": "", "placeholder": ""},
     "button", "Filters"),
    ({"tag": "div", "role": "listitem", "text": "Om Parekh\n  Last seen",
      "aria_label": "Om Parekh", "placeholder": ""},
     "listitem", "Om Parekh"),
    ({"tag": "div", "role": "textbox", "contenteditable": True,
      "aria_label": "Type a message", "text": "", "placeholder": ""},
     "textbox", "Type a message"),
    ({"tag": "select", "role": "", "text": "", "aria_label": "",
      "placeholder": ""},
     "combobox", ""),
]
for el, want_kind, want_label in CASES:
    got_kind = _kind_for_element(el)
    got_label = _label_for_element(el)
    assert got_kind == want_kind, \
        f"kind: got {got_kind!r} wanted {want_kind!r} for {el}"
    assert got_label == want_label, \
        f"label: got {got_label!r} wanted {want_label!r} for {el}"
print(_green(f"  PASS — {len(CASES)} kind/label mappings correct"))
passes.append("T2")


# ── T3: _format_inventory_for_llm prints [N] kind "label" ────
print("\n[T3] _format_inventory_for_llm prints the numbered list "
      "format the user specified")

inv = {
    "error": None, "region": "body", "truncated": False,
    "elements": [
        {"index": 1, "tag": "input", "role": "",
         "aria_label": "", "placeholder": "Search", "text": "",
         "candidate_selectors": ['[data-g-idx="1"]']},
        {"index": 2, "tag": "a", "role": "",
         "aria_label": "", "placeholder": "",
         "text": "Despacito - Luis Fonsi ft. Daddy Yankee",
         "candidate_selectors": ['[data-g-idx="2"]']},
        {"index": 3, "tag": "a", "role": "",
         "aria_label": "", "placeholder": "",
         "text": "Despacito (slowed + reverb)",
         "candidate_selectors": ['[data-g-idx="3"]']},
        {"index": 4, "tag": "button", "role": "",
         "aria_label": "", "placeholder": "", "text": "Filters",
         "candidate_selectors": ['[data-g-idx="4"]']},
    ],
}
formatted = _format_inventory_for_llm(inv)
# Confirm format matches the user's spec.
expected_lines = [
    '[1] textbox "Search"',
    '[2] link "Despacito - Luis Fonsi ft. Daddy Yankee"',
    '[3] link "Despacito (slowed + reverb)"',
    '[4] button "Filters"',
]
for line in expected_lines:
    assert line in formatted, f"missing line: {line!r}\nGOT:\n{formatted}"
# Confirm no raw selectors leak in.
assert "data-g-idx" not in formatted, \
    f"raw selector leaked into prompt: {formatted}"
assert "[role=" not in formatted, \
    f"raw selector leaked into prompt: {formatted}"
print(_green("  PASS — clean [N] kind \"label\" format, no selectors "
             "leak to the model"))
passes.append("T3")


# ── T4: _locator_candidates resolves index as the primary ────
print("\n[T4] _locator_candidates: index produces "
      "[data-g-idx='N'].first as the first candidate")


class FakeLocator:
    def __init__(self, label): self.label = label
    @property
    def first(self): return self
    def click(self, **kw): pass
    def fill(self, t, **kw): pass
    def wait_for(self, **kw): pass
    def inner_text(self, **kw): return f"INNER[{self.label}]"


class FakePage:
    def __init__(self):
        self.locator_calls = []
    def locator(self, sel):
        self.locator_calls.append(sel)
        return FakeLocator(f"css:{sel}")
    def get_by_role(self, role, name=None):
        return FakeLocator(f"role:{role}/name:{name}")
    def get_by_placeholder(self, t): return FakeLocator(f"ph:{t}")
    def get_by_text(self, t, exact=False): return FakeLocator(f"txt:{t}")


page = FakePage()
candidates = _locator_candidates(
    page, {"index": 3, "text": "Despacito", "role": "link"},
    include_text=True,
)
labels = [lbl for lbl, _ in candidates]
# index must be first.
assert labels[0] == "index=3", f"index not first: {labels}"
# Underlying locator call must have been [data-g-idx="3"]
assert any('[data-g-idx="3"]' in c for c in page.locator_calls), \
    f"data-g-idx selector not used: {page.locator_calls}"
print(_green(f"  PASS — index=3 -> page.locator('[data-g-idx=\"3\"]') "
             f"first; chain={labels}"))
passes.append("T4")


# ── T5: End-to-end loop with index-based actions ──────────────
print("\n[T5] End-to-end: model emits index-based actions; framework "
      "resolves via data-g-idx")

# Inventory snapshots simulating perceive turns.
INV_HOME = {
    "error": None, "region": "body", "truncated": False,
    "elements": [
        {"index": 1, "tag": "input", "role": "", "aria_label": "Search",
         "placeholder": "", "text": "",
         "candidate_selectors": ['[data-g-idx="1"]']},
    ],
}
INV_RESULTS = {
    "error": None, "region": "body", "truncated": False,
    "elements": [
        {"index": 1, "tag": "input", "role": "", "aria_label": "Search",
         "placeholder": "", "text": "Despacito",
         "candidate_selectors": ['[data-g-idx="1"]']},
        {"index": 2, "tag": "a", "role": "", "aria_label": "",
         "placeholder": "",
         "text": "Despacito - Luis Fonsi ft. Daddy Yankee",
         "candidate_selectors": ['[data-g-idx="2"]']},
        {"index": 3, "tag": "a", "role": "", "aria_label": "",
         "placeholder": "", "text": "Despacito (slowed)",
         "candidate_selectors": ['[data-g-idx="3"]']},
    ],
}
INV_PLAYING = {
    "error": None, "region": "body", "truncated": False,
    "elements": [
        {"index": 1, "tag": "input", "role": "", "aria_label": "Search",
         "placeholder": "", "text": "",
         "candidate_selectors": ['[data-g-idx="1"]']},
    ],
}


class StampedPage:
    def __init__(self, inventory_seq, verify_text_present=True):
        self.url = "https://www.youtube.com"
        self.inv_seq = list(inventory_seq)
        self.verify_ok = verify_text_present
        self.action_log = []
        # Track stamped indices the loop can resolve. We update from
        # the inventory we're about to return.
        self._current_indices = set()

    def title(self): return "YouTube"

    def evaluate(self, js, args=None):
        inv = (self.inv_seq.pop(0) if len(self.inv_seq) > 1
               else self.inv_seq[0])
        self._current_indices = {e["index"] for e in inv["elements"]}
        return inv

    def locator(self, sel):
        self.action_log.append(("locator", sel))
        # Resolve only if the selector matches a stamped index.
        # Otherwise the locator raises on click/wait_for (mimicking
        # Playwright's behavior when the element isn't there).
        import re
        m = re.match(r'\[data-g-idx="(\d+)"\]', sel)
        if m and int(m.group(1)) in self._current_indices:
            return FakeLocator(sel)
        if sel == "body":
            class Body:
                @property
                def first(self): return self
                def inner_text(self, **kw):
                    return "Some YouTube content head"
            return Body()
        class Failing:
            @property
            def first(self): return self
            def click(self, **kw):
                raise RuntimeError(
                    f"locator {sel!r} did not resolve"
                )
            def fill(self, t, **kw):
                raise RuntimeError(f"locator {sel!r}")
            def wait_for(self, **kw):
                raise RuntimeError(f"locator {sel!r}")
            def inner_text(self, **kw):
                raise RuntimeError(f"locator {sel!r}")
        return Failing()

    def get_by_text(self, text, exact=False):
        verify_ok = self.verify_ok
        class L:
            @property
            def first(self): return self
            def wait_for(self, **kw):
                if not verify_ok:
                    raise RuntimeError(f"text {text!r} not visible")
            def inner_text(self, **kw):
                return f"FOUND: {text}"
        return L()

    def get_by_role(self, role, name=None):
        # In agentic mode the model uses `index`; role is rarely used.
        return FakeLocator(f"role:{role}/name:{name}")

    def get_by_placeholder(self, t):
        return FakeLocator(f"ph:{t}")

    def goto(self, *a, **kw): pass

    @property
    def keyboard(self):
        page = self
        class K:
            def press(self, key):
                page.action_log.append(("keyboard.press", key))
            def type(self, t):
                page.action_log.append(("keyboard.type", t))
        return K()


# Script the LLM to emit purely index-based actions.
script_t5 = [
    json.dumps({"action": "type", "reasoning": "type query",
                "index": 1, "text": "Despacito"}),
    json.dumps({"action": "press", "reasoning": "submit search",
                "key": "Enter"}),
    json.dumps({"action": "click", "reasoning":
                "click first result, the original by Luis Fonsi",
                "index": 2}),
    json.dumps({"action": "done", "reasoning": "verify it's playing",
                "verification_text": "Despacito"}),
]


class ScriptedLLM:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.prompts = []
    def __call__(self, model, system, user, **kw):
        self.prompts.append((system, user))
        if not self.outputs:
            raise AssertionError("LLM called more times than scripted")
        return self.outputs.pop(0)


class FakeWorker:
    connection_path = "stub"


fake_vl = _types.ModuleType("vertex_llm")
llm = ScriptedLLM(script_t5)
fake_vl.generate_text = llm
sys.modules["vertex_llm"] = fake_vl


page_t5 = StampedPage([INV_HOME, INV_RESULTS, INV_RESULTS, INV_PLAYING],
                       verify_text_present=True)
orig_bringup = tb._bring_up_on_worker
tb._bring_up_on_worker = lambda w: page_t5
try:
    out = tb._handle({
        "objective": "play despacito on youtube",
        "starting_url": "https://www.youtube.com",
        "final_summary": "Playing Despacito on YouTube.",
    })
finally:
    tb._bring_up_on_worker = orig_bringup

assert out["success"] is True, f"expected success: {out}"
# Confirm at least one [data-g-idx="N"] locator call happened
idx_calls = [c for c in page_t5.action_log
             if c[0] == "locator" and "data-g-idx" in c[1]]
assert len(idx_calls) >= 2, \
    f"expected >=2 data-g-idx locator calls, got {idx_calls}"
# Confirm the FIRST line of the user prompt to iter 2 mentions [2] link
# Despacito — proves the model saw the numbered format
iter2_prompt = llm.prompts[1][1]   # iter 2 user prompt
assert "[2] link" in iter2_prompt, \
    f"numbered format not in prompt:\n{iter2_prompt[-400:]}"
print(_green(f"  PASS — driven by index; "
             f"{len(idx_calls)} data-g-idx locator resolutions; "
             f"verified=True"))
passes.append("T5")


# ── T6: wrong index -> fresh list -> corrected ──────────────────
print("\n[T6] End-to-end: model picks a stale index -> fails -> next "
      "turn shows fresh list -> picks the right index")

# Round 1 inventory has indices {1, 2}. Model picks index=3 (stale).
# Locator fails. Next snapshot reuses the same INV_RESULTS; model
# (per script) now picks index=2 and proceeds.
script_t6 = [
    json.dumps({"action": "click", "reasoning": "stale guess",
                "index": 99}),
    json.dumps({"action": "click", "reasoning": "correcting",
                "index": 2}),
    json.dumps({"action": "done", "reasoning": "verify",
                "verification_text": "Despacito"}),
]
fake_vl.generate_text = ScriptedLLM(script_t6)

page_t6 = StampedPage([INV_RESULTS, INV_RESULTS, INV_RESULTS, INV_RESULTS],
                       verify_text_present=True)
tb._bring_up_on_worker = lambda w: page_t6
try:
    out = tb._handle({
        "objective": "test recovery via index",
        "final_summary": "Done.",
    })
finally:
    tb._bring_up_on_worker = orig_bringup

assert out["success"] is True, f"expected eventual success: {out}"
actions = out["result"]["actions"]
# First action failed, second succeeded
assert actions[0]["ok"] is False, \
    f"expected first action to fail: {actions[0]}"
assert actions[1]["ok"] is True, \
    f"expected second action to succeed: {actions[1]}"
print(_green(f"  PASS — stale index failed, next iteration "
             f"corrected with index=2; total actions="
             f"{out['result']['actions_taken']}"))
passes.append("T6")


print("\n" + "=" * 60)
print(f"Results: {len(passes)} pass / {len(fails)} fail")
if fails:
    for t, e in fails:
        print(_red(f"  {t}: {e}"))
    sys.exit(1)
print(_green("ALL PASS"))
sys.exit(0)
