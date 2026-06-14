"""Regression test for the model-in-the-loop browser driver added
2026-05-31 round 3.

The loop should:
  1. Snapshot the page each turn.
  2. Call the brain LLM for ONE action.
  3. Execute it; record success or failure in history.
  4. On failure, NEXT turn shows the model the fresh inventory and
     it self-corrects from real elements (not memory).
  5. Stop when the model emits 'done' (verified) or 'give_up' or the
     action cap is hit.

We mock the LLM (vertex_llm.generate_text) to script a sequence of
decisions and assert the loop drives Playwright correctly.

Run: python test_browser_agentic_loop.py. Exits 0 on full pass.
"""
from __future__ import annotations

import json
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


# ── Fakes that mimic Playwright's sync API ─────────────────────

class FakeLocator:
    def __init__(self, label, *, raise_kinds=None):
        self.label = label
        self.raise_kinds = raise_kinds or set()
    @property
    def first(self):
        return self
    def click(self, **kw):
        if "click" in self.raise_kinds:
            raise RuntimeError(f"{self.label}: click failed")
    def fill(self, t, **kw):
        if "fill" in self.raise_kinds:
            raise RuntimeError(f"{self.label}: fill failed")
    def wait_for(self, **kw):
        if "wait_for" in self.raise_kinds:
            raise RuntimeError(f"{self.label}: wait_for failed")
    def inner_text(self, **kw):
        if "inner_text" in self.raise_kinds:
            raise RuntimeError(f"{self.label}: inner_text failed")
        if self.label == "body":
            return "Some visible page text content for context."
        return f"INNER[{self.label}]"


class FakePage:
    """Mimics Playwright. Selector behavior is configured per test.

    inventory_seq: list of inventories returned by page.evaluate in
                   order. Each call pops the head; once exhausted,
                   the last one repeats.
    failing_selectors: set of substrings. Any locator whose CSS
                      contains one of these raises on click/wait_for/
                      inner_text.
    """
    def __init__(self, *, inventory_seq, failing_selectors=None,
                  verify_should_pass=True):
        self.url = "https://web.whatsapp.com"
        self.inventory_seq = list(inventory_seq)
        self.failing_selectors = set(failing_selectors or ())
        self.verify_should_pass = verify_should_pass
        self.calls = []

    def title(self):
        return "WhatsApp"

    def _is_failing(self, label_or_sel):
        for needle in self.failing_selectors:
            if needle in label_or_sel:
                return True
        return False

    def locator(self, sel):
        self.calls.append(("locator", sel))
        if sel == "body":
            return FakeLocator("body")
        kinds = ({"click", "wait_for", "inner_text", "fill"}
                 if self._is_failing(sel) else set())
        return FakeLocator(f"css:{sel}", raise_kinds=kinds)

    def get_by_role(self, role, name=None):
        self.calls.append(("get_by_role", role, name))
        return FakeLocator(f"role:{role}/name:{name}")

    def get_by_placeholder(self, text):
        self.calls.append(("get_by_placeholder", text))
        return FakeLocator(f"placeholder:{text}")

    def get_by_text(self, text, exact=False):
        self.calls.append(("get_by_text", text, exact))
        # Verification path: page.get_by_text(verification_text).first
        # .wait_for(...) — make this PASS when verify_should_pass is True.
        kinds = set() if self.verify_should_pass else \
                {"wait_for", "inner_text"}
        return FakeLocator(f"text:{text}", raise_kinds=kinds)

    def evaluate(self, js, args=None):
        self.calls.append(("evaluate", args))
        if not self.inventory_seq:
            inv = {"error": None, "region": "body",
                   "truncated": False, "elements": []}
        else:
            inv = self.inventory_seq.pop(0) if len(self.inventory_seq) > 1 \
                  else self.inventory_seq[0]
        return inv

    def goto(self, *a, **kw):
        self.calls.append(("goto", a, kw))

    @property
    def keyboard(self):
        page = self
        class K:
            def press(self, key):
                page.calls.append(("keyboard.press", key))
            def type(self, text):
                page.calls.append(("keyboard.type", text))
        return K()


# ── LLM script: a sequence of action JSON strings ─────────────

class ScriptedLLM:
    """Replaces vertex_llm.generate_text. Pops one scripted JSON per
    call. If asked more times than the script provides, raises."""
    def __init__(self, scripted_outputs):
        self.scripted = list(scripted_outputs)
        self.prompts_seen = []

    def __call__(self, model, system, user, **kw):
        self.prompts_seen.append((system, user))
        if not self.scripted:
            raise AssertionError("LLM called more times than scripted")
        return self.scripted.pop(0)


# Patch the lazy import that _decide_next_action does.
import agentic.tools_browser as tb
import types as _types


def install_llm(script):
    """Install a fake vertex_llm.generate_text + config.MODEL_DEFAULT
    so _decide_next_action picks up the scripted outputs."""
    llm = ScriptedLLM(script)
    fake_vl = _types.ModuleType("vertex_llm")
    fake_vl.generate_text = llm
    sys.modules["vertex_llm"] = fake_vl
    # config is already importable; just make sure MODEL_DEFAULT exists.
    return llm


# Inventory snapshots simulating WhatsApp Web at various stages.
INV_START = {
    "error": None, "region": "body", "truncated": False,
    "elements": [
        {"tag": "div", "role": "textbox", "contenteditable": True,
         "aria_label": "Search input textbox", "placeholder": "",
         "text": "",
         "candidate_selectors": [
             "[aria-label*=\"Search input textbox\"]",
             "[role='textbox']",
         ]},
    ],
}
INV_AFTER_SEARCH = {
    "error": None, "region": "body", "truncated": False,
    "elements": [
        # Search box (still focused; has 'Om Parekh' as draft)
        {"tag": "div", "role": "textbox", "contenteditable": True,
         "aria_label": "Search input textbox", "placeholder": "",
         "text": "Om Parekh",
         "candidate_selectors": ["[role='textbox']"]},
        # The contact row — this is what the model should click
        {"tag": "div", "role": "listitem", "contenteditable": False,
         "aria_label": "Om Parekh", "placeholder": "",
         "text": "Om Parekh\nLast seen yesterday",
         "candidate_selectors": [
             "[aria-label*=\"Om Parekh\"]",
             "[role='listitem']",
         ]},
    ],
}
INV_AFTER_CLICK = {
    "error": None, "region": "body", "truncated": False,
    "elements": [
        # Composer input
        {"tag": "div", "role": "textbox", "contenteditable": True,
         "aria_label": "Type a message", "placeholder": "",
         "text": "",
         "candidate_selectors": [
             "[aria-label*=\"Type a message\"]",
             "[contenteditable='true'][data-tab='10']",
         ],
         "data_tab": "10"},
    ],
}
INV_AFTER_SEND = {
    "error": None, "region": "body", "truncated": False,
    "elements": [
        {"tag": "div", "role": "textbox", "contenteditable": True,
         "aria_label": "Type a message", "placeholder": "",
         "text": "",
         "candidate_selectors": ["[contenteditable='true'][data-tab='10']"]},
    ],
}


# ── T1: happy path — multi-iteration send completes ─────────────
print("\n[T1] objective mode: multi-iteration send with verification "
      "drives through 5 actions and DONE")

class FakeWorker:
    connection_path = "stub"

orig_bringup = tb._bring_up_on_worker

fake_page = FakePage(
    inventory_seq=[INV_START, INV_AFTER_SEARCH, INV_AFTER_CLICK,
                   INV_AFTER_SEND],
    failing_selectors=set(),
    verify_should_pass=True,
)

# Script: navigate is done by starting_url; loop iterates from there.
# 1. type 'Om Parekh' into search
# 2. wait_for contact by text
# 3. click contact by text
# 4. type 'yo' into composer
# 5. press Enter
# 6. done with verification_text='yo'
script = [
    json.dumps({"action": "type", "reasoning": "type contact name",
                "role": "textbox", "name": "Search",
                "text": "Om Parekh"}),
    json.dumps({"action": "wait_for", "reasoning": "wait for result",
                "text": "Om Parekh"}),
    json.dumps({"action": "click", "reasoning": "click contact",
                "text": "Om Parekh"}),
    json.dumps({"action": "type", "reasoning": "type message",
                "aria_label": "Type a message", "text": "yo"}),
    json.dumps({"action": "press", "reasoning": "send", "key": "Enter"}),
    json.dumps({"action": "done", "reasoning": "verify the send",
                "verification_text": "yo"}),
]
install_llm(script)
tb._bring_up_on_worker = lambda w: fake_page
try:
    out = tb._handle({
        "objective": "send 'yo' to Om Parekh on WhatsApp Web",
        "starting_url": "https://web.whatsapp.com",
        "final_summary": "Sent 'yo' to Om Parekh on WhatsApp Web.",
    })
finally:
    tb._bring_up_on_worker = orig_bringup

assert out["success"] is True, f"expected success, got {out}"
assert out["result"]["verified"] is True, \
    f"verified should be True: {out['result']}"
assert out["summary"] == "Sent 'yo' to Om Parekh on WhatsApp Web.", \
    f"final_summary should pass through after verify: {out['summary']!r}"
print(_green(f"  PASS — {out['result']['actions_taken']} actions, "
             f"verified=True, summary={out['summary']!r}"))
passes.append("T1")


# ── T2: failure -> recovery from inventory -> done ─────────────────
print("\n[T2] objective mode: first click misses; model sees inventory "
      "next turn and corrects")

fake_page2 = FakePage(
    inventory_seq=[INV_AFTER_SEARCH, INV_AFTER_SEARCH, INV_AFTER_CLICK,
                   INV_AFTER_SEND],
    failing_selectors={"data-testid=\"contact-row\""},  # bad guess
    verify_should_pass=True,
)

# Script: model first guesses a bad data-testid, sees the failure on
# next iter (with INV_AFTER_SEARCH showing the real listitem), corrects
# to text='Om Parekh', proceeds.
script2 = [
    # Iter 1: bad guess
    json.dumps({"action": "click", "reasoning": "guess at contact row",
                "selector": "[data-testid=\"contact-row\"]"}),
    # Iter 2: now the model sees the failure in history + inventory,
    #         corrects with text-locator
    json.dumps({"action": "click", "reasoning": "correcting to real text",
                "text": "Om Parekh"}),
    json.dumps({"action": "type", "reasoning": "type message",
                "aria_label": "Type a message", "text": "yo"}),
    json.dumps({"action": "press", "reasoning": "send", "key": "Enter"}),
    json.dumps({"action": "done", "reasoning": "verify",
                "verification_text": "yo"}),
]
llm = install_llm(script2)
tb._bring_up_on_worker = lambda w: fake_page2
try:
    out = tb._handle({
        "objective": "send 'yo' to Om Parekh on WhatsApp Web",
        "final_summary": "Sent 'yo' to Om Parekh on WhatsApp Web.",
    })
finally:
    tb._bring_up_on_worker = orig_bringup

assert out["success"] is True, f"expected success, got: {out}"
# Confirm the model SAW the failure in its history on its second turn.
# Find the second prompt (user message), assert it contains FAIL on
# step 1.
second_prompt = llm.prompts_seen[1][1]
assert "FAIL" in second_prompt, \
    f"second prompt should mention the failure: ...\n{second_prompt[-500:]}"
# Confirm the corrected click went through text-locator
actions = out["result"]["actions"]
clicks = [a for a in actions if a.get("action") == "click"]
assert len(clicks) == 2
# The recovered click should have ok=True
assert clicks[1].get("ok") is True
print(_green(f"  PASS — first click failed, second succeeded with "
             f"text-locator; total actions={out['result']['actions_taken']}"))
passes.append("T2")


# ── T3: max_actions cap halts the loop ───────────────────────
print("\n[T3] objective mode: max_actions cap halts a runaway")

fake_page3 = FakePage(
    inventory_seq=[INV_START] * 10,
    failing_selectors={"never-resolves"},
    verify_should_pass=True,
)
# Script every action to be a failing click
script3 = [
    json.dumps({"action": "click", "reasoning": "loop",
                "selector": "[data-testid=\"never-resolves\"]"})
    for _ in range(10)
]
install_llm(script3)
tb._bring_up_on_worker = lambda w: fake_page3
try:
    out = tb._handle({
        "objective": "test cap",
        "max_actions": 3,
    })
finally:
    tb._bring_up_on_worker = orig_bringup
assert out["success"] is False
assert "max actions" in out["error"], f"error: {out['error']}"
assert out["result"]["actions_taken"] == 3, \
    f"actions_taken={out['result']['actions_taken']}"
print(_green(f"  PASS — capped at 3 actions, honest failure"))
passes.append("T3")


# ── T4: verify_done miss -> success=False (honest) ─────────────
print("\n[T4] objective mode: model declares 'done' but verify_done "
      "misses -> success=False, no send-claim leak")

fake_page4 = FakePage(
    inventory_seq=[INV_START, INV_AFTER_SEND],
    failing_selectors=set(),
    verify_should_pass=False,   # get_by_text on verification text raises
)
script4 = [
    json.dumps({"action": "type", "reasoning": "type",
                "role": "textbox", "name": "Type", "text": "yo"}),
    json.dumps({"action": "press", "reasoning": "send", "key": "Enter"}),
    json.dumps({"action": "done", "reasoning": "claim done",
                "verification_text": "yo"}),
]
install_llm(script4)
tb._bring_up_on_worker = lambda w: fake_page4
try:
    out = tb._handle({
        "objective": "test verify",
        "final_summary": "Sent yo.",   # send-shape
    })
finally:
    tb._bring_up_on_worker = orig_bringup
assert out["success"] is False, f"expected verify failure: {out}"
assert "Sent yo" not in out["summary"], \
    f"FAKE-SUCCESS LEAK on verify miss: {out['summary']!r}"
assert "Couldn't complete" in out["summary"] or "couldn't" in \
        out["summary"].lower()
print(_green(f"  PASS — verify miss surfaced honestly: "
             f"{out['summary'][:80]!r}"))
passes.append("T4")


# ── T5: model emits give_up -> honest failure ─────────────────
print("\n[T5] objective mode: model emits 'give_up' -> honest failure")
fake_page5 = FakePage(inventory_seq=[INV_START])
script5 = [
    json.dumps({"action": "give_up", "reasoning": "can't find search",
                "give_up_reason": "no search input found on this page"}),
]
install_llm(script5)
tb._bring_up_on_worker = lambda w: fake_page5
try:
    out = tb._handle({
        "objective": "send yo to Bob",
        "final_summary": "Sent yo to Bob.",
    })
finally:
    tb._bring_up_on_worker = orig_bringup
assert out["success"] is False
assert "model gave up" in out["error"], f"error: {out['error']}"
assert "Sent yo" not in out["summary"], "FAKE-SUCCESS LEAK on give_up"
print(_green(f"  PASS — give_up honestly surfaced"))
passes.append("T5")


print("\n" + "=" * 60)
print(f"Results: {len(passes)} pass / {len(fails)} fail")
if fails:
    for t, e in fails:
        print(_red(f"  {t}: {e}"))
    sys.exit(1)
print(_green("ALL PASS"))
sys.exit(0)
