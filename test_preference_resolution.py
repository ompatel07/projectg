"""Regression test for the preference-resolution layer added
2026-05-31. When the user gives G an open-ended taste request, the
brain picks a CONCRETE target before handing off to the browser
tool.

Coverage:
  T1. _is_open_ended_preference catches the documented patterns.
  T2. _is_open_ended_preference does NOT trigger on concrete requests
      ('play despacito', 'open whatsapp', 'send X to Y', etc.).
  T3. _resolve_preference returns {objective, voice} from a scripted
      LLM response. Tolerates code-fence wrappers.
  T4. _resolve_preference returns None on malformed LLM output.

Run: python test_preference_resolution.py. Exits 0 on full pass.
"""
from __future__ import annotations

import sys
import types as _types


# Stub modules brain.py pulls in lazily so this test stays unit-y.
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


from brain import _is_open_ended_preference, _resolve_preference


# ── T1: positive cases the resolver should trigger on ─────────
print("\n[T1] _is_open_ended_preference catches open-ended requests")
POSITIVE = [
    "play some music you'd like",
    "play some music",
    "put on something",
    "put on something to listen to",
    "put me on a song",
    "find me a good movie",
    "find me something to watch",
    "recommend me a good article",
    "open something interesting",
    "watch something cool",
    "pick a song",
    "your pick on music tonight",
    "what should we listen to",
    "what do you suggest",
    "throw on a song",
    "play music",
    "play a song",
    "show me something good",
    "give me something to watch",
    "whatever you want",
    "you choose",
]
t1_misses = [t for t in POSITIVE if not _is_open_ended_preference(t)]
assert not t1_misses, f"missed positives: {t1_misses}"
print(_green(f"  PASS — all {len(POSITIVE)} open-ended requests caught"))
passes.append("T1")


# ── T2: concrete requests must NOT trigger ────────────────────
print("\n[T2] _is_open_ended_preference does NOT trigger on concrete "
      "requests")
NEGATIVE = [
    "play despacito",
    "play despacito on youtube",
    "play stereo love by edward maya",
    "play music by The Beatles",
    "open whatsapp",
    "open whatsapp and message Om hello",
    "send yo to Om on whatsapp",
    "open gmail",
    "search for python documentation",
    "navigate to twitter.com",
    "open the gmail tab",
    "play this song from spotify",  # 'this' is referential, not vague
    "find om parekh in whatsapp",   # specific contact
    "open the calculator",
    "edit video in premiere",
    "",
]
t2_false_pos = [t for t in NEGATIVE if _is_open_ended_preference(t)]
assert not t2_false_pos, f"false positives: {t2_false_pos}"
print(_green(f"  PASS — {len(NEGATIVE)} concrete requests untouched"))
passes.append("T2")


# ── T3: resolver returns parsed {objective, voice} ────────────
print("\n[T3] _resolve_preference returns parsed JSON from LLM response")

class ScriptedLLM:
    def __init__(self, output): self.output = output; self.prompts = []
    def __call__(self, model, system, user, **kw):
        self.prompts.append((system, user))
        return self.output


def install_llm(output):
    fake_vl = _types.ModuleType("vertex_llm")
    fake_vl.generate_text = ScriptedLLM(output)
    sys.modules["vertex_llm"] = fake_vl
    return fake_vl.generate_text


# Plain JSON
install_llm(
    '{"objective": "play \\"Stereo Love by Edward Maya\\" on YouTube",'
    ' "voice": "Stereo Love. Edward Maya. Hits different."}'
)
got = _resolve_preference("play some music you'd like")
assert got is not None, "expected resolved dict"
assert "Stereo Love" in got["objective"]
assert "YouTube" in got["objective"]
assert "Edward Maya" in got["voice"]
print(_green(f"  PASS (a) — plain JSON: objective={got['objective']!r}"))

# Wrapped in code fences
install_llm(
    "```json\n"
    '{"objective": "open the IMDb page for Nightcrawler (2014)", '
    '"voice": "Nightcrawler. Watch Jake cook."}\n'
    "```"
)
got = _resolve_preference("find me a good movie")
assert got is not None
assert "Nightcrawler" in got["objective"]
print(_green("  PASS (b) — code-fenced JSON parsed correctly"))

# Embedded in prose
install_llm(
    "I think Levitating would be the move.\n"
    '{"objective": "play Levitating by Dua Lipa on YouTube",'
    ' "voice": "Levitating. Dance-floor energy."}\n'
    "Vibes."
)
got = _resolve_preference("put on something")
assert got is not None
assert "Levitating" in got["objective"]
print(_green("  PASS (c) — prose-embedded JSON parsed correctly"))
passes.append("T3")


# ── T4: malformed LLM output returns None ─────────────────────
print("\n[T4] _resolve_preference returns None on malformed output")
install_llm("absolute garbage no JSON here")
got = _resolve_preference("play something")
assert got is None
print(_green("  PASS (a) — non-JSON returns None"))

# Empty objective
install_llm('{"objective": "", "voice": "Nothing."}')
got = _resolve_preference("play something")
assert got is None
print(_green("  PASS (b) — empty objective returns None"))

# Missing objective key
install_llm('{"voice": "Just a voice line, no plan."}')
got = _resolve_preference("play something")
assert got is None
print(_green("  PASS (c) — missing objective returns None"))
passes.append("T4")


print("\n" + "=" * 60)
print(f"Results: {len(passes)} pass / {len(fails)} fail")
if fails:
    for t, e in fails:
        print(_red(f"  {t}: {e}"))
    sys.exit(1)
print(_green("ALL PASS"))
sys.exit(0)
