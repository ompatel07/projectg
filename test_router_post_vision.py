"""Live router classification test for the 2026-05-30 router-tightening
patch. Hits the real Together LLM for each of the three test inputs the
user named and prints the routing decision.

  1. "open whatsapp and message Om hello"   -> must route to browser
  2. "play despacito on youtube"            -> must route to browser
  3. "edit video in premiere"               -> must route to no_tool (refusal)

Run: python test_router_post_vision.py. Exits 0 only if all three match.
"""
from __future__ import annotations

import json
import os
import sys


# Load .env so TOGETHER_API_KEY etc. are present.
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(__file__), ".env"),
                override=False)
except Exception:
    pass


# Force tools to register.
import agentic   # noqa: F401  (side-effect import wires up REGISTRY)
from agentic.router import route, _classify


def _green(s): return f"\033[32m{s}\033[0m"
def _red(s):   return f"\033[31m{s}\033[0m"
def _yellow(s): return f"\033[33m{s}\033[0m"


CASES = [
    ("open whatsapp and message Om hello",  "browser"),
    ("play despacito on youtube",           "browser"),
    ("edit video in premiere",              "none"),
]


fails = []

for objective, want in CASES:
    print(f"\n-> {objective!r}")
    print(f"  expected: tool={want!r}")
    try:
        # Use _classify (not route()) so we see the raw LLM pick without
        # actually running the tool. This is faster and won't touch
        # Chrome / Playwright.
        choice = _classify(objective)
    except Exception as exc:
        print(_red(f"  classifier raised: {exc!r}"))
        fails.append((objective, f"classifier raised: {exc}"))
        continue

    got = choice.get("tool") or "none"
    args = choice.get("args") or {}
    args_str = json.dumps(args, indent=2)
    if got == want:
        print(_green(f"  PASS — tool={got!r}"))
        if got != "none":
            print(f"  args (head):\n    " +
                  args_str.replace("\n", "\n    "))
    else:
        print(_red(f"  FAIL — tool={got!r}, wanted {want!r}"))
        if got != "none":
            print(_yellow(f"  args:\n    " +
                          args_str.replace("\n", "\n    ")))
        fails.append((objective, f"got {got!r}, wanted {want!r}"))


print("\n" + "=" * 60)
if fails:
    print(_red(f"{len(fails)} / {len(CASES)} routing failures:"))
    for obj, reason in fails:
        print(_red(f"  {obj!r}: {reason}"))
    sys.exit(1)
print(_green(f"ALL {len(CASES)} routes match expected."))
sys.exit(0)
