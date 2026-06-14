"""Run each of the three router test inputs 5 times and report how
many times each lands on the expected tier. Catches LLM
non-determinism at temp=0 (batched-inference quirks).
"""
from __future__ import annotations

import collections
import os
import sys

try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(__file__), ".env"),
                override=False)
except Exception:
    pass

import agentic   # noqa: F401
from agentic.router import _classify


def _green(s): return f"\033[32m{s}\033[0m"
def _red(s):   return f"\033[31m{s}\033[0m"


N_RUNS = 5
CASES = [
    ("open whatsapp and message Om hello",  "browser"),
    ("play despacito on youtube",           "browser"),
    ("edit video in premiere",              "none"),
]

for objective, want in CASES:
    print(f"\n-> {objective!r}  (expected: {want!r}, {N_RUNS} runs)")
    counts: collections.Counter = collections.Counter()
    for i in range(N_RUNS):
        try:
            choice = _classify(objective)
            tool = choice.get("tool") or "none"
        except Exception as exc:
            tool = f"ERROR:{exc.__class__.__name__}"
        counts[tool] += 1
    hits = counts[want]
    color = _green if hits == N_RUNS else _red
    print(color(f"  hit {want}: {hits}/{N_RUNS}"))
    print(f"  distribution: {dict(counts)}")
