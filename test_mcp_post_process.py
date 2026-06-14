"""Live test: prove the universal MCP post-processing layer.

Compares the SAME web_search_exa call two ways:

  RAW  — call the tool handler directly. envelope.summary is whatever
         the handler shaped from the raw Exa text (head of first
         result, API-shaped, not how G would talk).

  PROCESSED — call via router.route(objective). The router sees that
         the chosen tool has post_process=True, runs the raw result
         through result_processor.process_mcp_result, and REPLACES
         envelope.summary with G's in-character voice line.

A pass means: the two summaries are clearly different shapes —
raw has 'Title:' / 'URL:' / 'Highlights:' API fields; processed
reads like G talking.

Run: python test_mcp_post_process.py
"""
from __future__ import annotations

import os
import sys


# Env
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(__file__), ".env"),
                override=False)
except Exception:
    pass


def _g(s): return f"\033[32m{s}\033[0m"
def _r(s): return f"\033[31m{s}\033[0m"
def _b(s): return f"\033[36m{s}\033[0m"


# Trigger MCP registration via import
print(_b("\n[A] import agentic -> registers native + MCP tools"))
import agentic  # noqa: F401
from agentic.registry import REGISTRY
from agentic.router import route, _run_tool

tool = REGISTRY.get("web_search_exa")
if tool is None:
    print(_r("FAIL — web_search_exa not in REGISTRY. "
             "Confirm SMITHERY_API_KEY in .env."))
    sys.exit(2)
print(_g(f"  PASS — web_search_exa registered. "
         f"post_process={getattr(tool, 'post_process', False)}"))
if not getattr(tool, "post_process", False):
    print(_r("FAIL — post_process should be True for MCP tools."))
    sys.exit(2)


# Step B: bypass the router so we see the RAW handler envelope.
print(_b("\n[B] direct handler call — RAW envelope (no post-process)"))
raw_env = tool.handler({
    "query": "what is nano banana pro and how much does it cost",
    "numResults": 3,
})
raw_summary = raw_env.get("summary") or ""
print(f"  success: {raw_env.get('success')}")
print(f"  summary len: {len(raw_summary)}")
print(f"  summary head: {raw_summary[:300]!r}")


# Step C: full router pass with the original user-shaped objective.
print(_b("\n[C] route(objective) — POST-PROCESSED in-character output"))
router_result = route("what is nano banana pro and how much does it cost")
proc_summary = router_result.get("summary") or ""
print(f"  tier: {router_result.get('tier')}")
print(f"  tool: {router_result.get('tool')}")
print(f"  success: {router_result.get('success')}")
print(f"  summary len: {len(proc_summary)}")
print(f"  --- processed (this is what G would speak) ---")
print(proc_summary)
print("  ---")


# Step D: heuristic asserts — proves the processor actually fired
# and produced something that doesn't look like raw API output.
print(_b("\n[D] verdict"))
checks = []
# 1) Different content
if proc_summary.strip() and proc_summary.strip() != raw_summary.strip():
    checks.append(("summary changed",  True))
else:
    checks.append(("summary changed",  False))
# 2) Raw API fields gone (heuristic)
api_fields_in_proc = sum(
    proc_summary.count(s) for s in
    ("Title:", "URL:", "Highlights:\n", "Published: N/A", "Author: N/A")
)
checks.append(("api fields removed", api_fields_in_proc == 0))
# 3) Processed length is reasonable (not zero, not absurd)
checks.append(("non-empty result",   bool(proc_summary.strip())))
checks.append(("under 3000 chars",   len(proc_summary) < 3000))

passed = True
for name, ok in checks:
    print(f"  {(_g('PASS') if ok else _r('FAIL'))} {name}")
    if not ok:
        passed = False

if not passed:
    sys.exit(1)
print(_g("\nALL CHECKS PASS — universal MCP post-process is live."))
