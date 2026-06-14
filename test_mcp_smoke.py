"""End-to-end MCP smoke test.

  Step A — load .env so SMITHERY_API_KEY is present.
  Step B — import agentic (triggers register_all_mcp_tools at import).
  Step C — list every tool now in REGISTRY; confirm Exa's tools landed
           alongside the native ones (browser/filesystem/shell).
  Step D — call web_search_exa via the MCP client directly to prove
           the round-trip works end-to-end.
  Step E — call the same tool *through G's registry handler* to prove
           the integration layer also works (this is the same path
           the router will take).

Run:  python test_mcp_smoke.py
"""
from __future__ import annotations

import os
import sys


# Step A — env
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(__file__), ".env"),
                override=False)
except Exception:
    pass


def _g(s): return f"\033[32m{s}\033[0m"
def _r(s): return f"\033[31m{s}\033[0m"
def _b(s): return f"\033[36m{s}\033[0m"


# Step B — trigger registration via import
print(_b("\n[A] importing agentic — should auto-register MCP tools..."))
import agentic   # noqa: F401
from agentic.registry import REGISTRY
from agentic import mcp_client
from agentic.mcp_servers import get_mcp_servers


# Step C — what's in the registry?
print(_b("\n[B] registry inventory after import:"))
all_tools = REGISTRY.all_tools() if hasattr(REGISTRY, "all_tools") \
            else list(REGISTRY._tools.values())   # type: ignore[attr-defined]
native_names = {"browser", "filesystem", "shell"}
native_found, mcp_found = [], []
for t in all_tools:
    if t.name in native_names:
        native_found.append(t.name)
    else:
        mcp_found.append(t.name)

print(f"  native tools : {sorted(native_found)}")
print(f"  MCP tools    : {sorted(mcp_found)}")

if not native_found:
    print(_r("FAIL — native tools missing from REGISTRY"))
    sys.exit(2)
if not mcp_found:
    print(_r("FAIL — no MCP tools registered. Check SMITHERY_API_KEY "
             "and Smithery reachability."))
    # Show why: dump the configured servers.
    print(f"  servers configured: {get_mcp_servers()!r}")
    sys.exit(2)
print(_g(f"  PASS — {len(native_found)} native + {len(mcp_found)} "
         f"MCP tool(s) registered."))


# Step D — direct MCP-client call (proves transport works at all)
print(_b("\n[C] direct MCP call: web_search_exa('latest python 3.13 features')"))
exa_cfg = next((s for s in get_mcp_servers() if s["name"] == "exa"), None)
if exa_cfg is None:
    print(_r("FAIL — exa server not in config"))
    sys.exit(2)
try:
    direct = mcp_client.call_tool(
        exa_cfg["url"],
        "web_search_exa",
        {"query": "latest python 3.13 features", "numResults": 3},
        headers=exa_cfg.get("headers") or {},
        timeout=45.0,
    )
except Exception as exc:
    print(_r(f"FAIL — direct call raised {exc.__class__.__name__}: {exc}"))
    sys.exit(2)

if direct.get("is_error"):
    print(_r(f"FAIL — Exa returned is_error: "
             f"{(direct.get('content') or [{}])[0].get('text','')[:300]}"))
    sys.exit(2)

text_blocks = [c["text"] for c in (direct.get("content") or [])
               if c.get("type") == "text"]
joined = "\n".join(text_blocks)
print(_g(f"  PASS — got {len(joined)} chars of text back from Exa."))
print(f"  head: {joined[:300]!r}")
if not joined.strip():
    print(_r("FAIL — Exa response had no text content."))
    sys.exit(2)


# Step E — same call via the REGISTRY handler (what the router uses)
print(_b("\n[D] same call via REGISTRY handler (router-equivalent path)"))
tool = REGISTRY.get("web_search_exa")
if tool is None:
    print(_r("FAIL — web_search_exa not found in REGISTRY by name."))
    sys.exit(2)
envelope = tool.handler({"query": "anthropic claude 4 release date",
                          "numResults": 3})
print(f"  envelope keys: {list(envelope.keys())}")
print(f"  success: {envelope.get('success')}")
print(f"  summary head: {(envelope.get('summary') or '')[:200]!r}")
print(f"  result text head: "
      f"{(envelope.get('result',{}).get('text') or '')[:300]!r}")
if not envelope.get("success"):
    print(_r(f"FAIL — envelope reported failure: {envelope.get('error')}"))
    sys.exit(2)
print(_g("  PASS — registry handler returned a successful envelope."))


print(_g("\n=========================================================="))
print(_g("ALL PASS — MCP client + Exa integration is end-to-end live."))
