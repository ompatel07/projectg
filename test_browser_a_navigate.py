"""Test (a): "go to whatsapp.com and tell me what's on the page".

We dispatch directly to the browser tool handler so the result is
deterministic. Two ops:
  1. navigate(https://www.whatsapp.com)
  2. get_state()   — current URL + title + visible-text head

Pass criteria:
  - connection_path is 'cdp_attached' or 'cdp_launched' (CDP worked)
  - navigate landed on a whatsapp.com URL
  - get_state returned non-empty visible text

If the result shows connection_path='persistent', CDP failed and the
test fell back to a fresh profile (no user logins). The script prints
which path was used either way.
"""

from __future__ import annotations

import sys
import types

sys.path.insert(0, r"e:\Project G")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

config_stub = types.ModuleType("config")
config_stub.CONTROL_ENABLED = True
sys.modules.setdefault("config", config_stub)

from agentic.tools_browser import _handle, connection_path


def banner(s: str) -> None:
    print("\n" + "=" * 78)
    print(s)
    print("=" * 78)


banner("Test (a): navigate to whatsapp.com, then get_state")

r = _handle({
    "steps": [
        {"operation": "navigate", "url": "https://www.whatsapp.com",
         "timeout_ms": 30000},
        {"operation": "get_state"},
    ],
    "final_summary": "Opened whatsapp.com.",
})

print(f"\n  success         : {r.get('success')}")
print(f"  summary         : {r.get('summary')!r}")
print(f"  connection_path : {(r.get('result') or {}).get('connection_path')}")
print(f"  current_url     : {(r.get('result') or {}).get('current_url')}")
print(f"  current_title   : {(r.get('result') or {}).get('current_title')}")
print(f"  error           : {r.get('error')!r}")

# Pull the get_state detail.
state_detail = None
for sr in (r.get('result') or {}).get('results', []):
    if sr.get('operation') == "get_state":
        state_detail = sr.get('detail')
        break

if state_detail:
    print(f"\n  get_state.url      : {state_detail.get('url')}")
    print(f"  get_state.title    : {state_detail.get('title')}")
    print(f"  get_state.char_total: {state_detail.get('char_total')}")
    head = (state_detail.get('visible_text') or "")[:400]
    print(f"  visible_text head  :")
    for line in head.splitlines()[:8]:
        print(f"    {line[:120]}")

# Verdict
url = (r.get('result') or {}).get('current_url') or ""
landed_on_whatsapp = "whatsapp.com" in url
cdp_used = connection_path() in ("cdp_attached", "cdp_launched")
got_text = bool(state_detail and (state_detail.get('char_total') or 0) > 100)

print()
print(f"  [{'OK' if cdp_used else 'FALLBACK'}] CDP path used? {connection_path()!r}")
print(f"  [{'OK' if landed_on_whatsapp else 'FAIL'}] Landed on whatsapp.com URL? {landed_on_whatsapp}")
print(f"  [{'OK' if got_text else 'FAIL'}] get_state returned page content? {got_text}")

if r.get('success') and landed_on_whatsapp and got_text:
    print("\n  PASS — browser tool navigated + read state end-to-end")
    if not cdp_used:
        print("  (warning: fell back to persistent context — user's real "
              "Chrome logins NOT available. Close all Chrome and retry.)")
else:
    print("\n  FAIL — see details above")
    sys.exit(1)
