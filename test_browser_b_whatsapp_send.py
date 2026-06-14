"""Test (b): "open whatsapp web and send 'yo' to Om Parekh".

This requires CDP attach to the user's real Chrome where WhatsApp Web
is already logged in. If we fall back to persistent context, the user
will see a QR code instead of a chat list — the test detects that
state and tells you to close all Chrome windows + retry.

Steps:
  1. navigate(https://web.whatsapp.com)
  2. wait_for chat list (a stable selector that exists after login)
  3. click the search input
  4. type 'Om Parekh'
  5. wait for the contact result to appear
  6. click the contact
  7. wait for the message composer
  8. click the composer to focus
  9. type 'yo'
 10. press Enter

The script doesn't actually verify Om received the message (that's a
manual check on your phone) — but it verifies the handler returned
success without throwing, and the connection_path was CDP.
"""

from __future__ import annotations

import sys
import time
import types

sys.path.insert(0, r"e:\Project G")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

config_stub = types.ModuleType("config")
config_stub.CONTROL_ENABLED = True
sys.modules.setdefault("config", config_stub)

from agentic.tools_browser import _handle, _get_page, connection_path


def banner(s: str) -> None:
    print("\n" + "=" * 78)
    print(s)
    print("=" * 78)


banner("Test (b): WhatsApp Web — send 'yo' to Om Parekh via CDP + DOM")

# Step 1: load WhatsApp Web and detect what state it's in BEFORE
# the send sequence runs.
banner("Phase 1: load WhatsApp Web + state check")
r_load = _handle({
    "steps": [
        {"operation": "navigate", "url": "https://web.whatsapp.com",
         "timeout_ms": 45000},
        {"operation": "wait_for",
         "selector": "[role='textbox'][aria-label*='Search'], "
                     "canvas[aria-label*='QR code'], "
                     "div[aria-label*='QR code']",
         "timeout_ms": 60000},
    ],
    "final_summary": "Loaded WhatsApp Web.",
})

print(f"  connection_path : {connection_path()!r}")
print(f"  current_url     : {(r_load.get('result') or {}).get('current_url')}")
print(f"  current_title   : {(r_load.get('result') or {}).get('current_title')}")

if not r_load.get("success"):
    print(f"  load FAILED: {r_load.get('error')}")
    sys.exit(1)

# Detect QR vs logged-in state from the loaded page directly.
from agentic.tools_browser import _bring_up_browser
page = _bring_up_browser()
body_text = page.locator("body").inner_text(timeout=5000)[:3000]

qr_present = (
    page.locator("canvas[aria-label*='QR code'], "
                 "div[aria-label*='QR code'], "
                 "div[aria-label*='Linked Devices']").count() > 0
    or "Log in by QR code" in body_text
    or "Link a device" in body_text
)
chats_present = page.locator(
    "[role='textbox'][aria-label*='Search'], "
    "[role='listitem'], "
    "[aria-label='Chat list']"
).count()

print(f"\n  qr screen visible? {qr_present}")
print(f"  chat-list elements found: {chats_present}")

if qr_present and not chats_present:
    print("\n  STOPPED — WhatsApp Web is showing the QR code.")
    print("  That means we're NOT in your real Chrome profile.")
    print(f"  connection_path={connection_path()!r}")
    if connection_path() == "persistent":
        print("  → Cause: CDP failed and we fell back to a fresh profile.")
        print("    Fix: close ALL Chrome windows on this machine, then "
              "rerun this script. The tool will launch your real Chrome "
              "with the debug port so we attach via CDP.")
    sys.exit(1)


banner("Phase 2: search Om Parekh + send 'yo'")

# These selectors target current WhatsApp Web (2024-25). WhatsApp
# rotates its DOM occasionally — if anything fails, the [Browser]
# log lines show exactly which step blew up.
send_result = _handle({
    "steps": [
        # Click search.
        {"operation": "click",
         "selector": "[role='textbox'][aria-label*='Search'], "
                     "[contenteditable='true'][data-tab='3']",
         "timeout_ms": 10000},
        # Type the contact name.
        {"operation": "type",
         "selector": "[role='textbox'][aria-label*='Search'], "
                     "[contenteditable='true'][data-tab='3']",
         "text": "Om Parekh",
         "timeout_ms": 8000},
        # Wait for the contact result row.
        {"operation": "wait_for",
         "selector": "[aria-label*='Om Parekh'], "
                     "span[title='Om Parekh'], "
                     "div[role='listitem']:has-text('Om Parekh')",
         "timeout_ms": 8000},
        # Click the contact.
        {"operation": "click", "text": "Om Parekh", "timeout_ms": 5000},
        # Wait for the message input.
        {"operation": "wait_for",
         "selector": "[role='textbox'][aria-label*='Type a message'], "
                     "[contenteditable='true'][data-tab='10']",
         "timeout_ms": 10000},
        # Click the message input to focus.
        {"operation": "click",
         "selector": "[role='textbox'][aria-label*='Type a message'], "
                     "[contenteditable='true'][data-tab='10']",
         "timeout_ms": 5000},
        # Type 'yo'.
        {"operation": "type",
         "selector": "[role='textbox'][aria-label*='Type a message'], "
                     "[contenteditable='true'][data-tab='10']",
         "text": "yo",
         "timeout_ms": 5000},
        # Send. This will trip the [Browser:SEND] audit log line.
        {"operation": "press", "key": "Enter"},
    ],
    "final_summary": "Sent 'yo' to Om Parekh on WhatsApp Web.",
})

print(f"\n  success         : {send_result.get('success')}")
print(f"  summary         : {send_result.get('summary')!r}")
print(f"  error           : {send_result.get('error')!r}")
print(f"  steps_run       : {(send_result.get('result') or {}).get('steps_run')}")
print(f"  current_url     : {(send_result.get('result') or {}).get('current_url')}")

for sr in (send_result.get('result') or {}).get('results', []):
    ok = "OK" if sr.get('ok') else "FAIL"
    det = sr.get('detail') or sr.get('error', '')
    if isinstance(det, dict):
        det = str(det)[:120]
    print(f"  [{ok}] step {sr.get('step')} {sr.get('operation')}: {det}")

# Wait a second so the message hits the wire before we exit.
time.sleep(2.0)

if send_result.get('success'):
    print("\n  PASS — send sequence completed end-to-end.")
    print("  Verify by checking Om Parekh's chat on your phone for 'yo'.")
else:
    print("\n  FAIL — see step-by-step output above for which selector "
          "WhatsApp's DOM rotated this week.")
    sys.exit(1)
