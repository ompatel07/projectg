"""Browser tool smoke test.

What this proves:
  1. agentic.tools_browser is registered alongside filesystem and shell.
  2. The handler launches Chromium via persistent context, navigates,
     and the page settles.
  3. WhatsApp Web is reached. If the persistent profile is already
     logged in, the chat list is detected and we attempt to send a
     message. If not, the QR code is presented for one-time scan and
     the script saves a screenshot so the user can see what state the
     browser is in.
  4. Gmail is reached. Same — logged in → read inbox; not → save
     screenshot of the login prompt.

The script doesn't go through the router LLM — it calls _handle
directly so we prove the browser path works before adding a Kimi
round-trip. Tail of this file holds the browser open so you can
verify state in the visible Chromium window.
"""

from __future__ import annotations

import os
import sys
import time
import types

# Force UTF-8 stdout so unicode in our prints doesn't crash on
# Windows cp1252 console (the bug that killed the first run).
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

sys.path.insert(0, r"e:\Project G")

config_stub = types.ModuleType("config")
config_stub.CONTROL_ENABLED = True
sys.modules.setdefault("config", config_stub)


def banner(s: str) -> None:
    print("\n" + "=" * 78)
    print(s)
    print("=" * 78)


# ── Registry check ─────────────────────────────────────────
banner("Registry contents (filesystem + shell + browser expected)")
from agentic import all_tools
for t in all_tools():
    print(f"  {t.name}: {t.description[:90]}...")


from agentic.tools_browser import _handle, _get_page

SHOT_DIR = r"E:\Project G\g_workspace"


# ── Test (a) WhatsApp Web ──────────────────────────────────
banner("Test (a) WhatsApp Web: navigate + detect state + (if logged in) send 'yo' to Om Parekh")

# Step 1: navigate. We use the simple `wait_until=domcontentloaded`
# inside the handler; WhatsApp's heavy JS will keep loading after.
# Then a fixed 12s wait for the app shell to render before probing.
load_steps = [
    {"action": "navigate", "url": "https://web.whatsapp.com",
     "timeout_ms": 45000},
    # Fixed wait — WhatsApp Web hydrates from IndexedDB / shows the
    # QR canvas within 8-12s depending on connection. We probe DOM
    # state AFTER this wait so we don't depend on exact selectors.
    {"action": "wait_for", "timeout_ms": 12000},
    {"action": "screenshot",
     "path": os.path.join(SHOT_DIR, "_browser_whatsapp_state.png")},
]
r = _handle({"steps": load_steps,
              "final_summary": "Loaded WhatsApp Web."})
print(f"  success      : {r.get('success')}")
print(f"  current_url  : {(r.get('result') or {}).get('current_url')}")
print(f"  current_title: {(r.get('result') or {}).get('current_title')}")
print(f"  summary      : {r.get('summary')!r}")

# Now probe the page directly to figure out which screen WhatsApp is on.
# We do this from the test (not the handler) so the heuristic logic
# stays in the test layer where it can be tuned as WhatsApp's DOM
# evolves, without changing the connector.
page = _get_page()
body_text = page.locator("body").inner_text()[:4000]
print(f"\n  body text head (first 6 lines):")
for line in body_text.splitlines()[:6]:
    print(f"    {line[:100]}")

# Heuristics:
#   - QR scan screen contains the literal "Log in with QR code" or
#     "to connect" / "Link a device" depending on locale.
#   - Logged-in screen contains "Search" + a chat list (lots of
#     contact-like text). The reliable proxy is: does any chat row
#     exist? `[role="listitem"]` is what WhatsApp uses for chats.
qr_present  = ("QR" in body_text or "Log in" in body_text
               or "Linked" in body_text or "Link a device" in body_text)
chats_present = page.locator(
    "[role='listitem'], [aria-label='Chat list'], [data-testid='chat-list']"
).count()
print(f"\n  qr-screen text present?     {qr_present}")
print(f"  chat-list elements detected: {chats_present}")

state = ("logged_in" if chats_present > 0
         else "needs_qr" if qr_present
         else "unknown")
print(f"  state                       : {state}")
print(f"  screenshot                  : "
      f"{os.path.join(SHOT_DIR, '_browser_whatsapp_state.png')}")

if state == "logged_in":
    banner("Test (a) cont: attempt send 'yo' to Om Parekh")
    send_steps = [
        # WhatsApp Web's search activator. As of 2024 it's an element
        # with role=textbox and an aria-label that includes "Search".
        {"action": "click",
         "selector": "[role='textbox'][aria-label*='Search'], "
                     "[aria-label='Search input textbox']",
         "timeout_ms": 8000},
        {"action": "type",
         "selector": "[role='textbox'][aria-label*='Search'], "
                     "[aria-label='Search input textbox']",
         "text": "Om Parekh",
         "timeout_ms": 8000},
        {"action": "wait_for", "text": "Om Parekh", "timeout_ms": 8000},
        {"action": "click", "text": "Om Parekh", "timeout_ms": 5000},
        {"action": "wait_for",
         "selector": "[role='textbox'][aria-label*='Type a message'], "
                     "[contenteditable='true'][data-tab='10']",
         "timeout_ms": 10000},
        {"action": "click",
         "selector": "[role='textbox'][aria-label*='Type a message'], "
                     "[contenteditable='true'][data-tab='10']",
         "timeout_ms": 5000},
        {"action": "type",
         "selector": "[role='textbox'][aria-label*='Type a message'], "
                     "[contenteditable='true'][data-tab='10']",
         "text": "yo",
         "timeout_ms": 5000},
        {"action": "press_key", "key": "Enter"},
    ]
    rs = _handle({"steps": send_steps,
                   "final_summary": "Sent 'yo' to Om Parekh on WhatsApp Web."})
    print(f"  success      : {rs.get('success')}")
    print(f"  summary      : {rs.get('summary')!r}")
    print(f"  error        : {rs.get('error')!r}")
    for step_r in (rs.get('result') or {}).get('results', []):
        ok = "OK" if step_r.get('ok') else "FAIL"
        det = step_r.get('detail') or step_r.get('error', '')
        if isinstance(det, dict):
            det = str(det)[:120]
        print(f"    [{ok}] step {step_r.get('step')}: {det}")
elif state == "needs_qr":
    print("\n  ACTION NEEDED: open the Chromium window that just launched")
    print("  and scan the QR code with your phone's WhatsApp:")
    print("      WhatsApp -> Settings -> Linked Devices -> Link a Device")
    print(f"  Profile dir: E:\\Project G\\g_workspace\\playwright_profile")
    print("  Once linked, re-run this script and the send sequence will fire.")
else:
    print("\n  Couldn't classify state automatically.")
    print(f"  See the screenshot at "
          f"{os.path.join(SHOT_DIR, '_browser_whatsapp_state.png')}")


# ── Test (b) Gmail ─────────────────────────────────────────
banner("Test (b) Gmail: navigate + detect state + read inbox if logged in")

gmail_steps = [
    {"action": "navigate", "url": "https://mail.google.com",
     "timeout_ms": 45000},
    {"action": "wait_for", "timeout_ms": 10000},
    {"action": "screenshot",
     "path": os.path.join(SHOT_DIR, "_browser_gmail_state.png")},
]
rg = _handle({"steps": gmail_steps,
               "final_summary": "Reached Gmail."})
print(f"  success      : {rg.get('success')}")
print(f"  current_url  : {(rg.get('result') or {}).get('current_url')}")
print(f"  current_title: {(rg.get('result') or {}).get('current_title')}")

gmail_body = page.locator("body").inner_text()[:1500]
print(f"\n  body text head (first 8 lines):")
for line in gmail_body.splitlines()[:8]:
    print(f"    {line[:100]}")

# Logged-in Gmail has "Inbox" or "Compose" prominently. Login screen
# has "Sign in" / "Email or phone".
gm_state = ("logged_in" if ("Inbox" in gmail_body or "Compose" in gmail_body)
            else "needs_login" if ("Sign in" in gmail_body
                                    or "Email or phone" in gmail_body)
            else "unknown")
print(f"\n  state        : {gm_state}")
print(f"  screenshot   : {os.path.join(SHOT_DIR, '_browser_gmail_state.png')}")


# ── Engine model unchanged ────────────────────────────────
banner("Engine model — unchanged")
from os_control.providers.together import TogetherClient
print(f"  Engine model = {TogetherClient.DEFAULT_MODEL} (provider: together)")


banner("Smoke test complete — browser left open for inspection")
print("Press Ctrl+C in this terminal to close. The persistent profile")
print(r"  E:\Project G\g_workspace\playwright_profile")
print("survives across runs — any login you do now (WhatsApp QR scan,")
print("Gmail sign-in) will be there for the next test.")
try:
    while True:
        time.sleep(60)
except KeyboardInterrupt:
    print("\nclosing.")
