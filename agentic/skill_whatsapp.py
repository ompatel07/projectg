"""agentic/skill_whatsapp.py — deterministic WhatsApp Web sender (DOM).

Sending a WhatsApp message is the canonical "web app" task. Doing it via
the vision engine is unreliable (web content isn't in the UIA tree, so
the model guesses pixels). Doing it via the generic browser objective
loop is better but still flaky on WhatsApp's contenteditable DOM. This
module does it DETERMINISTICALLY with WhatsApp Web's real selectors over
the Playwright CDP page on G's persistent dedicated Chrome profile.

Login model (OpenClaw-style, login-once): the dedicated profile persists
sessions. If the user hasn't signed into WhatsApp THERE yet, the page
shows the QR — we detect that and return needs_login so G can ask the
user to scan once. After that it works forever via DOM.

Registered as the `whatsapp_send` tool. The orchestrator routes
"message X on whatsapp" here instead of the vision engine.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from .registry import Tool, register
from . import connections as _conn


_WA_URL = "https://web.whatsapp.com"

# Selectors verified against the LIVE WhatsApp Web DOM (2026-06). The
# search box is now an <input> (was a contenteditable div); the message
# box is still contenteditable but its aria-label includes the contact
# name ("Type a message to <X>"). Multiple fallbacks per role so a future
# redesign degrades gracefully.
_SEARCH_SELECTORS = [
    'input[aria-label="Search or start a new chat"]',
    '[aria-label="Search or start a new chat"]',
    'div[contenteditable="true"][data-tab="3"]',          # legacy
    '[aria-label="Search input textbox"]',                 # legacy
    '#side [contenteditable="true"]',
    '#side input',
]
_MSGBOX_SELECTORS = [
    'div[contenteditable="true"][aria-label^="Type a message"]',
    'div[contenteditable="true"][data-tab="10"]',
    'footer div[contenteditable="true"]',
    'div[aria-label="Type a message"]',                    # legacy exact
]
_LOGGED_IN_ANY = [
    '#side',
    'input[aria-label="Search or start a new chat"]',
    'div[aria-label="Chat list"]',
]
_LOGIN_WALL_ANY = [
    'canvas[aria-label*="Scan"]', 'div[data-ref]',
    'a[href*="whatsapp.com/download"]',
]


def _first_visible(page, selectors: List[str], timeout_ms: int = 1500):
    """Return the first selector locator that's visible, else None."""
    for sel in selectors:
        try:
            loc = page.locator(sel).first
            loc.wait_for(state="visible", timeout=timeout_ms)
            return loc
        except Exception:
            continue
    return None


def _detect_login(page, total_wait_s: float = 20.0) -> str:
    """Poll until WhatsApp shows the chat UI (logged_in) or the QR wall
    (needs_login). Returns 'logged_in' | 'needs_login' | 'unknown'."""
    deadline = time.monotonic() + total_wait_s
    while time.monotonic() < deadline:
        for sel in _LOGGED_IN_ANY:
            try:
                if page.locator(sel).first.is_visible():
                    return "logged_in"
            except Exception:
                pass
        for sel in _LOGIN_WALL_ANY:
            try:
                if page.locator(sel).first.is_visible():
                    return "needs_login"
            except Exception:
                pass
        time.sleep(0.5)
    return "unknown"


def _whatsapp_send_on_worker(w, contact: str, message: str) -> Dict[str, Any]:
    """Runs on the browser worker thread. Drives WhatsApp Web by DOM.
    Returns a structured dict the tool handler shapes into an envelope."""
    from .tools_browser import _bring_up_on_worker

    # Dedicated profile (profile_folder=None) — the persistent one the
    # user logs into once. Real everyday profile can't be CDP-driven on
    # Chrome 136+, so we don't even try here.
    page = _bring_up_on_worker(w)
    try:
        if (page.url or "").startswith("https://web.whatsapp.com"):
            pass
        else:
            page.goto(_WA_URL, wait_until="domcontentloaded", timeout=30_000)
    except Exception as exc:
        return {"ok": False, "needs_login": False,
                "error": f"couldn't open WhatsApp Web: {exc}"}

    state = _detect_login(page)
    if state == "needs_login":
        return {"ok": False, "needs_login": True,
                "error": "WhatsApp Web not logged in (QR shown)"}
    if state != "logged_in":
        return {"ok": False, "needs_login": True,
                "error": "couldn't confirm WhatsApp is logged in"}

    # 1. Search the contact. The search box is an <input> now, so set
    # the value directly (fill works on input AND contenteditable in
    # Playwright); fall back to click+type if fill is rejected.
    search = _first_visible(page, _SEARCH_SELECTORS, timeout_ms=8000)
    if search is None:
        return {"ok": False, "needs_login": False,
                "error": "WhatsApp search box not found (DOM changed?)"}
    try:
        search.click()
        try:
            search.fill("")
            search.fill(contact)
        except Exception:
            page.keyboard.press("Control+A")
            page.keyboard.type(contact, delay=20)
        time.sleep(2.0)  # let results filter
    except Exception as exc:
        return {"ok": False, "needs_login": False,
                "error": f"couldn't type contact: {exc}"}

    # 2. Open the chat. Click the matching result row in the chat-list
    # pane, else press Enter (opens the top result — verified).
    opened = False
    for sel in (f'#pane-side span[title="{contact}"]',
                f'span[title="{contact}"]',
                f'#pane-side span[title*="{contact}"]'):
        try:
            loc = page.locator(sel).first
            loc.wait_for(state="visible", timeout=3500)
            loc.click()
            opened = True
            break
        except Exception:
            continue
    if not opened:
        try:
            page.keyboard.press("Enter")  # opens top search result
            opened = True
        except Exception:
            pass
    if not opened:
        return {"ok": False, "needs_login": False,
                "error": f"contact {contact!r} not found in WhatsApp"}
    time.sleep(1.5)

    # 3. Type the message into the (contenteditable) message box.
    msgbox = _first_visible(page, _MSGBOX_SELECTORS, timeout_ms=8000)
    if msgbox is None:
        return {"ok": False, "needs_login": False,
                "error": "message box not found — chat may not have opened"}
    try:
        msgbox.click()
        page.keyboard.type(message, delay=10)
        time.sleep(0.4)
    except Exception as exc:
        return {"ok": False, "needs_login": False,
                "error": f"couldn't type message: {exc}"}

    # 4. Send (Enter) and VERIFY the outgoing bubble shows the message.
    try:
        page.keyboard.press("Enter")
        time.sleep(1.2)
    except Exception as exc:
        return {"ok": False, "needs_login": False,
                "error": f"couldn't press send: {exc}"}

    # Verify by reading the conversation rows (WhatsApp dropped the old
    # .message-out class — messages are now #main div[role="row"]). The
    # sent row renders a beat after Enter, so retry a few times. Match on
    # an alphanumeric-only slice so emoji / punctuation can't break it.
    def _alnum(s: str) -> str:
        return "".join(ch for ch in s.lower() if ch.isalnum())

    needle = _alnum(message)[:24]
    verified = False
    for _attempt in range(5):
        try:
            rows = page.locator('#main div[role="row"]')
            n = rows.count()
            for i in range(max(0, n - 5), n):
                try:
                    t = _alnum(rows.nth(i).inner_text(timeout=1200) or "")
                except Exception:
                    continue
                if needle and needle in t:
                    verified = True
                    break
        except Exception:
            pass
        if verified:
            break
        time.sleep(0.8)

    return {
        "ok": True, "needs_login": False, "verified": verified,
        "contact": contact, "message": message,
    }


def _handle(args: Dict[str, Any]) -> Dict[str, Any]:
    contact = (args.get("contact") or args.get("to") or args.get("name") or "").strip()
    message = (args.get("message") or args.get("text") or args.get("body") or "").strip()
    if not contact or not message:
        return {"success": False, "result": None,
                "error": "whatsapp_send needs 'contact' and 'message'",
                "summary": None}

    try:
        from .tools_browser import _get_worker
        worker = _get_worker()
    except Exception as exc:
        return {"success": False, "result": None,
                "error": f"browser worker unavailable: {exc}",
                "summary": None}

    try:
        res = worker.call(_whatsapp_send_on_worker, contact, message)
    except Exception as exc:
        return {"success": False, "result": None,
                "error": f"whatsapp flow error: {exc}", "summary": None}

    if res.get("needs_login"):
        _conn.set_status("whatsapp", "pending")
        return {
            "success": False,
            "result": {"needs_login": True},
            "error": "whatsapp_not_logged_in",
            # This IS spoken — it's an honest, actionable ask, not a failure.
            "summary": ("WhatsApp isn't logged into my browser yet. Scan the "
                        "QR in the Chrome window I just opened — one time — "
                        "then ask me again and I'll send it every time after."),
        }
    if not res.get("ok"):
        return {"success": False, "result": res,
                "error": res.get("error") or "whatsapp send failed",
                "summary": None}

    _conn.set_status("whatsapp", "connected")
    _conn.record_use("whatsapp")
    if res.get("verified"):
        summary = f"Sent to {contact} on WhatsApp: \"{message}\"."
    else:
        summary = (f"Typed and sent to {contact} on WhatsApp — couldn't "
                   f"100% confirm the bubble, give it a glance.")
    return {"success": True, "result": res, "error": None, "summary": summary}


def register_whatsapp_tool() -> None:
    register(Tool(
        name="whatsapp_send",
        description=(
            "Send a WhatsApp message RELIABLY via the real web DOM (not "
            "vision). Use this for ANY 'message/text/whatsapp X saying Y' "
            "request — it's exact and self-verifying. Drives G's dedicated "
            "Chrome profile; if WhatsApp isn't logged in there yet it asks "
            "the user to scan the QR once, then works forever. Prefer this "
            "over browser/visual_control for WhatsApp."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "contact": {"type": "string",
                            "description": "Contact/chat name as it appears in WhatsApp."},
                "message": {"type": "string",
                            "description": "The exact message text to send."},
            },
            "required": ["contact", "message"],
        },
        handler=_handle,
        post_process=False,
    ))
