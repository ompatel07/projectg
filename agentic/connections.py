"""agentic/connections.py — login-once web service registry (OpenClaw-style).

Modern Chrome (136+) blocks remote-debugging on the user's everyday
profile, so reliable web automation runs in G's OWN dedicated Chrome
profile (CuaProfile). The user signs into each service THERE once; the
login persists in that profile forever. This module tracks which
services are connected so G knows when it can act directly vs when it
must ask the user to do the one-time login.

State lives in g_workspace/connections.json:
  {
    "whatsapp": {
        "service": "whatsapp", "label": "WhatsApp",
        "url": "https://web.whatsapp.com",
        "status": "connected" | "pending" | "unknown",
        "connected_at_ms": 0, "last_used_ms": 0
    }, ...
  }

The UI's Connections page reads/writes through the bridge; the agentic
layer reads is_connected()/record_use() while driving tasks.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

_FILE = Path(__file__).resolve().parent.parent / "g_workspace" / "connections.json"
_LOCK = threading.Lock()


# ── Known-service catalog ───────────────────────────────────────
# Each entry: url to open for login + a DOM signal that proves the user
# is logged IN (any of logged_in_any visible) vs the login wall
# (login_wall_any visible). Selectors are deliberately broad / multiple
# so a WhatsApp/Gmail redesign doesn't silently break detection.
CATALOG: Dict[str, Dict[str, Any]] = {
    "whatsapp": {
        "label": "WhatsApp",
        "url": "https://web.whatsapp.com",
        "logged_in_any": [
            '#side',
            'input[aria-label="Search or start a new chat"]',
            'div[aria-label="Chat list"]',
        ],
        "login_wall_any": [
            'canvas[aria-label*="Scan"]',
            'div[data-ref]',
            'a[href*="whatsapp.com/download"]',
        ],
    },
    "gmail": {
        "label": "Gmail",
        "url": "https://mail.google.com/mail/u/0/",
        "logged_in_any": [
            'div[role="navigation"] [gh="cm"]',
            'div[gh="tm"]',
            'a[aria-label*="Compose"]',
        ],
        "login_wall_any": [
            'input[type="email"]',
            'input[type="password"]',
        ],
    },
    "x": {
        "label": "X / Twitter",
        "url": "https://x.com/home",
        "logged_in_any": [
            'a[data-testid="SideNav_NewTweet_Button"]',
            'div[data-testid="primaryColumn"]',
        ],
        "login_wall_any": [
            'a[href="/login"]',
            'a[data-testid="loginButton"]',
        ],
    },
    "linkedin": {
        "label": "LinkedIn",
        "url": "https://www.linkedin.com/feed/",
        "logged_in_any": ['div.feed-identity-module', 'input.search-global-typeahead__input'],
        "login_wall_any": ['input[name="session_key"]', 'a[href*="/login"]'],
    },
    "instagram": {
        "label": "Instagram",
        "url": "https://www.instagram.com/",
        "logged_in_any": ['svg[aria-label="Home"]', 'a[href="/direct/inbox/"]'],
        "login_wall_any": ['input[name="username"]', 'input[name="password"]'],
    },
    "youtube": {
        "label": "YouTube",
        "url": "https://www.youtube.com/",
        "logged_in_any": ['button#avatar-btn', 'img#img.yt-img-shadow'],
        "login_wall_any": ['a[aria-label="Sign in"]', 'ytd-button-renderer a[href*="accounts.google"]'],
    },
    "reddit": {
        "label": "Reddit",
        "url": "https://www.reddit.com/",
        "logged_in_any": ['#expand-user-drawer-button', 'a[href*="/user/"]'],
        "login_wall_any": ['a[href*="/login"]', 'span:has-text("Log In")'],
    },
    "github": {
        "label": "GitHub",
        "url": "https://github.com/",
        "logged_in_any": ['img.avatar', 'summary[aria-label*="View profile"]'],
        "login_wall_any": ['a[href="/login"]', 'input[name="login"]'],
    },
    "chatgpt": {
        "label": "ChatGPT",
        "url": "https://chatgpt.com/",
        "logged_in_any": ['button[data-testid="profile-button"]', 'textarea#prompt-textarea', 'div#prompt-textarea'],
        "login_wall_any": ['button:has-text("Log in")', 'a[href*="auth.openai.com"]'],
    },
    "slack": {
        "label": "Slack",
        "url": "https://app.slack.com/client",
        "logged_in_any": ['div.p-workspace__primary_view', 'div[data-qa="message_input"]'],
        "login_wall_any": ['input#email', 'a[href*="/signin"]'],
    },
    "notion": {
        "label": "Notion",
        "url": "https://www.notion.so/",
        "logged_in_any": ['div.notion-sidebar', 'div.notion-frame'],
        "login_wall_any": ['input[type="email"]', 'div:has-text("Log in")'],
    },
}


def _norm(service: str) -> str:
    s = (service or "").strip().lower()
    aliases = {
        "whatsapp web": "whatsapp", "wa": "whatsapp",
        "google mail": "gmail", "mail": "gmail",
        "twitter": "x", "x.com": "x",
    }
    return aliases.get(s, s)


def catalog_entry(service: str) -> Optional[Dict[str, Any]]:
    return CATALOG.get(_norm(service))


# ── Persistence ─────────────────────────────────────────────────
def _load() -> Dict[str, Any]:
    try:
        with open(_FILE, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save(data: Dict[str, Any]) -> None:
    try:
        _FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
    except Exception as exc:
        print(f"[Connections] save failed: {exc}")


# ── Public API ──────────────────────────────────────────────────
def get(service: str) -> Dict[str, Any]:
    svc = _norm(service)
    with _LOCK:
        data = _load()
    entry = data.get(svc) or {}
    cat = CATALOG.get(svc) or {}
    return {
        "service": svc,
        "label": entry.get("label") or cat.get("label") or svc.title(),
        "url": entry.get("url") or cat.get("url") or "",
        "status": entry.get("status") or "unknown",
        "connected_at_ms": entry.get("connected_at_ms", 0),
        "last_used_ms": entry.get("last_used_ms", 0),
        "known": svc in CATALOG,
    }


def is_connected(service: str) -> bool:
    return get(service).get("status") == "connected"


def set_status(service: str, status: str) -> None:
    """status in {'connected','pending','unknown','disconnected'}."""
    svc = _norm(service)
    cat = CATALOG.get(svc) or {}
    now = int(time.time() * 1000)
    with _LOCK:
        data = _load()
        entry = data.get(svc) or {}
        entry.update({
            "service": svc,
            "label": entry.get("label") or cat.get("label") or svc.title(),
            "url": entry.get("url") or cat.get("url") or "",
            "status": status,
        })
        if status == "connected":
            entry["connected_at_ms"] = now
        data[svc] = entry
        _save(data)
    print(f"[Connections] {svc} -> {status}")


def record_use(service: str) -> None:
    svc = _norm(service)
    with _LOCK:
        data = _load()
        if svc in data:
            data[svc]["last_used_ms"] = int(time.time() * 1000)
            _save(data)


def remove(service: str) -> None:
    svc = _norm(service)
    with _LOCK:
        data = _load()
        if svc in data:
            del data[svc]
            _save(data)


def add_custom(label: str, url: str) -> Dict[str, Any]:
    """Register a custom (non-catalog) web service so the user can connect
    ANY site, not just the built-ins. Keyed by a slug of the label."""
    label = (label or "").strip()
    url = (url or "").strip()
    if not url:
        return {"ok": False, "error": "url required"}
    if not url.startswith(("http://", "https://")):
        url = "https://" + url
    if not label:
        # Derive a label from the host.
        try:
            host = url.split("//", 1)[1].split("/", 1)[0]
            label = host.replace("www.", "").split(".")[0].title()
        except Exception:
            label = url
    svc = _norm(label)
    with _LOCK:
        data = _load()
        entry = data.get(svc) or {}
        entry.update({"service": svc, "label": label, "url": url,
                      "status": entry.get("status") or "unknown"})
        data[svc] = entry
        _save(data)
    return {"ok": True, "service": svc, "label": label, "url": url}


def open_login(service: str) -> Dict[str, Any]:
    """Open G's dedicated automation Chrome to a service's login page so
    the user can sign in ONCE. The login persists in that profile, so all
    future automation on that service works via DOM. Marks the service
    'pending'. Returns {ok, url, error}."""
    svc = _norm(service)
    cat = CATALOG.get(svc)
    url = (cat or {}).get("url")
    if not url:
        # Custom service — look up its saved URL.
        with _LOCK:
            saved = _load().get(svc) or {}
        url = saved.get("url")
    if not url:
        return {"ok": False, "error": f"unknown service {service!r}"}
    try:
        import os
        import subprocess
        from .tools_browser import _find_chrome_exe, _PROFILE_DIR_CUA
        chrome = _find_chrome_exe()
        if not chrome:
            return {"ok": False, "error": "chrome.exe not found"}
        os.makedirs(_PROFILE_DIR_CUA, exist_ok=True)
        flags = 0
        if hasattr(subprocess, "DETACHED_PROCESS"):
            flags = subprocess.DETACHED_PROCESS  # type: ignore[attr-defined]
        subprocess.Popen(
            [chrome, f"--user-data-dir={_PROFILE_DIR_CUA}",
             "--no-first-run", "--no-default-browser-check", url],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, creationflags=flags, close_fds=True,
        )
        set_status(svc, "pending")
        return {"ok": True, "url": url, "error": None}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def list_all() -> List[Dict[str, Any]]:
    """All catalog services merged with saved state — so the UI shows
    every connectable service plus its current status."""
    with _LOCK:
        data = _load()
    out: List[Dict[str, Any]] = []
    for svc, cat in CATALOG.items():
        entry = data.get(svc) or {}
        out.append({
            "service": svc,
            "label": cat.get("label", svc.title()),
            "url": cat.get("url", ""),
            "status": entry.get("status") or "unknown",
            "connected_at_ms": entry.get("connected_at_ms", 0),
            "last_used_ms": entry.get("last_used_ms", 0),
            "known": True,
        })
    # Include any saved non-catalog services too (custom skills).
    for svc, entry in data.items():
        if svc not in CATALOG:
            out.append({
                "service": svc,
                "label": entry.get("label", svc.title()),
                "url": entry.get("url", ""),
                "status": entry.get("status") or "unknown",
                "connected_at_ms": entry.get("connected_at_ms", 0),
                "last_used_ms": entry.get("last_used_ms", 0),
                "known": False,
            })
    out.sort(key=lambda e: (e["status"] != "connected", e["label"].lower()))
    return out
