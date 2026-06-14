"""agentic/session_context.py — cross-turn awareness for the agentic loop.

The orchestrator runs every turn STATELESS: orchestrate(goal) gets only
the goal string, with no idea what G did 30 seconds ago or what is
actually on the screen right now. That blind spot is what produced the
"open WhatsApp → then message Shiv spawns a SECOND browser" bug: turn 2
never knew turn 1 had already opened WhatsApp.

This module gives the planner two signals it never had:

  1. RECENT ACTIONS — the last few agentic turns this session: the goal,
     the tool that ran, the key args (profile / url / app), and the
     result. So "message shiv" sees "12s ago: opened WhatsApp Web in
     Chrome profile 'Nirav'" and reuses it instead of starting over.

  2. OPEN WINDOWS — the visible top-level windows on the desktop RIGHT
     NOW (titles like "WhatsApp - Google Chrome"). This is G "seeing
     what's on the screen" without any LLM cost — a plain Win32 window
     enumeration.

Both are rendered by `context_block()` and injected into the REASON
prompt next to the task-memory / ledger blocks. Everything here is
best-effort: any failure returns empty so a context hiccup can never
break a turn.
"""
from __future__ import annotations

import time
import threading
from collections import deque
from typing import Any, Deque, Dict, List, Optional


# ── Recent-actions ring (this process / session) ────────────────
# Kept in memory only — it's "what happened THIS session", not
# long-term knowledge (that's task_memory.py). Capped so the prompt
# block stays small.
_MAX_RECENT = 8
_recent: Deque[Dict[str, Any]] = deque(maxlen=_MAX_RECENT)
_lock = threading.Lock()


def _short(v: Any, n: int = 80) -> str:
    s = str(v if v is not None else "")
    s = " ".join(s.split())
    return s if len(s) <= n else s[: n - 1] + "…"


def _summarize_winning_steps(history: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Pull the most informative successful step out of a run's history
    so the recent-actions entry carries the concrete app/profile/url —
    the stuff the next turn needs to decide 'is it already open?'."""
    tool = None
    profile = None
    url = None
    last_summary = None
    for s in history or []:
        if not isinstance(s, dict):
            continue
        if s.get("summary"):
            last_summary = s["summary"]
        if not s.get("success"):
            continue
        args = s.get("args") or {}
        t = s.get("tool")
        if t in ("chrome_profile", "browser", "visual_control"):
            tool = t
            profile = profile or args.get("profile_name") or args.get("profile")
            url = url or args.get("url") or args.get("starting_url")
        elif t and tool is None:
            tool = t
    return {
        "tool": tool,
        "profile": profile,
        "url": url,
        "summary": last_summary,
    }


def record_turn(goal: str,
                envelope: Optional[Dict[str, Any]],
                history: Optional[List[Dict[str, Any]]] = None) -> None:
    """Append one completed agentic turn to the session ring.

    Called by the orchestrator right before it returns. Safe to call
    with a failed envelope — a failed turn is still context ('I tried
    to X and it didn't land')."""
    try:
        env = envelope or {}
        info = _summarize_winning_steps(history or [])
        entry = {
            "ts": time.time(),
            "goal": _short(goal, 120),
            "tool": info["tool"] or env.get("tool"),
            "profile": info["profile"],
            "url": info["url"],
            "success": bool(env.get("success")),
            "summary": _short(info["summary"] or env.get("summary") or "", 110),
        }
        with _lock:
            _recent.append(entry)
    except Exception as exc:
        print(f"[SessionCtx] record_turn failed (non-fatal): {exc!r}")


def _recent_block() -> str:
    with _lock:
        items = list(_recent)
    if not items:
        return ""
    now = time.time()
    lines = ["RECENT ACTIONS THIS SESSION (most recent last — REUSE what's "
             "already open instead of starting over):"]
    for e in items:
        ago = max(0, int(now - e["ts"]))
        ago_str = f"{ago}s ago" if ago < 90 else f"{ago // 60}m ago"
        bits = [f"\"{e['goal']}\""]
        if e.get("tool"):
            bits.append(f"via {e['tool']}")
        if e.get("profile"):
            bits.append(f"profile={e['profile']!r}")
        if e.get("url"):
            bits.append(f"url={_short(e['url'], 50)!r}")
        status = "ok" if e.get("success") else "failed"
        tail = f" — {e['summary']}" if e.get("summary") else ""
        lines.append(f"  • {ago_str}: {' '.join(bits)} [{status}]{tail}")
    return "\n".join(lines)


# ── Open-window enumeration (screen awareness) ──────────────────
# Win32 EnumWindows: visible top-level windows with a non-empty title.
# Microseconds, no daemon, always available (pywin32 is a hard dep).
# Cached briefly so calling it on every REASON step is free.
_WIN_CACHE: Dict[str, Any] = {"ts": 0.0, "titles": []}
_WIN_CACHE_TTL = 1.0  # seconds

# Window titles that are pure desktop chrome / noise — never useful to
# the planner, so we drop them to keep the block signal-dense.
_WIN_TITLE_NOISE = {
    "program manager", "windows input experience", "settings",
    "microsoft text input application", "default ime", "g",
}


def open_windows(limit: int = 12) -> List[str]:
    """Visible top-level window titles, most relevant first (longest /
    most descriptive titles tend to be real app windows). Cached for
    ~1s. Returns [] on any failure."""
    now = time.time()
    if now - _WIN_CACHE["ts"] < _WIN_CACHE_TTL and _WIN_CACHE["titles"]:
        return _WIN_CACHE["titles"][:limit]
    titles: List[str] = []
    try:
        import win32gui  # from pywin32

        def _cb(hwnd, _acc):
            if not win32gui.IsWindowVisible(hwnd):
                return
            title = win32gui.GetWindowText(hwnd) or ""
            title = title.strip()
            if not title:
                return
            if title.lower() in _WIN_TITLE_NOISE:
                return
            titles.append(title)

        win32gui.EnumWindows(_cb, None)
    except Exception as exc:
        print(f"[SessionCtx] open_windows failed (non-fatal): {exc!r}")
        return []
    # De-dup, preserve order.
    seen = set()
    uniq = []
    for t in titles:
        if t not in seen:
            seen.add(t)
            uniq.append(t)
    _WIN_CACHE["ts"] = now
    _WIN_CACHE["titles"] = uniq
    return uniq[:limit]


def _windows_block() -> str:
    titles = open_windows()
    if not titles:
        return ""
    lines = ["OPEN WINDOWS RIGHT NOW (what's actually on screen — if the "
             "target app/page is already here, act on IT with visual_control; "
             "do NOT launch a new browser/profile):"]
    for t in titles:
        lines.append(f"  • {_short(t, 90)}")
    return "\n".join(lines)


def context_block() -> str:
    """The combined RECENT ACTIONS + OPEN WINDOWS block for the REASON
    prompt. Empty string when there's nothing to report."""
    parts = [b for b in (_recent_block(), _windows_block()) if b]
    if not parts:
        return ""
    return "\n\n".join(parts) + "\n\n"


def clear() -> None:
    """Reset session memory (e.g. for tests)."""
    with _lock:
        _recent.clear()
    _WIN_CACHE["ts"] = 0.0
    _WIN_CACHE["titles"] = []
