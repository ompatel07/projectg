"""
agentic/tools_browser.py — Playwright browser tool, CDP via dedicated profile.

We launch a SEPARATE Chrome user-data-dir for automation (not the
user's main profile). Chrome's same-profile singleton merge — the
behavior that made our previous --user-data-dir=<main profile>
launches silently fold into the running Chrome and drop our debug
flag — does not apply when the data dir is different. The dedicated
profile lets us launch Chrome with --remote-debugging-port=9222
reliably while the user's main Chrome is still running and untouched.

The trade-off is one-time auth cost: the dedicated profile starts
empty, so the first time G opens WhatsApp Web the user scans the QR
on their phone (Linked Devices → Link a Device), and the first time
G opens Gmail the user signs in. After that the cookies persist in
this profile across launches forever — it's just a Chrome profile
that lives in a different folder. Standard Playwright+CDP pattern on
Windows.

== Connection path order ==

  1. CDP attach (preferred):
     connect_over_cdp("http://localhost:9222"). Works on every G
     invocation after the first one in a session — the Chrome we
     launched in step 2 is still running with the debug port open.
  2. Launch + CDP:
     Spawn chrome.exe with --remote-debugging-port=9222 and
     --user-data-dir=<CuaProfile>. Because the data dir is dedicated
     to automation, Chrome cannot merge into the user's running
     instance — it starts fresh with the debug port. Port opens
     reliably.
  3. Persistent-context fallback (opt-in via env var):
     Playwright's bundled Chromium at a separate profile dir. Same
     auth tradeoff as path 2 but uses Playwright's Chromium build
     instead of the user's real Chrome — used only when the user
     explicitly opts in (AGENTIC_BROWSER_ALLOW_PERSISTENT=1) and CDP
     paths have failed (e.g., Chrome policy disables remote debugging).

== Tool surface ==

ONE tool, ONE register line. Single-op style with an `operation`
field. The model picks one operation per call. The orchestrator can
call the tool multiple times to compose a workflow (navigate, then
click, then type, then press), OR pass a `steps` array for one-shot
multi-step execution.

Operations:
  - navigate(url)               — page.goto
  - click(selector | text)      — click by CSS selector or visible text
  - type(selector, text)        — fill an input
  - press(key)                  — keyboard.press (Enter, Tab, Escape, …)
  - read(selector?)             — inner_text of selector or body
  - wait_for(selector)          — wait until selector visible
  - get_state()                 — current URL + title + visible-text head

Guardrails:
  - CONTROL_ENABLED gate.
  - Every operation logs to stdout AND the session log: URL, selector,
    text typed, key pressed.
  - Send/submit actions (press Enter on a form, click [type=submit]) get
    an explicit [Browser:SEND] tag for audit.
  - Per-op timeout default 15s; callers can override via timeout_ms.

== Why CDP over a clean persistent profile ==

The persistent-context fallback works mechanically but the user has
to re-authenticate to every site they care about (WhatsApp Web QR,
Google OAuth, etc.). CDP attach to the user's real Chrome bypasses
all of that — their existing browser session IS the browser G drives.
"""

from __future__ import annotations

import hashlib
import os
import queue
import socket
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional

from .registry import Tool, register


# ── Constants ────────────────────────────────────────────────
_CDP_HOST     = "127.0.0.1"
_CDP_PORT     = 9222
_CDP_URL      = f"http://{_CDP_HOST}:{_CDP_PORT}"

# Dedicated Chrome profile for automation. Lives alongside the user's
# main "User Data" but in a separate folder, so Chrome's same-profile
# singleton merge cannot fire — our launch never folds into the user's
# running Chrome. Empty on first run; persists logins after the user
# signs in once. Was %LOCALAPPDATA%\Google\Chrome\User Data (the user's
# real profile) until 2026-05-30, but that hit Chrome's merge-and-drop-
# the-debug-flag behavior on every launch where the user had Chrome
# open. Dedicated profile is the standard Playwright+CDP pattern.
_PROFILE_DIR_CUA      = os.path.expandvars(
    r"%LOCALAPPDATA%\Google\Chrome\CuaProfile"
)
_PROFILE_DIR_FALLBACK = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "g_workspace", "playwright_profile",
)

_DEFAULT_TIMEOUT_MS  = 15_000
_NAVIGATE_TIMEOUT_MS = 30_000

# Opt-in flag for the persistent-Chromium fallback. Off by default
# because if we silently fall back, the user opens a Chromium with
# nothing logged in — looks like the tool succeeded but they see the
# WhatsApp QR / a Gmail signin page. Better to abort loudly and tell
# them to close Chrome. Set AGENTIC_BROWSER_ALLOW_PERSISTENT=1 to
# allow the fallback (useful for dev / tests / first-run sign-ins).
_ALLOW_PERSISTENT = bool(int(
    os.environ.get("AGENTIC_BROWSER_ALLOW_PERSISTENT", "0") or "0"
))


# ── Guards / logging ─────────────────────────────────────────
def _control_enabled() -> bool:
    try:
        from config import CONTROL_ENABLED
        return bool(CONTROL_ENABLED)
    except Exception:
        return False


def _log(line: str, *, send: bool = False) -> None:
    """Print + append to session log. `send=True` flags submit / send
    actions with [Browser:SEND] so they're easy to audit."""
    tag = "[Browser:SEND]" if send else "[Browser]"
    print(f"{tag} {line}", flush=True)
    sess = os.environ.get("PROJECT_G_SESSION_LOG")
    if not sess:
        return
    try:
        with open(sess, "a", encoding="utf-8", errors="replace") as f:
            f.write(f"{tag} {line}\n")
    except Exception:
        pass


# ── CDP probing + Chrome launch ──────────────────────────────
def _port_open(host: str, port: int, timeout_s: float = 1.0) -> bool:
    """True if a TCP connect to (host, port) succeeds inside
    timeout_s. We use this to detect whether Chrome's debug port is
    live before paying for a Playwright connect_over_cdp call."""
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return True
    except Exception:
        return False


def _find_chrome_exe() -> Optional[str]:
    """Locate chrome.exe. Standard install layouts in priority order.
    Returns the first path that exists; None if Chrome isn't found."""
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        os.path.expandvars(
            r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe"
        ),
    ]
    for p in candidates:
        if os.path.isfile(p):
            return p
    return None


def _launch_chrome_with_debug_port() -> tuple[bool, str]:
    """Spawn chrome.exe with the debug port + the DEDICATED Cua profile
    dir (not the user's main one — that would merge into the running
    Chrome and drop our flag). Returns (launched, diag). Doesn't WAIT
    for the port to come up — caller polls afterwards.

    We ensure the profile dir exists before launch; Chrome creates the
    profile structure (Default subfolder, prefs, etc.) on first run."""
    chrome_exe = _find_chrome_exe()
    if not chrome_exe:
        return False, "chrome.exe not found in standard locations"
    try:
        os.makedirs(_PROFILE_DIR_CUA, exist_ok=True)
    except Exception as exc:
        return False, (f"could not create profile dir {_PROFILE_DIR_CUA!r}: "
                       f"{exc.__class__.__name__}: {exc}")
    args = [
        chrome_exe,
        f"--remote-debugging-port={_CDP_PORT}",
        f"--user-data-dir={_PROFILE_DIR_CUA}",
        "--no-first-run",
        "--no-default-browser-check",
    ]
    creationflags = 0
    if sys.platform == "win32":
        DETACHED_PROCESS         = 0x00000008
        CREATE_NEW_PROCESS_GROUP = 0x00000200
        creationflags = DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
    try:
        subprocess.Popen(
            args,
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creationflags, close_fds=True,
        )
        return True, (f"spawned {os.path.basename(chrome_exe)} with "
                      f"dedicated profile at {_PROFILE_DIR_CUA!r}")
    except Exception as exc:
        return False, f"Popen raised: {exc.__class__.__name__}: {exc}"


# ── Real user-profile driving (opt-in via profile_name) ──────────
# The CuaProfile above is isolated — it has NONE of the user's Google
# logins. When the user says "send mail FROM Nirav's account", G must
# drive the REAL Chrome profile that's actually signed into that
# account. This block launches the user's real "User Data" dir with
# --profile-directory=<folder> + the debug port.
#
# Chrome's singleton is keyed on user-data-dir: if ANY Chrome window
# is already open on the real "User Data" dir, a new launch merges
# into it and drops our debug flag (the bug that birthed CuaProfile).
# So real-profile mode must first ensure no Chrome owns that dir. We
# do that by closing Chrome and relaunching with session-restore, so
# the user's tabs come back AND the debug port opens. Gated to only
# fire when profile_name is explicitly requested.
_REAL_USER_DATA_DIR = os.path.expandvars(
    r"%LOCALAPPDATA%\Google\Chrome\User Data"
)


def _resolve_real_profile(profile_name: str) -> Optional[str]:
    """Map a human profile name ('nirav', 'om') to its real Chrome
    profile FOLDER ('Default', 'Profile 1') by reusing the matcher in
    tools_chrome_profile. Returns None when no profile matches."""
    name = (profile_name or "").strip()
    if not name:
        return None
    try:
        from .tools_chrome_profile import _discover_profiles, _match_profile
        profiles = _discover_profiles()
        match = _match_profile(name, profiles)
        if match:
            return match.get("folder")
    except Exception as exc:
        _log(f"real-profile resolve failed: {exc.__class__.__name__}: {exc}")
    return None


def _chrome_pids_on_real_dir() -> bool:
    """True if any chrome.exe process is currently running. We can't
    cheaply tell WHICH user-data-dir each owns, so any running Chrome
    is treated as a potential owner of the real User Data dir."""
    try:
        out = subprocess.run(
            ["tasklist", "/FI", "IMAGENAME eq chrome.exe", "/NH"],
            capture_output=True, text=True, timeout=8,
        )
        return "chrome.exe" in (out.stdout or "").lower()
    except Exception:
        return False


def _close_running_chrome() -> str:
    """Gracefully close all chrome.exe so we can relaunch the real
    profile with the debug port. Chrome's session-restore brings the
    user's tabs back on relaunch, so this is non-destructive in
    practice. Returns a short diag string."""
    try:
        subprocess.run(["taskkill", "/IM", "chrome.exe", "/F", "/T"],
                       capture_output=True, text=True, timeout=12)
        # Give Windows a moment to release the singleton lock file.
        for _ in range(20):
            if not _chrome_pids_on_real_dir():
                break
            time.sleep(0.25)
        return "closed running Chrome (session-restore will reopen tabs)"
    except Exception as exc:
        return f"taskkill failed: {exc.__class__.__name__}: {exc}"


def _launch_chrome_real_profile(profile_folder: str) -> tuple[bool, str]:
    """Launch the user's REAL Chrome profile with the debug port so G
    can drive the already-signed-in session. Returns (launched, diag)."""
    chrome_exe = _find_chrome_exe()
    if not chrome_exe:
        return False, "chrome.exe not found in standard locations"
    args = [
        chrome_exe,
        f"--remote-debugging-port={_CDP_PORT}",
        f"--user-data-dir={_REAL_USER_DATA_DIR}",
        f"--profile-directory={profile_folder}",
        "--restore-last-session",
        "--no-first-run",
        "--no-default-browser-check",
    ]
    creationflags = 0
    if sys.platform == "win32":
        DETACHED_PROCESS         = 0x00000008
        CREATE_NEW_PROCESS_GROUP = 0x00000200
        creationflags = DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
    try:
        subprocess.Popen(
            args,
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creationflags, close_fds=True,
        )
        return True, (f"spawned {os.path.basename(chrome_exe)} on REAL "
                      f"profile {profile_folder!r}")
    except Exception as exc:
        return False, f"Popen raised: {exc.__class__.__name__}: {exc}"


def _wait_for_port(timeout_s: float) -> bool:
    """Poll _port_open until it succeeds or timeout."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if _port_open(_CDP_HOST, _CDP_PORT, timeout_s=0.5):
            return True
        time.sleep(0.3)
    return False


# ── Worker thread (owns Playwright) ───────────────────────
# Playwright's sync_api is strictly thread-bound — the
# `sync_playwright()` instance you start can only be used from the
# thread that started it. G's voice loop hands work to a different
# thread per turn, so a naive module-level Playwright instance hit
# 'cannot switch to a different thread (which happens to have
# exited)' on the second turn. We isolate Playwright behind a
# dedicated worker thread: it owns the runtime + browser + page,
# accepts callables off a queue, runs them, returns the result. The
# handler thread blocks on a result queue but never touches Playwright
# objects directly — those never leave the worker.

class BrowserAbort(RuntimeError):
    """Raised by bring-up when CDP cannot be established AND the
    persistent fallback is disabled. The handler converts this to a
    success=False envelope with a voice line that tells the user how
    to fix it (close Chrome and retry)."""


class _BrowserWorker:
    def __init__(self) -> None:
        self._req_q: queue.Queue = queue.Queue()
        self._ready = threading.Event()
        self._init_error: Optional[Exception] = None   # set if _loop startup fails
        self._thread = threading.Thread(
            target=self._loop, name="agentic-browser-worker",
            daemon=True,
        )
        self._thread.start()
        # Per-worker state — only the worker thread touches these.
        self._pw     = None
        self._page   = None
        self._ctx    = None
        self._browser = None
        self._connection_path: Optional[str] = None
        # Which Chrome profile the live session is bound to. None =
        # the dedicated CuaProfile (default). A non-None value is the
        # real-profile folder (e.g. "Default", "Profile 1") the user
        # asked G to drive. When a new call requests a DIFFERENT
        # profile than the cached page, the page is torn down and a
        # fresh Chrome is launched for the requested profile.
        self._active_profile: Optional[str] = None

    # ── Public surface (callable from any thread) ────────────
    def call(self, fn: Callable, *args: Any, **kwargs: Any) -> Any:
        """Dispatch fn(worker, *args, **kwargs) onto the worker thread.
        Blocks the caller until the worker finishes; re-raises any
        exception fn raised."""
        if not self._ready.wait(timeout=15.0):
            raise RuntimeError(
                "browser worker failed to start within 15 s — "
                "is playwright installed? (pip install playwright)"
            )
        if self._init_error is not None:
            raise self._init_error
        result_q: queue.Queue = queue.Queue(maxsize=1)
        self._req_q.put((fn, args, kwargs, result_q))
        status, value = result_q.get()
        if status == "ok":
            return value
        raise value

    @property
    def connection_path(self) -> Optional[str]:
        return self._connection_path

    # ── Worker loop (runs on the worker thread) ──────────────
    def _loop(self) -> None:
        try:
            from playwright.sync_api import sync_playwright
            self._pw = sync_playwright().start()
        except Exception as exc:
            _log(f"worker init FAILED: {exc.__class__.__name__}: {exc}")
            self._init_error = exc
            self._ready.set()   # unblock call() so it can surface the error
            return
        self._ready.set()
        while True:
            req = self._req_q.get()
            if req is None:
                break
            fn, args, kwargs, result_q = req
            try:
                value = fn(self, *args, **kwargs)
                result_q.put(("ok", value))
            except Exception as exc:
                result_q.put(("err", exc))


# Singleton worker — lazy-created so the import doesn't fork a thread
# in environments that don't need the browser (e.g. unit tests).
_WORKER: Optional[_BrowserWorker] = None
_WORKER_LOCK = threading.Lock()


def _get_worker() -> _BrowserWorker:
    global _WORKER
    with _WORKER_LOCK:
        if _WORKER is None:
            _WORKER = _BrowserWorker()
        return _WORKER


# ── Worker-thread functions (run via worker.call) ─────────
# These functions are invoked ONLY by the worker thread. They take a
# _BrowserWorker as first arg so they can stash/retrieve the page +
# Playwright instance on the worker, not in module globals.

def _bring_up_real_profile(w: _BrowserWorker, profile_folder: str):
    """Establish a CDP session against the user's REAL Chrome profile.

    Returns a live Page bound to `profile_folder`, or raises
    BrowserAbort with an actionable voice line. Handles Chrome's
    user-data-dir singleton: if the debug port isn't already open and
    Chrome is running on the real dir, it closes Chrome and relaunches
    the requested profile WITH the port (session-restore reopens the
    user's tabs).
    """
    def _connect_and_bind(path_label: str):
        browser = w._pw.chromium.connect_over_cdp(_CDP_URL, timeout=10_000)
        ctx = (browser.contexts[0] if browser.contexts
               else browser.new_context())
        page = (ctx.pages[0] if ctx.pages else ctx.new_page())
        page.set_default_timeout(_DEFAULT_TIMEOUT_MS)
        w._browser = browser
        w._ctx = ctx
        w._page = page
        w._connection_path = path_label
        w._active_profile = profile_folder
        return page

    # If a debug Chrome is already live, attach to it. We assume a
    # port we opened earlier for this same profile (the worker resets
    # the session on profile switch, so a stale CuaProfile port won't
    # be reused for a real-profile request).
    if _port_open(_CDP_HOST, _CDP_PORT, timeout_s=1.0):
        try:
            _log(f"real-profile CDP attach on {_CDP_URL} "
                 f"(profile {profile_folder!r})")
            return _connect_and_bind("cdp_real_attached")
        except Exception as exc:
            _log(f"real-profile attach failed: "
                 f"{exc.__class__.__name__}: {exc}")

    # Port not open. If Chrome is running on the real User Data dir,
    # the singleton would swallow our debug flag — close it first.
    if _chrome_pids_on_real_dir():
        _log(f"Chrome running — closing to free the real User Data dir "
             f"so {profile_folder!r} can launch with the debug port")
        _log(_close_running_chrome())

    launched, diag = _launch_chrome_real_profile(profile_folder)
    _log(f"real-profile launch: {diag}")
    # Heavy profiles + session-restore can take >15s to open the debug
    # port on a cold launch; 30s avoids a false abort that drops the
    # whole web task back to the (unreliable) vision path.
    if launched and _wait_for_port(30.0):
        try:
            return _connect_and_bind("cdp_real_launched")
        except Exception as exc:
            _log(f"real-profile connect after launch failed: "
                 f"{exc.__class__.__name__}: {exc}")

    raise BrowserAbort(
        f"Couldn't drive your real Chrome profile {profile_folder!r}. "
        f"Make sure Chrome can open its debug port (antivirus or Chrome "
        f"policy may be blocking localhost:9222), then try again."
    )


def _bring_up_on_worker(w: _BrowserWorker, profile_folder: Optional[str] = None):
    """Acquire a live Page on the worker thread. Caches across calls.

    Path order:
      0. REAL-PROFILE mode (profile_folder set). Drive the user's
         actual signed-in Chrome profile so account-bound tasks
         (send mail from Nirav's Gmail) run where the login already
         lives — no second empty window.
      1. CDP attach if :9222 is already open (G's previous turn left
         the dedicated-profile Chrome running with the debug port).
      2. Launch chrome.exe with --user-data-dir=<CuaProfile> +
         --remote-debugging-port=9222. The dedicated profile means
         Chrome cannot merge into the user's main Chrome — it starts
         fresh and opens the debug port reliably regardless of what
         else the user has running.
      3. Persistent-context fallback (opt-in via env var). Only used
         when CDP paths fail (Chrome policy disables remote debugging,
         AV blocks localhost:9222, etc.).

    Raises BrowserAbort when CDP can't be established and persistent
    fallback isn't allowed.
    """
    # If the cached session is bound to a DIFFERENT profile than the
    # one requested now, tear it down so we relaunch on the right one.
    if (w._page is not None
            and (profile_folder or None) != (w._active_profile or None)):
        _log(f"profile switch {w._active_profile!r} -> {profile_folder!r}: "
             f"resetting browser session")
        try:
            if w._browser is not None:
                w._browser.close()
        except Exception:
            pass
        w._page = w._ctx = w._browser = None
        w._connection_path = None

    if w._page is not None:
        try:
            if not w._page.is_closed():
                return w._page
        except Exception:
            pass

    # ── Path 0: REAL user profile (opt-in via profile_folder) ──
    # Chrome 136+ (this machine runs 149) DISABLED --remote-debugging-port
    # on the default user-data-dir as a security mitigation, so the user's
    # everyday signed-in profile CANNOT be driven via CDP on modern Chrome
    # — _bring_up_real_profile will abort ("debug port won't open"). On
    # older Chrome it still works. So: TRY the real profile; if it can't
    # get the debug port, FALL BACK to G's dedicated automation profile
    # (Path 1/2 below) instead of failing the whole web task into the
    # unreliable vision path. The dedicated profile persists logins — the
    # user signs into each service there once.
    if profile_folder:
        try:
            return _bring_up_real_profile(w, profile_folder)
        except BrowserAbort as exc:
            _log(f"real-profile unavailable on this Chrome ({exc}); "
                 f"falling back to G's dedicated automation profile "
                 f"(log into the service there ONCE — it persists)")
            # fall through to the dedicated-profile paths below.

    # ── Path 1: CDP attach to an already-running debug Chrome ──
    if _port_open(_CDP_HOST, _CDP_PORT, timeout_s=1.0):
        _log(f"CDP attach attempt on {_CDP_URL}")
        try:
            browser = w._pw.chromium.connect_over_cdp(_CDP_URL,
                                                      timeout=10_000)
            ctx = (browser.contexts[0] if browser.contexts
                   else browser.new_context())
            page = (ctx.pages[0] if ctx.pages else ctx.new_page())
            page.set_default_timeout(_DEFAULT_TIMEOUT_MS)
            w._browser = browser
            w._ctx     = ctx
            w._page    = page
            w._connection_path = "cdp_attached"
            _log(f"connected via CDP attach (existing debug Chrome "
                 f"on :{_CDP_PORT})")
            return page
        except Exception as exc:
            _log(f"CDP attach FAILED: {exc.__class__.__name__}: {exc}")

    # ── Path 2: launch Chrome with debug port + dedicated profile ──
    # The dedicated profile (_PROFILE_DIR_CUA) is the whole point of
    # this design. Chrome's singleton-merge is keyed on user-data-dir,
    # so a *different* directory cannot merge into the user's main
    # Chrome. The launch reliably opens the debug port even if 50
    # chrome.exe processes are running on the user's main profile.
    launched, diag = _launch_chrome_with_debug_port()
    _log(f"launch: {diag}")
    if launched and _wait_for_port(15.0):
        try:
            browser = w._pw.chromium.connect_over_cdp(_CDP_URL,
                                                      timeout=10_000)
            ctx = (browser.contexts[0] if browser.contexts
                   else browser.new_context())
            page = (ctx.pages[0] if ctx.pages else ctx.new_page())
            page.set_default_timeout(_DEFAULT_TIMEOUT_MS)
            w._browser = browser
            w._ctx     = ctx
            w._page    = page
            w._connection_path = "cdp_launched"
            _log(f"connected via CDP launch (dedicated profile at "
                 f"{_PROFILE_DIR_CUA!r})")
            return page
        except Exception as exc:
            _log(f"CDP connect after launch FAILED: "
                 f"{exc.__class__.__name__}: {exc}")

    # Launch didn't open the port within 15s, or the connect call
    # itself raised. With a dedicated profile this is rare — most
    # likely causes: Chrome policy disables remote debugging
    # (RemoteDebuggingAllowed=0 in registry/GPO), AV / firewall is
    # blocking localhost:9222, or chrome.exe couldn't be found.
    voice_fail = (
        "Couldn't open Chrome's debug port. Likely Chrome policy or "
        "antivirus is blocking remote debugging on localhost:9222 — "
        "check the trace."
    )
    if not _ALLOW_PERSISTENT:
        raise BrowserAbort(voice_fail)
    _log("AGENTIC_BROWSER_ALLOW_PERSISTENT=1 → continuing to "
         "persistent fallback")

    # ── Path 3: persistent-context fallback (opt-in only) ──
    _log(f"persistent fallback at {_PROFILE_DIR_FALLBACK!r}")
    os.makedirs(_PROFILE_DIR_FALLBACK, exist_ok=True)
    ctx = w._pw.chromium.launch_persistent_context(
        user_data_dir=_PROFILE_DIR_FALLBACK,
        headless=False,
        viewport=None,
        accept_downloads=True,
        args=[
            "--start-maximized",
            "--disable-blink-features=AutomationControlled",
        ],
    )
    page = (ctx.pages[0] if ctx.pages else ctx.new_page())
    page.set_default_timeout(_DEFAULT_TIMEOUT_MS)
    w._browser = ctx
    w._ctx     = ctx
    w._page    = page
    w._connection_path = "persistent"
    return page


def connection_path() -> Optional[str]:
    """Diagnostic accessor used by the test scripts."""
    return _WORKER.connection_path if _WORKER else None


# ── Operation dispatch ───────────────────────────────────────
_SEND_TAGS = ("send", "submit", "post", "publish")

# Send-shape detector for final_summary suppression. If the model's
# voice line CLAIMS it sent / messaged / posted / replied / submitted /
# published something, we treat that as a SEND CLAIM — and we will only
# let the claim through if the steps array also contains a verification
# step that proves the message landed. Otherwise the tool would happily
# speak a fabricated success line whenever Playwright didn't raise,
# regardless of whether the chat actually received anything.
#
# Round-3 verdict 3 caught a false-positive: "Posted page rendered" /
# "Submitted form data" / "Published article visible" match the verbs
# but aren't send claims — they're past-participle adjectives. Fix:
# anchor the regex to the START of the string. Voice-line send claims
# start with the verb in first-person-omitted form ("Sent yo to Om",
# "Posted tweet", "Replied to John"). Past-participle adjective usage
# almost always follows a determiner / preposition, never starts the
# line. Anchor-at-start trades a tiny false-negative risk (model writes
# a send claim with "Just sent…" prefix) for elimination of the
# adjective false-positives. And the safe direction is to OVER-suppress
# — a benign mislabel just nudges the model to use accurate verbs;
# under-suppression is the actual lie we're closing.
import re as _re
_SEND_SHAPE_RE = _re.compile(
    r"^\s*(sent|sending|messaged|posted|reposted|replied|"
    r"submitted|published|delivered|dm'?d|dmed)\b",
    _re.IGNORECASE,
)


def _is_send_claim(final_summary: str) -> bool:
    """True if the model's final_summary looks like a send / submit /
    post claim. Used to gate whether we let the line through."""
    if not final_summary:
        return False
    return bool(_SEND_SHAPE_RE.search(final_summary))


def _has_verification_step(steps: Optional[List[Dict[str, Any]]]) -> bool:
    """Decide whether a steps array proves a send landed. The model is
    responsible for VERIFYING its own send claims — the tool stays
    site-agnostic. We accept either: a wait_for step with an explicit
    `text` field, or a wait_for whose selector contains :has-text() /
    text= (so the match is content-specific, not just "any node
    appeared"), or a read step (the model is going to see the rendered
    text and can react on the next turn). We do NOT bake in DOM
    selectors — the model picks them. We just confirm the model
    BOTHERED to write a verification op. No verification op →
    suppress the optimistic claim."""
    if not steps:
        return False
    for step in steps:
        op = (step.get("operation") or "").strip().lower()
        if op == "wait_for":
            sel = (step.get("selector") or "")
            if step.get("text"):
                return True
            if ":has-text(" in sel or "text=" in sel:
                return True
        if op == "read":
            return True
    return False


def _suppressed_send_summary(steps_run: Any, current_title: str) -> str:
    """Honest neutral voice line used when we suppress a send-shape
    final_summary. Tells the user the mechanical run finished but the
    send wasn't auto-verified so they should eyeball it."""
    title = current_title or "the page"
    if steps_run is None:
        return (f"Ran the browser step on {title!r}. "
                f"Send not auto-verified — check the chat to confirm.")
    return (f"Ran {steps_run} browser step(s) on {title!r}. "
            f"Send not auto-verified — check the chat to confirm.")


def _is_send_step(op: str, args: Dict[str, Any]) -> bool:
    """Heuristic: this step looks like a 'send / submit / post' action
    worth flagging in the log for audit. Press-Enter on a form, click
    a button whose text says 'Send' / 'Submit', etc."""
    if op == "press" and (args.get("key") or "").lower() in ("enter", "return"):
        return True
    if op == "click":
        target = (args.get("text") or args.get("selector") or "").lower()
        if any(tag in target for tag in _SEND_TAGS):
            return True
    return False


# JS payload for `discover`. Inventories the page's interactive
# elements with their semantic metadata so the model can pick
# selectors that ACTUALLY EXIST on the live DOM instead of guessing
# stale data-testids. Returns a dict (not a list) so we can carry
# region + truncation flags. Site-agnostic; nothing in here knows
# about WhatsApp / Gmail / etc.
_DISCOVER_JS = """
(opts) => {
  // OpenClaw-style page perception. Walk the live rendered DOM
  // (post-JS), keep only meaningful interactive elements, STAMP each
  // with `data-g-idx="N"`, return an indexed list. The model picks
  // elements by INDEX — never writes selectors. Stamping makes
  // "click [3]" resolve via [data-g-idx="3"] regardless of class
  // churn / data-testid drift.
  //
  // Clear stamps from the prior snapshot first so indices reset
  // cleanly on every re-perceive.
  document.querySelectorAll('[data-g-idx]').forEach(el => {
    el.removeAttribute('data-g-idx');
  });

  const root = opts.region ? document.querySelector(opts.region) : document.body;
  if (!root) {
    return {error: 'region not found: ' + (opts.region || ''),
            region: opts.region || null, elements: [], truncated: false};
  }
  const limit = Math.max(1, Math.min(opts.limit || 80, 300));
  const INTERACTIVE_TAGS = new Set(['INPUT','TEXTAREA','SELECT','BUTTON','A']);
  const INTERACTIVE_ROLES = new Set([
    'textbox','searchbox','button','link','menuitem','menuitemcheckbox',
    'option','tab','checkbox','radio','combobox','listbox','switch'
  ]);
  // Words that mark an element as page chrome rather than content.
  // Deprioritised in scoring so video results / message rows / inbox
  // entries surface above the rail / filters / footer.
  const CHROME_WORDS = new Set([
    'home','shorts','subscriptions','library','history','your channel',
    'studio','watch later','liked videos','sign in','sign out',
    'settings','help','feedback','about','press','copyright',
    'contact us','creators','advertise','developers','terms','privacy',
    'send feedback','more','expand menu','collapse menu',
    'skip to content','clear search','create',
    'notifications','guide','filters','filter','sort by','share',
    'save','flag','translate','keyboard shortcuts','menu',
    // 2026-06-08: VOICE-INPUT elements heavily deprioritized.
    // The model kept clicking 'Search with your voice' (the mic
    // icon next to the YouTube search box) when the goal was
    // "type a query and search", because the mic button sits
    // RIGHT NEXT TO the search input and its label loosely matches
    // "search". Clicking it opens a voice dialog that intercepts
    // every subsequent pointer event via an overlay on
    // <div id="microphone">. Marking these as chrome ensures the
    // textbox/combobox candidates score higher than the mic.
    'search with your voice','voice search','search by voice',
    'voice input','microphone','start voice search','talk to search',
    'speak now','speak to search',
  ]);
  const esc = (s) => String(s).slice(0, 60).replace(/"/g, '\\"');

  // PHASE 1 - collect every visible interactive candidate with a score.
  const candidates = [];
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_ELEMENT);
  let node = walker.currentNode;
  let domOrder = 0;
  while (node) {
    const el = node;
    const tag = el.tagName;
    const role = el.getAttribute('role') || '';
    const ce = el.getAttribute('contenteditable');
    const isInteractive = INTERACTIVE_TAGS.has(tag)
                          || INTERACTIVE_ROLES.has(role)
                          || ce === 'true';
    if (isInteractive) {
      const rect = el.getBoundingClientRect();
      const style = getComputedStyle(el);
      const visible = (rect.width >= 4 && rect.height >= 4)
        && style.visibility !== 'hidden'
        && style.display !== 'none'
        && parseFloat(style.opacity || '1') > 0.01;
      if (visible) {
        const ariaLabel = el.getAttribute('aria-label') || '';
        const placeholder = el.getAttribute('placeholder')
                            || el.getAttribute('aria-placeholder') || '';
        const dataTab = el.getAttribute('data-tab') || '';
        const id = el.id || '';
        const href = (tag === 'A') ? (el.getAttribute('href') || '') : '';
        const rawText = (el.innerText || el.value || '');
        const text = rawText.replace(/\\s+/g, ' ').slice(0, 200).trim();
        const hasSignal = ariaLabel || placeholder || text
                          || tag === 'INPUT' || tag === 'TEXTAREA'
                          || tag === 'SELECT';
        if (hasSignal) {
          // SCORE - higher means more likely to be content.
          let score = 0;
          const labelLen = (text || ariaLabel || placeholder || '').length;
          if (labelLen >= 20) score += 6;
          else if (labelLen >= 10) score += 3;
          else if (labelLen >= 4) score += 1;
          // Anchors that link to content paths score high. YouTube
          // results are <a href="/watch?v=...">. WhatsApp doesn't
          // use <a> for contact rows so this only helps where
          // applicable.
          if (tag === 'A' && href) {
            if (/^(\\/watch|\\/playlist|\\/channel|\\/c\\/|\\/@|\\/feed|\\/results|\\/shorts)/.test(href)) {
              score += 5;
            } else if (href.startsWith('http')) {
              score += 2;
            }
          }
          if (tag === 'INPUT' || tag === 'TEXTAREA' || ce === 'true'
              || role === 'textbox' || role === 'searchbox') {
            score += 8;
          }
          if (role === 'listitem' || role === 'option'
              || role === 'menuitem' || role === 'row') {
            score += 4;
          }
          const lowLabel = (ariaLabel || text || '').toLowerCase().trim();
          if (CHROME_WORDS.has(lowLabel)) score -= 5;
          // 2026-06-08: substring chrome-word check too, so an
          // aria-label like 'Search with your voice (English)' or
          // 'Microphone (mic icon)' still gets demoted even though
          // the full string isn't an exact CHROME_WORDS entry.
          for (const w of CHROME_WORDS) {
            if (lowLabel.indexOf(w) !== -1) { score -= 3; break; }
          }
          // Hard-demote elements whose id contains 'microphone' /
          // 'voice-search' — the YouTube voice popup uses
          // <div id="microphone"> which gets stamped and indexed
          // when visible, and the model would happily click it.
          const lowId = (id || '').toLowerCase();
          if (lowId.indexOf('microphone') !== -1
              || lowId.indexOf('voice-search') !== -1
              || lowId.indexOf('voice_search') !== -1) {
            score -= 12;
          }
          if (rect.width >= 200) score += 2;
          if (rect.top < -2000 || rect.top > window.innerHeight + 4000) {
            score -= 4;
          }
          candidates.push({
            el, tag, role, ce, ariaLabel, placeholder, dataTab,
            id, href, text, score, domOrder,
          });
        }
      }
    }
    node = walker.nextNode();
    domOrder++;
  }

  // PHASE 2 - keep the top-N by score, then re-sort to DOM order
  // so the model sees them in visual reading order.
  candidates.sort((a, b) => {
    if (b.score !== a.score) return b.score - a.score;
    return a.domOrder - b.domOrder;
  });
  const kept = candidates.slice(0, limit);
  kept.sort((a, b) => a.domOrder - b.domOrder);

  // PHASE 3 - stamp + emit.
  const out = [];
  let idx = 0;
  for (const c of kept) {
    idx += 1;
    c.el.setAttribute('data-g-idx', String(idx));
    const sels = ['[data-g-idx="' + idx + '"]'];
    if (c.id) sels.push('#' + c.id);
    if (c.ariaLabel) sels.push('[aria-label*="' + esc(c.ariaLabel) + '"]');
    if (c.placeholder) {
      sels.push('[placeholder*="' + esc(c.placeholder) + '"]');
      sels.push('[aria-placeholder*="' + esc(c.placeholder) + '"]');
    }
    if (c.role) sels.push('[role="' + c.role + '"]');
    if (c.ce === 'true' && c.dataTab) {
      sels.push('[contenteditable="true"][data-tab="' + esc(c.dataTab) + '"]');
    } else if (c.ce === 'true') {
      sels.push('[contenteditable="true"]');
    }
    const item = {
      index: idx,
      tag: c.tag.toLowerCase(),
      role: c.role,
      contenteditable: c.ce === 'true',
      aria_label: c.ariaLabel,
      placeholder: c.placeholder,
      score: c.score,
    };
    if (c.text) item.text = c.text;
    if (c.id) item.id = c.id;
    if (c.dataTab) item.data_tab = c.dataTab;
    if (c.href) item.href = c.href;
    item.candidate_selectors = sels;
    out.push(item);
  }
  return {error: null, region: opts.region || 'body',
          elements: out,
          truncated: candidates.length > limit,
          total_candidates: candidates.length};
}
""".strip()


def _discover_interactive_elements(page,
                                    region: Optional[str] = None,
                                    limit: int = 50) -> Dict[str, Any]:
    """Read the live DOM and return an inventory of interactive
    elements (inputs, textareas, buttons, links, ARIA-interactive
    roles, contenteditable nodes) with their semantic metadata. The
    model uses this output to pick selectors that ACTUALLY EXIST on
    the page instead of guessing data-testids from memory.

    Output shape:
      {error: str | None,
       region: str,
       truncated: bool,
       elements: [{tag, role, contenteditable, aria_label, placeholder,
                   text?, id?, data_tab?, candidate_selectors: [...]}]}

    Each element's `candidate_selectors` list contains stable locators
    the model can copy verbatim into its next step. Site-agnostic —
    works on any page; the model picks meaningful elements from the
    inventory based on aria_label / role / text."""
    return page.evaluate(_DISCOVER_JS, {"region": region, "limit": limit})


def _locator_candidates(page, op_args: Dict[str, Any],
                         *, include_text: bool = False):
    """Build an ordered list of (label, Locator) pairs the op should
    try, IN ORDER. Each candidate gets its OWN full timeout — slow-
    mount sites get the same patience the model asked for, just
    across multiple guesses. The label is used for logging only.

    Order (HIGHEST priority first):
      0. `index` — model picks an element by its INDEX from the live
         inventory; framework resolves to [data-g-idx='N']. This is
         the canonical OpenClaw-style locator in agentic loop mode
         and supersedes selector guessing.
      1. `selector` — single CSS / Playwright selector string
      2. `selectors[]` — fallback CSS chain
      3. `role` (+ optional `name`) — Playwright accessibility match
      4. `aria_label` — substring [aria-label*='X']
      5. `placeholder` — Playwright get_by_placeholder (case-insens.
         substring; also matches aria-placeholder via fallback)
      6. `text` (only when include_text=True) — Playwright
         get_by_text. Robust locator for "click the X named Y" /
         "wait for X to appear" / "read element with X". Disabled
         for `type` because `text` there is the VALUE to type.

    Site-agnostic: knows nothing about WhatsApp / Gmail / etc. The
    model can mix-and-match (e.g. pass an index AND a role+name as
    a backstop). When `index` is set, every other locator becomes
    a safety net."""
    out: List = []
    seen: set = set()

    def _add(label: str, loc):
        if label in seen:
            return
        seen.add(label)
        out.append((label, loc))

    # 0) `index` — primary OpenClaw-style locator. The framework
    # resolves [N] -> [data-g-idx="N"] on the live DOM. Stamps are
    # set fresh on every discover() snapshot, so indices are valid
    # only within the latest perceive turn.
    idx = op_args.get("index")
    if isinstance(idx, int) and idx > 0:
        _add(f"index={idx}",
             page.locator(f"[data-g-idx=\"{idx}\"]").first)

    sel = op_args.get("selector")
    if isinstance(sel, str) and sel.strip():
        s = sel.strip()
        _add(f"css:{s}", page.locator(s).first)

    extra = op_args.get("selectors")
    if isinstance(extra, list):
        for s in extra:
            if isinstance(s, str) and s.strip():
                s = s.strip()
                _add(f"css:{s}", page.locator(s).first)

    role = op_args.get("role")
    if isinstance(role, str) and role.strip():
        r = role.strip()
        name = op_args.get("name")
        if isinstance(name, str) and name.strip():
            n = name.strip()
            _add(f"role={r!r} name={n!r}",
                 page.get_by_role(r, name=n).first)
        else:
            _add(f"role={r!r}", page.get_by_role(r).first)

    aria = op_args.get("aria_label")
    if isinstance(aria, str) and aria.strip():
        v = aria.strip().replace("'", "\\'")
        _add(f"aria-label*={aria.strip()!r}",
             page.locator(f"[aria-label*='{v}']").first)

    ph = op_args.get("placeholder")
    if isinstance(ph, str) and ph.strip():
        _add(f"placeholder~={ph.strip()!r}",
             page.get_by_placeholder(ph.strip()).first)

    if include_text:
        t = op_args.get("text")
        if isinstance(t, str) and t.strip():
            ts = t.strip()
            _add(f"text~={ts[:40]!r}",
                 page.get_by_text(ts, exact=False).first)

    return out


# ── Auto-recovery: close the loop on step failure ──────────────
# When a step fails, we already capture a discover() inventory. Round
# 2 (2026-05-31) takes the next step: USE that inventory in-tool. We
# extract the intent text (what the model was trying to target), find
# the matching element in the inventory, and retry the original op ONCE
# with the matched element's real candidate_selectors. If retry
# succeeds, the chain continues — no user round-trip needed. This is
# what the user asked for: "USE the recovery inventory to retry, don't
# just report it."
def _extract_intent_text(failed_step: Dict[str, Any],
                          prior_steps: List[Dict[str, Any]]) -> Optional[str]:
    """Best-effort: figure out what visible text the failed step was
    trying to target. Sources, in order:
      1. The failed step's `text` field (visible-text intent), but
         only if op is NOT `type` (where text is the value to enter).
      2. The last preceding `type` step's text — the search query the
         user just typed is almost always what we're trying to click
         next.
      3. Quoted substrings inside semantic attribute selectors
         (title*='...', aria-label*='...', :has-text('...'), text=...).
         data-testid values are SKIPPED — they're class-shaped, not
         user-visible names.
      4. The failed step's `aria_label` / `placeholder` / `name`.
    Returns None if no plausible intent text can be recovered."""
    op = (failed_step.get("operation") or "").lower()

    t = failed_step.get("text")
    if op != "type" and isinstance(t, str) and t.strip():
        return t.strip()

    for s in reversed(prior_steps):
        if (s.get("operation") or "").lower() == "type":
            t = s.get("text") or ""
            if isinstance(t, str) and t.strip():
                return t.strip()

    import re as _re_intent
    sel = failed_step.get("selector") or ""
    for s in (failed_step.get("selectors") or []):
        if isinstance(s, str):
            sel += " " + s
    semantic = _re_intent.findall(
        r"(?:title|aria-label|aria-placeholder|placeholder)\*?=['\"]"
        r"([^'\"]+)['\"]",
        sel,
    )
    if semantic:
        return max(semantic, key=len).strip()
    has_text = _re_intent.findall(r":has-text\(['\"]?([^'\")]+)['\"]?\)",
                                   sel)
    if has_text:
        return max(has_text, key=len).strip()
    text_eq = _re_intent.findall(r"text=['\"]?([^'\")]+)['\"]?", sel)
    if text_eq:
        return max(text_eq, key=len).strip()

    for k in ("aria_label", "placeholder", "name"):
        v = failed_step.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return None


def _find_inventory_match(elements: List[Dict[str, Any]],
                           intent_text: str) -> Optional[Dict[str, Any]]:
    """Scan a discover() inventory for an element whose visible text /
    aria_label / placeholder contains the intent text (case-insens.
    substring). Returns the BEST match by a small score that prefers
    non-input, role-listitem-ish, text-matching elements — since
    those are usually what the model wanted to click on. Returns None
    if nothing matches."""
    needle = (intent_text or "").lower().strip()
    if not needle:
        return None
    preferred_roles = {
        "listitem", "button", "row", "option", "menuitem", "link", "tab",
        "cell", "treeitem",
    }
    scored: List[tuple] = []
    for el in elements or []:
        text   = (el.get("text") or "").lower()
        aria   = (el.get("aria_label") or "").lower()
        place  = (el.get("placeholder") or "").lower()
        if not (needle in text or needle in aria or needle in place):
            continue
        score = 0
        if el.get("role") in preferred_roles:
            score += 10
        if el.get("tag") not in ("input", "textarea"):
            score += 5
        if needle in text:
            score += 3
        if needle in aria:
            score += 2
        if el.get("contenteditable"):
            # contenteditable elements are usually inputs (composers),
            # not click targets. Demote.
            score -= 8
        scored.append((score, el))
    if not scored:
        return None
    scored.sort(key=lambda x: -x[0])
    return scored[0][1]


def _build_retry_args(failed_step: Dict[str, Any],
                       matched_element: Dict[str, Any],
                       intent_text: str) -> Dict[str, Any]:
    """Build the args for a retry attempt. Strategy: preserve the op +
    timeout, replace the failed selector strategy with the matched
    element's real candidate_selectors, AND add `text` (the intent) as
    a final fallback — most robust for click-the-named-thing patterns.
    For `type` ops, preserve the text-to-type value untouched."""
    retry: Dict[str, Any] = {"operation": failed_step.get("operation")}
    if failed_step.get("timeout_ms"):
        retry["timeout_ms"] = failed_step["timeout_ms"]
    op = (failed_step.get("operation") or "").lower()
    if op == "type":
        retry["text"] = failed_step.get("text") or ""
    else:
        if intent_text:
            retry["text"] = intent_text
    cands = list(matched_element.get("candidate_selectors") or [])
    if cands:
        retry["selectors"] = cands
    return retry


def _try_each_locator(candidates, attempt: Callable[[Any], Any]):
    """Iterate (label, locator) candidates, invoking attempt(locator)
    until one succeeds. Returns (label_that_worked, attempt_return).
    Raises the LAST exception if every candidate fails."""
    last_exc: Optional[Exception] = None
    for label, loc in candidates:
        try:
            return label, attempt(loc)
        except Exception as exc:
            last_exc = exc
            _log(f"locator candidate {label!r} did not resolve: "
                 f"{exc.__class__.__name__}: {exc}")
            continue
    if last_exc is not None:
        raise last_exc
    raise ValueError("no locator candidates provided")


def _run_op(page, op_args: Dict[str, Any]) -> Dict[str, Any]:
    """Execute one browser operation. Raises on failure — caller
    catches and shapes the envelope. Returns a dict fragment to put
    into the per-op log."""
    op = (op_args.get("operation") or "").strip().lower()
    timeout = int(op_args.get("timeout_ms") or _DEFAULT_TIMEOUT_MS)
    is_send = _is_send_step(op, op_args)

    if op == "navigate":
        url = op_args.get("url") or ""
        if not url:
            raise ValueError("navigate requires `url`")
        _log(f"navigate {url!r}", send=False)
        page.goto(url, timeout=max(timeout, _NAVIGATE_TIMEOUT_MS),
                  wait_until="domcontentloaded")
        return {"navigated_to": page.url, "title": page.title()}

    if op == "click":
        candidates = _locator_candidates(page, op_args, include_text=True)
        if not candidates:
            raise ValueError("click requires `selector` / `selectors` / "
                             "`role` / `aria_label` / `placeholder` "
                             "or `text`")
        labels = [lbl for lbl, _ in candidates]
        _log(f"click candidates={labels!r}", send=is_send)
        try:
            used, _ = _try_each_locator(
                candidates,
                lambda loc: loc.click(timeout=timeout),
            )
            return {"clicked_via": used}
        except Exception as exc:
            # 2026-06-08 popup-intercept recovery. If the click
            # failed because something else is intercepting pointer
            # events (Playwright phrasing varies: "intercepts
            # pointer events", "Element is outside of the viewport",
            # "<other> subtree intercepts"), there's almost always
            # a modal / popup / autocomplete-dropdown covering the
            # target. We try ONE Escape to dismiss it, then re-run
            # the same candidates. If that still fails, propagate
            # the original error.
            msg = str(exc).lower()
            looks_intercepted = (
                "intercepts pointer events" in msg
                or "subtree intercepts" in msg
                or "element is not stable" in msg
                or "is not visible" in msg
                or "outside of the viewport" in msg
            )
            if not looks_intercepted:
                raise
            _log(f"click intercepted -> Escape + retry once  "
                 f"(original: {str(exc)[:140]})")
            try:
                page.keyboard.press("Escape")
                page.wait_for_timeout(200)
            except Exception:
                pass
            used, _ = _try_each_locator(
                candidates,
                lambda loc: loc.click(timeout=timeout),
            )
            return {"clicked_via": used, "recovered_from_popup": True}

    if op == "type":
        text       = op_args.get("text") or ""
        candidates = _locator_candidates(page, op_args)
        if not candidates:
            raise ValueError("type requires `selector` / `selectors` / "
                             "`role` / `aria_label` / `placeholder` and `text`")
        labels = [lbl for lbl, _ in candidates]
        _log(f"type candidates={labels!r} text={text[:80]!r}")
        def _type_attempt(loc):
            loc.click(timeout=timeout)
            try:
                loc.fill(text, timeout=timeout)
            except Exception:
                # contenteditable rejects fill — fall back to keyboard.
                page.keyboard.type(text)
            return True
        used, _ = _try_each_locator(candidates, _type_attempt)
        return {"typed_via": used, "chars": len(text)}

    if op == "press":
        key = op_args.get("key") or ""
        if not key:
            raise ValueError("press requires `key`")
        _log(f"press key={key!r}", send=is_send)
        page.keyboard.press(key)
        return {"pressed": key}

    if op == "wait_for":
        candidates = _locator_candidates(page, op_args, include_text=True)
        if not candidates:
            raise ValueError("wait_for requires `selector` / `selectors` / "
                             "`role` / `aria_label` / `placeholder` / "
                             "`text`")
        labels = [lbl for lbl, _ in candidates]
        _log(f"wait_for candidates={labels!r} timeout_ms={timeout}")
        used, _ = _try_each_locator(
            candidates,
            lambda loc: loc.wait_for(state="visible", timeout=timeout),
        )
        return {"waited_for": used}

    if op == "read":
        candidates = _locator_candidates(page, op_args, include_text=True)
        if candidates:
            labels = [lbl for lbl, _ in candidates]
            _log(f"read candidates={labels!r}")
            used, text = _try_each_locator(
                candidates,
                lambda loc: loc.inner_text(timeout=timeout),
            )
        else:
            _log("read body (full visible text)")
            text = page.locator("body").inner_text(timeout=timeout)
            used = "css:body"
        # cap to keep memory + LLM token use reasonable
        return {"text": text[:8000], "read_via": used}

    if op == "discover":
        region = op_args.get("region_selector")
        limit  = int(op_args.get("limit") or 50)
        if region is not None and not isinstance(region, str):
            raise ValueError("discover: region_selector must be a string")
        _log(f"discover region={region!r} limit={limit}")
        inv = _discover_interactive_elements(page, region, limit)
        n = len(inv.get("elements") or [])
        _log(f"discover -> {n} interactive element(s)"
             f"{' (truncated)' if inv.get('truncated') else ''}")
        return {"discovered": inv}

    if op == "get_state":
        _log("get_state")
        body = ""
        try:
            body = page.locator("body").inner_text(timeout=timeout)
        except Exception:
            pass
        return {
            "url":            page.url,
            "title":          page.title(),
            "visible_text":   body[:4000],
            "char_total":     len(body),
        }

    raise ValueError(f"unknown operation: {op!r}")


# ── Input schema ─────────────────────────────────────────────
_INPUT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "objective": {
            "type": "string",
            "description": (
                "PREFERRED MODE for dynamic / unfamiliar / search-and-"
                "click tasks. Hand the tool a single sentence "
                "describing what to accomplish — e.g. 'Send \"yo\" to "
                "Om Parekh on WhatsApp Web', 'Play Despacito on "
                "YouTube', 'Open the latest email from Mom and reply "
                "Coming home tonight'. The tool runs a MODEL-IN-THE-"
                "LOOP driver: every turn it snapshots the live DOM, "
                "asks the brain LLM for the next single action, "
                "executes it, observes the result, and loops. On any "
                "step failure the next iteration shows the model the "
                "REAL on-screen elements so it self-corrects from "
                "reality instead of dying on a wrong selector. Caps "
                "at `max_actions` (default 15) to prevent infinite "
                "loops. For send/post/message tasks, the model "
                "MUST declare `done` with `verification_text` "
                "(substring of what it sent) — the tool re-reads the "
                "DOM to confirm before declaring success. Use this "
                "for anything involving finding human-named content."
            ),
        },
        "starting_url": {
            "type": "string",
            "description": (
                "Optional first-action navigate for `objective` mode. "
                "Set to 'https://web.whatsapp.com' / 'https://"
                "www.youtube.com' / etc. when the task targets a "
                "specific site; saves one LLM turn."
            ),
        },
        "profile_name": {
            "type": "string",
            "description": (
                "OPTIONAL. The user's Chrome profile to AUTOMATE INSIDE "
                "(e.g. 'Nirav', 'Om'). Set this whenever the task is "
                "bound to a specific signed-in account — 'send mail from "
                "Nirav's Gmail', 'post from Om's account', 'reply on my "
                "work profile'. G then drives that REAL, already-logged-"
                "in Chrome profile directly, so there is NO second empty "
                "window and NO wrong-account send. ONE browser call does "
                "the whole job — do NOT call chrome_profile first. Omit "
                "for generic browsing where the account doesn't matter."
            ),
        },
        "max_actions": {
            "type": "integer",
            "description": (
                "Optional cap on agentic-loop iterations for "
                "`objective` mode. Default 15. If the loop hits this "
                "without the model declaring 'done', the tool "
                "surfaces an honest failure with action history."
            ),
        },
        "operation": {
            "type": "string",
            "enum": ["navigate", "click", "type", "press",
                     "read", "wait_for", "get_state", "discover"],
            "description": (
                "Single browser operation — use when you know exactly "
                "which mechanical action to perform and don't need a "
                "model loop. For most user-facing tasks involving "
                "search-and-click, PREFER `objective` mode (above) "
                "which self-corrects on wrong selectors. Use single-"
                "op for tight programmatic control: navigate to a "
                "URL, read the body, get_state, discover the page. "
                "The `discover` op inventories interactive elements "
                "on the live DOM — use it standalone when scripting "
                "manual exploration."
            ),
        },
        "url":        {"type": "string",
                       "description": "URL for `navigate`."},
        "selector":   {
            "type": "string",
            "description": (
                "CSS / Playwright selector. Used by click / type / "
                "wait_for / read.\n"
                "Selector tips that avoid the common failure modes:\n"
                "  • For aria-label, use the SUBSTRING form "
                "[aria-label*='X'], not an exact match — sites "
                "localize / decorate labels. "
                "Example for a chat composer: "
                "[role='textbox'][aria-label*='Type a message'].\n"
                "  • For contenteditable composers (rich-text chat "
                "inputs like WhatsApp Web), [contenteditable='true']"
                "[data-tab='10'] is a stable companion locator that "
                "often resolves when aria changes.\n"
                "  • Comma-separated selectors are OR'd by Playwright. "
                "E.g. \"[aria-label*='Type a message'], "
                "[contenteditable='true'][data-tab='10']\" tries both.\n"
                "  • For verifying a send, target the NEW bubble with "
                "a content match: use the `text` field on a `wait_for` "
                "step, or write a selector like "
                "\"div.message-out:has-text('yo')\"."
            ),
        },
        "selectors": {
            "type": "array",
            "items": {"type": "string"},
            "description": (
                "Optional ordered fallback chain. Tried in order; "
                "each candidate gets its own full timeout (not "
                "sliced). Use this when you have multiple plausible "
                "locators and don't want to commit to one. Works on "
                "click / type / wait_for / read. Combine with "
                "`selector` (which is tried first) or use alone."
            ),
        },
        "index": {
            "type": "integer",
            "description": (
                "Numbered-index locator from the latest discover() / "
                "agentic-loop inventory. The tool stamps each "
                "captured element with data-g-idx='N' so 'click "
                "[N]' resolves on the real DOM regardless of class "
                "churn / data-testid drift. PRIMARY locator strategy "
                "in `objective` mode — model never writes selectors, "
                "just picks numbers from the inventory."
            ),
        },
        "role": {
            "type": "string",
            "description": (
                "ARIA role for click / type / wait_for / read — "
                "Playwright walks the accessibility tree at runtime "
                "instead of relying on CSS attribute guesses. "
                "Examples: 'textbox', 'searchbox', 'button', 'link', "
                "'menuitem', 'option', 'tab', 'combobox'. Combine "
                "with `name` for partial-substring name matching."
            ),
        },
        "name": {
            "type": "string",
            "description": (
                "Accessible name for `role` matching — partial, case-"
                "insensitive substring. E.g. {role:'textbox', "
                "name:'Search'} matches an element with accessible "
                "name 'Search input textbox'. Avoids exact-match "
                "fragility when sites localize / decorate labels."
            ),
        },
        "aria_label": {
            "type": "string",
            "description": (
                "Shortcut for [aria-label*='X'] substring match. "
                "Equivalent to passing `selector: \"[aria-label*='X']\"`. "
                "Use when the model is sure of the aria-label "
                "fragment but not the full attribute."
            ),
        },
        "placeholder": {
            "type": "string",
            "description": (
                "Match by placeholder text (input placeholder / "
                "aria-placeholder). Case-insensitive substring. E.g. "
                "{operation:'type', placeholder:'Type a message', "
                "text:'yo'}."
            ),
        },
        "region_selector": {
            "type": "string",
            "description": (
                "For `discover` only — CSS selector of the region to "
                "inventory. Default: document.body (whole page). Use "
                "to scope discovery to a panel, sidebar, or section "
                "(e.g. 'div#side' for WhatsApp's left rail)."
            ),
        },
        "limit": {
            "type": "integer",
            "description": (
                "For `discover` only — maximum number of elements to "
                "return. Default 50, capped at 200. Higher = more "
                "context but more tokens."
            ),
        },
        "text":       {"type": "string",
                       "description": "Polysemous — meaning depends on op:\n"
                                      "  • For `type`: the value to enter "
                                      "into the focused element.\n"
                                      "  • For `click`: a visible-text "
                                      "match. Use this for 'click the "
                                      "contact named X' patterns — "
                                      "Playwright's get_by_text walks "
                                      "the live DOM and is MORE RELIABLE "
                                      "than guessing [title*='X'] or "
                                      "[data-testid='...']. Example: "
                                      "{operation:'click', text:'Om Parekh'}.\n"
                                      "  • For `wait_for`: wait for an "
                                      "element with that visible text to "
                                      "appear. Use after typing in a "
                                      "search field to wait for the "
                                      "result row by NAME, not by guessed "
                                      "attribute selector.\n"
                                      "  • For `read`: read the element "
                                      "containing this visible text."},
        "key":        {"type": "string",
                       "description": "Keyboard key for `press`: "
                                      "Enter | Tab | Escape | ArrowDown …"},
        "timeout_ms": {"type": "integer",
                       "description": "Per-op timeout. Default 15000."},
        "steps": {
            "type": "array",
            "description": (
                "Multi-op workflow — array of op dicts executed in "
                "order. Each item has `operation` plus its fields. "
                "First failure stops the sequence. Use this for tasks "
                "like 'open WhatsApp Web and send X to Y' where the "
                "model wants to chain navigate→wait_for→click→type→"
                "press in one call."
            ),
            "items": {
                "type": "object",
                "required": ["operation"],
                "properties": {
                    "operation":       {"type": "string"},
                    "url":             {"type": "string"},
                    "selector":        {"type": "string"},
                    "selectors":       {"type": "array",
                                        "items": {"type": "string"}},
                    "index":           {"type": "integer"},
                    "role":            {"type": "string"},
                    "name":            {"type": "string"},
                    "aria_label":      {"type": "string"},
                    "placeholder":     {"type": "string"},
                    "region_selector": {"type": "string"},
                    "limit":           {"type": "integer"},
                    "text":            {"type": "string"},
                    "key":             {"type": "string"},
                    "timeout_ms":      {"type": "integer"},
                },
            },
        },
        "final_summary": {
            "type": "string",
            "description": (
                "Optional voice line G says on success. e.g. 'Sent "
                "\"yo\" to Om Parekh on WhatsApp Web.' Better than "
                "the default 'Done.'\n"
                "IMPORTANT — send-claim rule: if final_summary starts "
                "with a send-shape verb (sent / messaged / posted / "
                "replied / submitted / published / delivered / dm'd), "
                "the `steps` array MUST include a verification step "
                "that proves the message landed. A valid verification "
                "is a `wait_for` whose `selector` targets the new "
                "outgoing bubble AND whose `text` field contains a "
                "substring of the typed message (or whose selector "
                "embeds :has-text(...) / text=... with that substring). "
                "A `read` step that reads the message list also "
                "counts. Without such a step, the tool will SUPPRESS "
                "the optimistic line and speak a neutral 'send not "
                "auto-verified — check the chat to confirm' instead. "
                "The tool refuses to lie about send claims; "
                "verification is yours to write."
            ),
        },
    },
}


# ── Worker-thread workflow runners ─────────────────────────
# These execute on the worker thread (dispatched via worker.call).
# They never touch Playwright objects from the caller's thread.

def _safe_title(page) -> str:
    try:
        return page.title() if page else ""
    except Exception:
        return ""


# ── Agentic loop: model-in-the-loop browser driver ─────────────
# 2026-05-31 round 3. Instead of a pre-planned `steps[]` array (which
# fails the whole task on one wrong selector), the model now picks
# ONE action at a time based on the LIVE page state. Each iteration:
#   1. snapshot the page (URL, title, interactive-element inventory)
#   2. ask the LLM: given the objective + history + current state,
#      what's the next single action?
#   3. execute that one action
#   4. record success or failure — the model sees both on the next
#      iteration and self-corrects from real elements (not memory).
#   5. loop until the model emits action='done' (with a
#      verification_text the tool re-checks), action='give_up', or
#      the action cap is hit.
#
# Reliability >> latency: 3-8x slower than a pre-planned chain, but
# wrong-selector death disappears because the model gets reality
# back after every miss.

_AGENTIC_MAX_ACTIONS_DEFAULT = 15
# Bumped 2026-05-31 round 6. The earlier 40-element cap on
# content-dense sites (YouTube results, Gmail inbox, Twitter feed)
# was being filled by top-nav + sidebar + filters chrome BEFORE the
# walker reached the actual content links. The result: model
# perceived only nav/menu junk, had nothing clickable to act on,
# and the loop dithered. 80 leaves headroom; the JS ranking below
# also re-orders so content elements surface even when the cap bites.
_AGENTIC_INVENTORY_LIMIT     = 80
_AGENTIC_HISTORY_TAIL        = 10
_AGENTIC_VERIFY_TIMEOUT_MS   = 6000
# Set True to dump the full indexed inventory to the trace every
# iteration. On by default — when the model loops without acting,
# this is the load-bearing signal showing whether content links are
# in the inventory or not.
_AGENTIC_DUMP_INVENTORY = True

_AGENTIC_SYSTEM_PROMPT = """You drive a Chrome browser ONE action at a time to accomplish an OBJECTIVE. Every turn the tool shows you a NUMBERED list of the interactive elements currently on the live page:

    [1] textbox "Search"
    [2] link "Despacito - Luis Fonsi ft. Daddy Yankee"
    [3] link "Despacito (slowed + reverb)"
    [4] button "Filters"

You ACT BY INDEX. You NEVER write CSS selectors. You NEVER guess data-testid or title=. You only pick numbers from the list right in front of you.

Output STRICT JSON for ONE action per turn:

{
  "action": "<click | type | press | navigate | done | give_up | read>",
  "reasoning": "<one short sentence — what + why>",
  ...action-specific args...
}

Action args:
  - click: {"action":"click", "index": N}                  — clicks element [N].
  - type:  {"action":"type",  "index": N, "text": "..."}    — focuses [N], types the text.
  - press: {"action":"press", "key": "Enter"}              — keyboard key (Enter/Tab/Escape/ArrowDown/...). No index.
  - navigate: {"action":"navigate", "url": "https://..."}  — go to a URL.
  - done:  {"action":"done", "verification_text": "..."}   — declare task complete. The tool re-reads the DOM and confirms `verification_text` is visible BEFORE accepting success. For send/post tasks, set this to the message you sent.
  - give_up: {"action":"give_up", "give_up_reason": "..."} — abort honestly when blocked.
  - read:  {"action":"read",  "index": N}                  — LAST-RESORT. Reads [N]'s inner_text. The inventory ALREADY shows each element's visible text — only use `read` for content NOT surfaced there (e.g. body of a long article, hidden tooltip after hover). NEVER use `read` to "confirm" what's already in the list.

STRONG ACTION BIAS — read these like rules of the road:

  RULE 1 — IF THE TARGET IS IN THE LIST, ACT NOW. When your objective says "play Despacito" and you see "[3] link 'Despacito - Luis Fonsi'", click [3] THIS turn. Do not read it first. Do not look for filters. Do not browse for "the best result". The first plausible match is the right answer 95% of the time. Bias toward acting.

  RULE 2 — ZERO exploratory `read` actions. The inventory's `text` field already shows each element's visible label. Reading the same element back is a wasted turn that burns your action budget. If you EVER find yourself emitting `read` to confirm what the inventory said, stop — emit click/type/done instead.

  RULE 3 — VERIFY by RESULT, not by READ. To know if a send landed, emit `done` with `verification_text`. The tool will check the DOM. Don't pre-read with `read`.

  RULE 4 — Indices are valid ONLY for THIS turn. After every action the page is re-snapshotted and indices regenerate. Always pick from THIS turn's list, never from memory.

  RULE 5 — If your previous action FAILED, the new list shows real elements. Find the one matching your intent by visible label and pick its NEW index. Don't repeat the same wrong index.

  RULE 6 — Action budget is capped (default 15). If you can't see progress in the current state, emit `give_up` with a reason — honest failure beats a runaway loop. Two consecutive failed actions on the same intent → reconsider or give_up.

  RULE 7 — GATHER MODE. When your OBJECTIVE says collect / list / gather / scrape N items (leads, results, products, contacts, links, etc.), and the page inventory ALREADY contains the fields you need to collect (e.g. each list item shows name + phone + area), you READ THEM OFF THE LIST DIRECTLY. Do NOT click into a detail page per item and navigate back — that's the single worst failure mode of this tool.
    - Each list-item row in the inventory typically has its name in `text` and ancillary info (button labels, surrounding text) right next to it. Extract from there.
    - When you've harvested everything on the current page, click "Next" / page-N to paginate. Repeat until you've hit the target count OR there's no Next button.
    - Done verification for gather tasks is by ROW COUNT against your target, not by visible text. Emit `done` once the target is reached; the orchestrator's ledger has the count.
    - If you find yourself clicking into the SAME entity twice, you've fallen into drill-and-bounce — stop, emit `give_up` with `give_up_reason="drill-and-bounce on <entity>"` so the orchestrator can intervene.

For send/post/message tasks: you MUST verify before done — set `verification_text` to a substring the tool can find in the rendered DOM to confirm the action actually landed.

GOOGLE ACCOUNT SWITCHING (Gmail, Drive, Google services):
  If your objective specifies a particular email address or account name
  (e.g. "from nirav.abb@gmail.com", "using Om's account"):
  1. After navigating to the site, check the page state for the active
     account (usually shown in the top-right avatar / account switcher).
  2. If wrong account is active: click the avatar/profile icon → look for
     "Switch account" or "Add another account" link → click the target
     account name in the list.
  3. If the target account is not in the switcher list, emit give_up with
     reason "account <email> not signed into this browser — user needs to
     sign in once in G's CuaProfile".
  4. Never try to type a new password or sign in from scratch — just switch
     between already-signed-in accounts via the account switcher.

Output ONE JSON object. No prose. No code fences. No alternative actions."""


def _safe_first_line(s: str, limit: int = 160) -> str:
    if not isinstance(s, str):
        return ""
    s = s.strip().splitlines()
    if not s:
        return ""
    return s[0][:limit]


def _kind_for_element(el: Dict[str, Any]) -> str:
    """Map an inventory element to a short kind label the model
    speaks (textbox / button / link / listitem / combobox / etc.).
    Role > tag-specific > contenteditable."""
    role = (el.get("role") or "").strip().lower()
    if role:
        return role
    tag = (el.get("tag") or "").strip().lower()
    if tag in ("input", "textarea"):
        return "textbox"
    if tag == "select":
        return "combobox"
    if tag == "button":
        return "button"
    if tag == "a":
        return "link"
    if el.get("contenteditable"):
        return "textbox"
    return tag or "element"


def _label_for_element(el: Dict[str, Any]) -> str:
    """Best-effort visible label: aria-label > visible text >
    placeholder. Cleaned and truncated to ~100 chars for the
    model's prompt."""
    for k in ("aria_label", "text", "placeholder"):
        v = (el.get(k) or "").strip()
        if v:
            # Collapse internal whitespace + cap length.
            return " ".join(v.split())[:100]
    return ""


def _format_inventory_for_llm(inv: Dict[str, Any]) -> str:
    """Render the live inventory as a numbered list the model picks
    from BY INDEX. Format:

        [1] textbox "Search"
        [2] link    "Despacito - Luis Fonsi"
        [3] button  "Filters"

    The model never sees raw selectors — it acts by index. Framework
    resolves [N] -> [data-g-idx='N']."""
    elements = (inv or {}).get("elements") or []
    if not elements:
        return "(no interactive elements found on this page)"
    lines = []
    for e in elements:
        idx = e.get("index")
        kind = _kind_for_element(e)
        label = _label_for_element(e)
        prefix = f"[{idx}]" if idx is not None else "[?]"
        if label:
            lines.append(f"{prefix} {kind} \"{label}\"")
        else:
            lines.append(f"{prefix} {kind} (no visible label)")
    if inv.get("truncated"):
        lines.append("(... inventory truncated — there are more "
                     "off-screen elements)")
    return "\n".join(lines)


def _format_history_for_llm(history: List[Dict[str, Any]]) -> str:
    if not history:
        return "(no actions yet)"
    tail = history[-_AGENTIC_HISTORY_TAIL:]
    lines = []
    for h in tail:
        action = h.get("action", "?")
        reasoning = (h.get("reasoning") or "")[:80]
        if h.get("ok"):
            detail = h.get("detail") or {}
            outcome = "OK"
            if detail:
                # Show the most informative detail field per op.
                if "clicked_via" in detail:
                    outcome = f"OK (via {detail['clicked_via']})"
                elif "typed_via" in detail:
                    outcome = f"OK (typed {detail.get('chars',0)} via "\
                              f"{detail['typed_via']})"
                elif "waited_for" in detail:
                    outcome = f"OK (resolved {detail['waited_for']})"
                elif "navigated_to" in detail:
                    outcome = f"OK (at {detail['navigated_to']})"
                elif "pressed" in detail:
                    outcome = f"OK (pressed {detail['pressed']})"
                elif "discovered" in detail:
                    n = len((detail['discovered'] or {})
                            .get('elements') or [])
                    outcome = f"OK (inventoried {n})"
                elif "text" in detail:
                    head = _safe_first_line(detail['text'], 60)
                    outcome = f"OK (read: {head!r})"
        else:
            outcome = f"FAIL: {h.get('error', '')}"
        lines.append(f"  {action}: {reasoning} -> {outcome}")
    return "\n".join(lines)


def _parse_action_json(raw: str) -> Dict[str, Any]:
    """Tolerant JSON parse — strip code fences, recover from prose."""
    t = (raw or "").strip()
    import re as _re_a
    t = _re_a.sub(r"^```(?:json)?\s*", "", t, flags=_re_a.IGNORECASE)
    t = _re_a.sub(r"\s*```\s*$", "", t).strip()
    try:
        import json as _j
        d = _j.loads(t)
    except Exception:
        import json as _j
        m = _re_a.search(r"\{.*\}", t, _re_a.DOTALL)
        if not m:
            return {}
        try:
            d = _j.loads(m.group(0))
        except Exception:
            return {}
    return d if isinstance(d, dict) else {}


_EXPLORATORY_ACTIONS = {"read", "discover"}


def _action_bias_hint(history: List[Dict[str, Any]]) -> str:
    """If the model has been exploring (read/discover) instead of
    acting, inject a hard nudge into the next prompt. Without this
    the model on slower tasks gravitates toward 'one more read' and
    burns the action budget without progress."""
    tail = history[-3:]
    exploratory = sum(
        1 for h in tail
        if (h.get("action") or "").lower() in _EXPLORATORY_ACTIONS
    )
    if exploratory >= 2:
        return (
            "\n\nACTION-BIAS NUDGE: your last actions have been "
            "exploratory (read/discover). The inventory above is "
            "sufficient — STOP reading, pick a target by index and "
            "act with click/type/press, OR emit done/give_up.\n"
        )
    # Also: if two of the last 3 actions failed on the same intent,
    # nudge toward give_up / reconsider.
    fails = [h for h in tail if not h.get("ok")]
    if len(fails) >= 2:
        return (
            "\n\nACTION-BIAS NUDGE: multiple recent actions failed. "
            "Re-read the inventory and pick a DIFFERENT element this "
            "turn, or emit give_up with a reason — do not retry the "
            "same target.\n"
        )
    return ""


def _decide_next_action(objective: str,
                         history: List[Dict[str, Any]],
                         state: Dict[str, Any],
                         extra_nudge: str = "",
                         ) -> Dict[str, Any]:
    """Ask the brain LLM for the next ONE action. Lazy-imports the LLM
    backend so this module doesn't pay the import cost for non-agentic
    (steps/operation) paths."""
    inv_block = _format_inventory_for_llm(state.get("inventory") or {})
    hist_block = _format_history_for_llm(history)
    visible_head = (state.get("visible_text_head") or "")[:600]
    bias_hint = _action_bias_hint(history)
    hydration = (state.get("hydration") or "loaded").strip()
    elements = state.get("inventory", {}).get("elements") or []

    # Hydration prefix — when the page is still loading, force a wait
    # action and refuse give_up. The 2026-06-09 fix: previously empty
    # snapshots triggered fabricated give_up reasons like "needs QR
    # login" — never warranted by the observation. Now we tell the
    # model the literal state and constrain choices accordingly.
    hydration_block = ""
    if hydration == "loading":
        hydration_block = (
            "\nHYDRATION: loading\n"
            "The page returned 0 interactive elements on this snapshot. "
            "It is STILL MOUNTING (SPA hydration not complete). DO NOT "
            "emit give_up. DO NOT emit done. Emit `press` Enter on no "
            "element to do nothing useful — instead, emit `wait_for` "
            "on a selector you expect (e.g. role=textbox), or `read` "
            "on body to keep the loop alive while the page mounts.\n"
        )
    elif hydration == "empty_after_timeout":
        hydration_block = (
            "\nHYDRATION: empty_after_timeout\n"
            "After repeated waits the page still has 0 interactive "
            "elements. If you give_up, the `give_up_reason` MUST be "
            "the LITERAL observed fact: 'page returned 0 interactive "
            "elements after hydration timeout' — NOT a guess about "
            "login state, network, or page semantics that the "
            "observation doesn't support.\n"
        )

    user_prompt = (
        f"OBJECTIVE: {objective}\n"
        f"{hydration_block}{extra_nudge}\n"
        f"CURRENT PAGE STATE:\n"
        f"  url: {state.get('url','')!r}\n"
        f"  title: {state.get('title','')!r}\n\n"
        f"INTERACTIVE ELEMENTS (the only real targets — pick from "
        f"these, do not invent):\n{inv_block}\n\n"
        f"VISIBLE TEXT HEAD:\n{visible_head}\n\n"
        f"RECENT ACTIONS:\n{hist_block}{bias_hint}\n\n"
        # Evidence-bound give_up reasoning rule. Repeated in the
        # user message AS WELL AS the system prompt because the
        # model attends much more reliably to constraints next
        # to the live data than to system-level meta-rules.
        f"GIVE_UP RULES (load-bearing):\n"
        f"  - If you give_up, the give_up_reason MUST be supported "
        f"by something in the lists above — a specific inventory "
        f"entry, the literal page title, or the URL.\n"
        f"  - NEVER assert 'login required' / 'needs QR code' / "
        f"'session expired' / 'blocked by anti-bot' unless an "
        f"inventory entry literally contains a login / QR / "
        f"verification element. Counter-evidence (e.g. a 'Chats' / "
        f"'Search or start a new chat' element above) means the "
        f"user is logged IN — say so.\n"
        f"  - When unsure of the cause, report what literally "
        f"happened: 'hit step budget after clicking X', '0 "
        f"elements after hydration timeout', 'click failed with "
        f"<verbatim error>'. Unknown cause beats a wrong cause.\n\n"
        f"What is the next single action? Output ONE action JSON."
    )

    try:
        from vertex_llm import generate_text
        from config import MODEL_DEFAULT
        raw = generate_text(
            MODEL_DEFAULT, _AGENTIC_SYSTEM_PROMPT, user_prompt,
            max_tokens=2048, temperature=0.0,
        )
    except Exception as exc:
        _log(f"agentic loop LLM call failed: {exc}")
        return {"action": "give_up",
                "give_up_reason": f"action-decider LLM error: {exc}"}
    return _parse_action_json(raw)


def _action_to_op_args(decision: Dict[str, Any]) -> Dict[str, Any]:
    """Translate a model decision into _run_op args. Just renames
    `action` to `operation` and passes the rest through. `index` is
    the agentic-loop primary locator — framework maps it to
    [data-g-idx='N'] inside _locator_candidates."""
    out: Dict[str, Any] = {"operation": decision.get("action")}
    for k in ("index", "url", "selector", "selectors", "role", "name",
              "aria_label", "placeholder", "text", "key",
              "region_selector", "limit", "timeout_ms"):
        if k in decision and decision[k] not in (None, ""):
            out[k] = decision[k]
    return out


_HYDRATION_POLL_ATTEMPTS = 4    # initial snapshot + 3 retries
_HYDRATION_POLL_WAIT_MS  = 700  # wait between empty-inventory retries
_HYDRATION_NETWORKIDLE_MS = 1500


def _snapshot_state(page) -> Dict[str, Any]:
    """Capture current page state for the next decision.

    2026-06-09 hydration rewrite: never decide on a single empty
    snapshot. Many SPAs (WhatsApp Web, Gmail, Slack, etc.) render
    HEAD chrome immediately but the interactive elements stream
    in over a couple of seconds. The previous snapshot returned
    `inventory.elements = []` on the first try, and the decision
    model interpreted that as "page blocked, give up" — leading
    to fabricated reasons like "needs QR login" when nothing in
    the observation said anything of the sort.

    New behaviour:
      - Wait once for networkidle (capped at 1.5s)
      - Snapshot the inventory
      - If 0 elements: poll up to N more times with short waits
        until elements appear OR we've waited long enough
      - Return a `hydration` field in {loaded, loading,
        empty_after_timeout} so the decider can tell the
        difference between "still loading" and "actually empty"
    """
    # Initial settle wait — cap networkidle which can hang
    # indefinitely on telemetry-heavy sites.
    try:
        page.wait_for_load_state("networkidle",
                                  timeout=_HYDRATION_NETWORKIDLE_MS)
    except Exception:
        pass

    inv: Dict[str, Any] = {}
    hydration = "loaded"
    last_count = 0

    for attempt in range(_HYDRATION_POLL_ATTEMPTS):
        try:
            inv = _discover_interactive_elements(
                page, None, _AGENTIC_INVENTORY_LIMIT,
            )
        except Exception as exc:
            _log(f"snapshot: discover failed (attempt {attempt+1}): {exc}")
            inv = {"elements": [], "error": str(exc)}
        elements = inv.get("elements") or []
        last_count = len(elements)
        if last_count > 0:
            hydration = "loaded"
            break
        # 0 elements — could be still mounting. Poll if attempts remain.
        if attempt < _HYDRATION_POLL_ATTEMPTS - 1:
            hydration = "loading"
            _log(f"snapshot: 0 elements (attempt {attempt+1}/"
                 f"{_HYDRATION_POLL_ATTEMPTS}) — waiting "
                 f"{_HYDRATION_POLL_WAIT_MS}ms for hydration")
            try:
                page.wait_for_timeout(_HYDRATION_POLL_WAIT_MS)
            except Exception:
                pass
        else:
            # Out of attempts; really empty.
            hydration = "empty_after_timeout"

    visible_head = ""
    try:
        visible_head = (page.locator("body").inner_text(timeout=2000) or "")
        visible_head = "\n".join(
            (line for line in visible_head.splitlines() if line.strip())
        )[:1500]
    except Exception:
        pass

    if hydration != "loaded":
        _log(f"snapshot: hydration={hydration} elements={last_count}")

    return {
        "url":               getattr(page, "url", "") or "",
        "title":             _safe_title(page),
        "inventory":         inv,
        "visible_text_head": visible_head,
        "hydration":         hydration,
    }


def _verify_done(page, verification_text: Optional[str],
                  timeout_ms: int = _AGENTIC_VERIFY_TIMEOUT_MS
                  ) -> tuple[bool, Optional[str]]:
    """Verify a task succeeded. 2026-06-08 rewrite — the previous
    version REQUIRED `verification_text` to be VISUALLY visible,
    which caused infinite replay loops on sites that hide UI
    during normal operation (YouTube hides the title overlay
    during playback → verify failed → orchestrator replayed → ...
    forever).

    Now checks in order of robustness, returning True on the
    first signal that fires:

      1. Site-specific success signals (YouTube playback: video
         element exists, !paused, currentTime > 0, URL contains
         /watch).
      2. DOM-attached text match (state='attached' instead of
         'visible'). An element being in the DOM is enough
         evidence the page reached the expected state — many
         sites hide elements during transitions/animations/
         overlays.
      3. Full document body innerText search — catches text in
         the rendered tree that get_by_text() can miss (attr
         text, slot fills, shadow DOM aria labels).

    Only returns False when all signals fail.
    """
    if not verification_text or not str(verification_text).strip():
        return True, None
    v = str(verification_text).strip()
    # Half the original timeout per check so the total ceiling
    # stays similar across 3 fallbacks.
    per_check_ms = max(1000, timeout_ms // 2)

    # ── 1. Site-specific success signals ──
    try:
        current_url = page.url or ""
    except Exception:
        current_url = ""

    # YouTube playback success — RELAXED 2026-06-08.
    # The previous version required (video.paused === false AND
    # currentTime > 0.2). That failed during ad pre-rolls and at
    # the exact moment the user's verify call fired (sometimes
    # the video element exists but the play() promise hasn't
    # resolved yet, so paused is briefly true). Result: success
    # was indistinguishable from failure → orchestrator kept
    # retrying a task that had already succeeded.
    #
    # New rule (matches what the user explicitly requested):
    #   on /watch?v= page AND a <video> element exists in DOM
    #   = SUCCESS. That's the canonical "we landed on the right
    #   page with a player ready". Whether the video is paused
    #   at this exact millisecond is irrelevant — the navigation
    #   succeeded.
    is_youtube = ("youtube.com" in current_url) or ("youtu.be" in current_url)
    if is_youtube:
        on_watch = ("/watch" in current_url) or ("watch?v=" in current_url)
        if on_watch:
            try:
                has_video = page.evaluate(
                    "() => !!document.querySelector('video')"
                )
                if has_video:
                    ev = f"YouTube /watch page with <video> element @ {current_url[:120]}"
                    _log(f"verify_done({v!r}) -> OK via YT watch+video signal")
                    return True, ev
            except Exception as exc:
                _log(f"verify_done({v!r}) YT signal probe failed: "
                     f"{exc.__class__.__name__}: {exc}")
            # Even if the JS probe failed, being on /watch?v= is
            # itself a strong signal — YouTube only routes you
            # there when a video page loaded.
            ev = f"YouTube /watch page (probe failed but URL matched) @ {current_url[:120]}"
            _log(f"verify_done({v!r}) -> OK via /watch URL alone")
            return True, ev

    # ── 2. DOM-attached text (NOT requiring visible) ──
    try:
        loc = page.get_by_text(v, exact=False).first
        loc.wait_for(state="attached", timeout=per_check_ms)
        evidence = None
        try:
            evidence = (loc.inner_text(timeout=1000) or "")[:200]
        except Exception:
            evidence = v
        _log(f"verify_done({v!r}) -> OK via DOM-attached")
        return True, evidence
    except Exception as exc:
        _log(f"verify_done({v!r}) DOM-attached failed: "
             f"{exc.__class__.__name__}: {exc}")

    # ── 3. Full-document innerText fallback ──
    # Catches text rendered into the DOM via shadow trees, slots,
    # or get_by_text-resistant nodes (e.g. inside aria-label
    # attributes on icon-only buttons).
    try:
        found = page.evaluate(
            "(needle) => document.body && "
            "document.body.innerText.toLowerCase().includes(needle.toLowerCase())",
            v,
        )
        if found:
            _log(f"verify_done({v!r}) -> OK via document.body innerText")
            return True, f"text {v!r} present in document.body"
    except Exception as exc:
        _log(f"verify_done({v!r}) innerText fallback failed: "
             f"{exc.__class__.__name__}: {exc}")

    _log(f"verify_done({v!r}) FAILED all checks (url={current_url[:80]!r})")
    return False, None


def _validate_give_up_reason(raw_reason: str,
                              state: Dict[str, Any],
                              history: List[Dict[str, Any]]) -> str:
    """When the model emits give_up, sanity-check the stated reason
    against the actual observation. If the model invented a cause
    that isn't supported by the inventory / errors / URL, rewrite
    to the LITERAL observed cause.

    Three classes of fabricated causes we catch today:
      - Login-state claims ("needs QR", "login required", "session
        expired") when no login element is in the inventory
      - "Page blocked" / "rate-limited" when hydration timed out
        with 0 elements (could be either; we report the literal
        fact and let the orchestrator decide)
      - "Page empty" claims when the inventory actually has
        elements (rare but happens after a failed click streak)
    """
    if not raw_reason:
        raw_reason = "no reason given"
    lower = raw_reason.lower()

    elements = state.get("inventory", {}).get("elements") or []
    inv_count = len(elements)
    hydration = state.get("hydration") or "loaded"

    # Build a lower-cased pool of every label/aria-label/text in
    # the current inventory so we can spot literal supporting
    # evidence with cheap substring checks.
    label_pool = []
    for el in elements:
        for k in ("aria_label", "text", "placeholder"):
            v = (el.get(k) or "").strip()
            if v:
                label_pool.append(v.lower())
    label_blob = " | ".join(label_pool)

    # Login-related fabrication detector. Words the model uses
    # when it invents a login cause.
    login_claim_markers = (
        "qr code", "qr scan", "scan the qr", "link a device",
        "needs login", "login required", "must log in", "must sign in",
        "sign in required", "session expired", "not logged in",
        "authenticate", "authentication required",
    )
    # Evidence that would make a login claim legitimate. Only
    # actual login affordances on the page.
    login_evidence_markers = (
        "qr code", "scan the qr", "link a device", "link with phone",
        "sign in", "log in", "sign-in", "log-in", "use phone number",
        "continue with google", "continue with apple",
    )

    claimed_login = any(m in lower for m in login_claim_markers)
    has_login_evidence = any(m in label_blob for m in login_evidence_markers)

    if claimed_login and not has_login_evidence:
        # Fabricated login claim — rewrite to the literal observation.
        url = (state.get("url") or "").strip()
        title = (state.get("title") or "").strip()
        if hydration in ("loading", "empty_after_timeout") and inv_count == 0:
            return (f"page returned 0 interactive elements after "
                    f"hydration {hydration}; cause unknown "
                    f"(no login/QR element observed). "
                    f"url={url!r} title={title!r}")
        # Inventory has elements but model still claimed login —
        # cite the inventory's top-level evidence pushing back.
        first_labels = ", ".join(
            f"{i+1}={lbl!r}" for i, lbl in enumerate(label_pool[:4])
        )
        return (f"agent gave up with a login claim NOT supported by "
                f"the inventory; first elements: {first_labels} "
                f"(hydration={hydration}). cause unknown.")

    # "Page blocked" / "anti-bot" / "captcha" / "empty page" claims
    # when inventory clearly has elements
    blocked_claim_markers = (
        "page blocked", "page empty", "no content",
        "nothing on the page", "blocked by", "anti-bot", "bot detection",
        "captcha", "rate limit", "rate-limit", "geo-block",
        "geo-blocked", "access denied", "403 forbidden",
    )
    blocked_claim = any(m in lower for m in blocked_claim_markers)
    if blocked_claim and inv_count >= 3:
        first_labels = ", ".join(
            f"{i+1}={lbl!r}" for i, lbl in enumerate(label_pool[:4])
        )
        return (f"agent claimed page was blocked / rate-limited / "
                f"captcha'd, but inventory has {inv_count} interactive "
                f"elements; first: {first_labels}. claim NOT supported "
                f"by observation. cause unknown.")

    return raw_reason


def _run_agentic_loop_on_worker(w: _BrowserWorker,
                                 args: Dict[str, Any]) -> Dict[str, Any]:
    """The main model-in-the-loop driver. Runs on the worker thread."""
    page = _bring_up_on_worker(w, _resolve_real_profile(
        (args.get("profile_name") or "").strip()))

    objective    = (args.get("objective") or "").strip()
    max_actions  = int(args.get("max_actions") or _AGENTIC_MAX_ACTIONS_DEFAULT)
    starting_url = (args.get("starting_url") or "").strip()

    history: List[Dict[str, Any]] = []
    actions_taken = 0

    # Optional priming navigate. Counts against the budget so we can't
    # loop on a navigate-only chain forever.
    if starting_url:
        try:
            _run_op(page, {"operation": "navigate", "url": starting_url})
            history.append({"action": "navigate",
                            "reasoning": "starting_url provided",
                            "ok": True,
                            "detail": {"navigated_to": page.url}})
        except Exception as exc:
            history.append({"action": "navigate",
                            "reasoning": "starting_url provided",
                            "ok": False,
                            "error": f"{exc.__class__.__name__}: {exc}"})
        actions_taken += 1

    last_verification_text: Optional[str] = None

    # ── Browser-loop progress guard (2026-06-09 round 2) ──
    # Track per-iter "state fingerprint": (url, hash of inventory
    # label set, last click target index). If the SAME fingerprint
    # appears for 3 consecutive iters AND the model is still
    # picking the same click target, we inject a PROGRESS_GUARD
    # nudge into the next prompt. If the FOURTH iter is still the
    # same, we forcibly emit give_up with a literal state-loop
    # reason — no fabricated cause.
    state_fingerprints: List[str] = []
    last_click_target: Optional[Any] = None
    progress_guard_warned: bool = False

    while actions_taken < max_actions:
        state = _snapshot_state(page)
        inv_elements = state['inventory'].get('elements') or []
        total_cands = state['inventory'].get('total_candidates')
        truncated = state['inventory'].get('truncated')
        cand_note = (
            f" ({total_cands} total candidates, "
            f"{'TRUNCATED' if truncated else 'kept all'})"
            if total_cands is not None else ""
        )
        _log(f"iter {actions_taken}: url={state['url']!r} "
             f"inv={len(inv_elements)} elt(s){cand_note}")

        # Compute the state fingerprint BEFORE the decision so the
        # nudge can be added to this turn's prompt if we're in a loop.
        inv_label_blob = "|".join(
            sorted(((el.get("aria_label") or el.get("text") or el.get("placeholder") or "")[:60]
                    for el in inv_elements))
        )
        state_fp = hashlib.sha1(
            (str(state.get("url", "")) + "::" + inv_label_blob)
            .encode("utf-8")
        ).hexdigest()[:16]
        state_fingerprints.append(state_fp)
        # Keep window bounded
        state_fingerprints = state_fingerprints[-4:]

        progress_guard_block: str = ""
        # 3 consecutive identical fingerprints triggers the nudge
        stuck = (
            len(state_fingerprints) >= 3
            and state_fingerprints[-1] == state_fingerprints[-2] == state_fingerprints[-3]
        )
        # 4 identical fingerprints triggers the force give_up
        very_stuck = (
            len(state_fingerprints) >= 4
            and state_fingerprints[-1] == state_fingerprints[-2]
                == state_fingerprints[-3] == state_fingerprints[-4]
        )
        if very_stuck and progress_guard_warned:
            # Force give_up — the model ignored the nudge.
            forced_reason = (
                f"progress-guard force-quit: identical page state "
                f"(url + inventory) across 4 consecutive iters "
                f"(fp={state_fp})"
            )
            _log(f"iter {actions_taken}: FORCE GIVE_UP — {forced_reason}")
            history.append({"action": "give_up",
                            "reasoning": "progress guard",
                            "ok": False,
                            "error": forced_reason,
                            "raw_give_up_reason": forced_reason})
            return {
                "_ok":             False,
                "objective":       objective,
                "actions":         history,
                "actions_taken":   actions_taken + 1,
                "current_url":     state.get("url", ""),
                "current_title":   state.get("title", ""),
                "error":           f"model forced to give up by progress guard: {forced_reason}",
                "give_up_evidence": {
                    "raw":           "(progress guard)",
                    "validated":     forced_reason,
                    "hydration":     state.get("hydration"),
                    "inv_count":     len(inv_elements),
                    "url":           state.get("url"),
                    "title":         state.get("title"),
                    "state_fingerprint": state_fp,
                },
            }
        if stuck:
            progress_guard_warned = True
            progress_guard_block = (
                "\n\nPROGRESS_GUARD NUDGE: The URL + interactive "
                "elements haven't changed across the last 3 iters. "
                "If you keep picking the same target you'll force "
                "a give_up. Change strategy NOW — pick a different "
                "element (Next page? scroll? a sibling row?), or "
                "emit give_up with a literal reason ('state loop "
                "on <url>' is fine).\n"
            )
            _log(f"iter {actions_taken}: PROGRESS GUARD — same state "
                 f"3x; nudging model to change strategy")
        # Dump the full indexed inventory so we can SEE what the model
        # saw — load-bearing for diagnosing "loops without acting"
        # bugs. Toggle off via _AGENTIC_DUMP_INVENTORY = False.
        if _AGENTIC_DUMP_INVENTORY:
            formatted = _format_inventory_for_llm(state['inventory'])
            for line in formatted.splitlines():
                _log(f"  inv: {line}")
        decision = _decide_next_action(objective, history, state,
                                        extra_nudge=progress_guard_block)
        action = (decision.get("action") or "").strip().lower()
        reasoning = decision.get("reasoning") or ""

        if not action:
            history.append({"action": "?",
                            "reasoning": "model returned no action",
                            "ok": False,
                            "error": "empty action"})
            actions_taken += 1
            continue

        if action == "done":
            last_verification_text = (
                decision.get("verification_text") or ""
            ).strip()
            _log(f"iter {actions_taken}: DONE — "
                 f"verifying {last_verification_text!r}")
            ok, evidence = _verify_done(page, last_verification_text)
            history.append({
                "action": "done",
                "reasoning": reasoning,
                "ok": ok,
                "detail": {"verification_text": last_verification_text,
                           "evidence": evidence},
            })
            return {
                "_ok":             ok,
                "objective":       objective,
                "actions":         history,
                "actions_taken":   actions_taken + 1,
                "verified":        ok,
                "verification_text": last_verification_text,
                "evidence":        evidence,
                "current_url":     page.url,
                "current_title":   _safe_title(page),
                "error":           None if ok else
                                    f"could not verify "
                                    f"{last_verification_text!r} on the page",
            }

        if action == "give_up":
            raw_reason = (decision.get("give_up_reason")
                          or "no reason given").strip()
            # ── Evidence-bound give_up reason ──
            # The model still occasionally invents a cause that
            # doesn't match what's on the page (the classic
            # "needs QR login" hallucination when the chat list
            # was actually visible). We post-validate the reason
            # against the actual inventory and rewrite to the
            # LITERAL observed cause if the claim isn't supported.
            reason = _validate_give_up_reason(
                raw_reason, state, history,
            )
            if reason != raw_reason:
                _log(f"iter {actions_taken}: GIVE_UP reason rewritten "
                     f"(unsupported by observation)\n"
                     f"  model said:  {raw_reason!r}\n"
                     f"  recorded as: {reason!r}")
            else:
                _log(f"iter {actions_taken}: GIVE_UP — {reason}")
            history.append({"action": "give_up",
                            "reasoning": reasoning,
                            "ok": False,
                            "error": reason,
                            "raw_give_up_reason": raw_reason})
            return {
                "_ok":           False,
                "objective":     objective,
                "actions":       history,
                "actions_taken": actions_taken + 1,
                "current_url":   page.url,
                "current_title": _safe_title(page),
                "error":         f"model gave up: {reason}",
                "give_up_evidence": {
                    "raw":            raw_reason,
                    "validated":      reason,
                    "hydration":      state.get("hydration"),
                    "inv_count":      len(state.get("inventory", {}).get("elements") or []),
                    "url":            state.get("url"),
                    "title":          state.get("title"),
                },
            }

        op_args = _action_to_op_args(decision)
        # Track click target for the progress-guard fingerprint
        # — same state + same click target = stuck.
        if action == "click":
            last_click_target = (decision.get("index")
                                  or decision.get("text")
                                  or decision.get("aria_label")
                                  or "?")
        actions_taken += 1
        try:
            detail = _run_op(page, op_args)
            history.append({"action": action,
                            "reasoning": reasoning,
                            "ok": True,
                            "detail": detail,
                            "args": op_args})
            _log(f"iter {actions_taken}: {action!r} OK"
                 + (f"  click_target={last_click_target!r}"
                    if action == "click" else ""))
        except Exception as exc:
            err = f"{exc.__class__.__name__}: {exc}"
            history.append({"action": action,
                            "reasoning": reasoning,
                            "ok": False,
                            "error": err,
                            "args": op_args})
            _log(f"iter {actions_taken}: {action!r} FAILED: {err} "
                 f"(model will see fresh inventory next turn)")
            # Don't break — the next iteration's state snapshot will
            # show the model the real elements; it self-corrects.

    # Cap hit without DONE.
    final_state = _snapshot_state(page)
    return {
        "_ok":           False,
        "objective":     objective,
        "actions":       history,
        "actions_taken": actions_taken,
        "current_url":   final_state["url"],
        "current_title": final_state["title"],
        "error":         (f"max actions ({max_actions}) reached without "
                          f"the model declaring done"),
    }


def _run_single_op_on_worker(w: _BrowserWorker,
                              args: Dict[str, Any]) -> Dict[str, Any]:
    """One-shot: bring browser up, run a single op, return the result
    dict (success or failure shape). Runs on the worker thread."""
    page = _bring_up_on_worker(w, _resolve_real_profile(
        (args.get("profile_name") or "").strip()))
    try:
        detail = _run_op(page, args)
        return {
            "_ok":             True,
            "operation":       args.get("operation"),
            "detail":          detail,
            "current_url":     page.url,
            "current_title":   _safe_title(page),
        }
    except Exception as exc:
        return {
            "_ok":             False,
            "operation":       args.get("operation"),
            "error":           f"{exc.__class__.__name__}: {exc}",
            "current_url":     page.url if page else "",
            "current_title":   _safe_title(page),
        }


def _run_steps_on_worker(w: _BrowserWorker,
                          steps: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Sequence of ops; first failure stops the chain. On a step
    failure we auto-run a discover inventory AND attempt ONE in-tool
    retry using the matched element from the inventory — closes the
    loop the user asked for ("USE the recovery inventory to retry").
    If retry also fails, surface the original failure with the
    inventory attached for the next user turn."""
    page = _bring_up_on_worker(w)
    results: List[Dict[str, Any]] = []
    for i, step in enumerate(steps):
        try:
            detail = _run_op(page, step)
            results.append({"step": i, "ok": True,
                            "operation": step.get("operation"),
                            "detail": detail})
            continue
        except Exception as exc:
            _log(f"step {i} FAILED: {step.get('operation')} -> "
                 f"{exc.__class__.__name__}: {exc}")
            # 1) Capture the live DOM inventory.
            recovery: Optional[Dict[str, Any]] = None
            try:
                recovery = _discover_interactive_elements(page, None, 50)
                _log(f"step {i} recovery inventory: "
                     f"{len(recovery.get('elements') or [])} element(s)")
            except Exception as rec_exc:
                _log(f"step {i} recovery inventory FAILED: "
                     f"{rec_exc.__class__.__name__}: {rec_exc}")

            # 2) Close the loop: try to retry the step ONCE using a
            #    matched element from the inventory.
            retry_ok    = False
            retry_detail: Optional[Dict[str, Any]] = None
            retry_intent: Optional[str] = None
            retry_match_summary: Optional[str] = None
            if recovery and (recovery.get("elements") or []):
                intent = _extract_intent_text(step, steps[:i])
                if intent:
                    match = _find_inventory_match(
                        recovery["elements"], intent,
                    )
                    if match:
                        retry_args = _build_retry_args(step, match, intent)
                        match_brief = (
                            f"tag={match.get('tag')!r} "
                            f"role={match.get('role')!r} "
                            f"text={(match.get('text') or '')[:40]!r} "
                            f"aria={(match.get('aria_label') or '')[:40]!r}"
                        )
                        _log(f"step {i} RETRY intent={intent!r} "
                             f"matched {match_brief}")
                        try:
                            retry_detail = _run_op(page, retry_args)
                            retry_ok = True
                            retry_intent = intent
                            retry_match_summary = match_brief
                            _log(f"step {i} RETRY succeeded")
                        except Exception as retry_exc:
                            _log(f"step {i} RETRY failed: "
                                 f"{retry_exc.__class__.__name__}: "
                                 f"{retry_exc}")
                    else:
                        _log(f"step {i} no inventory match for "
                             f"intent={intent!r}")
                else:
                    _log(f"step {i} no intent text extractable from "
                         f"failed step")

            if retry_ok:
                results.append({
                    "step":           i,
                    "ok":             True,
                    "operation":      step.get("operation"),
                    "detail":         retry_detail,
                    "recovered":      True,
                    "recovery_intent": retry_intent,
                    "recovery_match":  retry_match_summary,
                })
                continue

            # 3) No retry path or retry also failed — surface failure +
            #    the inventory for the next user turn.
            results.append({
                "step":      i,
                "ok":        False,
                "operation": step.get("operation"),
                "error":     f"{exc.__class__.__name__}: {exc}",
                "discovered_on_failure": recovery,
            })
            return {
                "_ok":             False,
                "steps_run":       i,
                "results":         results,
                "current_url":     page.url,
                "current_title":   _safe_title(page),
                "error":           f"step {i} ({step.get('operation')}) failed: {exc}",
                "discovered_on_failure": recovery,
            }
    return {
        "_ok":             True,
        "steps_run":       len(steps),
        "results":         results,
        "current_url":     page.url,
        "current_title":   _safe_title(page),
    }


# ── Handler (caller-thread surface) ────────────────────────
def _handle(args: Dict[str, Any]) -> Dict[str, Any]:
    """Public tool entrypoint. Wraps _handle_inner in an outer
    try/except so NO exception path escapes to the router — every
    failure mode (Chrome subprocess crash, worker death, schema
    mismatch, unexpected None, etc.) becomes a structured envelope.
    This is the universal crash guard that keeps G responsive when
    the browser tool itself blows up."""
    try:
        out = _handle_inner(args)
    except Exception as exc:
        _log(f"_handle uncaught: {exc.__class__.__name__}: {exc}")
        return {
            "success": False,
            "result":  None,
            "error":   (f"browser tool uncaught "
                        f"{exc.__class__.__name__}: {exc}"),
            "summary": (f"The browser tool hit an unexpected "
                        f"{exc.__class__.__name__}. Try again."),
        }
    # Defensive shape check — handler bug or schema drift must not
    # surface as a None / non-dict to the router.
    if not isinstance(out, dict):
        _log(f"_handle returned {type(out).__name__} (not dict)")
        return {
            "success": False, "result": None,
            "error":   f"_handle returned {type(out).__name__}",
            "summary": "Browser tool returned an unexpected shape.",
        }
    return out


def _handle_inner(args: Dict[str, Any]) -> Dict[str, Any]:
    # Fast-fail if playwright isn't installed so we never hang on
    # _get_worker() → _ready.wait() with a dead thread.
    try:
        import playwright  # noqa: F401  (just checking availability)
    except ImportError:
        _log("playwright not installed — browser tool unavailable")
        return {
            "success": False, "result": None,
            "error":   "playwright not installed",
            "summary": ("I need Playwright to drive the browser. "
                        "Run: pip install playwright && "
                        "playwright install chromium"),
        }

    if not _control_enabled():
        _log("REFUSED (CONTROL_ENABLED off)")
        return {"success": False, "result": None,
                "error":   "CONTROL_ENABLED is off",
                "summary": "Control's off. Flip it on first."}

    objective    = (args.get("objective") or "").strip()
    has_objective = bool(objective)
    steps        = args.get("steps")
    has_steps    = isinstance(steps, list) and bool(steps)
    has_op       = bool(args.get("operation"))

    if not (has_objective or has_steps or has_op):
        return {"success": False, "result": None,
                "error":   "missing `objective` / `operation` / `steps`",
                "summary": "Tell me what to do in the browser."}

    final_summary = (args.get("final_summary") or "").strip()

    worker = _get_worker()

    # All Playwright work runs on the worker thread. The handler's
    # only job is to dispatch + shape the envelope. The worker raises
    # BrowserAbort when CDP isn't usable and persistent fallback isn't
    # allowed — we catch that here and turn it into a clear voice line.
    try:
        if has_objective:
            inner = worker.call(_run_agentic_loop_on_worker, args)
        elif has_steps:
            inner = worker.call(_run_steps_on_worker, steps)
        else:
            inner = worker.call(_run_single_op_on_worker, args)
    except BrowserAbort as exc:
        _log(f"ABORT: {exc}")
        return {
            "success": False,
            "result":  {"connection_path": worker.connection_path,
                        "abort": True},
            "error":   "browser abort: chrome blocking debug port",
            "summary": str(exc),
        }
    except Exception as exc:
        _log(f"worker call FAILED: {exc.__class__.__name__}: {exc}")
        return {
            "success": False,
            "result":  {"connection_path": worker.connection_path},
            "error":   f"browser worker error: {exc}",
            "summary": f"Browser blew up: {exc}",
        }

    # ── Shape the envelope from inner ─────────────────────────
    # OBJECTIVE mode first: the agentic loop. Verified-done → success.
    # Anything else → honest failure, NEVER the optimistic final_summary.
    if has_objective:
        ok = bool(inner.get("_ok"))
        verified = bool(inner.get("verified"))
        actions = inner.get("actions") or []
        actions_taken = inner.get("actions_taken") or len(actions)
        current_title = inner.get("current_title") or ""
        if ok:
            # The model declared done AND _verify_done passed (or the
            # model omitted verification_text — treat as opt-out). If
            # the user passed a send-shape final_summary AND the model
            # ALSO produced a verification_text that matched, we trust
            # the claim. If the model emitted 'done' without
            # verification_text on a send-shape claim, suppress (no
            # proof).
            if final_summary and _is_send_claim(final_summary) \
                    and not (inner.get("verification_text") or "").strip():
                _log(f"SUPPRESSED unverified send-claim summary "
                     f"(objective mode): {final_summary!r} "
                     f"(model declared 'done' with no verification_text)")
                summary = _suppressed_send_summary(
                    actions_taken, current_title,
                )
            else:
                summary = (
                    final_summary
                    or f"Done — {actions_taken} action(s) on "
                       f"{current_title!r}."
                )
            return {
                "success": True,
                "result": {
                    "connection_path":   worker.connection_path,
                    "objective":         inner.get("objective"),
                    "actions_taken":     actions_taken,
                    "verified":          verified,
                    "verification_text": inner.get("verification_text"),
                    "evidence":          inner.get("evidence"),
                    "current_url":       inner.get("current_url"),
                    "current_title":     current_title,
                    "actions":           actions,
                },
                "error":   None,
                "summary": summary,
            }
        # FAILED: max actions, give_up, or verify_done miss.
        err = inner.get("error") or "unknown failure"
        return {
            "success": False,
            "result": {
                "connection_path":   worker.connection_path,
                "objective":         inner.get("objective"),
                "actions_taken":     actions_taken,
                "verified":          False,
                "verification_text": inner.get("verification_text"),
                "current_url":       inner.get("current_url"),
                "current_title":     current_title,
                "actions":           actions,
            },
            "error":   err,
            "summary": (f"Couldn't complete that — {err} "
                        f"(tried {actions_taken} action(s)). "
                        f"Check the chat to see how far it got."),
        }

    # Shape the envelope from inner.
    if has_steps:
        if inner.get("_ok"):
            # Anti-lie gate: if final_summary claims a send/post/etc
            # happened, the steps array MUST contain a verification op
            # (wait_for with text, or read). Otherwise swap the
            # optimistic claim for an honest neutral. Non-send
            # final_summaries (e.g. 'Opened gmail.com.') pass through.
            if final_summary and _is_send_claim(final_summary) \
                    and not _has_verification_step(steps):
                _log(f"SUPPRESSED unverified send-claim summary: "
                     f"{final_summary!r} (no verification step in steps)")
                effective_summary = _suppressed_send_summary(
                    inner.get("steps_run"),
                    inner.get("current_title") or "",
                )
            else:
                effective_summary = (
                    final_summary
                    or f"Ran {inner.get('steps_run')} browser "
                       f"step(s) on "
                       f"{inner.get('current_title')!r}."
                )
            return {
                "success": True,
                "result": {
                    "connection_path": worker.connection_path,
                    "steps_run":       inner.get("steps_run"),
                    "results":         inner.get("results"),
                    "current_url":     inner.get("current_url"),
                    "current_title":   inner.get("current_title"),
                },
                "error":   None,
                "summary": effective_summary,
            }
        # FAILURE path: do NOT honour final_summary. The model populates
        # it as the planned-success line — letting it win here speaks
        # 'Sent X to Y.' after a step blew up (the round-1 trace bug).
        # Mirror the single-op failure branch below: build the line
        # strictly from the actual error.
        recovery_inv = inner.get("discovered_on_failure") or {}
        n_recovered = len(recovery_inv.get("elements") or [])
        recovery_hint = (
            f" (auto-inventoried {n_recovered} real element"
            f"{'s' if n_recovered != 1 else ''} for retry)"
            if n_recovered else ""
        )
        return {
            "success": False,
            "result": {
                "connection_path": worker.connection_path,
                "steps_run":       inner.get("steps_run"),
                "results":         inner.get("results"),
                "current_url":     inner.get("current_url"),
                "current_title":   inner.get("current_title"),
                "discovered_on_failure": recovery_inv or None,
            },
            "error":   inner.get("error"),
            "summary": (f"Browser stopped at step "
                        f"{inner.get('steps_run')}: "
                        f"{inner.get('error')}{recovery_hint}"),
        }

    # Single op
    if inner.get("_ok"):
        op = inner.get("operation")
        # Single-op anti-lie gate: a lone press / click / type can
        # only PERFORM an action — it cannot ALSO verify the action
        # landed (verification is a separate read / wait_for). So any
        # send-shape final_summary on a single op is unverified by
        # definition. Suppress and speak the honest neutral. Non-send
        # final_summaries (e.g. 'Opened gmail.com') pass through.
        if final_summary and _is_send_claim(final_summary):
            _log(f"SUPPRESSED unverified send-claim summary on single "
                 f"op {op!r}: {final_summary!r}")
            effective_summary = _suppressed_send_summary(
                None, inner.get("current_title") or "",
            )
        else:
            effective_summary = (
                final_summary
                or _summary_for(op, inner.get("detail"), inner)
            )
        return {
            "success": True,
            "result": {
                "connection_path": worker.connection_path,
                "operation":       op,
                "detail":          inner.get("detail"),
                "current_url":     inner.get("current_url"),
                "current_title":   inner.get("current_title"),
            },
            "error":   None,
            "summary": effective_summary,
        }
    return {
        "success": False,
        "result": {
            "connection_path": worker.connection_path,
            "operation":       inner.get("operation"),
            "current_url":     inner.get("current_url"),
            "current_title":   inner.get("current_title"),
        },
        "error":   inner.get("error"),
        "summary": f"Browser {inner.get('operation')} failed: "
                   f"{inner.get('error')}",
    }


def _summary_for(op: str, detail: Any, inner: Dict[str, Any]) -> str:
    """One-line voice line for single-op success. The router LLM can
    override this by passing `final_summary` — this is just the
    fallback. We read URL/title from the worker-returned `inner` dict
    rather than a Page object since Playwright objects don't cross
    threads."""
    current_url   = (inner or {}).get("current_url",   "")
    current_title = (inner or {}).get("current_title", "")
    if op == "navigate":
        return f"Opened {(detail or {}).get('title') or current_url}."
    if op == "click":
        target = (detail or {}).get("clicked_text") \
                 or (detail or {}).get("clicked_via") \
                 or (detail or {}).get("clicked_selector") \
                 or "the target"
        return f"Clicked {target}."
    if op == "type":
        return f"Typed {((detail or {}).get('chars') or 0)} chars."
    if op == "press":
        return f"Pressed {(detail or {}).get('pressed') or '?'}."
    if op == "wait_for":
        return f"{(detail or {}).get('waited_for')!r} appeared."
    if op == "read":
        text = (detail or {}).get("text") or ""
        head = (text.strip().splitlines() or [""])[0][:120]
        return head or "(empty)"
    if op == "get_state":
        title = (detail or {}).get("title") or current_url
        return f"On {title!r}."
    if op == "discover":
        inv = (detail or {}).get("discovered") or {}
        n = len(inv.get("elements") or [])
        region = inv.get("region") or "body"
        return (f"Inventoried {n} interactive element"
                f"{'s' if n != 1 else ''} in {region!r}.")
    return "Done."


# ── Registration ─────────────────────────────────────────────
def register_browser_tool() -> None:
    register(Tool(
        name="browser",
        description=(
            "Drive Chrome via Chrome DevTools Protocol to do ANY task "
            "on a website or web app. THIS IS THE TOOL FOR: WhatsApp "
            "messaging, YouTube playback, Gmail, Twitter/X, GitHub, "
            "Linear, Discord, Slack, Notion, Spotify Web, web searches, "
            "any URL, any website, ANY app that has a web version. "
            "\n\n"
            "DEFAULT-TO-WEB rule (critical): the user does NOT have to "
            "say 'web' or name the URL. Route HERE for ALL of these:\n"
            "  • 'open whatsapp', 'message Om', 'text Alice', 'DM Bob', "
            "'send X to Y on whatsapp' → navigate to web.whatsapp.com "
            "and run the send flow.\n"
            "  • 'play despacito', 'play <song>', 'play music', "
            "'put on <track>' → navigate to youtube.com and play.\n"
            "  • 'check gmail', 'open email', 'send an email to X' → "
            "navigate to mail.google.com.\n"
            "  • 'search for X', 'look up Y', 'google Z' → google.com.\n"
            "  • 'post a tweet', 'tweet X' → twitter.com (or x.com).\n"
            "  • 'open <name of any website>' / any URL → navigate.\n"
            "Because the desktop visual control engine is DISABLED, "
            "this tool is the ONLY way to do anything on these apps. "
            "If you're tempted to refuse with 'none' because the user "
            "said 'whatsapp' instead of 'whatsapp web' — DON'T. Route "
            "here.\n\n"
            "Profile model: runs in a DEDICATED Chrome profile at "
            "%LOCALAPPDATA%\\Google\\Chrome\\CuaProfile, separate from "
            "the user's main Chrome (so the user's main browser is "
            "never disturbed). The profile persists logins across "
            "sessions — on first use of a site (WhatsApp Web, Gmail), "
            "the user signs in once and that login persists. "
            "\n\n"
            "TWO MODES — pick by task shape:\n\n"
            "(A) objective MODE (PREFERRED for dynamic tasks). Pass "
            "{objective:'<one sentence>'} plus optional "
            "starting_url. The tool runs a MODEL-IN-THE-LOOP driver: "
            "each turn it snapshots the live DOM and asks the brain "
            "LLM for the next single action; on any selector miss "
            "the next turn shows the REAL elements so it self-"
            "corrects. Capped at 15 actions by default. ALWAYS use "
            "this for: messaging a contact (WhatsApp/Discord/Slack), "
            "playing a named song, opening a specific email, posting "
            "a tweet — anything where the right click target depends "
            "on the live page state. For send tasks the loop's "
            "'done' action requires verification_text, which the "
            "tool re-reads before claiming success.\n\n"
            "(B) steps[] / single operation MODE (for tight "
            "programmatic control). Set `operation` for one op, or "
            "`steps:[...]` for a fixed pre-planned chain. Use only "
            "when you know the exact mechanical actions and don't "
            "need self-correction (navigate to a URL, read the body, "
            "discover the page). A wrong selector kills the chain — "
            "fall back to objective mode if you're uncertain.\n\n"
            "Operations (used by both modes): "
            "navigate(url) | click(...) | type(...,text) | press(key) | "
            "read(...) | wait_for(...) | get_state() | discover(...). "
            "\n\n"
            "LOCATOR STRATEGY — STOP GUESSING data-testids and title=. "
            "Prefer SEMANTIC locators that resolve against the live DOM "
            "at runtime. In order of preference:\n"
            "  1. `text` (VISIBLE TEXT) — most robust for click / "
            "wait_for / read. For 'click the contact named X', "
            "'wait for X to appear in search results', 'tap the song "
            "called Y' — pass `text: 'X'`. Playwright's get_by_text "
            "walks the rendered DOM and matches visible characters. "
            "Beats every attribute-based guess for human-named items.\n"
            "  2. `role` + `name` — Playwright accessibility tree. "
            "{role:'textbox', name:'Search'} matches an element with "
            "accessible name containing 'Search' (case-insens. "
            "substring). Best for inputs / buttons / links by their "
            "ARIA role.\n"
            "  3. `aria_label` — substring match on aria-label "
            "attribute. {aria_label:'Type a message'} → builds "
            "[aria-label*='Type a message'].\n"
            "  4. `placeholder` — partial / case-insensitive match on "
            "input placeholder. {placeholder:'Search...'}.\n"
            "  5. `selector` / `selectors` — explicit CSS as a last "
            "resort. Use `selectors: [a, b, c]` to pass multiple "
            "candidates tried in order (each gets full timeout).\n\n"
            "RULE OF THUMB: human-named things (contacts, songs, "
            "chats, articles, buttons with visible labels) → `text`. "
            "Form inputs / generic widgets → `role` + `name` or "
            "`aria_label` or `placeholder`. Never invent a "
            "[data-testid='...'] or [title*='...'] from memory — those "
            "are app-version-dependent and the tool can't fix wrong "
            "guesses without retrying.\n\n"
            "DISCOVER pattern — when you don't know the page's "
            "structure (unfamiliar site, suspected DOM change, last "
            "attempt timed out): call the `discover` op as a SINGLE "
            "op call to read the live DOM. Returns an inventory of "
            "interactive elements with their tag / role / aria_label "
            "/ placeholder / text / candidate_selectors. Copy a "
            "selector from `candidate_selectors` straight into your "
            "next call's `selector` field. Use `region_selector` to "
            "scope (e.g. 'div#side' for sidebar). Default limit: 50.\n\n"
            "RECOVERY (automatic) — if a step in `steps[]` fails AND "
            "the failed step has a recoverable intent (e.g. it was "
            "trying to find a contact by name), the tool will "
            "AUTOMATICALLY: (a) snapshot the live DOM, (b) find the "
            "matching element by visible text / aria-label, (c) retry "
            "the step using the matched element's real selectors. The "
            "result.results[N] entry will carry `recovered: true` and "
            "`recovery_match: '<element summary>'` when this happens. "
            "If the retry ALSO fails, `result.discovered_on_failure` "
            "carries the inventory the model can read on the next user "
            "turn. This means: chain your steps confidently, but USE "
            "`text` / `role` / `aria_label` to give the recovery layer "
            "something to anchor on.\n\n"
            "For multi-step workflows ('open whatsapp and message Om "
            "hello'), pass `steps`: an array of operation dicts "
            "executed in order. Always pass `final_summary` — the "
            "one-line voice line G says when the workflow finishes "
            "('Sent \"yo\" to Om Parekh on WhatsApp Web', 'Opened "
            "gmail.com', etc.). Send-shape claims "
            "(sent/messaged/posted/replied/submitted) REQUIRE a "
            "verification step in `steps` (a wait_for whose `text` "
            "field contains a substring of the typed message) — "
            "otherwise the tool will speak a neutral 'send not auto-"
            "verified' line instead of the claim.\n\n"
            "NOT for: native desktop apps with NO web version (use "
            "filesystem/shell for what you can; refuse cleanly via "
            "'none' if no tool fits). NOT for local files on disk "
            "(use filesystem). NOT for shell commands (use shell)."
        ),
        input_schema=_INPUT_SCHEMA,
        handler=_handle,
    ))
