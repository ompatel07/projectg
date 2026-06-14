"""Subprocess client for trycua's `cua-driver` binary.

cua-driver is a long-running daemon (`cua-driver serve`) listening on a
Windows named pipe (`\\\\.\\pipe\\cua-driver`). One-shot CLI invocations
(`cua-driver call <tool> <json>`) proxy to the daemon, so per-window
state (element_index cache, agent-cursor overlay) is preserved across
calls — that's the property that makes get_window_state → click(idx)
workflows possible from Python without speaking MCP stdio ourselves.

Why subprocess + CLI and not MCP?
  - Speaking MCP stdio from Python means JSON-RPC framing, tool-list
    discovery, initialization handshakes, persistent pipe management.
  - `cua-driver call` is one-line, fully synchronous, returns JSON. The
    daemon already carries the state, so we get the same correctness
    with a fraction of the integration surface.

Why a singleton client?
  - Each subprocess call has ~30ms fork overhead. Doesn't matter for our
    iteration cadence (~1 call per second per turn). We don't bother
    pooling.
  - The daemon's element-cache is process-global, scoped per (pid,
    window_id). Any Python process talking to the same daemon sees the
    same cache. So a fresh CuaDriverClient on every turn is fine.

Returns/errors:
  - Success: parsed JSON dict (or {"_text": "..."} for tools that emit
    plain text on success, like kill_app).
  - Schema/protocol failure (bad args, missing pid, unknown tool): dict
    with {"_error": "..."} carrying the daemon's stderr. The caller (the
    orchestrator's tool handler) reflects this back to the model so it
    self-corrects on the next iteration — same pattern os_control used.
  - Process failure (binary missing, daemon dead, timeout): raises
    CuaDriverError. The engine catches and returns a voice line.

The driver binary lives at the path install.ps1 creates. We resolve it
once at module import; if the path is wrong (custom $env:CUA_DRIVER_RS_HOME,
older layout), the user gets a clear error pointing at the installer.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional

_logger = logging.getLogger("os_control.cua")


class CuaDriverError(RuntimeError):
    """Raised when the cua-driver binary is missing, the daemon is
    unreachable, or a subprocess call times out — i.e. errors that aren't
    the model's fault and that the engine should surface to the user."""


# ── Binary resolution ────────────────────────────────────────
# install.ps1 puts cua-driver.exe under
#   %LOCALAPPDATA%\Programs\Cua\cua-driver\bin\cua-driver.exe
# (older v0.2.13 layout used Programs\trycua\cua-driver-rs\, auto-migrated
# by re-running install.ps1). We try the canonical path first, then PATH
# as a fallback so a user who relocated the install via $env:CUA_DRIVER_RS_INSTALL_DIR
# still works.

_DEFAULT_PATH = os.path.expandvars(
    r"%LOCALAPPDATA%\Programs\Cua\cua-driver\bin\cua-driver.exe"
)


def resolve_binary() -> str:
    """Locate cua-driver.exe. Cached after first lookup. Raises
    CuaDriverError with a fix-it message if not found."""
    cached = getattr(resolve_binary, "_cached", None)
    if cached:
        return cached
    if os.path.exists(_DEFAULT_PATH):
        resolve_binary._cached = _DEFAULT_PATH    # type: ignore[attr-defined]
        return _DEFAULT_PATH
    # Fall back to PATH lookup
    which = shutil.which("cua-driver") or shutil.which("cua-driver.exe")
    if which:
        resolve_binary._cached = which            # type: ignore[attr-defined]
        return which
    raise CuaDriverError(
        "cua-driver.exe not found. Run install.ps1:\n"
        "  irm https://raw.githubusercontent.com/trycua/cua/main/"
        "libs/cua-driver/scripts/install.ps1 | iex"
    )


# ── Daemon health ────────────────────────────────────────────
# The element_index cache only persists if the daemon (`cua-driver serve`)
# is running. Without it every call is a fresh process with an empty
# cache and the orchestrator loop deadlocks on "Element N not in cache".

def daemon_running() -> bool:
    """True if `cua-driver status` reports the daemon up. Returns False
    on any failure — we don't want a temporary timeout to look like
    'running' and have the engine then break on the first real call."""
    try:
        proc = subprocess.run(
            [resolve_binary(), "status"],
            capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=10.0,
        )
    except Exception as exc:
        _logger.warning("daemon status check failed: %s", exc)
        return False
    return proc.returncode == 0 and "is running" in (proc.stdout or "")


# Possible values from _autostart_query() — surfaced into the bring-up
# chain so we can branch on the actual state instead of guessing.
_AUTOSTART_REGISTERED     = "registered"
_AUTOSTART_NOT_REGISTERED = "not-registered"
_AUTOSTART_UNKNOWN        = "unknown"


def _autostart_query() -> tuple[str, str]:
    """Parse `cua-driver autostart status`. Returns (state, diag).
    `state` is one of 'registered' | 'not-registered' | 'unknown'.
    `diag` carries the raw stdout/stderr when the parse failed so
    the bring-up chain can surface a real error instead of swallowing it.

    Bug fix (2026-05-31): cua-driver prints the literal string
    'not-registered' (hyphen, no space). The old check was
    `'registered' in out and 'not registered' not in out` — with a
    SPACE. That made the substring check return True for 'not-registered'
    and the bring-up chain skipped `autostart enable`, then `kick`
    failed because the task didn't exist. Now we test for the
    hyphenated form explicitly before falling through to the bare
    'registered' match.
    """
    try:
        proc = subprocess.run(
            [resolve_binary(), "autostart", "status"],
            capture_output=True, text=True, timeout=10.0,
        )
    except Exception as exc:
        return _AUTOSTART_UNKNOWN, f"query raised: {exc.__class__.__name__}: {exc}"
    out = (proc.stdout or "").strip().lower()
    err = (proc.stderr or "").strip()
    # cua-driver emits a single token. Hyphen form first so it doesn't
    # match the bare 'registered' check below.
    if "not-registered" in out or "not registered" in out:
        return _AUTOSTART_NOT_REGISTERED, err
    if "registered" in out:
        return _AUTOSTART_REGISTERED, err
    return _AUTOSTART_UNKNOWN, err or f"unparseable autostart status: {out[:200]!r}"


def _autostart_registered() -> bool:
    """Back-compat boolean wrapper for callers that only need yes/no."""
    return _autostart_query()[0] == _AUTOSTART_REGISTERED


def _run_cua_subcommand(binary: str, args: list[str],
                         timeout: float) -> tuple[bool, str]:
    """Run a `cua-driver <args...>` subcommand. Returns (success, error_msg).
    On non-zero exit, surfaces what cua-driver said in stderr/stdout
    so the bring-up chain can print the REAL reason instead of just
    'exit 1'."""
    try:
        proc = subprocess.run(
            [binary, *args],
            capture_output=True, text=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return False, f"timed out after {timeout}s"
    except Exception as exc:
        return False, f"raised: {exc.__class__.__name__}: {exc}"
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout or "").strip()[:400]
        return False, msg or f"exit {proc.returncode}"
    return True, ""


def _spawn_serve_detached(binary: str) -> tuple[bool, str]:
    """Fire-and-forget `cua-driver serve` as a detached background
    process. Used as the fallback when autostart can't be registered
    (domain policy, missing admin, schtasks misbehaving). Less stable
    than the Scheduled Task path on Windows — sometimes SIGSEGVs after
    a few calls — but better than no daemon at all."""
    creationflags = 0
    if sys.platform == "win32":
        DETACHED_PROCESS         = 0x00000008
        CREATE_NEW_PROCESS_GROUP = 0x00000200
        creationflags = DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
    try:
        subprocess.Popen(
            [binary, "serve"],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creationflags, close_fds=True,
        )
        return True, ""
    except Exception as exc:
        return False, f"{exc.__class__.__name__}: {exc}"


def _poll_daemon_up(timeout_s: float) -> bool:
    """Poll daemon_running() until True or timeout. Returns whether
    the daemon came up within the window."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if daemon_running():
            return True
        time.sleep(0.4)
    return False


def ensure_daemon(timeout_s: float = 10.0) -> bool:
    """Self-healing daemon bring-up:

        step 1 — daemon already running? → done
        step 2 — query autostart task state
        step 3 — if not registered, run `autostart enable`
        step 4 — if registered (or just registered), run `autostart kick`
        step 5 — poll for daemon
        step 6 — if still down, fall back to spawning `cua-driver serve`
        step 7 — poll again; return False only if everything failed

    Prints one line per step with the real error message when a step
    fails. main.py just calls this and reads the surfaced log. Returns
    True iff the daemon is reachable when the function returns.

    Why this is non-trivial:
      - cua-driver's GUI tools (click, type_text, get_window_state)
        require access to the interactive WinSta0 window station. A
        detached Popen daemon can't open WinSta0 and SIGSEGVs after a
        handful of calls.
      - The documented stable path is the Scheduled Task at
        RunLevel=Highest + LogonType=Interactive, which lands the
        daemon in Session 1+ with an attached desktop.
      - The Task has to be registered (`autostart enable`) before
        `autostart kick` can fire it. If we skip the registration
        check, kick fails with the cryptic 'schtasks /Run failed:
        cannot find the file specified'.
      - Direct `serve` works as a last resort even though it's the
        less stable path.
    """
    # step 1 — already up?
    if daemon_running():
        return True

    binary = resolve_binary()
    print("[cua-driver] daemon not running — running self-heal chain",
          flush=True)

    # step 2 — query
    state, diag = _autostart_query()
    print(f"[cua-driver]   autostart status: {state}"
          + (f"  ({diag[:200]})" if diag else ""),
          flush=True)

    # step 3 — register if needed
    if state != _AUTOSTART_REGISTERED:
        if state == _AUTOSTART_NOT_REGISTERED:
            print("[cua-driver]   step: register autostart task "
                  "(`cua-driver autostart enable`)", flush=True)
        else:
            print("[cua-driver]   step: status unknown — try `autostart "
                  "enable` anyway", flush=True)
        ok, err = _run_cua_subcommand(binary, ["autostart", "enable"],
                                       timeout=30.0)
        if ok:
            print("[cua-driver]     autostart enable: OK", flush=True)
            state = _AUTOSTART_REGISTERED
        else:
            print(f"[cua-driver]     autostart enable FAILED: {err}",
                  flush=True)
            # don't return yet — step 6 (direct serve) can still save us

    # step 4 — kick the task (only meaningful if it's registered)
    if state == _AUTOSTART_REGISTERED:
        print("[cua-driver]   step: kick autostart "
              "(`cua-driver autostart kick`)", flush=True)
        ok, err = _run_cua_subcommand(binary, ["autostart", "kick"],
                                       timeout=30.0)
        if ok:
            print("[cua-driver]     autostart kick: OK", flush=True)
            # step 5 — poll
            if _poll_daemon_up(timeout_s):
                print("[cua-driver] daemon UP via autostart path",
                      flush=True)
                return True
            print(f"[cua-driver]   daemon didn't come up within {timeout_s:.0f}s",
                  flush=True)
        else:
            print(f"[cua-driver]     autostart kick FAILED: {err}",
                  flush=True)

    # step 6 — direct serve fallback
    print("[cua-driver]   step: fallback to direct `cua-driver serve` "
          "subprocess", flush=True)
    ok, err = _spawn_serve_detached(binary)
    if not ok:
        print(f"[cua-driver]     direct serve FAILED to spawn: {err}",
              flush=True)
        return False
    print("[cua-driver]     spawned cua-driver serve (detached)",
          flush=True)

    # step 7 — last poll
    if _poll_daemon_up(5.0):
        print("[cua-driver] daemon UP via direct-serve fallback "
              "(less stable than autostart)", flush=True)
        return True

    print("[cua-driver] daemon STILL not running after all paths — "
          "visual control will not work", flush=True)
    return False


# ── Client ──────────────────────────────────────────────────
class CuaDriverClient:
    """Thin wrapper around `cua-driver call <tool> <json>`.

    Lifecycle: instantiate at the start of a turn, call .ensure_ready()
    once (auto-spawns daemon if needed), then issue tool calls via .call().
    Threadsafe — each .call() spawns its own subprocess.
    """

    def __init__(self, *, default_timeout_s: float = 30.0) -> None:
        self._binary = resolve_binary()
        self._default_timeout = float(default_timeout_s)

    def ensure_ready(self) -> None:
        """Confirm the daemon is reachable. Auto-start if not. Raises
        CuaDriverError if it can't be brought up — engine catches and
        returns a voice line instead of a crash."""
        if not ensure_daemon():
            raise CuaDriverError(
                "cua-driver daemon won't start. Try `cua-driver serve` "
                "in a terminal to see the actual error."
            )

    # Markers that mean the daemon went away mid-call. We auto-restart
    # and retry once when we see these, since they're recoverable —
    # unlike a tool-level error which should be reflected back to the
    # model so it picks a different action.
    _DAEMON_DEAD_MARKERS = (
        "daemon is not running",
        "could not connect to",
        "the system cannot find the file",   # pipe gone
        "no process is on the other end of the pipe",
        "connection refused", "broken pipe",
    )

    def _is_daemon_dead(self, stderr: str) -> bool:
        low = (stderr or "").lower()
        return any(m in low for m in self._DAEMON_DEAD_MARKERS)

    def call(self, tool: str, args: Optional[Dict[str, Any]] = None,
             *, timeout_s: Optional[float] = None) -> Dict[str, Any]:
        """Invoke a cua-driver tool by name. Returns the daemon's JSON
        response as a dict.

        On structured tool error (background_unavailable, bad pid, unknown
        element index, etc.) the returned dict carries `_error: True` and
        `_stderr: "<message>"`. The caller surfaces that as a tool_result
        so the model self-corrects.

        If the daemon died between calls (SIGSEGV is a known cua-driver
        failure mode on Windows when spawned non-interactively), we try
        to bring it back via ensure_daemon() and retry the call ONCE. We
        don't retry repeatedly — a daemon that crashes twice in a row
        is broken in a way the engine layer can't fix.

        Plain-text-on-success tools (kill_app prints '✅ Terminated pid …')
        are wrapped as {"_text": "..."} since the orchestrator expects a
        dict everywhere.
        """
        timeout = timeout_s if timeout_s is not None else self._default_timeout
        result = self._call_once(tool, args, timeout)
        if (result.get("_error")
                and self._is_daemon_dead(result.get("_stderr", ""))):
            _logger.warning("cua-driver daemon died on %s — restarting and "
                            "retrying once", tool)
            if ensure_daemon():
                result = self._call_once(tool, args, timeout)
        return result

    def _call_once(self, tool: str, args: Optional[Dict[str, Any]],
                   timeout: float) -> Dict[str, Any]:
        payload = json.dumps(args or {}, ensure_ascii=False)
        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                [self._binary, "call", tool, payload],
                capture_output=True, text=True, encoding="utf-8",
                errors="replace", timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return {"_error": True,
                    "_stderr": f"cua-driver call {tool} timed out",
                    "_elapsed_ms": int((time.monotonic() - t0) * 1000)}
        elapsed_ms = int((time.monotonic() - t0) * 1000)

        if proc.returncode != 0:
            return {
                "_error": True,
                "_stderr": (proc.stderr or "").strip()[:1000]
                           or f"cua-driver exit {proc.returncode}",
                "_elapsed_ms": elapsed_ms,
            }

        out = proc.stdout
        try:
            data = json.loads(out)
            if isinstance(data, dict):
                data.setdefault("_elapsed_ms", elapsed_ms)
            return data if isinstance(data, dict) else {"_data": data,
                                                          "_elapsed_ms": elapsed_ms}
        except json.JSONDecodeError:
            # Plain-text success path (kill_app etc.)
            return {"_text": (out or "").strip()[:500],
                    "_elapsed_ms": elapsed_ms}


# Convenience for ad-hoc scripts (test harness, debugging).
_default_client: Optional[CuaDriverClient] = None


def get_client() -> CuaDriverClient:
    """Lazy module-level singleton. Use in scripts; in the engine prefer
    constructing CuaDriverClient() explicitly at turn start."""
    global _default_client
    if _default_client is None:
        _default_client = CuaDriverClient()
    return _default_client
