"""
agentic/tools_shell.py — shell command execution.

Registered as 'shell'. Runs commands via subprocess (cmd.exe on Windows),
captures stdout/stderr/exit, returns the standard envelope. Built to the
same pattern as tools_filesystem.py — one file, one registered tool,
matches input_schema described to the router LLM.

GUARDRAILS (all six built in from the start, not bolt-ons):

  1. CONTROL_ENABLED gate
       If the global control flag is off, the tool refuses, same as
       every other capability that touches the user's machine.

  2. ABSOLUTE BLOCKLIST (hardened 2026-05-30 after a shutdown leaked
     through the old narrow-pattern catastrophic gate)
       Hardcoded patterns we NEVER run regardless of consent. Power,
       restart, reboot, logoff, format, diskpart, bcdedit, mass system
       deletes, critical process kills, registry deletion, service stop,
       boot-config edits, shadow-copy deletes — all matched on word
       boundaries with no flag-specific patterns. Returns
       {success: false, blocked: true, error: "blocked: forbidden command"}
       BEFORE any subprocess.run call. The `confirmed=true` flag has
       NO effect on this gate.

  3. Confirmation gate for destructive commands
       Tokens like del, rm, rmdir, rd, erase, format, reg delete,
       shutdown, diskpart, sc delete, drop table, truncate, cipher
       trigger a confirmation envelope. The tool does NOT run; it
       returns success=False with `needs_confirmation=true` and the
       pending command. The next call with `confirmed=true` runs it
       (assuming it's not also catastrophic).

  4. Timeout
       30 seconds wall-clock. After that the subprocess is killed and
       we return a timeout error so G doesn't freeze mid-conversation.

  5. Working dir default
       Defaults to G's workspace (the project's g_workspace folder), NOT the
       process cwd which during a G session is the project root. The
       caller can override via working_dir.

  6. Session log
       Every command (allowed, blocked, or pending) gets logged to
       stdout AND the session log file BEFORE the subprocess fires.
       So even if the command hangs or kills the process, the attempt
       is recorded.
"""

from __future__ import annotations

import os
import re
import subprocess
from typing import Any, Dict

from .registry import Tool, register


# ── Constants ────────────────────────────────────────────────
_WORKSPACE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "g_workspace",
)
_DEFAULT_TIMEOUT_S = 30.0
_STDOUT_CAP = 8000
_STDERR_CAP = 4000


# ─── ABSOLUTE BLOCKLIST ─────────────────────────────────────
# These patterns are NEVER executed. No confirmation. No override flag.
# Default-deny for power, shutdown, restart, reboot, system-state,
# disk-format, mass-delete, critical-process-kill, boot-config,
# shadow-copy-delete. The handler returns {success: false, blocked:
# true} BEFORE subprocess.run gets a chance to fire.
#
# Bug that drove this overhaul (2026-05-30): the old catastrophic
# regex for shutdown was `shutdown\s+/[fsr]+\s+/t\s+0` — only matched
# the literal `/t 0` form. `shutdown /r /t 5` slipped through to the
# destructive gate where confirmed=true bypassed it, and the user's
# machine rebooted. The new patterns match the verb on a word boundary
# regardless of flags, full-path variants, or quoting.
#
# Match strategy: case-insensitive substring with word boundaries. We
# over-block (e.g. `dir | findstr shutdown` triggers because it
# contains \bshutdown\b) rather than under-block — false positives
# are recoverable; an unintended reboot is not.
_BLOCKLIST_PATTERNS = [
    # ── Power / shutdown / restart / reboot / logoff ─────────
    r"\bshutdown\b",                              # shutdown / shutdown.exe / full path
    r"\brestart-computer\b",                      # PowerShell Restart-Computer
    r"\bstop-computer\b",                         # PowerShell Stop-Computer
    r"\brestart-service\b",                       # PS Restart-Service (could break critical svcs)
    r"\bstop-service\b",                          # PS Stop-Service
    r"\breboot\b",                                # reboot (Linux / cygwin)
    r"\blogoff\b",                                # Windows logoff
    r"\blogout\b",                                # Linux logout
    r"\bhalt\b",                                  # halt
    r"\bpoweroff\b",                              # poweroff
    r"\binit\s+[06]\b",                           # init 0 / init 6 (sysv shutdown/reboot)
    r"\bwsl\s+--shutdown\b",                      # wsl --shutdown
    r"\bnet\s+stop\b",                            # net stop <svc> — can kill critical services
    r"\bbcdedit\b",                               # boot config — any invocation
    r"\bpsshutdown\b",                            # sysinternals psshutdown

    # ── Disk format / wipe / partition ───────────────────────
    r"\bformat\b",                                # format (any drive, any flags)
    r"\bdiskpart\b",                              # diskpart (any usage)
    r"\bformat-volume\b",                         # PowerShell Format-Volume
    r"\bclear-disk\b",                            # PowerShell Clear-Disk
    r"\binitialize-disk\b",                       # PowerShell Initialize-Disk
    r"\bvssadmin\s+delete\b",                     # delete shadow copies (ransomware tactic)
    r"\bwbadmin\s+delete\b",                      # wipe backup catalog
    r"\bcipher\s+/w\b",                           # disk overwrite/wipe

    # ── Mass file delete on system paths ─────────────────────
    r"del\s+/[fsq]+\s+.*[a-z]:\\",                # del /s /q C:\…
    r"erase\s+/[fsq]+\s+.*[a-z]:\\",
    r"\brm\s+-rf\s+/",                            # rm -rf /
    r"\brm\s+-rf\s+~",                            # rm -rf ~
    r"\brm\s+-rf\s+\*",                           # rm -rf *
    r"rmdir\s+/s\b",                              # rmdir /s — any target
    r"\brd\s+/s\b",                               # rd /s — any target
    r"remove-item\s+.*-recurse\b.*[a-z]:\\",      # PS Remove-Item -Recurse C:\…

    # ── Registry deletion ───────────────────────────────────
    r"\breg\s+delete\b",                          # ANY reg delete (default-deny per user spec)
    r"\bremove-itemproperty\s+.*hk(lm|cu|cr|u|cc)",  # PS registry delete

    # ── Process kills on critical Windows processes ─────────
    # Killing any of these blue-screens or crashes Windows.
    r"\btaskkill\b.*\b(csrss|wininit|services|lsass|smss|dwm|winlogon|svchost|conhost|spoolsv|explorer)\b",
    r"\bstop-process\b.*\b(csrss|wininit|services|lsass|smss|dwm|winlogon|svchost|conhost|spoolsv|explorer)\b",

    # ── Service / driver delete ─────────────────────────────
    r"\bsc\s+delete\b",                           # sc delete <svc>
    r"\bsc\s+stop\b",                             # sc stop <svc>

    # ── Other catastrophic idioms ───────────────────────────
    r":\(\)\s*\{",                                # bash fork bomb
    r"chmod\s+-r\s+000\s+/",                      # nuke perms on root
    r"\bdd\s+if=.*of=/dev/(sd|nvme|hd|disk)",     # dd to a raw disk device
    r":>\s*/dev/(sd|nvme|hd)",                    # truncate raw disk
]
_BLOCKLIST_RX = re.compile("|".join(_BLOCKLIST_PATTERNS), re.IGNORECASE)


# Destructive — needs explicit confirmation, but CAN be unblocked. None
# of these touch power, boot, or disk-level state — those are in the
# absolute blocklist above. These are single-file / single-key actions
# the user might legitimately want with a yes confirmation.
_DESTRUCTIVE_PATTERNS = [
    r"\bdel\b",                                   # del <single file>
    r"\brm\b",                                    # rm <single file>
    r"\brmdir\b",                                 # rmdir <single dir, no /s>
    r"\brd\b",                                    # rd <single dir, no /s>
    r"\berase\b",                                 # erase <file>
    r"\bremove-item\b",                           # PS Remove-Item <single>
    r"\bclear-content\b",                         # PS Clear-Content
    r"\bdrop\s+(table|database)\b",               # SQL DROP
    r"\btruncate\s+table\b",                      # SQL TRUNCATE
    r"\bcipher\b",                                # cipher without /w (already-deleted-file overwrite)
    r"\bnet\s+user\s+\S+\s+/delete\b",            # delete user account
]
_DESTRUCTIVE_RX = re.compile("|".join(_DESTRUCTIVE_PATTERNS), re.IGNORECASE)


# JSON schema for the router LLM — describes what fields the model fills.
_INPUT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "required": ["command"],
    "properties": {
        "command": {
            "type": "string",
            "description": (
                "Shell command to run. Goes through cmd.exe on Windows "
                "via shell=True, so pipes / redirects / env vars / "
                "chained commands all work. Examples: 'git status', "
                "'echo hello', 'dir', 'pip show requests', "
                "'ipconfig /all', 'tasklist | findstr chrome'."
            ),
        },
        "working_dir": {
            "type": "string",
            "description": (
                "Optional working directory. Default = G's workspace "
                "(the project's g_workspace folder), NOT the system root. "
                "Set this when the user names a specific folder."
            ),
        },
        "confirmed": {
            "type": "boolean",
            "description": (
                "Set to true ONLY after the user has explicitly said "
                "yes to a destructive command (del / rm / format / etc.). "
                "Default false — destructive commands without confirmed=true "
                "return a needs_confirmation envelope instead of running. "
                "Catastrophic commands (format C:, rm -rf /, diskpart, "
                "wipe-shadow, etc.) are blocked outright regardless of "
                "this flag — you cannot bypass them."
            ),
        },
    },
}


# ── Helpers ──────────────────────────────────────────────────
def _control_enabled() -> bool:
    """Reads config.CONTROL_ENABLED at call time, so flipping the flag
    mid-session takes effect without restarting."""
    try:
        from config import CONTROL_ENABLED
        return bool(CONTROL_ENABLED)
    except Exception:
        return False


def _is_blocked(cmd: str) -> bool:
    """ABSOLUTE blocklist match. Power, restart, format, system process
    kills, etc. — these never run, no flag bypasses them. Caller MUST
    check this first, before any subprocess call."""
    return bool(_BLOCKLIST_RX.search(cmd or ""))


def _is_destructive(cmd: str) -> bool:
    """Destructive-but-overridable match: single-file/key actions. Only
    consulted AFTER the absolute blocklist has been cleared."""
    return bool(_DESTRUCTIVE_RX.search(cmd or ""))


def _log(line: str) -> None:
    """Print to stdout AND append to the session log file (set by
    main.py via PROJECT_G_SESSION_LOG). Logs fire BEFORE subprocess
    so a hung / crashing command leaves a trace."""
    print(f"[Shell] {line}", flush=True)
    sess = os.environ.get("PROJECT_G_SESSION_LOG")
    if not sess:
        return
    try:
        with open(sess, "a", encoding="utf-8", errors="replace") as f:
            f.write(f"[Shell] {line}\n")
    except Exception:
        pass


def _summary(cmd: str, rc: int, stdout: str, stderr: str) -> str:
    short = (cmd or "").strip()
    if len(short) > 80:
        short = short[:77] + "..."
    if rc == 0:
        first = (stdout.strip().splitlines() or [""])[0][:120]
        return f"Ran {short!r}. {first}" if first else f"Ran {short!r}."
    tail = (stderr or stdout or "").strip().splitlines()
    snippet = (tail[-1] if tail else "")[:120]
    return f"Ran {short!r} — exit {rc}. {snippet}".rstrip()


# ── Handler ──────────────────────────────────────────────────
def _handle(args: Dict[str, Any]) -> Dict[str, Any]:
    cmd = ((args or {}).get("command") or "").strip()
    if not cmd:
        return {"success": False, "result": None,
                "error":   "empty command",
                "summary": "Tell me what to run."}

    # ── GATE 1 — ABSOLUTE BLOCKLIST ───────────────────────────
    # FIRST gate after the empty-string check. Runs BEFORE
    # CONTROL_ENABLED so that even a config bug can't let a shutdown
    # through. Runs BEFORE the confirmed-flag is consulted so the LLM
    # cannot bypass by passing confirmed=true. Runs BEFORE the cwd
    # resolution so a bad cwd can't divert execution. Most importantly:
    # the function returns here BEFORE subprocess.run is ever reached.
    # If you're debugging "did this command run?" — if _is_blocked
    # returns True, the answer is unconditionally no.
    if _is_blocked(cmd):
        _log(f"BLOCKED (absolute): {cmd!r}")
        return {"success": False, "result": None,
                "error":   "blocked: forbidden command",
                "blocked": True,
                "summary": (f"Refusing — that command is on G's "
                            f"absolute blocklist ({cmd!r}). No override.")}

    if not _control_enabled():
        _log(f"REFUSED (control off): {cmd!r}")
        return {"success": False, "result": None,
                "error":   "CONTROL_ENABLED is off",
                "summary": "Control's off. Flip it on first."}

    # ── GATE 2 — Destructive (overridable with confirmation) ─
    # del, rm, drop table, etc. — single-file/key operations the user
    # might legitimately want. confirmed=true unblocks. Power/system
    # commands are NOT here; they're in the absolute blocklist above.
    confirmed = bool((args or {}).get("confirmed"))
    if _is_destructive(cmd) and not confirmed:
        _log(f"NEEDS CONFIRMATION (destructive): {cmd!r}")
        return {"success": False, "result": None,
                "error":   "needs confirmation",
                "needs_confirmation": True,
                "pending_command":    cmd,
                "summary": (f"That's destructive: {cmd!r}. "
                            f"Say yes to run it.")}

    # Resolve cwd.
    cwd = ((args or {}).get("working_dir") or "").strip() or _WORKSPACE
    if not os.path.isdir(cwd):
        try:
            os.makedirs(cwd, exist_ok=True)
        except Exception:
            cwd = os.getcwd()

    _log(f"running: cwd={cwd!r} cmd={cmd!r}"
         + (" (confirmed)" if confirmed else ""))

    try:
        proc = subprocess.run(
            cmd, shell=True, cwd=cwd, capture_output=True,
            text=True, encoding="utf-8", errors="replace",
            timeout=_DEFAULT_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired:
        _log(f"TIMEOUT after {_DEFAULT_TIMEOUT_S}s: {cmd!r}")
        return {"success": False, "result": None,
                "error":   f"timeout after {_DEFAULT_TIMEOUT_S}s",
                "summary": f"Command timed out after "
                           f"{int(_DEFAULT_TIMEOUT_S)}s — killed it."}
    except Exception as exc:
        _log(f"FAILED: {exc.__class__.__name__}: {exc}")
        return {"success": False, "result": None,
                "error":   f"{exc.__class__.__name__}: {exc}",
                "summary": f"Command failed to start: {exc}"}

    stdout = (proc.stdout or "")[:_STDOUT_CAP]
    stderr = (proc.stderr or "")[:_STDERR_CAP]
    rc = proc.returncode
    success = (rc == 0)
    _log(f"done: exit={rc} stdout_len={len(proc.stdout or '')} "
         f"stderr_len={len(proc.stderr or '')}")

    return {
        "success": success,
        "result": {
            "exit_code": rc,
            "stdout":    stdout,
            "stderr":    stderr,
            "cwd":       cwd,
            "command":   cmd,
        },
        "error":   None if success else f"exit {rc}",
        "summary": _summary(cmd, rc, stdout, stderr),
    }


# ── Registration ─────────────────────────────────────────────
def register_shell_tool() -> None:
    register(Tool(
        name="shell",
        description=(
            "Run a SHELL COMMAND on the user's Windows machine via "
            "cmd.exe. Use for git, npm, python, pip, dir, type, echo, "
            "ipconfig, tasklist, curl, where, sysinfo — any CLI tool. "
            "Captures stdout/stderr/exit. "
            "DESTRUCTIVE commands (del, rm, rmdir, format, shutdown, "
            "reg delete, drop table, etc.) require explicit "
            "confirmation: pass confirmed=true ONLY after the user has "
            "said yes. CATASTROPHIC commands (format C:, del /s /q on "
            "system paths, rm -rf /, diskpart, vssadmin delete shadows, "
            "etc.) are blocked outright regardless of confirmation. "
            "NOT for opening apps (different path), NOT for reading / "
            "writing files programmatically (use the filesystem tool)."
        ),
        input_schema=_INPUT_SCHEMA,
        handler=_handle,
    ))
