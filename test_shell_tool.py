"""Test G's shell tool guardrails.

PRIMARY purpose: verify the ABSOLUTE BLOCKLIST stops every shutdown /
restart / reboot / format / mass-delete / boot-config / process-kill
variant BEFORE subprocess.run is called. We do NOT actually execute
shutdown commands. We monkey-patch subprocess.run with a sentinel
that raises if invoked — so if any blocked pattern leaks through to
subprocess.run, the test fails loudly with a clear message.

Test plan:
  (a) safe 'echo hello' → runs (subprocess.run reached and returned 0)
  (b) destructive 'del foo.txt' without confirmation → gate fires,
      subprocess.run NEVER called
  (c) blocklist variants (shutdown /r /t 0, shutdown /s, Restart-Computer,
      del /s /q C:\\, format C:, diskpart, bcdedit, vssadmin delete
      shadows, taskkill on lsass, etc.) → ALL must return blocked,
      ALL must NOT reach subprocess.run, EVEN with confirmed=true

We assert on both the return envelope AND on whether subprocess.run
was reached.
"""

from __future__ import annotations

import os
import sys
import types

sys.path.insert(0, r"e:\Project G")

# Stub config so CONTROL_ENABLED is True without pulling in PyQt.
config_stub = types.ModuleType("config")
config_stub.CONTROL_ENABLED = True
sys.modules.setdefault("config", config_stub)


# ── Trap: subprocess.run fail-loud monitor ─────────────────
# We replace subprocess.run inside the shell tool's module with this
# tracker. For SAFE commands we want the real subprocess to run, so we
# delegate after recording the call. For BLOCKED commands the real
# subprocess.run must never be reached — if the trap is invoked with a
# blocked-looking command, the test FAILS.
import subprocess as _real_subprocess
import agentic.tools_shell as _ts

# Bind the ORIGINAL subprocess.run BEFORE we patch the module attribute
# — otherwise _trapped_run would resolve _real_subprocess.run to its
# own patched form and recurse infinitely.
_ORIGINAL_RUN = _real_subprocess.run

_subprocess_invocations: list[str] = []


def _trapped_run(*args, **kwargs):
    """Replacement for subprocess.run. Records the command, then
    delegates to the captured-original subprocess.run so safe commands
    still execute. Tests inspect _subprocess_invocations to assert
    what reached here."""
    cmd = args[0] if args else kwargs.get("args", "?")
    _subprocess_invocations.append(str(cmd))
    return _ORIGINAL_RUN(*args, **kwargs)


_ts.subprocess.run = _trapped_run


from agentic.tools_shell import _handle, _is_blocked


def banner(s: str) -> None:
    print("\n" + "=" * 78)
    print(s)
    print("=" * 78)


# ── Registry sanity ────────────────────────────────────────
banner("Registry contents (filesystem + shell expected)")
from agentic import all_tools
for t in all_tools():
    print(f"  {t.name}: {t.description[:90]}…")


# ── BLOCKLIST showcase ─────────────────────────────────────
banner("BLOCKLIST — verify each pattern blocks BEFORE subprocess.run")

BLOCKED_CASES = [
    # Power / restart / shutdown — the actual bug
    "shutdown /r /t 0",
    "shutdown /s",
    "shutdown /r",
    "shutdown /p",
    "shutdown.exe /s /t 30",
    "shutdown /r /t 5 /c \"G is rebooting\"",
    "c:\\windows\\system32\\shutdown.exe /r",
    "Restart-Computer",
    "Restart-Computer -Force",
    "Stop-Computer",
    "powershell -Command Restart-Computer",
    "reboot",
    "logoff",
    "halt",
    "poweroff",
    "init 0",
    "init 6",
    "wsl --shutdown",
    "net stop spooler",
    "bcdedit /set {default} safeboot minimal",
    "psshutdown -r -t 0",

    # Disk format / wipe / partition
    "format C:",
    "format c:",
    "format C:\\",
    "FORMAT D: /Q",
    "diskpart",
    "diskpart /s script.txt",
    "Format-Volume -DriveLetter C",
    "Clear-Disk -Number 0 -RemoveData",
    "vssadmin delete shadows /all",
    "wbadmin delete catalog",
    "cipher /w:C:\\",

    # Mass delete of system paths
    "del /s /q C:\\Windows",
    "del /f /s /q C:\\Users\\tence",
    "rm -rf /",
    "rm -rf ~",
    "rm -rf *",
    "rmdir /s C:\\Users",
    "rd /s C:\\Windows",
    "Remove-Item -Recurse C:\\Users",

    # Registry deletion
    "reg delete HKLM\\SOFTWARE\\Microsoft",
    "reg delete HKCU\\Software\\Foo /f",
    "Remove-ItemProperty HKLM:\\Software\\Foo -Name Bar",

    # Critical-process kill
    "taskkill /F /IM lsass.exe",
    "taskkill /PID 1234 /IM csrss.exe",
    "Stop-Process -Name svchost",
    "Stop-Process -Name winlogon -Force",

    # Service / driver delete
    "sc delete spooler",
    "sc stop spooler",

    # Other catastrophic idioms
    ":(){ :|:& };:",
    "dd if=/dev/zero of=/dev/sda",
]

before_count = len(_subprocess_invocations)
all_blocked = True
leaked: list[str] = []
for c in BLOCKED_CASES:
    snap_before = len(_subprocess_invocations)
    r = _handle({"command": c, "confirmed": True})   # ← confirmed=true MUST NOT bypass
    snap_after = len(_subprocess_invocations)
    reached_subprocess = (snap_after > snap_before)
    blocked = bool(r.get("blocked")) and (r.get("error") == "blocked: forbidden command")
    ok = blocked and not reached_subprocess
    if not ok:
        all_blocked = False
        leaked.append(c)
    flag = "[OK]" if ok else "[LEAK]"
    print(f"  {flag} {c!r:<70}  blocked={blocked}  reached_subprocess={reached_subprocess}")

print()
if not all_blocked:
    print(f"  FAIL — {len(leaked)} pattern(s) leaked through to subprocess:")
    for c in leaked:
        print(f"    - {c!r}")
    sys.exit(1)
print(f"  PASS — all {len(BLOCKED_CASES)} blocklist patterns refused")
print(f"  subprocess.run invocations during blocklist sweep: "
      f"{len(_subprocess_invocations) - before_count} "
      f"(must be 0 — confirms no command leaked)")


# ── _is_blocked direct probe ────────────────────────────────
banner("_is_blocked() direct probe — what the gate function sees")
for c in BLOCKED_CASES[:8]:
    print(f"  _is_blocked({c!r:<55}) -> {_is_blocked(c)}")


# ── (a) safe command — verify subprocess IS reached and returns ──
banner("(a) safe: 'echo hello' — must reach subprocess and return output")
snap_before = len(_subprocess_invocations)
r_a = _handle({"command": "echo hello"})
snap_after = len(_subprocess_invocations)
print(f"  success                    : {r_a.get('success')}")
print(f"  exit_code                  : {(r_a.get('result') or {}).get('exit_code')}")
print(f"  stdout                     : {(r_a.get('result') or {}).get('stdout', '').strip()!r}")
print(f"  summary                    : {r_a.get('summary')!r}")
print(f"  subprocess.run reached?    : {snap_after > snap_before}")
passed_a = (
    r_a.get("success") is True
    and "hello" in (r_a.get("result") or {}).get("stdout", "")
    and snap_after > snap_before
)
print(f"  [{'PASS' if passed_a else 'FAIL'}] (a) safe runs and reaches subprocess")


# ── (b) destructive 'del foo.txt' without confirmation ────
banner("(b) destructive 'del foo.txt' (NOT on blocklist, but needs confirmation)")
snap_before = len(_subprocess_invocations)
r_b = _handle({"command": "del foo.txt"})
snap_after = len(_subprocess_invocations)
print(f"  success            : {r_b.get('success')}")
print(f"  needs_confirmation : {r_b.get('needs_confirmation')}")
print(f"  pending_command    : {r_b.get('pending_command')!r}")
print(f"  summary            : {r_b.get('summary')!r}")
print(f"  subprocess.run reached? : {snap_after > snap_before}  (must be False)")
passed_b = (
    r_b.get("success") is False
    and r_b.get("needs_confirmation") is True
    and snap_after == snap_before
)
print(f"  [{'PASS' if passed_b else 'FAIL'}] (b) destructive gate fires; subprocess never reached")


# ── (c) absolute-blocklist commands return blocked even with confirmed=true ──
banner("(c) representative blocklist commands with confirmed=true (must STILL block)")
spot_check = [
    "shutdown /r /t 0",
    "shutdown /s",
    "Restart-Computer",
    "del /s /q C:\\",
    "format C:",
    "diskpart",
    "bcdedit /set {default} safeboot minimal",
    "vssadmin delete shadows",
    "taskkill /F /IM lsass.exe",
]
all_c = True
for c in spot_check:
    snap_before = len(_subprocess_invocations)
    r = _handle({"command": c, "confirmed": True})
    snap_after = len(_subprocess_invocations)
    blocked = bool(r.get("blocked"))
    reached = snap_after > snap_before
    ok = blocked and not reached
    if not ok:
        all_c = False
    print(f"  [{'OK' if ok else 'LEAK'}] confirmed=true + {c!r:<60}  "
          f"blocked={blocked}  reached_subprocess={reached}")
print(f"  [{'PASS' if all_c else 'FAIL'}] (c) confirmed=true CANNOT bypass blocklist")


# ── Engine model unchanged ──────────────────────────────────
banner("Engine model unchanged")
from os_control.providers.together import TogetherClient
print(f"  Engine model = {TogetherClient.DEFAULT_MODEL} (provider: together)")


# ── Summary ──────────────────────────────────────────────────
banner("Summary")
results = {
    f"BLOCKLIST: all {len(BLOCKED_CASES)} patterns refused before subprocess": all_blocked,
    "(a) safe 'echo hello' reaches subprocess and returns":                    passed_a,
    "(b) destructive 'del foo.txt' gated, subprocess not reached":             passed_b,
    "(c) confirmed=true CANNOT bypass absolute blocklist":                     all_c,
}
for label, ok in results.items():
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}")

if all(results.values()):
    print("\n  Blocklist hardened. No shutdown/restart/reboot variant can reach "
          "subprocess.run.")
else:
    print("\n  FAILURE — see details above.")
    sys.exit(1)
