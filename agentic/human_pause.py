"""Human-in-the-loop pause primitive for the orchestrator.

The orchestrator runs on a QThread (TextTurnWorker in shell.py).
This module gives it a way to BLOCK until the user replies through
the chat UI — without freezing the Qt main thread.

Design rule (extension, not duplication):
  - The pause event reuses the existing `_emit_stage` channel as a
    new `NEEDS_HUMAN` stage. The UI's existing
    orchestration_event subscription renders it. The user replies
    via a new bridge slot (`submit_human_reply`) that calls
    `deliver_reply()` here.
  - This module is the ONLY new piece of machinery. Everything
    else (event stream, registry hot-load, skill validate) reuses
    what's already in agentic/orchestrator.py + agentic/skill_gen.py.

Reply shape (delivered from the UI to the orchestrator):
  {
    "action":    "give_up" | "help" | "skill_key" | "skill_code",
    "text":      str,        # the user's typed message (for 'help')
    "key_value": str,        # for 'skill_key' — the actual API key
    "code":      str,        # for 'skill_code' — raw Python module body
    "skill_name": str,       # which skill this reply pertains to
  }

`action` semantics:
  - give_up    — abort cleanly; orchestrator emits the terminal
                 SUMMARY_REPORT failure and returns.
  - help       — generic guidance string injected into the next
                 REASON prompt as a high-priority HUMAN_DIRECTIVE.
                 Anti-loop counters for the offending tool are
                 cleared so the new direction gets a fresh budget.
  - skill_key  — the user gave us an API key for an existing
                 designed-but-not-installed skill. Orchestrator
                 sets os.environ[KEY] and retries install.
  - skill_code — the user supplied raw Python for a skill. We run
                 it through skill_gen._validate_code and
                 skill_gen.install — live hot-load into REGISTRY
                 if it passes. (Pause stays alive while we try; we
                 emit a SKILL_VALIDATE/SKILL_INSTALL event chain
                 to keep the UI honest.)
"""
from __future__ import annotations

import threading
import time
from typing import Any, Dict, Optional


# Per-run pause registry. Keyed by run_id. The event lets the
# orchestrator block until the bridge slot fires deliver_reply.
class _PauseSlot:
    __slots__ = ("event", "reply", "created_at")

    def __init__(self) -> None:
        self.event = threading.Event()
        self.reply: Optional[Dict[str, Any]] = None
        self.created_at = time.time()


_lock = threading.Lock()
_slots: Dict[str, _PauseSlot] = {}


# Hard wall-clock cap so a forgotten pause can never wedge the
# worker thread forever. 30 minutes is generous for a live demo
# but bounded — if the user truly walks away, the run exits.
_PAUSE_TIMEOUT_S = 30 * 60


def wait_for_reply(run_id: str,
                   timeout_s: float = _PAUSE_TIMEOUT_S
                   ) -> Optional[Dict[str, Any]]:
    """Block until deliver_reply(run_id, ...) is called OR timeout.
    Returns the reply dict or None on timeout / unknown run_id.

    Called by the orchestrator on the worker thread. SAFE to call
    from any thread — uses a threading.Event under a process-wide
    lock; no Qt primitives involved.
    """
    with _lock:
        slot = _slots.get(run_id)
        if slot is None:
            slot = _PauseSlot()
            _slots[run_id] = slot
    fired = slot.event.wait(timeout=timeout_s)
    with _lock:
        # Always pop — a fresh pause within the same run_id makes
        # a new slot. Leaving stale events around would let a late
        # reply land on the next pause.
        _slots.pop(run_id, None)
    if not fired:
        print(f"[HumanPause] timeout after {timeout_s}s for run {run_id!r}")
        return None
    return slot.reply


def deliver_reply(run_id: str, reply: Dict[str, Any]) -> bool:
    """Called from the bridge slot when the user submits an answer
    in the UI. Returns True if a paused run was waiting; False
    when the run had already moved on (stale reply).
    """
    with _lock:
        slot = _slots.get(run_id)
        if slot is None:
            print(f"[HumanPause] reply for {run_id!r} but no pause "
                  f"is waiting (stale or unknown)")
            return False
        slot.reply = reply or {}
        slot.event.set()
    return True


def cancel(run_id: str) -> None:
    """Best-effort: drop any waiting slot for run_id. Used when
    a turn is interrupted from outside (e.g. user mutes mic +
    sends a fresh prompt). Pause exits with reply=None which
    the orchestrator treats as 'give_up'."""
    with _lock:
        slot = _slots.get(run_id)
        if slot is not None:
            slot.event.set()
            _slots.pop(run_id, None)


def is_paused(run_id: str) -> bool:
    """Diagnostic: True iff a worker thread is currently parked
    in wait_for_reply for this run_id."""
    with _lock:
        slot = _slots.get(run_id)
        return slot is not None and not slot.event.is_set()
