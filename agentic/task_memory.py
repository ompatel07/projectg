"""
agentic/task_memory.py — Episodic task memory for self-learning.

G saves the winning tool sequence every time a task succeeds. On the
next similar task, the orchestrator injects a PAST_TASK_MEMORY block
into the REASON prompt so the model starts with a proven approach
instead of re-discovering it from scratch.

Format on disk (g_workspace/task_memory.json):
  [
    {
      "goal":      "original user goal string",
      "steps":     [{"tool": "...", "args": {...}}, ...],  # winning sequence
      "narration": "final narration that succeeded",
      "timestamp": 1234567890.0
    },
    ...
  ]

Similarity matching:
  Simple bag-of-words overlap (no LLM call, no embeddings) so it works
  even when the API is down. Top-1 match above a threshold is injected.
  Threshold tuned to be permissive for domain-similar goals ("open X in
  profile", "open Y in profile") while avoiding cross-domain false
  positives ("open youtube in chrome" vs "open a file").
"""
from __future__ import annotations

import json
import os
import re
import time
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

_MEMORY_FILE = Path(__file__).resolve().parent.parent / "g_workspace" / "task_memory.json"
_FAIL_FILE    = Path(__file__).resolve().parent.parent / "g_workspace" / "task_failures.json"
_MAX_ENTRIES  = 200   # cap to avoid unbounded growth
_MAX_FAILS    = 100
_LOCK         = threading.Lock()


# ── Persistence ───────────────────────────────────────────────────
def _load() -> List[Dict[str, Any]]:
    try:
        with open(_MEMORY_FILE, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _save(entries: List[Dict[str, Any]]) -> None:
    try:
        os.makedirs(_MEMORY_FILE.parent, exist_ok=True)
        with open(_MEMORY_FILE, "w", encoding="utf-8") as f:
            json.dump(entries, f, indent=2, ensure_ascii=False)
    except Exception as exc:
        print(f"[TaskMemory] save failed: {exc}")


# ── Tokeniser (very simple) ───────────────────────────────────────
_STOP = {
    "a", "an", "the", "in", "on", "at", "to", "for", "of", "and",
    "or", "it", "is", "be", "as", "that", "this", "with", "from",
    "i", "me", "my", "you", "your", "please", "can", "could", "would",
    "will", "should", "do", "did", "does", "just", "up", "me", "let",
}


def _tokens(text: str) -> set:
    words = re.findall(r"[a-z0-9]+", (text or "").lower())
    return {w for w in words if w not in _STOP and len(w) > 1}


def _similarity(a: str, b: str) -> float:
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return 0.0
    intersection = len(ta & tb)
    return intersection / max(len(ta), len(tb))


# ── Public API ────────────────────────────────────────────────────
def save_success(goal: str,
                 steps: List[Dict[str, Any]],
                 narration: str) -> None:
    """Call after a successful orchestrate() run to persist the approach."""
    if not goal or not steps:
        return
    entry = {
        "goal":      goal.strip(),
        "steps":     [
            {"tool": s.get("tool"), "args": s.get("args") or {}}
            for s in steps
            if s.get("tool") and s.get("success")
        ],
        "narration": (narration or "").strip(),
        "timestamp": time.time(),
    }
    if not entry["steps"]:
        return
    with _LOCK:
        entries = _load()
        # Remove very similar older entries to keep the list fresh
        entries = [
            e for e in entries
            if _similarity(e.get("goal", ""), goal) < 0.85
        ]
        entries.append(entry)
        # Cap
        if len(entries) > _MAX_ENTRIES:
            entries = entries[-_MAX_ENTRIES:]
        _save(entries)
    print(f"[TaskMemory] saved: {goal[:60]!r} "
          f"({len(entry['steps'])} step(s))")


def _load_fails() -> List[Dict[str, Any]]:
    try:
        with open(_FAIL_FILE, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def save_failure(goal: str, approach: str, reason: str) -> None:
    """Record an approach that FAILED for a goal, so G can avoid
    repeating it. This is the other half of self-learning — wins teach
    what works, failures teach what to skip."""
    if not goal or not reason:
        return
    entry = {"goal": goal.strip(),
             "approach": (approach or "")[:200],
             "reason": (reason or "")[:240],
             "timestamp": time.time()}
    with _LOCK:
        fails = _load_fails()
        fails.append(entry)
        if len(fails) > _MAX_FAILS:
            fails = fails[-_MAX_FAILS:]
        try:
            os.makedirs(_FAIL_FILE.parent, exist_ok=True)
            with open(_FAIL_FILE, "w", encoding="utf-8") as f:
                json.dump(fails, f, indent=2, ensure_ascii=False)
        except Exception as exc:
            print(f"[TaskMemory] save_failure failed: {exc}")
    print(f"[TaskMemory] logged failure: {goal[:50]!r} -> {reason[:60]!r}")


def recall_failures(goal: str, top_k: int = 3,
                    threshold: float = 0.35) -> List[Dict[str, Any]]:
    if not goal:
        return []
    scored = [(e, _similarity(e.get("goal", ""), goal)) for e in _load_fails()]
    scored.sort(key=lambda x: x[1], reverse=True)
    return [e for e, s in scored[:top_k] if s >= threshold]


def recall(goal: str,
           top_k: int = 2,
           threshold: float = 0.35) -> List[Dict[str, Any]]:
    """Return up to top_k past entries similar to `goal`."""
    if not goal:
        return []
    entries = _load()
    scored = [
        (e, _similarity(e.get("goal", ""), goal))
        for e in entries
    ]
    scored.sort(key=lambda x: x[1], reverse=True)
    return [
        e for e, score in scored[:top_k]
        if score >= threshold
    ]


def memory_prompt_block(goal: str) -> str:
    """Return a formatted PAST_TASK_MEMORY block for the REASON prompt.
    Returns empty string when nothing relevant is found."""
    hits = recall(goal)
    lines = []
    if hits:
        lines.append("PAST TASK MEMORY (proven approaches — treat as strong hints):")
        for h in hits:
            steps_str = " → ".join(
                f"{s['tool']}({', '.join(f'{k}={v!r}' for k, v in list(s['args'].items())[:3])})"
                for s in h["steps"][:4]
            )
            lines.append(f"  • Goal: {h['goal'][:80]!r}")
            lines.append(f"    Winning sequence: {steps_str}")
            lines.append(f"    Result: {h['narration'][:80]!r}")
    # Failures to AVOID for similar goals — the self-learning negative.
    fails = recall_failures(goal)
    if fails:
        lines.append("APPROACHES THAT FAILED BEFORE on similar goals — do NOT repeat:")
        for f in fails:
            ap = f.get("approach") or "(an approach)"
            lines.append(f"  ✗ {ap[:70]} — failed: {f.get('reason','')[:80]}")
    if not lines:
        return ""
    lines.append("")
    return "\n".join(lines)
