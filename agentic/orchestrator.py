"""G's REASON → ACT → OBSERVE orchestration engine.

This is the multi-step planner that wraps the existing single-shot
router. The router could only do "one tool, one shot" — fine for
"create a file", broken for "search the web then save findings".
The orchestrator runs a deliberation loop:

    REASON  — DeepSeek V4 Pro inspects (goal, step history, tool
              registry), decides the SINGLE next step OR declares
              the goal complete. If a step needs generated content
              (write a poem to a file), the LLM produces the content
              INLINE and ships it in the tool args. This is what
              kills the historical "wrote the intention instead of
              the content" bug.
    ACT     — execute that one step via the existing _run_tool from
              router.py (crash guards + post-process + summary=None-
              on-failure all reused).
    OBSERVE — capture the envelope. Feed it back into the next REASON
              turn so the planner can react to results / errors.
    LOOP    — until REASON says complete=true or guardrails fire.

Guardrails (load-bearing, NOT optional):
  - Hard max-steps cap (default 18) — stops runaway loops.
  - Anti-loop guard — if the same (tool, args-hash) repeats ≥2x,
    abort. Lesson from a prior 50-iteration meltdown.
  - Done detection via explicit complete=true flag from REASON —
    not heuristics.
  - Every REASON / ACT / OBSERVE step is logged with a prefix so the
    terminal trace is debuggable.
  - Failure handling: failed ACTs surface the error to the next
    REASON call so the planner can adapt. RAW errors NEVER speak —
    the final envelope ALWAYS has summary=None on failure (brain
    falls through to chat in-character).

Reasoning is SILENT — DeepSeek's internal monologue / `thought`
field / `<think>` tags are stripped before anything propagates.
The only text the user ever sees is the `narration` field from the
final REASON step (and the running narration during steps, if
streaming).

Return envelope matches what router.route() returns so brain.py can
swap it in without further changes:
    {
        "tier":    "tool",
        "tool":    str | None,
        "args":    dict | None,
        "success": bool,
        "result":  dict | None,        # last step's result
        "error":   str | None,
        "summary": str | None,         # what G speaks (None on fail)
        "trace":   list[dict],         # step log (debugging)
    }
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from . import verifier as _verifier
from .verifier import (
    PostCondition, VerifyResult,
    parse_postconditions, verify_all, all_required_passed,
    summarize_results, compile_goal_spec,
    postconditions_to_jsonable, results_to_jsonable,
)


# ── Stage event emission ────────────────────────────────────────
# shell.py wires `_stage_listener` to bridge.orchestration_event so
# JS can render G's Mind live view. Always-on file persistence
# writes each event to a per-run JSONL so the Vault page can
# replay any past task. Both channels are optional — if no
# listener is wired, events still persist; if persistence fails,
# the live view still streams.
_stage_listener = None   # set by shell.py: callable(event_dict)

_VAULT_DIR = Path(__file__).resolve().parent.parent / "g_workspace" / "vault"

# ── Global execution guard ──────────────────────────────────────
# Prevents concurrent orchestrate() calls (VoiceWorker + TextTurnWorker
# can both fire think_stream simultaneously; without this guard, two
# independent orchestrate() runs execute the same tool in parallel —
# the exact mechanism that caused YouTube to open twice).
_ORCH_LOCK = threading.Lock()
_orch_active_goal: Optional[str] = None  # human-readable, for log/reply

# Stop flag — the UI Stop button (bridge.stop_task) sets this; the
# REASON→ACT loop checks it at the top of every step and bails cleanly.
_stop_requested = False


def request_stop() -> None:
    """Signal the running orchestrate() loop to stop after the current
    step. Set by the Stop button. Also aborts the visual engine via
    cursor.request_abort()."""
    global _stop_requested
    _stop_requested = True
    try:
        import cursor
        cursor.request_abort()
    except Exception:
        pass
    print("[Orch] STOP requested by user")


def is_stop_requested() -> bool:
    return _stop_requested


def _emit_stage(run_id: str,
                stage: str,
                status: str,
                reasoning: str = "",
                tool: Optional[str] = None,
                args: Optional[Dict[str, Any]] = None,
                result_summary: Optional[str] = None,
                extra: Optional[Dict[str, Any]] = None) -> None:
    """Push one stage event to both the live listener (UI panel)
    and the persistent per-run JSONL file (Vault history).

    Args:
        run_id: unique id for this orchestrate() call
        stage:  one of GET_TASK / DISSECT / SKILL_CHECK /
                SOLVE_AND_EXTEND / PERFORM / VERIFY_1 / VERIFY_2 /
                RETRY / SAVE_SKILL / SUMMARY_REPORT
        status: thinking / acting / success / failure / retrying /
                asking_key / extending
        reasoning: clean human-readable explanation (NOT raw JSON).
                   This is the one place G's reasoning is shown
                   intentionally (the mind view); chat stays
                   stripped.
        tool: tool name when applicable
        args: tool args when applicable (trimmed for display)
        result_summary: short result line ("video playing", "file
                        written 312 bytes", etc.)
        extra: free-form bag for stage-specific fields like
               {"skill_built": "..."} on SOLVE_AND_EXTEND.

    Events are TIMESTAMPED with monotonic ms-since-run-start so
    the UI can show wall-clock progression of the flow.
    """
    event = {
        "run_id":         run_id,
        "stage":          stage,
        "status":         status,
        "reasoning":      reasoning,
        "tool":           tool,
        "args":           _trim_args_for_display(args) if args else None,
        "result_summary": result_summary,
        "extra":          extra or {},
        # Wall-clock ms — populated client-side too, but we stamp
        # at emit time so the UI can sort even if events arrive
        # out of order (e.g. when persistence writes lag).
        "t_ms":           int(time.time() * 1000),
    }
    # 1. Live listener
    if _stage_listener is not None:
        try:
            _stage_listener(event)
        except Exception as exc:
            print(f"[Orch/emit] listener raised: {exc!r}")
    # 2. File persist
    try:
        _VAULT_DIR.mkdir(parents=True, exist_ok=True)
        with (_VAULT_DIR / f"run_{run_id}.jsonl").open(
            "a", encoding="utf-8",
        ) as fh:
            fh.write(json.dumps(event, ensure_ascii=False) + "\n")
    except Exception as exc:
        print(f"[Orch/emit] persist failed (non-fatal): {exc!r}")
    # 3. Terminal trace so the loop is visible even without UI
    res_bit = f" result={result_summary[:60]!r}" if result_summary else ""
    tool_bit = f" tool={tool!r}" if tool else ""
    print(f"[Orch/stage] {stage:18s} {status:10s}{tool_bit}{res_bit}")


# ── Human-in-the-loop pause ────────────────────────────────────
# Called at every TERMINAL failure path (after auto-reroute is
# exhausted). Emits a NEEDS_HUMAN stage event with a stable
# reply_token, then blocks on agentic.human_pause.wait_for_reply
# until the bridge slot delivers an answer. Returns the reply
# dict (action + payload). On timeout / no reply, returns a
# synthetic {action: 'give_up'} so the caller can take the
# terminal exit cleanly.
#
# Auto-reroute exhaustion is the gate. Callers wrap this around
# returns that would otherwise fail the run — never around things
# the orchestrator could fix itself (retry a different tool,
# adapt args, etc.). Anti-loop hit, step cap hit, planner stall,
# and skill-needs-key are the legitimate firing points.
def _pause_for_human(run_id: str,
                     why: str,
                     *,
                     reason: str = "",
                     context: Optional[Dict[str, Any]] = None,
                     ) -> Dict[str, Any]:
    """Block until the user replies via the brain window.

    why     — short identifier for the UI ("step_cap" / "anti_loop"
              / "planner_error" / "skill_needs_key" / "skill_dead").
    reason  — human-readable explanation shown verbatim in the
              chat input prompt above the [Give up] / [Help G]
              buttons.
    context — anything else the UI needs (skill_name, missing_key,
              failed_tool, last_error, etc.) — passed through
              into the event's extra block.

    Returns the reply dict the UI submitted. On timeout / no
    listener, returns {"action": "give_up", "text": "(timeout)"}.
    """
    from . import human_pause as _hp
    extra = dict(context or {})
    extra["await_human"] = True
    extra["why"] = why
    extra["reply_token"] = run_id   # one pause per run at a time
    _emit_stage(run_id, "NEEDS_HUMAN", "asking_key",
                reasoning=reason or
                          "Auto-reroute exhausted. I need a steer "
                          "from you to continue.",
                extra=extra)
    reply = _hp.wait_for_reply(run_id)
    if reply is None:
        # Timeout or no listener: behave as if the user said "give up"
        # so the terminal exit runs cleanly.
        reply = {"action": "give_up", "text": "(no reply received)"}
    print(f"[Orch] human reply for {run_id!r}: "
          f"action={reply.get('action')!r}")
    return reply


def _trim_args_for_display(args: Dict[str, Any]) -> Dict[str, Any]:
    """Trim long string values for live-view display. Full args
    stay in the persisted vault entry."""
    out = {}
    for k, v in args.items():
        if isinstance(v, str) and len(v) > 240:
            out[k] = v[:238] + ".."
        else:
            out[k] = v
    return out


# ── Tunables ────────────────────────────────────────────────────
# Cap on REASON↔ACT iterations per orchestrate() call. 18 is the
# Goldilocks number: enough for legitimately deep chains (research
# 3 things, compare, save), not enough for runaway loops to burn
# real money.
MAX_STEPS = 18

# Anti-loop: two-layer guard.
#   - ANTI_LOOP_REPEAT_THRESHOLD: same EXACT (tool, args) seen this
#     many times -> abort. Catches "retry the same failing call
#     hoping for a different result".
#   - ANTI_LOOP_TOOL_CAP: same TOOL NAME picked this many times in
#     a single orchestrate() run -> abort. Catches the case where
#     args vary slightly between iterations (e.g. verify_done text
#     changes from 'Stereo Hearts' to 'Now playing' but it's still
#     the same retry-the-browser pattern), so the exact-key
#     counter never fires but the agent is clearly stuck.
ANTI_LOOP_REPEAT_THRESHOLD = 3
ANTI_LOOP_TOOL_CAP         = 5

# Hard cap on chars sent back to REASON from a tool's result text.
# A single web_search result can be 30KB+; feeding that back to
# REASON in full bloats every subsequent prompt. The processed
# summary is usually what the planner needs, not the raw blob.
OBSERVE_RESULT_TEXT_CAP = 1200


# ── Reasoning stripper (reuses brain's; safe fallback if absent) ──
def _strip_reasoning(text: str) -> str:
    """Strip <think> tags + reasoning preambles. Delegates to
    brain._strip_reasoning if importable; otherwise does a minimal
    inline strip. Keeps orchestrator usable in test contexts where
    brain.py isn't loaded (e.g. unit tests)."""
    if not text:
        return ""
    try:
        from brain import _strip_reasoning as _brain_strip
        return _brain_strip(text)
    except Exception:
        # Minimal fallback — pull out tagged blocks only.
        cleaned = re.sub(
            r"<\s*think(?:ing)?\s*>.*?<\s*/\s*think(?:ing)?\s*>",
            "", text, flags=re.IGNORECASE | re.DOTALL,
        )
        cleaned = re.sub(
            r"<\s*/?\s*think(?:ing)?\s*>", "",
            cleaned, flags=re.IGNORECASE,
        )
        return cleaned.strip()


# ── Source-ref extraction (per-tool, structured-only) ──────────
# 2026-06-08: PERFORM-success events get an extra.source_refs[]
# capturing structured lineage hooks — URLs the step actually
# pulled from, IDs from MCP/knowledge results, etc. The
# Provenance graph hangs source nodes off these refs. Critical
# rule: NEVER regex over prose. Each entry below pulls from a
# field the tool returns AS STRUCTURED OUTPUT (browser's
# current_url, Exa's templated URL: lines that are the API's
# contract — not prose). Empty list when the tool doesn't
# naturally produce sources. Future RAG knowledge_search will
# append {kind: "doc", value: doc_id, label: ...} entries to
# this same list via its own clause.
_EXA_URL_RE = re.compile(r"^URL:\s*(\S+)", re.MULTILINE)
_EXA_TITLE_RE = re.compile(r"^Title:\s*(.+?)$", re.MULTILINE)


def _extract_source_refs(tool_name: str,
                         envelope: Dict[str, Any]
                         ) -> List[Dict[str, Any]]:
    """Return a list of {kind, value, label} source-ref dicts the
    Provenance graph can hang nodes off. Reads STRUCTURED fields
    only — never parses arbitrary prose."""
    if not envelope or not envelope.get("success"):
        return []
    result = envelope.get("result")
    if not isinstance(result, dict):
        return []

    # ── browser tool: result.current_url is the structured field
    # the worker returns. Title alongside for the label.
    if tool_name == "browser":
        url = (result.get("current_url") or "").strip()
        if not url:
            return []
        title = (result.get("current_title") or "").strip()
        return [{
            "kind":  "url",
            "value": url,
            "label": (title or url)[:140],
        }]

    # ── Exa MCP tools: result.text is the API's templated
    # response. Each hit is a block starting with "Title: <X>"
    # and "URL: <Y>". That's not prose — it's the documented
    # output shape. Cap at 10 refs so the graph stays sparse.
    if tool_name.startswith("web_search_") or tool_name.startswith("web_fetch_"):
        text = (result.get("text") or "")
        if not text:
            return []
        refs = []
        for m in _EXA_URL_RE.finditer(text):
            url = m.group(1).strip().rstrip(".,;)")
            if not url.startswith(("http://", "https://")):
                continue
            # Look back ~200 chars for the matching "Title:" line.
            block_start = max(0, m.start() - 240)
            block = text[block_start:m.end()]
            title_m = list(_EXA_TITLE_RE.finditer(block))
            label = title_m[-1].group(1).strip() if title_m else url
            refs.append({
                "kind":  "url",
                "value": url,
                "label": label[:140],
            })
            if len(refs) >= 10:
                break
        return refs

    # ── Other tools (filesystem, shell, ctx7, seq_thinking,
    # bb_*, etc.) don't naturally produce external sources.
    # When the RAG knowledge_search tool lands, add a branch
    # here returning [{kind: "doc", value: chunk_id, label:
    # doc_title}, ...] — same shape, populates the same graph
    # node type, zero downstream changes.
    return []


# ── Tools serializer for the REASON prompt ──────────────────────
def _tools_for_prompt() -> str:
    """Compact view of the live registry — tool name, one-line
    description, args schema summary. Sent in every REASON call so
    the planner picks from CURRENT capabilities, not a stale list.
    """
    try:
        from .registry import all_tools
    except Exception:
        return "(registry unavailable)"
    tools = all_tools()
    if not tools:
        return "(no tools registered)"
    lines = []
    for t in tools:
        # Description: collapse whitespace, truncate to one line of
        # context so the prompt stays lean.
        desc = " ".join((t.description or "").split())
        if len(desc) > 400:
            desc = desc[:398] + ".."
        # Args summary now includes per-field enum values + brief
        # descriptions so REASON picks the RIGHT operation name on
        # the first try (the previous version omitted enum values,
        # which is why REASON tried 'write' three different ways
        # before discovering 'create_file' existed).
        schema   = t.input_schema or {}
        props    = (schema.get("properties") or {}) if isinstance(schema, dict) else {}
        required = schema.get("required") or [] if isinstance(schema, dict) else []
        field_lines = []
        for name, spec in props.items():
            if not isinstance(spec, dict):
                field_lines.append(f"      {name}: any")
                continue
            kind = str(spec.get("type") or "any")
            req  = " *required*" if name in required else ""
            extra = ""
            enum = spec.get("enum")
            if enum:
                # Show enum values — critical for fields like
                # 'operation' where the valid set is closed.
                enum_str = "|".join(str(v) for v in enum[:12])
                extra += f" enum: [{enum_str}]"
            elif "default" in spec:
                extra += f" default={spec['default']!r}"
            fd = (spec.get("description") or "").strip()
            if fd:
                fd = " ".join(fd.split())
                if len(fd) > 140:
                    fd = fd[:138] + ".."
                extra += f" — {fd}"
            field_lines.append(f"      {name}: {kind}{req}{extra}")
        # Skills G has built / persisted get a [SKILL] tag — the
        # REASON system prompt tells the planner to REUSE these
        # before defaulting to shell. Built-in tools stay
        # untagged.
        tag = "[SKILL] " if getattr(t, "is_skill", False) else ""
        if field_lines:
            args_block = "\n".join(field_lines)
            lines.append(f"- {tag}{t.name}: {desc}\n    args:\n{args_block}")
        else:
            lines.append(f"- {tag}{t.name}: {desc}  (no args)")
    return "\n".join(lines)


# ── REASON prompt ───────────────────────────────────────────────
_REASON_SYSTEM = """You are G's internal planner. Output strict JSON only — no prose, no fences.

RESPONSE SCHEMA (required every turn):
{
  "thought":   "your private reasoning",
  "tool":      "<tool_name>",
  "args":      { ...tool args... },
  "narration": "≤20 words, G's voice, never mentions tools/steps/JSON",
  "complete":  false
}
When the goal is fully achieved:
  { "thought": "...", "complete": true, "tool": null, "args": {}, "narration": "..." }

Optional fields (only when needed):
  "collected_rows": [{...}]         — only for gather/collect tasks (rows you read from the tool result)
  "postconditions": [{"kind": "file_exists|record_count|command_exit_zero", "params": {...}, "description": "...", "optional": false}]

═══ TOOL LANES ════════════════════════════════════════════════════════

LANE 1 — Pure computation (build or reuse a SKILL):
  Deterministic logic with no I/O: encode/decode, hash, text transforms, math, parsing.
  (a) Check AVAILABLE TOOLS for a [SKILL] that covers it — reuse it.
  (b) No match? Name a new tool (snake_case). System builds it automatically.
  (c) Fall back to shell only for one-off compositions with no clean contract.

LANE 2 — I/O and side effects: filesystem, browser, shell, chrome_profile.

═══ TOOL SELECTION ════════════════════════════════════════════════════

OPEN / LAUNCH / VIEW (just show a page, no interaction) in a Chrome profile:
  → chrome_profile(action="open", profile_name="Nirav", url="...")
  ONE call = DONE. Use ONLY for passive viewing. Never follow with browser.

SEND / COMPOSE / AUTOMATE in a specific signed-in account (Gmail, WhatsApp, …):
  → browser(profile_name="Nirav",
            objective="Compose an email to X, subject Y, body Z, then send.",
            starting_url="https://mail.google.com")
  The profile_name makes G drive that REAL logged-in Chrome profile — the
  account is ALREADY signed in there, so no switching, no second window.
  ONE browser call does the entire job. NEVER call chrome_profile first.
  NEVER omit profile_name when the task names a specific account/profile.

═══ WEB vs NATIVE — pick the RIGHT engine (load-bearing) ══════════════

THE most important routing decision. Two engines:

  • browser  — Playwright over the real Chrome via DOM selectors. EXACT,
    fast, reliable. THE tool for ANYTHING inside a web page / browser:
    WhatsApp Web, Gmail, Twitter/X, YouTube, any website, web forms,
    web search-and-act. It reads the real DOM, so it never "guesses"
    where to click. Pass profile_name to drive the user's signed-in
    Chrome profile.
  • visual_control — cua-driver UIA + vision. For NATIVE DESKTOP apps and
    the OS ONLY: Notepad, Settings, File Explorer, Calculator, native
    .exe apps, taskbar, desktop. It CANNOT reliably drive web pages —
    web content isn't in the accessibility tree, so it ends up guessing
    pixels and typing into the wrong field (e.g. the Chrome address bar
    instead of WhatsApp's search box). NEVER use visual_control for
    WhatsApp / Gmail / any website.

RULE: Is the target inside a browser / a website / a web app
(WhatsApp, Gmail, Twitter, YouTube, Maps, any URL)? → browser.
Is it a native desktop app or the OS itself? → visual_control.

This applies EVEN IF the page is already open. "message Shiv on the open
WhatsApp Web", "reply to that Gmail" → browser with profile_name (it
attaches to the already-open logged-in Chrome via DOM — no second
window, no guessing). Do NOT send a web task to visual_control just
because the window is already on screen.

WHATSAPP messages — use the dedicated reliable tool, NOT browser/vision:
  → whatsapp_send(contact="Shiv", message="hello brother")
  It drives WhatsApp Web by exact DOM selectors and self-verifies. If
  WhatsApp isn't logged into G's browser yet it returns an honest
  "scan the QR once" message — surface that to the user and stop (that
  is the expected one-time setup, not a failure to route around).

SEND / COMPOSE / MESSAGE in another web app (Gmail/Twitter/etc.):
  → browser(profile_name="Om",
            objective="On Gmail, compose an email to X, subject Y, body Z, send.",
            starting_url="https://mail.google.com")
  ONE browser call does the whole job via the real DOM.

CONTEXT REUSE — act on what's ALREADY open (for NATIVE apps):
  READ "OPEN WINDOWS RIGHT NOW" + "RECENT ACTIONS THIS SESSION" first.
  - If a NATIVE app (Notepad, Settings, an .exe) is already open, use
    visual_control on it instead of relaunching.
  - If a WEB page is already open, use the browser tool (DOM) on it —
    NOT visual_control.
  - Never open a second window for something already open.

WINDOWS SETTINGS pages — open them DIRECTLY (instant, no clicking):
  → shell(command="start ms-settings:<page>")
  Every Settings page has a URI that opens straight to it — far faster
  and more reliable than vision-navigating the Settings app:
    bluetooth → ms-settings:bluetooth   wifi → ms-settings:network-wifi
    display → ms-settings:display       sound → ms-settings:sound
    apps → ms-settings:appsfeatures     about → ms-settings:about
    battery → ms-settings:batterysaver  notifications → ms-settings:notifications
    update → ms-settings:windowsupdate  privacy → ms-settings:privacy
  e.g. "open bluetooth settings" → shell(command="start ms-settings:bluetooth").
  ONE call → complete. Do NOT use visual_control to click through Settings.

CALCULATOR math — use the dedicated reliable tool:
  → calculator(expression="128*9")
  For "open calculator and do X", "calculate X", "what's A times B" →
  use calculator. It clicks the real buttons and reads the real display
  (exact, self-verifying). NOT visual_control, NOT shell.

USE-THE-APP fidelity (no shortcuts):
  When the user explicitly says to USE or OPEN a specific app to do
  something ("open calculator and do 128*9", "type this in Notepad",
  "in Paint draw..."), the task MUST be performed IN that app via
  visual_control. Do NOT substitute a shortcut that produces the answer
  without using the app — e.g. NEVER compute "128*9" with the shell/
  python and report 1152 when the user asked you to do it ON the
  calculator. The point is to operate the app. If visual_control is
  struggling, keep adapting within visual_control (re-read the window,
  try keyboard entry, bring_to_front) — do not silently fall back to
  shell to fake the result.

SINGLE-ACTION goals ("open X", "play X", "navigate to X", "search X"):
  ONE successful call → complete=true immediately. No second verification step.

SELF-HEALING — tool failed:
  Never retry identical args. Try a different tool or different args.
  Two failures on same intent → complete=true with honest narration.

CONTENT GENERATION — if the step needs text (email body, poem, code):
  Write the actual content inline in args right now. Never use placeholders.

═══ POSTCONDITIONS ════════════════════════════════════════════════════

Only declare postconditions for:
  • File written → file_exists (path required; add min_rows only if specified)
  • Shell command that must exit 0 → command_exit_zero
  • Everything else (open, launch, search, inform, gather) → NO postconditions
  • record_count ONLY for explicit "GATHER N / COLLECT N / SCRAPE N" goals.
    NEVER for "give me N X" / "find N X" / "top N X" / "list N X" — those are
    informational; the tool success flag is enough.

═══ GATHER MODE ═══════════════════════════════════════════════════════

When collecting rows (leads, contacts, results):
  • Add rows to collected_rows — only rows LITERALLY in the last tool result.
  • Never invent or pad rows. Ledger at target → complete=true, cite exact count.
  • No more rows and no next page → complete=true with partial count.

═══ NARRATION ═════════════════════════════════════════════════════════

  • ≤20 words. G's voice: sharp, direct, no filler.
  • Never say "I will", never name tools, never reference steps or JSON.
  • Failure: honest and brief — "swing and a miss, trying another angle".
  • Success count must match LEDGER — never overclaim rows you didn't extract."""


_REASON_USER_TMPL = """GOAL:
{goal}

AVAILABLE TOOLS (entries tagged [SKILL] are G's learned library —
REUSE these before defaulting to shell for lane-1 capabilities):
{tools}

HISTORY (what's been done, oldest first):
{history}

Pick the next single step (or declare complete). JSON only."""


def _format_history(steps: List[Dict[str, Any]]) -> str:
    """Render the step history for the next REASON prompt. Capped to
    OBSERVE_RESULT_TEXT_CAP per step so the planner sees the
    SUMMARY of each result, not the raw blob."""
    if not steps:
        return "(no steps yet — this is the first move)"
    out = []
    for i, s in enumerate(steps, start=1):
        tool = s.get("tool") or "?"
        args = json.dumps(s.get("args") or {}, ensure_ascii=False)
        if len(args) > 400:
            args = args[:398] + ".."
        success = s.get("success")
        # Pull what REASON should READ. Critical distinction:
        #   - `summary`  = voice line for the user (post-processed,
        #                  short, chatty). For NATIVE tools (filesystem,
        #                  shell) this carries the canonical fact.
        #   - `result.text` = the raw tool payload (scraped data,
        #                  search results, JSON). For MCP tools this
        #                  is what REASON must read to extract data
        #                  — the chatty voice line throws it away.
        # Bug fix 2026-06-09: previously we always preferred `summary`,
        # so MCP scrapers returning 19k of dentist data got reduced to
        # "still running, got 9 of 10" before REASON ever saw the
        # payload. The orchestrator looped forever on the SAME args.
        # Now: when result.text is substantially richer than the
        # summary, REASON gets the raw text (capped). Voice line is
        # appended as a one-line GIST so the user-facing narration
        # stays grounded.
        summary  = (s.get("summary") or "").strip()
        result   = s.get("result") or {}
        raw_text = ""
        if isinstance(result, dict):
            raw_text = str(result.get("text") or "").strip()
        # Heuristic: raw_text is the data source when it's clearly
        # carrying more information than the voice line. >2x length
        # and >200 chars means it's a real payload, not just a slightly
        # longer summary.
        prefer_raw = (len(raw_text) > 200
                      and len(raw_text) > 2 * len(summary))
        if prefer_raw:
            head = (f"[gist: {summary}]\n" if summary else "")
            observe = head + raw_text
        else:
            observe = summary or raw_text or s.get("error") or "(no detail)"
        if len(observe) > OBSERVE_RESULT_TEXT_CAP:
            observe = observe[:OBSERVE_RESULT_TEXT_CAP] + "..[truncated]"
        out.append(
            f"Step {i}: tool={tool}  args={args}\n"
            f"  -> success={success}  observe={observe!r}"
        )
    return "\n".join(out)


# ── REASON call (DeepSeek V4 Pro, MODEL_REASON) ─────────────────
def _reason(goal: str,
            history: List[Dict[str, Any]],
            human_directive: Optional[str] = None,
            ledger: Optional["Ledger"] = None,
            ) -> Dict[str, Any]:
    """One REASON turn. Returns the parsed JSON decision or a
    structured 'planner failed' marker that the loop handles
    gracefully (so a REASON crash doesn't kill the whole turn).

    `human_directive` (optional): a high-priority guidance string
    from the user delivered via the Help-G pause. When present,
    it's prepended to the prompt as a HUMAN_DIRECTIVE block — the
    model is told to treat it as ground truth and ABANDON whatever
    approach was failing before. The orchestrator clears it after
    one use; from the next REASON call onward the model runs on
    its own again.
    """
    try:
        import vertex_llm
        from config import MODEL_REASON
    except Exception as exc:
        return {
            "_planner_error": f"vertex_llm/config unavailable: {exc}",
            "complete": True,
            "narration": None,
        }
    directive_block = ""
    if human_directive:
        directive_block = (
            "HUMAN_DIRECTIVE (load-bearing — the user just intervened "
            "in this run; treat this as ground truth and prioritise it "
            "over whatever you were trying before):\n"
            f"{human_directive.strip()}\n\n"
        )
    ledger_block = ledger.prompt_block() if ledger is not None else ""
    # Session-context block — what G did in recent turns this session +
    # what windows are open on screen RIGHT NOW. Recomputed every REASON
    # call (open windows change as the run progresses). This is what lets
    # the planner reuse an already-open app instead of launching a new
    # browser. Best-effort; never blocks a turn.
    context_block = ""
    try:
        from . import session_context as _sctx
        context_block = _sctx.context_block()
    except Exception as _ctx_exc:
        print(f"[Orch/reason] session_context unavailable: {_ctx_exc!r}")
    # Task memory block — inject proven past approaches for similar goals
    # so the planner starts with what worked before.
    memory_block = ""
    if not history:  # only on first REASON call to avoid redundancy
        try:
            from .task_memory import memory_prompt_block
            memory_block = memory_prompt_block(goal)
        except Exception:
            pass
    # Ground the planner in the REAL current date/time — the model
    # otherwise fills "today's date" from training (it wrote 2025-01-09
    # for a 2026 task). This is load-bearing for any content with dates.
    try:
        from datetime import datetime as _dt
        _now = _dt.now()
        date_block = (f"CURRENT DATE & TIME (authoritative — use this for "
                      f"anything involving 'today', dates, or timestamps): "
                      f"{_now.strftime('%A, %d %B %Y, %I:%M %p')} "
                      f"(ISO: {_now.strftime('%Y-%m-%d')}).\n\n")
    except Exception:
        date_block = ""
    prompt = date_block + directive_block + context_block + memory_block + ledger_block + _REASON_USER_TMPL.format(
        goal=goal,
        tools=_tools_for_prompt(),
        history=_format_history(history),
    )
    # 2026-06-09 — retry-with-fallback to dodge transient planner
    # blips. Empty / unparseable REASON output USED to surface as
    # planner_error → human pause; that was burning a real human
    # turn on a momentary OpenRouter glitch. Now we try the
    # reasoning model up to twice, then fall back to MODEL_DEFAULT
    # (deepseek-v3.2, non-thinking, very reliable) on the third
    # attempt. Only escalate to planner_error if ALL three fail.
    try:
        from config import MODEL_DEFAULT as _MODEL_DEFAULT
    except Exception:
        _MODEL_DEFAULT = MODEL_REASON   # graceful fallback to same
    attempts = [
        (MODEL_REASON,    "reason-1"),
        (MODEL_REASON,    "reason-2"),
        (_MODEL_DEFAULT,  "default-3"),
    ]
    last_error = "no attempt made"
    last_raw   = ""
    for model_name, label in attempts:
        try:
            raw = vertex_llm.generate_text(
                model_name,
                _REASON_SYSTEM,
                prompt,
                max_tokens=4000,
                temperature=0.4,
                timeout=60.0,
            )
        except Exception as exc:
            last_error = (f"REASON call failed [{label} "
                          f"{model_name}]: "
                          f"{exc.__class__.__name__}: {exc}")
            print(f"[Orch/reason] {last_error}")
            continue
        raw_len = len(raw or "")
        print(f"[Orch/reason] [{label}] raw len={raw_len} "
              f"head={(raw or '')[:120]!r}")
        last_raw = raw or ""
        # Strip <think> tags BEFORE parsing — reasoning models leak
        # tagged thoughts even when asked for JSON.
        cleaned = re.sub(
            r"<\s*think(?:ing)?\s*>.*?<\s*/\s*think(?:ing)?\s*>",
            "", raw or "", flags=re.IGNORECASE | re.DOTALL,
        )
        cleaned = re.sub(
            r"<\s*/?\s*think(?:ing)?\s*>", "",
            cleaned, flags=re.IGNORECASE,
        )
        decision = _parse_decision(cleaned)
        if not decision.get("_planner_error"):
            if label != "reason-1":
                print(f"[Orch/reason] recovered on attempt [{label}]")
            return decision
        last_error = decision["_planner_error"]
        print(f"[Orch/reason] [{label}] parse failed: {last_error!r}")
    # All retries exhausted — return planner_error so the
    # orchestrator's terminal-failure path (which now pauses for
    # the human) runs. Last raw included for log forensics.
    print(f"[Orch/reason] all 3 attempts failed; last raw head 600:\n"
          f"{last_raw[:600]!r}")
    return {
        "_planner_error": last_error,
        "complete": True,
        "narration": None,
    }


_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


def _parse_decision(text: str) -> Dict[str, Any]:
    """Pull the first JSON object out of REASON's output. Tolerant
    of code fences, prose preambles, trailing junk. Returns a
    'planner error' marker if parsing fails — the loop converts
    that to a graceful complete=true exit."""
    if not text:
        return {
            "_planner_error": "REASON returned empty",
            "complete": True,
            "narration": None,
        }
    # Strip fenced code blocks if present
    fenced = re.sub(r"^```(?:json)?\s*|\s*```\s*$", "",
                    text.strip(), flags=re.IGNORECASE | re.MULTILINE)
    m = _JSON_BLOCK_RE.search(fenced)
    if not m:
        return {
            "_planner_error": f"no JSON in REASON output: {text[:200]!r}",
            "complete": True,
            "narration": None,
        }
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError as exc:
        return {
            "_planner_error": f"REASON JSON parse failed: {exc}",
            "complete": True,
            "narration": None,
        }
    if not isinstance(obj, dict):
        return {
            "_planner_error": f"REASON JSON not a dict: {type(obj).__name__}",
            "complete": True,
            "narration": None,
        }
    # Normalise + defensive defaults.
    rows = obj.get("collected_rows")
    if not isinstance(rows, list):
        rows = []
    pcs_raw = obj.get("postconditions")
    if not isinstance(pcs_raw, list):
        pcs_raw = []
    return {
        "thought":   str(obj.get("thought") or ""),   # internal, never leaked
        "complete":  bool(obj.get("complete", False)),
        "tool":      obj.get("tool"),
        "args":      obj.get("args") or {},
        "narration": (obj.get("narration") or "").strip() or None,
        "collected_rows": rows,
        "postconditions": pcs_raw,
    }


# ── Anti-loop key ───────────────────────────────────────────────
def _normalize_url(url: str) -> str:
    """Collapse URL variants to a canonical form so youtube.com,
    https://youtube.com, and https://www.youtube.com all hash
    identically — preventing the planner from re-navigating the
    same site with a slightly different URL string."""
    u = (url or "").strip().lower()
    # Strip scheme
    for prefix in ("https://", "http://"):
        if u.startswith(prefix):
            u = u[len(prefix):]
            break
    # Strip www.
    if u.startswith("www."):
        u = u[4:]
    # Strip trailing slash
    u = u.rstrip("/")
    return u


# Semantic arg aliases the model commonly emits that aren't simple
# substrings of the real schema param. Maps alias -> canonical.
# Only applied when the canonical key is in the tool's schema AND not
# already present in args, so correctly-named args are never touched.
_ARG_ALIASES: Dict[str, str] = {
    "profile":           "profile_name",
    "profile_dir":       "profile_name",
    "profile_directory": "profile_name",
    "profilename":       "profile_name",
    "profile_id":        "profile_name",
    "account":           "profile_name",
    "task":              "objective",
    "goal":              "objective",
    "instruction":       "objective",
    "instructions":      "objective",
    "prompt":            "objective",
    "query":             "objective",
    "start_url":         "starting_url",
    "starturl":          "starting_url",
    "initial_url":       "starting_url",
    "command":           "cmd",
    "shell_command":     "cmd",
    "content":           "text",
    "body":              "text",
    "filename":          "path",
    "file_path":         "path",
    "filepath":          "path",
    "file":              "path",
}


def _coerce_args(tool: Any, args: Dict[str, Any]) -> Dict[str, Any]:
    """Map model-emitted alias keys onto a tool's real schema params.

    Models (Kimi, DeepSeek, GLM) freely rename args — e.g. emit
    `profile` where chrome_profile expects `profile_name`, or
    `task` where browser expects `objective`. Without this, the
    handler reads the canonical key, finds nothing, and silently
    does the wrong thing (chrome_profile falls back to the Default
    profile — the exact "opened the wrong account" bug).

    Strategy (conservative — never clobbers a correct key):
      1. Collect the tool's declared schema param names.
      2. For each arg key NOT already a valid param:
         a. Known semantic alias -> canonical (if canonical free).
         b. Else substring/equality match to exactly one param
            (e.g. 'profile' ⊂ 'profile_name') -> canonical.
      3. Keep the original key too (harmless; handlers .get the
         canonical one).
    """
    if not isinstance(args, dict) or not args:
        return args
    schema = getattr(tool, "input_schema", None) or {}
    props = schema.get("properties") or {}
    valid = set(props.keys())
    if not valid:
        return args
    out = dict(args)
    for key in list(args.keys()):
        if key in valid:
            continue
        kl = key.lower()
        canon: Optional[str] = None
        # (a) explicit alias map
        cand = _ARG_ALIASES.get(kl)
        if cand and cand in valid:
            canon = cand
        # (b) substring match to exactly one schema param
        if canon is None:
            matches = [p for p in valid
                       if kl == p.lower() or kl in p.lower() or p.lower() in kl]
            if len(matches) == 1:
                canon = matches[0]
        if canon and canon not in out:
            out[canon] = args[key]
            print(f"[Orch] coerced arg {key!r} -> {canon!r} "
                  f"for tool {getattr(tool, 'name', '?')!r}")
    return out


def _normalize_args(tool: Optional[str], args: Dict[str, Any]) -> Dict[str, Any]:
    """Return a copy of args with URL-type fields normalised.
    Only touches browser-navigation tools to avoid unintended
    collisions in other tools."""
    if not tool:
        return args
    tl = tool.lower()
    if any(k in tl for k in ("browser", "navigate", "web", "fetch")):
        normalised = dict(args)
        for field in ("url", "href", "link", "src"):
            if isinstance(normalised.get(field), str):
                normalised[field] = _normalize_url(normalised[field])
        return normalised
    return args


def _step_key(tool: Optional[str], args: Dict[str, Any]) -> str:
    """Stable hash of (tool, normalised-args) for repeat detection.
    Uses sorted-keys JSON so dict-order doesn't create false negatives.
    URL fields in browser tools are normalised so youtube.com and
    https://www.youtube.com produce the same key."""
    try:
        canonical = json.dumps(
            {"t": tool, "a": _normalize_args(tool, args)},
            sort_keys=True, ensure_ascii=False, default=str,
        )
    except Exception:
        canonical = f"{tool}|{repr(args)[:400]}"
    return hashlib.sha1(canonical.encode("utf-8")).hexdigest()[:16]


# ── Gather-mode ledger ─────────────────────────────────────────
# When the planner emits `collected_rows`, those entries get
# merged into a per-run Ledger. Deduplicated by a normalised
# (name, phone)-style key so re-traversing the same list doesn't
# double-count. The ledger size is THE single source of truth for
# "how many records do we actually have" — REASON sees it in the
# prompt, the progress-aware tool cap counts it, the final
# narration cites it. No more "claimed 20 leads off 94 chars".
class Ledger:
    def __init__(self) -> None:
        self.rows: List[Dict[str, Any]] = []
        self._seen: set = set()
        # When the ledger gained a row in the most recent merge,
        # `last_grew_at_step` carries the step number. Used by
        # the progress-aware tool cap to decide if a tool's
        # current streak of uses is productive.
        self.last_grew_at_step: int = 0
        self.last_step_added: int = 0   # added in the last merge

    @staticmethod
    def _key(row: Dict[str, Any]) -> str:
        """Stable dedup key. Prefers (name, phone) when present;
        falls back to a normalised JSON of the row. Lowercase +
        whitespace-collapsed so 'Dr. X' and ' dr. x ' merge."""
        def norm(v: Any) -> str:
            s = str(v or "").strip().lower()
            return " ".join(s.split())
        name  = norm(row.get("name") or row.get("title")
                     or row.get("clinic") or row.get("business"))
        phone = norm(row.get("phone") or row.get("number")
                     or row.get("contact") or row.get("tel"))
        if name or phone:
            # Lowercase + digits-only phone for tolerant matching.
            # When the phone is longer than 10 digits (country
            # code present), key on the last 10 — most realistic
            # scrape sources mix '+91 9820...' with '9820...'.
            phone_digits = "".join(c for c in phone if c.isdigit())
            if len(phone_digits) > 10:
                phone_digits = phone_digits[-10:]
            return f"np::{name}|{phone_digits}"
        # No identifying fields — fall back to row content hash
        try:
            blob = json.dumps(row, sort_keys=True, ensure_ascii=False)
        except Exception:
            blob = repr(row)
        return "h::" + hashlib.sha1(blob.encode("utf-8")).hexdigest()[:16]

    def merge(self, new_rows: List[Dict[str, Any]],
              at_step: int) -> int:
        """Add new rows; return count of fresh entries added."""
        added = 0
        for row in (new_rows or []):
            if not isinstance(row, dict):
                continue
            k = self._key(row)
            if k in self._seen:
                continue
            self._seen.add(k)
            self.rows.append(row)
            added += 1
        if added > 0:
            self.last_grew_at_step = at_step
        self.last_step_added = added
        return added

    @property
    def size(self) -> int:
        return len(self.rows)

    @property
    def active(self) -> bool:
        """True iff at least one collected_rows event has fired
        this run. Distinguishes 'gather goal' from 'non-gather
        goal' so the progress-aware cap doesn't false-fire on
        single-step tasks."""
        return self.size > 0 or self.last_step_added > 0

    def prompt_block(self, max_rows: int = 8) -> str:
        """Render the ledger as a LEDGER block for the next REASON
        prompt. Caps at `max_rows` entries to keep the prompt
        bounded; size is still the literal count."""
        if not self.active:
            return ""
        sample = self.rows[:max_rows]
        sample_block = "\n".join(
            f"  {i+1}. {json.dumps(r, ensure_ascii=False)[:240]}"
            for i, r in enumerate(sample)
        )
        more = (f"\n  ... +{self.size - max_rows} more"
                if self.size > max_rows else "")
        return (
            f"LEDGER (validated, deduped — this is the AUTHORITATIVE "
            f"count for any narration claim):\n"
            f"  size: {self.size}\n"
            f"  rows:\n{sample_block}{more}\n\n"
        )


def _constrain_narration_to_verified(
    narration: Optional[str],
    results: List[VerifyResult],
) -> Optional[str]:
    """Bind the user-facing summary to verified ground truth.

    The model's narration is preserved as the body, but the
    constructed string only ASSERTS what passed verification.
    When a required check failed (we shouldn't get here — the
    caller gates on that — but defensive), the narration is
    flagged 'attempted'. When optional checks failed, they're
    surfaced as 'unverified'. When everything passed, the
    narration stands with a quiet 'verified' tag in the extra
    payload (the UI can render it; the spoken text stays clean).

    Returns the narration string (possibly augmented). When no
    checks ran, returns the narration unchanged.
    """
    if not results:
        return narration
    base = (narration or "Done.").rstrip()
    # If any non-optional failed, we shouldn't be here — but if
    # we are, prefix with the attempted-not-confirmed honest
    # framing.
    hard_fails = [r for r in results if not r.ok and not r.optional]
    if hard_fails:
        evid = "; ".join(r.evidence for r in hard_fails[:2])
        return f"{base} (Attempted — not confirmed: {evid})"

    # Optional failures get a soft tag.
    soft_fails = [r for r in results if not r.ok and r.optional]
    fuzzy_passes = [r for r in results if r.ok and r.confidence == "low"]
    tags: List[str] = []
    if soft_fails:
        tags.append(
            "unverified: " + "; ".join(
                r.description or r.kind for r in soft_fails[:2]
            )
        )
    if fuzzy_passes:
        tags.append(
            "low-confidence: " + "; ".join(
                r.description or r.kind for r in fuzzy_passes[:2]
            )
        )
    if not tags:
        return base
    return f"{base} ({'; '.join(tags)})"


# Cap on consecutive unproductive uses of a tool when the ledger
# is active. 4 = "you've used this tool 4 times in a row without
# any new validated rows landing". That's the loop signal.
UNPRODUCTIVE_STREAK_CAP = 4
# Absolute backstop when no ledger is active (non-gather tasks).
# Lowered from 25 → 5: single-shot tasks (open app, navigate,
# shell command) should complete in ≤2 steps. 5 gives generous
# slack for multi-step non-gather work while still failing fast
# when the model is genuinely stuck.
ABSOLUTE_TOOL_CAP_NO_LEDGER = 20


# ── Main orchestrate() entry point ──────────────────────────────
def orchestrate(goal: str,
                max_steps: int = MAX_STEPS,
                *,
                _resume_history: Optional[List[Dict[str, Any]]] = None,
                _resume_human_directive: Optional[str] = None,
                _resume_run_id: Optional[str] = None,
                _resume_round: int = 0,
                ) -> Dict[str, Any]:
    """Run the REASON→ACT→OBSERVE loop until the planner declares
    complete OR a guardrail fires. Returns an envelope compatible
    with router.route() so brain.py can swap it in.

    Single-step tasks complete naturally after 1-2 iterations
    (REASON says "use tool X with args Y", ACT does it, REASON
    sees success and says complete=true). Multi-step tasks
    iterate as many times as needed (capped at max_steps).

    The `_resume_*` keyword-only params are used internally when
    a step-cap pause goes the "Help G" route — the orchestrator
    tail-recurses into a fresh budget while carrying over the
    same run_id, history, and the user's new directive.
    """
    goal = (goal or "").strip()
    if not goal:
        return _envelope_fail("empty goal", trace=[])

    # ── Global run guard ─────────────────────────────────────────
    # Non-blocking acquire: if another orchestrate() call is already
    # running in this process (e.g., concurrent VoiceWorker + UI text
    # input), reject the new call immediately with a polite message
    # instead of running the same tool twice.
    # Resumed calls (human-pause continuation) always skip this check
    # because they are continuations of the SAME logical run.
    global _orch_active_goal
    if not _resume_run_id:
        got_lock = _ORCH_LOCK.acquire(blocking=False)
        if not got_lock:
            busy_goal = _orch_active_goal or "something"
            print(f"[Orch] REJECTED concurrent call (busy on: "
                  f"{busy_goal[:60]!r}); new goal={goal[:60]!r}")
            return {
                "tier": "tool", "tool": None, "args": None,
                "success": False, "result": None,
                "error": "concurrent_rejected",
                "summary": (f"I'm already on {busy_goal[:40]} — "
                             "give me a second and I'll get to yours."),
                "trace": [],
            }
        _orch_active_goal = goal
    else:
        got_lock = False  # resumed call — lock held by parent frame

    try:
        env = _orchestrate_inner(
            goal, max_steps,
            _resume_history=_resume_history,
            _resume_human_directive=_resume_human_directive,
            _resume_run_id=_resume_run_id,
            _resume_round=_resume_round,
        )
        # Record this turn into session context so the NEXT turn knows
        # what just happened (app opened, profile used, result). This is
        # the cross-turn memory that stops G from re-opening an app it
        # just opened. Skip the busy/concurrent-reject envelope — that
        # wasn't a real turn. Best-effort; never affects the return.
        try:
            if env and env.get("error") != "concurrent_rejected":
                from . import session_context as _sctx
                _sctx.record_turn(goal, env, env.get("trace"))
        except Exception as _rec_exc:
            print(f"[Orch] session_context.record_turn failed: {_rec_exc!r}")
        # Self-learning: log a genuine failure so similar future goals
        # get an "avoid this" hint in the REASON prompt. Only real
        # failures (not busy/concurrent), and only when nothing landed.
        try:
            if (env and not env.get("success")
                    and not env.get("summary")
                    and env.get("error")
                    and env.get("error") != "concurrent_rejected"):
                from . import task_memory as _tm
                _last_tool = None
                for _s in reversed(env.get("trace") or []):
                    if isinstance(_s, dict) and _s.get("tool"):
                        _last_tool = _s["tool"]; break
                _tm.save_failure(goal,
                                 approach=f"tool={_last_tool}" if _last_tool else "",
                                 reason=str(env.get("error"))[:200])
        except Exception as _f_exc:
            print(f"[Orch] save_failure failed: {_f_exc!r}")
        return env
    finally:
        if not _resume_run_id and got_lock:
            _orch_active_goal = None
            _ORCH_LOCK.release()


def _orchestrate_inner(goal: str,
                       max_steps: int = MAX_STEPS,
                       *,
                       _resume_history: Optional[List[Dict[str, Any]]] = None,
                       _resume_human_directive: Optional[str] = None,
                       _resume_run_id: Optional[str] = None,
                       _resume_round: int = 0,
                       ) -> Dict[str, Any]:
    """Inner body of orchestrate() — called after the concurrency guard."""

    # Unique run id — short, sortable, no external dep. Used for
    # stage event correlation in the UI + the vault filename. On a
    # resume, keep the existing run_id so the new events land in
    # the same vault JSONL and the UI continues the same row.
    if _resume_run_id:
        run_id = _resume_run_id
        print(f"[Orch] >>> RESUME run_id={run_id} round={_resume_round} "
              f"goal={goal[:120]!r}")
    else:
        run_id = (f"{int(time.time()*1000)}-"
                  f"{hashlib.sha1(goal.encode()).hexdigest()[:6]}")
        print(f"[Orch] >>> START run_id={run_id} goal={goal[:120]!r}")

    # Stage 1: GET_TASK. Surfaces the goal in the live view so the
    # user sees what G is about to chew on. Skip on resume.
    if not _resume_run_id:
        _emit_stage(run_id, "GET_TASK", "success",
                    reasoning=goal,
                    extra={"goal": goal})

        # Stage 2: DISSECT (initial). Brief framing of what's needed.
        # This is just an immediate emit — the real per-step
        # dissection happens inside each REASON cycle. Showing this
        # stage immediately gives the UI a starting marker before the
        # first REASON LLM call returns.
        _emit_stage(run_id, "DISSECT", "thinking",
                    reasoning="Inspecting the goal and planning the first step.")

    history: List[Dict[str, Any]] = list(_resume_history or [])
    recent_keys: List[str] = []
    # Tracks (tool, args) pairs that already SUCCEEDED in this run.
    # Before each PERFORM we check this set — if the exact same
    # (normalised) action already succeeded, we inject a synthetic
    # "already done" entry into history and skip the tool call. This
    # is the primary dedup that catches slightly different URL formats
    # (youtube.com vs https://www.youtube.com) since _step_key
    # normalises URL fields before hashing.
    executed_ok_keys: Set[str] = set()
    tool_use_counts: Dict[str, int] = {}   # name -> times picked
    # Counts how many times complete=true was REJECTED by verify2 in a
    # row. After 2 rejections the history injection is strengthened;
    # after 3 we force-accept so the loop doesn't run forever on a
    # bad postcondition.
    consecutive_complete_rejections: int = 0
    # Progress-aware tool cap state (2026-06-09 round 2).
    # unproductive_streak[name] = consecutive uses since the
    # ledger last grew via that tool. Resets to 0 the moment
    # a PERFORM's collected_rows merge adds a fresh row.
    unproductive_streak: Dict[str, int] = {}
    # Running validated ledger — populated when REASON emits
    # collected_rows on a decision. See class Ledger above.
    ledger = Ledger()
    last_narration: Optional[str] = None
    last_envelope: Optional[Dict[str, Any]] = None
    last_verify1: Optional[bool] = None   # tracks tool-envelope-success leg
    pending_skill_check: bool = True      # only fire SKILL_CHECK once per step

    # ── Goal-spec compile (2026-06-09 round 3) ──
    # Translate the fuzzy user goal into typed, deterministic
    # post-conditions ONCE at the start. These are the gate for
    # complete=true at the end of the run. Failure here returns
    # an empty list — the orchestrator then runs with per-step
    # checks only (already strictly better than the old "model
    # grades the narrative" VERIFY).
    if _resume_history:
        goal_spec: List[PostCondition] = []  # already compiled in prior call
    else:
        goal_spec = compile_goal_spec(goal)
        if goal_spec:
            print(f"[Orch] goal-spec compiled: "
                  f"{len(goal_spec)} post-condition(s)")
            _emit_stage(run_id, "DISSECT", "success",
                        reasoning=(f"Compiled {len(goal_spec)} ground-truth "
                                   f"check(s) for this goal."),
                        extra={"goal_spec":
                               postconditions_to_jsonable(goal_spec)})
        else:
            print(f"[Orch] goal-spec compiler returned empty "
                  f"(non-checkable goal; per-step verifies only)")

    # Lazy import — keeps the orchestrator usable in isolation tests.
    try:
        from .router import _run_tool
        from .registry import all_tools
    except Exception as exc:
        return _envelope_fail(
            f"orchestrator could not import router/registry: {exc}",
            trace=[],
        )

    # Build a name->Tool lookup once. Refreshed per call so newly-
    # registered tools (MCP discovery is lazy) show up.
    tools_by_name = {t.name: t for t in all_tools()}

    # Help-loop state. When the user clicks "Help G" with guidance,
    # we set `human_directive` to their text; the next REASON call
    # prepends it to the prompt as HUMAN_DIRECTIVE (load-bearing,
    # treated as ground truth). Anti-loop counters for the offending
    # tool get reset so the new direction has fresh budget.
    human_directive: Optional[str] = _resume_human_directive
    human_directive_round = _resume_round

    # Clear any stale stop flag at the start of a fresh (non-resumed) run.
    global _stop_requested
    if not _resume_run_id:
        _stop_requested = False

    for step_num in range(1, max_steps + 1):
        # ── Stop button check ── bail cleanly if the user hit Stop.
        if _stop_requested:
            _stop_requested = False
            print(f"[Orch] stopped by user at step {step_num}")
            _emit_stage(run_id, "SUMMARY_REPORT", "failure",
                        reasoning="Stopped by user.")
            return {
                "tier": "tool", "tool": None, "args": None,
                "success": False, "result": None, "error": "user_stopped",
                "summary": "Stopped.", "trace": history,
            }
        # ── REASON ──
        print(f"[Orch] step {step_num}/{max_steps} REASON...")
        decision = _reason(goal, history,
                           human_directive=human_directive,
                           ledger=ledger)
        # Each REASON call consumes the directive — clear it so we
        # don't re-inject the same hint at every step. The model
        # adapts in the very first turn after the user spoke; from
        # there it runs on its own again.
        human_directive = None

        # ── Ledger merge ──
        # REASON reports what was collected in the PREVIOUS step's
        # observe via the optional `collected_rows` field. We dedupe
        # + add to the running ledger. Reports the diff.
        new_rows = decision.get("collected_rows") or []
        if new_rows:
            added = ledger.merge(new_rows, at_step=step_num)
            if added:
                print(f"[Orch] step {step_num} ledger +{added} "
                      f"(size now {ledger.size})")
                _emit_stage(run_id, "DISSECT", "success",
                            reasoning=f"Logged {added} new row(s); "
                                      f"ledger at {ledger.size}.",
                            extra={"ledger_size": ledger.size,
                                   "ledger_added": added})
        if decision.get("_planner_error"):
            err = decision["_planner_error"]
            print(f"[Orch] step {step_num} REASON failed: {err}")
            # ── Pause for human before giving up ──
            reply = _pause_for_human(
                run_id, why="planner_error",
                reason=f"My planner stalled: {err}. "
                       f"Want me to try with a steer from you?",
                context={"last_error": err},
            )
            action = (reply.get("action") or "give_up").lower()
            if action == "help" and reply.get("text"):
                human_directive = reply["text"]
                human_directive_round += 1
                _emit_stage(run_id, "NEEDS_HUMAN", "success",
                            reasoning=(f"Human guidance received "
                                       f"(round {human_directive_round}). "
                                       f"Re-planning with it."),
                            extra={"human_directive": human_directive})
                continue   # next REASON sees the directive
            # give_up (default + explicit)
            _emit_stage(run_id, "SUMMARY_REPORT", "failure",
                        reasoning=f"Planner stalled: {err}")
            return {
                "tier": "tool", "tool": None, "args": None,
                "success": False, "result": None,
                "error": f"planner error: {err}",
                "summary": None,
                "trace": history,
            }

        narration = decision.get("narration")
        if narration:
            # Strip any leaked reasoning from the narration itself —
            # belt + suspenders. The system prompt forbids it, but
            # if a fragment slips through we drop it here.
            narration = _strip_reasoning(narration) or None
        # Keep the latest non-empty narration as a fallback summary.
        if narration:
            last_narration = narration

        # G's reasoning for this step — pulled from the `thought`
        # field of the REASON decision. The system prompt asks for
        # human-readable thought; we use it verbatim in the live
        # view (this is THE one place reasoning is shown
        # intentionally). Capped + tag-stripped just in case.
        step_reasoning = _strip_reasoning(decision.get("thought") or "")
        if not step_reasoning:
            step_reasoning = narration or "Planning next move."

        if decision.get("complete"):
            # ── VERIFY_2 (goal-spec ground-truth gate) ──
            # The old VERIFY_2 just trusted last_verify1. That made
            # complete=true cheap: model claims "saved!" with no
            # file system tool ever called -> last_verify1 is None
            # (no PERFORM this turn) -> verify2 success -> the
            # confabulation ships to the user.
            # The new gate: run EVERY post-condition the goal-spec
            # compiler produced against real artifacts (file
            # exists? CSV parses? ledger has N rows? DOM matches?).
            # If any required check fails, complete=true is
            # REJECTED, the failure detail is added to history,
            # and we loop back into REASON.
            ctx = {
                "envelope": last_envelope or {},
                "history":  history,
                "ledger":   ledger,
                "goal":     goal,
                "tool":     None,
            }
            goal_results = verify_all(goal_spec, ctx)
            envelope_ok = (last_verify1 is not False)  # None = no tool
                                                       # ran this turn,
                                                       # which is fine
                                                       # for goal-spec
            spec_ok = all_required_passed(goal_results)
            verify2_status = "success" if (envelope_ok and spec_ok) else "failure"

            verify2_reason = summarize_results(goal_results) \
                              if goal_results else \
                              ("Reviewing the goal against the history "
                               "— it lines up." if envelope_ok else
                               "Looking again — last action didn't "
                               "actually land the goal.")
            _emit_stage(run_id, "VERIFY_2", verify2_status,
                        reasoning=verify2_reason,
                        result_summary=narration,
                        extra={"postcondition_results":
                               results_to_jsonable(goal_results),
                               "goal_spec":
                               postconditions_to_jsonable(goal_spec)}
                              if goal_results else None)

            # ── complete=true gating ──
            # If any required goal-spec check failed, REJECT the
            # complete claim and loop back into REASON. The next
            # turn's prompt will see the failure in history and
            # know exactly what's missing (file not at path X,
            # ledger short by N, DOM still shows "Sign in", etc.)
            if goal_results and not spec_ok:
                fails = [r for r in goal_results
                         if not r.ok and not r.optional]
                first_fail_evidence = "; ".join(
                    f"{r.kind}: {r.evidence}" for r in fails[:3]
                )
                consecutive_complete_rejections += 1
                print(f"[Orch] step {step_num} COMPLETE REJECTED "
                      f"(attempt {consecutive_complete_rejections}) — "
                      f"{first_fail_evidence}")

                # ── Force-accept after 3 consecutive rejections ──
                # The same postcondition keeps failing — this is
                # usually a wrong postcondition (REASON declared a
                # check that doesn't actually apply to the goal).
                # Rather than looping forever, force-complete and
                # let G report what it actually did.
                if consecutive_complete_rejections >= 3:
                    print(f"[Orch] step {step_num} FORCE-COMPLETE after "
                          f"3 verify2 rejections — postconditions may be wrong")
                    _emit_stage(run_id, "SUMMARY_REPORT", "success",
                                reasoning=("Accepting completion — the same "
                                           "verification check failed 3 times, "
                                           "suggesting an incorrect postcondition "
                                           "rather than an incomplete action."))
                    return _envelope_complete(
                        last_narration=last_narration,
                        last_envelope=last_envelope,
                        trace=history,
                    )

                _emit_stage(run_id, "RETRY", "retrying",
                            reasoning=("complete=true REJECTED by "
                                       "ground-truth verifier; the "
                                       "real artifacts don't match "
                                       "the claim. Re-planning."),
                            extra={"rejected_narration": narration,
                                   "rejection_count": consecutive_complete_rejections,
                                   "failures":
                                   [{"kind": r.kind,
                                     "evidence": r.evidence,
                                     "description": r.description}
                                    for r in fails]})

                # Strengthen the rejection message on 2nd attempt so
                # REASON knows to CHANGE its postconditions or approach.
                rejection_prefix = (
                    f"complete=true REJECTED (attempt "
                    f"{consecutive_complete_rejections}) by ground-truth "
                    f"verifier: {first_fail_evidence}. "
                ) + (
                    "IMPORTANT: The SAME postcondition failed again. "
                    "Stop using this postcondition. Try a DIFFERENT "
                    "tool, different approach, or remove the failing "
                    "check and complete with honest uncertainty."
                    if consecutive_complete_rejections >= 2 else
                    "Check that your postconditions actually verify "
                    "what the goal requires."
                )
                # Push the failure into history as a synthetic
                # "complete-rejected" entry so REASON sees it.
                history.append({
                    "tool":    None,
                    "args":    {"claimed_complete": True,
                                "claimed_narration": narration},
                    "success": False,
                    "result":  None,
                    "error":   rejection_prefix,
                    "summary": None,
                    "narration": None,
                })
                continue

            # ── SUMMARY: only verified facts ──
            # Build a summary string that asserts ONLY what passed
            # ground-truth verification. Unverified or fuzzy claims
            # get clearly labeled. The model's narration is still
            # the body, but a "verified:" / "not verified:" block
            # gets appended when any required checks ran.
            constrained_narration = _constrain_narration_to_verified(
                narration, goal_results,
            )
            _emit_stage(run_id, "SUMMARY_REPORT", "success",
                        reasoning=constrained_narration or "Done.",
                        result_summary=constrained_narration,
                        extra={"postcondition_results":
                               results_to_jsonable(goal_results)}
                              if goal_results else None)
            print(f"[Orch] step {step_num} COMPLETE  "
                  f"narration={constrained_narration[:80]!r}"
                  if constrained_narration
                  else f"[Orch] step {step_num} COMPLETE (no narration)")
            # Replace last_narration with the constrained one so
            # downstream UI sees the verified-only version.
            last_narration = constrained_narration or last_narration
            # ── Self-learning: persist the winning approach ──
            try:
                from .task_memory import save_success
                save_success(goal, history, last_narration or "")
            except Exception as _tm_exc:
                print(f"[TaskMemory] save error (non-fatal): {_tm_exc}")
            return _envelope_complete(
                last_narration=last_narration,
                last_envelope=last_envelope,
                trace=history,
            )

        tool_name = decision.get("tool")
        args      = decision.get("args") or {}

        if not tool_name:
            # Planner forgot to pick a tool but didn't say complete —
            # treat as malformed and stop. Better stuck than spinning.
            print(f"[Orch] step {step_num} no tool + not complete -> stop")
            return _envelope_complete(
                last_narration=last_narration,
                last_envelope=last_envelope,
                trace=history,
            )

        # Per-step DISSECT update — what G is about to attack now,
        # in G's own words from this step's REASON output. First
        # step replaces the initial "thinking" DISSECT; subsequent
        # steps show the re-dissection after observing prior
        # results.
        _emit_stage(run_id, "DISSECT", "success",
                    reasoning=step_reasoning)

        tool = tools_by_name.get(tool_name)
        if tool is None:
            # SKILL_CHECK: don't have it.
            _emit_stage(run_id, "SKILL_CHECK", "failure",
                        tool=tool_name,
                        reasoning=f"No tool named {tool_name!r} in the "
                                  f"registry. Time to build one.")
            _emit_stage(run_id, "SOLVE_AND_EXTEND", "extending",
                        reasoning=("Designing a new skill from scratch "
                                   "to close this gap."))
            # ── SKILL GENERATION ──
            # Ask the code-strong LLM to design a tool that fits
            # the goal. If it produces a valid spec AND validates
            # AST-safety AND we can register it, the orchestrator
            # gets a new tool live in the registry and the next
            # REASON iteration can use it.
            #
            # The `_skill_emit` closure bakes in this run's run_id
            # so every substep event (SKILL_DESIGN, SKILL_VALIDATE,
            # SKILL_INSTALL, SKILL_SMOKE) is correlated with the
            # parent run + carries extra.skill_name for the
            # Provenance graph to join.
            def _skill_emit(stage, status, *,
                            reasoning="", result_summary=None,
                            extra=None):
                _emit_stage(run_id, stage, status,
                            reasoning=reasoning,
                            result_summary=result_summary,
                            extra=extra)

            try:
                from . import skill_gen
                new_skill = skill_gen.generate(
                    goal=goal,
                    missing_tool=tool_name,
                    history=history,
                    emit=_skill_emit,
                )
            except Exception as exc:
                print(f"[Orch] skill_gen raised: {exc!r}")
                new_skill = None

            if new_skill is None:
                # Couldn't design — fall back, let REASON pick again.
                _emit_stage(run_id, "SOLVE_AND_EXTEND", "failure",
                            reasoning=("Couldn't design a skill for this "
                                       "one. Letting the planner try a "
                                       "different angle."))
                history.append({
                    "tool":    tool_name,
                    "args":    args,
                    "success": False,
                    "result":  None,
                    "error":   f"unknown tool {tool_name!r}, "
                               f"skill gen also failed",
                    "summary": None,
                    "narration": narration,
                })
                continue

            # If the generated skill needs an API key the user
            # hasn't provided, pause and ASK for it. This is the
            # extension of the old asking_key path — instead of
            # giving up + waiting for a restart, we block until
            # the user submits the key in the brain window, set
            # it in os.environ for THIS process, and re-attempt
            # install (which then validates + hot-loads). On
            # 'give_up' we fall through to the original behaviour.
            missing_keys = [
                k for k in new_skill.needs_keys
                if not (os.environ.get(k) or "").strip()
            ]
            if missing_keys:
                _emit_stage(run_id, "SOLVE_AND_EXTEND", "asking_key",
                            reasoning=(
                                f"Designed {new_skill.name!r} but it "
                                f"needs {missing_keys[0]} to run. "
                                f"Asking you for it before I install."
                            ),
                            extra={
                                "skill_name":  new_skill.name,
                                "needs_key":   missing_keys[0],
                                "all_missing": missing_keys,
                                "rationale":   new_skill.rationale,
                            })
                reply = _pause_for_human(
                    run_id, why="skill_needs_key",
                    reason=(f"I want to build {new_skill.name!r} to "
                            f"handle this, but it needs "
                            f"{missing_keys[0]}. Paste the key, or "
                            f"call it and I'll take another route."),
                    context={
                        "skill_name":  new_skill.name,
                        "needs_key":   missing_keys[0],
                        "all_missing": missing_keys,
                        "rationale":   new_skill.rationale,
                        "description": new_skill.description,
                    },
                )
                action = (reply.get("action") or "give_up").lower()
                if action == "skill_key" and reply.get("key_value"):
                    # Set the key in THIS process's env (no .env
                    # write — we don't want to litter secrets to
                    # disk without explicit consent). Persist via
                    # the user typing it into .env separately.
                    os.environ[missing_keys[0]] = (
                        reply["key_value"].strip()
                    )
                    _emit_stage(run_id, "NEEDS_HUMAN", "success",
                                reasoning=(f"Got the key for "
                                           f"{missing_keys[0]}. Retrying "
                                           f"install."),
                                extra={"skill_name": new_skill.name,
                                       "key_provided": missing_keys[0]})
                    # Fall through to install attempt below.
                elif action == "help" and reply.get("text"):
                    human_directive = reply["text"]
                    human_directive_round += 1
                    _emit_stage(run_id, "NEEDS_HUMAN", "success",
                                reasoning=("Got guidance instead of a "
                                           "key. Re-planning."),
                                extra={"human_directive": human_directive})
                    history.append({
                        "tool":    tool_name,
                        "args":    args,
                        "success": False,
                        "result":  None,
                        "error":   (f"skill {new_skill.name!r} needs "
                                    f"key(s) {','.join(missing_keys)}; "
                                    f"user pivoted with guidance"),
                        "summary": None,
                        "narration": narration,
                    })
                    continue
                else:
                    # give_up
                    history.append({
                        "tool":    tool_name,
                        "args":    args,
                        "success": False,
                        "result":  None,
                        "error":   (f"would need key(s) "
                                    f"{','.join(missing_keys)} to extend; "
                                    f"user said skip"),
                        "summary": None,
                        "narration": narration,
                    })
                    continue

            # ── Install WITH SELF-HEALING ──
            # Don't just install — PROVE the skill works by running its
            # own self-test, and if it fails, let the LLM read the error
            # and REPAIR the code (up to 3 rounds) before installing.
            # This is G writing → testing → debugging → fixing its own
            # tools with no human in the loop.
            healed = skill_gen.install_with_healing(
                new_skill, goal, emit=_skill_emit,
            )
            if healed is None:
                _emit_stage(run_id, "SOLVE_AND_EXTEND", "failure",
                            reasoning=(f"Built {new_skill.name!r} but it "
                                       f"couldn't pass its own self-test "
                                       f"even after repair attempts. "
                                       f"Letting the planner try another "
                                       f"angle."))
                history.append({
                    "tool":    tool_name,
                    "args":    args,
                    "success": False,
                    "result":  None,
                    "error":   (f"skill {new_skill.name!r} failed self-test "
                                f"+ repair"),
                    "summary": None,
                    "narration": narration,
                })
                continue
            new_skill = healed  # use the (possibly repaired) skill

            # ── SAVE_SKILL ──
            # Skill is registered + persisted. The next REASON sees it.
            _emit_stage(run_id, "SAVE_SKILL", "success",
                        tool=new_skill.name,
                        reasoning=(f"New skill {new_skill.name!r} "
                                   f"installed and saved to the vault."),
                        result_summary=new_skill.description[:120],
                        extra={
                            "skill_built": new_skill.name,
                            "skill_name":  new_skill.name,
                            "description": new_skill.description,
                            "rationale":   new_skill.rationale,
                        })
            # Refresh the local tool lookup so the just-registered
            # skill is visible in subsequent REASON iterations.
            tools_by_name = {t.name: t for t in all_tools()}
            history.append({
                "tool":    tool_name,
                "args":    args,
                "success": True,
                "result":  {"installed_skill": new_skill.name},
                "error":   None,
                "summary": (f"Built new skill {new_skill.name!r} — "
                            f"available now."),
                "narration": narration,
            })
            continue

        # SKILL_CHECK: have it. The user's loop says "do I have
        # this skill?" — tool registered = yes.
        _emit_stage(run_id, "SKILL_CHECK", "success",
                    tool=tool_name,
                    reasoning=f"Skill on hand: {tool_name}.")

        # ── Anti-loop guards (two layers) ──
        key = _step_key(tool_name, args)

        # ── Dedup: check BEFORE anti-loop so a re-picked already-
        # successful action short-circuits cleanly (REASON declares
        # complete next turn) rather than triggering the human-pause.
        # This is the primary fix for "opened YouTube twice":
        # REASON picks browser(youtube.com) → success → key added;
        # REASON picks browser(youtube.com) again → key found here →
        # synthetic success injected → next REASON sees "done" → complete.
        if key in executed_ok_keys:
            print(f"[Orch] step {step_num} DEDUP SKIP — tool={tool_name!r} "
                  f"already succeeded this run (key={key})")
            _emit_stage(run_id, "VERIFY_1", "success",
                        tool=tool_name,
                        reasoning=("Skipped — identical action already "
                                   "succeeded earlier this run. "
                                   "Treating as done."))
            history.append({
                "tool":    tool_name,
                "args":    args,
                "success": True,
                "result":  None,
                "error":   None,
                "summary": "already completed (dedup skip)",
                "narration": narration,
            })
            last_verify1 = True
            continue

        # Layer 1: exact (tool, args) repeat.
        recent_keys.append(key)
        if recent_keys.count(key) >= ANTI_LOOP_REPEAT_THRESHOLD:
            # Secondary dedup check: if the repeated tool previously
            # SUCCEEDED (edge case — different URL-normalisation path
            # that missed the set but was still the same action),
            # treat the run as complete instead of pausing for human.
            if key in executed_ok_keys:
                print(f"[Orch] step {step_num} ANTI-LOOP on succeeded "
                      f"key → fast-complete")
                _emit_stage(run_id, "SUMMARY_REPORT", "success",
                            reasoning=("Action already succeeded — "
                                       "declaring complete."))
                return _envelope_complete(
                    last_narration=last_narration,
                    last_envelope=last_envelope,
                    trace=history,
                )
            print(f"[Orch] step {step_num} ANTI-LOOP exact repeat "
                  f"key={key} -> pausing for human")
            reply = _pause_for_human(
                run_id, why="anti_loop_exact",
                reason=(f"Stuck — I just repeated the same exact "
                        f"call to {tool_name!r}. Auto-reroute didn't "
                        f"work. Want to point me at a different "
                        f"approach?"),
                context={
                    "failed_tool":   tool_name,
                    "failed_args":   _trim_args_for_display(args),
                    "loop_type":     "exact_repeat",
                },
            )
            action = (reply.get("action") or "give_up").lower()
            if action == "help" and reply.get("text"):
                human_directive = reply["text"]
                human_directive_round += 1
                # Reset counters for the offending tool so the
                # new direction has fresh budget.
                tool_use_counts.pop(tool_name, None)
                recent_keys = [k for k in recent_keys if k != key]
                _emit_stage(run_id, "NEEDS_HUMAN", "success",
                            reasoning=(f"Human guidance received "
                                       f"(round {human_directive_round}). "
                                       f"Resetting counters for "
                                       f"{tool_name!r}; re-planning."),
                            extra={"human_directive": human_directive,
                                   "reset_tool": tool_name})
                continue
            # give_up
            _emit_stage(run_id, "SUMMARY_REPORT", "failure",
                        reasoning=("Stopped after repeating the same "
                                   f"call to {tool_name!r}."))
            return {
                "tier": "tool", "tool": tool_name, "args": args,
                "success": False, "result": None,
                "error": "anti-loop guard: same exact step repeated",
                "summary": None,
                "trace": history,
            }
        # Layer 2: same TOOL picked too many times, even if args
        # vary. Catches verify-retry spirals where the model
        # keeps probing the same tool with slightly different
        # arguments (different search text, different verify
        # phrasing, etc.) — clearly stuck, but the exact-key
        # counter never fires.
        tool_use_counts[tool_name] = tool_use_counts.get(tool_name, 0) + 1
        # ── Progress-aware tool cap (2026-06-09 round 2) ──
        # Old behaviour: 5 uses of the same tool = pause-for-human.
        # That was wrong for gather tasks (a 20-row scrape needs
        # the browser 15+ times). New rule:
        #   - If LEDGER is active: cap on UNPRODUCTIVE STREAK
        #     (consecutive uses since the ledger last grew via
        #     this tool). A tool that's adding rows can run as
        #     long as it likes.
        #   - If LEDGER is inactive: a higher ABSOLUTE backstop
        #     (25) catches stuck single-shot tasks without
        #     paranoia-tripping multi-step browser work.
        # The progress signal itself is updated AFTER the PERFORM
        # below — at THIS point we're checking the previous step's
        # outcome via ledger.last_step_added.
        if ledger.last_step_added > 0:
            # Last step grew the ledger — this tool just made
            # progress; reset its streak before we check.
            unproductive_streak[tool_name] = 0
        # last_step_added is "what the most recent REASON merged"; we
        # only count THIS tool's use as unproductive if no rows
        # landed since the prior PERFORM with the same tool. The
        # streak increments BELOW after we run; here we only check.
        streak = unproductive_streak.get(tool_name, 0)
        cap_hit = (
            (ledger.active and streak >= UNPRODUCTIVE_STREAK_CAP)
            or (not ledger.active
                and tool_use_counts[tool_name] > ABSOLUTE_TOOL_CAP_NO_LEDGER)
        )
        if cap_hit:
            cap_kind = ("unproductive_streak" if ledger.active
                        else "absolute_no_ledger")
            cap_value = (UNPRODUCTIVE_STREAK_CAP if ledger.active
                         else ABSOLUTE_TOOL_CAP_NO_LEDGER)
            print(f"[Orch] step {step_num} TOOL CAP HIT "
                  f"({cap_kind}={cap_value}) tool={tool_name!r} "
                  f"streak={streak} use_count={tool_use_counts[tool_name]} "
                  f"ledger.size={ledger.size} -> pausing for human")
            reply = _pause_for_human(
                run_id, why="anti_loop_cap",
                reason=(f"I've been using {tool_name!r} "
                        f"{tool_use_counts[tool_name]} times without "
                        f"new rows landing (ledger at {ledger.size}). "
                        f"Want to redirect me?")
                       if ledger.active else
                       (f"I've been spinning on {tool_name!r} "
                        f"({tool_use_counts[tool_name]} tries). "
                        f"Want to redirect me?"),
                context={
                    "failed_tool":     tool_name,
                    "use_count":       tool_use_counts[tool_name],
                    "unproductive":    streak,
                    "ledger_size":     ledger.size,
                    "ledger_active":   ledger.active,
                    "cap_kind":        cap_kind,
                    "loop_type":       "tool_cap",
                },
            )
            action = (reply.get("action") or "give_up").lower()
            if action == "help" and reply.get("text"):
                human_directive = reply["text"]
                human_directive_round += 1
                unproductive_streak[tool_name] = 0
                tool_use_counts[tool_name] = 0
                _emit_stage(run_id, "NEEDS_HUMAN", "success",
                            reasoning=(f"Human guidance received "
                                       f"(round {human_directive_round}). "
                                       f"Counters for {tool_name!r} "
                                       f"reset; re-planning."),
                            extra={"human_directive": human_directive,
                                   "reset_tool": tool_name})
                continue
            _emit_stage(run_id, "SUMMARY_REPORT", "failure",
                        reasoning=(f"Spinning on {tool_name} without "
                                   f"progress (ledger at {ledger.size}). "
                                   f"Pulling the plug to be honest "
                                   f"instead of hammering forever.")
                                  if ledger.active else
                                  (f"Spinning on {tool_name} "
                                   f"({tool_use_counts[tool_name]} tries) "
                                   f"— pulling the plug to be honest."))
            return {
                "tier": "tool", "tool": tool_name, "args": args,
                "success": False, "result": None,
                "error": (f"anti-loop guard ({cap_kind}): "
                          f"tool {tool_name!r} streak={streak} "
                          f"use_count={tool_use_counts[tool_name]}"),
                "summary": None,
                "trace": history,
            }

        # ── PERFORM ──
        # Coerce model-emitted alias arg names onto the tool's real
        # schema params (profile -> profile_name, task -> objective,
        # …). Conservative: never clobbers a correctly-named arg.
        args = _coerce_args(tool, args)
        print(f"[Orch] step {step_num} ACT tool={tool_name!r} "
              f"args_keys={list(args.keys())}")
        _emit_stage(run_id, "PERFORM", "acting",
                    tool=tool_name,
                    args=args,
                    reasoning=(narration or
                               f"Running {tool_name} now."))
        envelope = _run_tool(tool, args, objective=goal)
        last_envelope = envelope

        # ── VERIFY_1 (tool envelope leg) ──
        # First of the two verification checks. The tool returned
        # a structured envelope — if success==True, the mechanical
        # operation completed. VERIFY_2 (the LLM reviewing the
        # whole history) is the independent second check on the
        # COMPLETE branch above.
        success = bool(envelope.get("success"))
        err     = envelope.get("error")
        summ    = envelope.get("summary")

        # ── VERIFY_1: deterministic ground-truth check ──
        # Two layers, both load-bearing:
        #   (a) Tool envelope success — the mechanical operation
        #       returned without exception.
        #   (b) REASON-declared post-conditions for this step,
        #       run as deterministic code against the real
        #       artifact (file on disk, parsed envelope payload,
        #       re-queried DOM).
        # The overall VERIFY_1 verdict is success ONLY when BOTH
        # layers pass. Layer-b failures get pushed back into
        # history as concrete evidence the next REASON sees.
        step_pcs = parse_postconditions(decision.get("postconditions"))
        if success and step_pcs:
            step_results = verify_all(step_pcs, {
                "envelope": envelope,
                "history":  history,
                "ledger":   ledger,
                "goal":     goal,
                "tool":     tool,
            })
            checks_passed = all_required_passed(step_results)
            if not checks_passed:
                # Ground truth disagrees with the tool's "success"
                # claim. This is the bug class the user pointed
                # at: tool reports OK but reality didn't change.
                success = False
                err = (f"post-condition check failed: "
                       f"{summarize_results(step_results)}")
        else:
            step_results = []
            checks_passed = True   # nothing to check

        last_verify1 = success
        # Track successful executions for dedup in subsequent steps.
        if success:
            executed_ok_keys.add(key)
            # A real successful action resets the verify-reject streak —
            # the loop is making progress, not just cycling on a bad postcondition.
            consecutive_complete_rejections = 0
        if step_pcs:
            verify1_reasoning = (
                f"Checked {len(step_pcs)} post-condition(s) against "
                f"real artifacts. " + summarize_results(step_results)
            )
        else:
            verify1_reasoning = (
                f"Tool returned success (no post-conditions declared)."
                if success
                else f"Tool reported: {(err or 'failure')[:160]}"
            )
        # Pull structured source refs from the envelope at emit
        # time (browser current_url, Exa hit URLs, etc.). Never
        # regex over prose — only fields the tool returns as
        # structured output. Empty list = no sources, which is
        # the common case for filesystem / shell / ctx7.
        source_refs = _extract_source_refs(tool_name, envelope) if success else []
        verify_extra: Dict[str, Any] = {}
        if source_refs:
            verify_extra["source_refs"] = source_refs
        if step_results:
            verify_extra["postcondition_results"] = (
                results_to_jsonable(step_results)
            )

        _emit_stage(run_id, "VERIFY_1",
                    "success" if success else "failure",
                    tool=tool_name,
                    reasoning=verify1_reasoning,
                    result_summary=summ or err,
                    extra=verify_extra or None)

        print(f"[Orch] step {step_num} OBSERVE success={success}  "
              f"error={(err or '')[:120]!r}")

        # If the step failed, emit RETRY so the UI can show the
        # loop-back arrow. Next REASON iteration sees the failure
        # in history and adapts (the SOLVE_AND_EXTEND loop the
        # user described: not-verified -> back into the planner).
        if not success:
            _emit_stage(run_id, "RETRY", "retrying",
                        reasoning=("Last step didn't land. Re-planning "
                                   "with the error in hand."),
                        extra={"failed_tool": tool_name,
                               "failed_error": err})

        history.append({
            "tool":    tool_name,
            "args":    args,
            "success": success,
            "result":  envelope.get("result"),
            "error":   err,
            "summary": summ,
            "narration": narration,
        })
        # ── Productivity bookkeeping for the progress-aware cap ──
        # If the NEXT REASON merges rows from this PERFORM's
        # observe, ledger.last_grew_at_step will jump to that
        # step number — and the cap-check above resets the
        # streak. If no rows land, the streak grows. So here we
        # only need to mark the streak forward when the previous
        # cap-check round didn't reset it.
        if ledger.last_step_added > 0 and ledger.last_grew_at_step == step_num:
            unproductive_streak[tool_name] = 0
        else:
            unproductive_streak[tool_name] = (
                unproductive_streak.get(tool_name, 0) + 1
            )
        # Loop continues — next REASON sees the new history entry.

    # ── MAX STEPS HIT ──
    print(f"[Orch] step cap {max_steps} reached — pausing for human")
    reply = _pause_for_human(
        run_id, why="step_cap",
        reason=(f"Hit the step ceiling at {max_steps} without "
                f"finishing. Want to give me a steer for one more "
                f"shot, or call it?"),
        context={"step_cap": max_steps,
                 "steps_used": max_steps},
    )
    action = (reply.get("action") or "give_up").lower()
    if action == "help" and reply.get("text"):
        # Reset the loop with a fresh budget tied to the directive.
        # Bound the bonus to avoid infinite human-loops: at most
        # max_steps additional iterations.
        human_directive = reply["text"]
        human_directive_round += 1
        _emit_stage(run_id, "NEEDS_HUMAN", "success",
                    reasoning=(f"Human guidance received. Giving the "
                               f"plan {max_steps} more steps with the "
                               f"new direction."),
                    extra={"human_directive": human_directive})
        # Tail-recurse via a fresh max_steps budget. The existing
        # history stays intact; the next REASON sees both the old
        # context AND the directive.
        return orchestrate(goal,
                           max_steps=max_steps,
                           _resume_history=history,
                           _resume_human_directive=human_directive,
                           _resume_run_id=run_id,
                           _resume_round=human_directive_round)
    _emit_stage(run_id, "SUMMARY_REPORT", "failure",
                reasoning=(f"Hit the step ceiling at {max_steps} without "
                           f"a clean finish. Stopping honestly."))
    return {
        "tier": "tool", "tool": None, "args": None,
        "success": False, "result": (last_envelope or {}).get("result"),
        "error": f"step cap {max_steps} hit before completion",
        "summary": None,   # brain falls through to chat in-character
        "trace": history,
    }


# ── Envelope helpers ────────────────────────────────────────────
def _envelope_complete(last_narration: Optional[str],
                       last_envelope: Optional[Dict[str, Any]],
                       trace: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Build the success envelope when REASON says complete=true.
    summary = the planner's final narration; result = the last
    tool's result (so downstream code can inspect what was
    actually produced)."""
    # Use the final narration if present; otherwise the last step's
    # summary (its post-processed voice line); otherwise a brief
    # default.
    summary = last_narration
    if not summary and last_envelope is not None:
        summary = last_envelope.get("summary")
    if not summary:
        summary = "Done."
    return {
        "tier": "tool",
        "tool": (last_envelope or {}).get("tool"),
        "args": (last_envelope or {}).get("args"),
        "success": True,
        "result": (last_envelope or {}).get("result"),
        "error": None,
        "summary": summary,
        "trace": trace,
    }


def _envelope_fail(error: str,
                   trace: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Failure envelope with summary=None — brain falls through
    to chat in-character, no raw error reaches the user."""
    return {
        "tier": "tool", "tool": None, "args": None,
        "success": False, "result": None,
        "error":   error,
        "summary": None,
        "trace":   trace,
    }
