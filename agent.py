"""
agent.py — Phase 2 Step C: agentic loop with slot filling + clarification.

Flow:
  brain.py asks should_handle_as_action(text). If true, it calls
  handle_action_turn(text), which:

    - starts a new action (plan_action) when none is open, OR
    - fills a slot from the user's answer when one is open,
    then either asks the next clarifying question (missing required slot)
    or executes the tool and voices a natural confirmation.

State is a single module-level ActiveAction guarded by a lock. Actions
auto-expire after ACTION_TIMEOUT so a half-finished request can't wedge
the assistant forever.

Models (transport picked by name in vertex_llm):
  plan_action            → MODEL_AGENTIC — multi-step tool + arg extraction
  clarify / fill / voice → MODEL_DEFAULT — fast non-thinking model for
                                            slot-filling and confirmation
                                            phrasing (Together: Llama 3.3
                                            70B Instruct Turbo)
"""

import json
import os
import re
import threading
import time
from dataclasses import dataclass

from config import MODEL_AGENTIC, MODEL_DEFAULT
from intent import classify_intent
from memory import get_recent_commitments, update_commitment_status
from tools import TOOLS_SCHEMA, execute_tool
from vertex_llm import generate_json, generate_text


def _CONTROL_ENABLED() -> bool:
    """Late-bound lookup so a runtime config tweak takes effect without
    re-importing agent.py."""
    try:
        from config import CONTROL_ENABLED
        return bool(CONTROL_ENABLED)
    except Exception:
        return False

ACTION_TIMEOUT = 120.0   # seconds — auto-clear a stale half-filled action

# action_type (from intent classifier) → tool name (in tools.py).
# Recognized actions without a tool yet fall through to normal chat.
_ACTION_TOOL = {
    "file_create": "create_file",
    "file_read":   "read_file",
    "file_copy":   "copy_file",
    "file_move":   "move_file",
    "file_list":   "list_directory",
    "file_search": "search_files",
    "web_search":  "web_search",
}


# ── State ────────────────────────────────────────────────────
@dataclass
class ActiveAction:
    action_type:        str
    tool_name:          str
    slots:              dict
    required_slots:     list
    optional_slots:     list
    started_at:         float
    turn_count:         int = 0
    last_question:      str | None = None
    last_question_back: bool = False   # last reply wasn't an answer — re-ask concretely


_active_action: ActiveAction | None = None
_lock = threading.Lock()


# ── Schema lookups (tools.py is authoritative for required/optional) ──
def _tool_schema(tool_name: str) -> dict | None:
    for t in TOOLS_SCHEMA:
        if t["name"] == tool_name:
            return t
    return None


def _required_for(tool_name: str) -> list:
    s = _tool_schema(tool_name)
    return [k for k, v in s["parameters"].items() if v.get("required")] if s else []


def _optional_for(tool_name: str) -> list:
    s = _tool_schema(tool_name)
    return [k for k, v in s["parameters"].items() if not v.get("required")] if s else []


def _param_desc(tool_name: str, slot: str) -> str:
    s = _tool_schema(tool_name)
    if not s:
        return slot
    return s["parameters"].get(slot, {}).get("description", slot)


def _is_empty(v) -> bool:
    return v is None or (isinstance(v, str) and not v.strip())


# ── Slot validation / cleaning ───────────────────────────────
# Leading command verbs / framing the user speaks that aren't part of the
# actual file content. Stripped from content slots (longest first).
_CONTENT_PREFIXES = [
    "with the content of", "with the content", "with content",
    "that says", "the content is", "content is", "content:",
    "create a file called", "create a file named", "create a file",
    "make a file called", "make a file named", "make a file",
    "write a file called", "write a file named", "write a file",
    "a paragraph on", "a paragraph about", "paragraph on", "paragraph about",
    "create a", "make a", "write a", "create", "make", "write", "saying",
]


def _clean_content(value):
    """Trim leading STT command artifacts from a content slot."""
    if not isinstance(value, str):
        return value
    t = value.strip().strip('"').strip("'").strip()
    changed = True
    while changed:
        changed = False
        low = t.lower()
        for p in _CONTENT_PREFIXES:
            if low.startswith(p + " ") or low == p:
                t = t[len(p):].lstrip(" :,-").strip()
                changed = True
                break
    return t


# A plausible filename: no spaces, has an extension, not a whole sentence.
_FILENAME_RE = re.compile(r'^[^<>:"/\\|?*\s]+\.[A-Za-z0-9]{1,8}$')


def _path_invalid(value) -> bool:
    """True if a create_file path doesn't look like a real filename."""
    if not isinstance(value, str):
        return True
    v = value.strip().strip('"').strip("'")
    if not v or " " in v or len(v) > 50:
        return True
    base = os.path.basename(v)
    return _FILENAME_RE.match(base) is None


def _sanitize_slots(action: ActiveAction) -> None:
    """Clean values in place (currently: content artifact trimming)."""
    if "content" in action.slots:
        action.slots["content"] = _clean_content(action.slots["content"])


def _validate_slots(action: ActiveAction) -> str | None:
    """Return a forced re-ask question if a filled slot is invalid, else None.
    Invalid values are cleared so the slot reads as missing."""
    if action.tool_name == "create_file":
        path = action.slots.get("path")
        if not _is_empty(path) and _path_invalid(path):
            action.slots["path"] = None
            return "That doesn't sound like a filename. What should I name it?"
    return None


def _missing_required(action: ActiveAction) -> list:
    return [s for s in action.required_slots if _is_empty(action.slots.get(s))]


def _clean_slots(action: ActiveAction) -> dict:
    valid = set(action.required_slots) | set(action.optional_slots)
    return {k: v for k, v in action.slots.items() if k in valid and not _is_empty(v)}


# ── Planning ─────────────────────────────────────────────────
def plan_action(user_text: str, action_type: str) -> ActiveAction:
    """Pick the tool and extract whatever args are already present.
    required/optional are taken from the tool schema, not the model, so
    they're always correct."""
    tool = _ACTION_TOOL.get(action_type, "")
    schema_json = json.dumps(TOOLS_SCHEMA)
    system = (
        f"User wants to perform action_type={action_type}. "
        f"Available tools: {schema_json}. "
        "Pick the single best tool for this action and extract argument values "
        "from the user's message. For each tool parameter, fill the value if "
        "present in the user's message, else null. "
        'Output JSON only: {"tool": str, "slots": {arg_name: value or null}, '
        '"required": [arg_names], "optional": [arg_names]}'
    )
    extracted: dict = {}
    try:
        data = generate_json(MODEL_AGENTIC, system, user_text)
        tool = data.get("tool") or tool
        extracted = data.get("slots") or {}
    except Exception as exc:
        print(f"[Agent] plan_action error: {exc}")

    required = _required_for(tool)
    optional = _optional_for(tool)
    # keep only known params; treat empties as unset
    valid = set(required) | set(optional)
    slots = {k: v for k, v in extracted.items() if k in valid and not _is_empty(v)}

    action = ActiveAction(
        action_type=action_type,
        tool_name=tool,
        slots=slots,
        required_slots=required,
        optional_slots=optional,
        started_at=time.time(),
        turn_count=1,
    )
    _sanitize_slots(action)
    return action


# ── Clarification ────────────────────────────────────────────
def next_clarification(action: ActiveAction) -> str | None:
    """Ask for the first missing required slot, or None if all are filled."""
    missing = _missing_required(action)
    if not missing:
        return None
    slot = missing[0]
    desc = _param_desc(action.tool_name, slot)
    filled = {k: v for k, v in action.slots.items() if not _is_empty(v)}

    # If the previous reply wasn't actually an answer, the re-ask needs to
    # be more concrete — include a short example so the user knows what
    # shape of answer to give.
    extra = ""
    if action.last_question_back:
        extra = (" The user's last reply was a question back, not an answer. "
                 "Give a more concrete question this time, with a brief example "
                 "of what a valid answer looks like.")

    system = (
        f"User wants to {action.action_type}. They've given: {json.dumps(filled)}. "
        f"Missing: {slot} ({desc}). Write ONE short natural question to ask them, "
        f"like a friend would. 1 sentence. No preamble.{extra}"
    )
    try:
        q = generate_text(MODEL_DEFAULT, system, f"Ask for the {slot}.", max_tokens=50)
    except Exception as exc:
        print(f"[Agent] clarification error: {exc}")
        q = f"What's the {slot}?"
    action.last_question = q
    return q


# ── Slot filling from a reply ────────────────────────────────
def fill_slot_from_response(action: ActiveAction, user_text: str) -> ActiveAction | None:
    """Decide what the user's reply actually IS before touching any slot.

    The model classifies the reply as:
      answer        — genuinely answering the asked question with a value
      question_back — asking the agent something instead of answering
      abandon       — wanting to cancel ("never mind", "cancel", "forget it")

    Only `answer` writes to a slot. Anything else leaves slots untouched and
    sets last_question_back=True so the next clarification can re-ask
    concretely instead of guessing at the user's words.

    Returns:
      ActiveAction — slot updated or left alone for re-ask
      None         — user abandoned the action
    """
    valid_slots = list(action.required_slots) + list(action.optional_slots)
    schema = _tool_schema(action.tool_name)
    slot_meanings = (
        {s: schema["parameters"].get(s, {}).get("description", "") for s in valid_slots}
        if schema else {}
    )

    system = (
        f"The agent just asked: {action.last_question!r}\n"
        f"Action: '{action.action_type}'. Fillable slots: {valid_slots}\n"
        f"What each slot means: {json.dumps(slot_meanings)}\n\n"
        "Decide what the user's reply actually is. Classify it as one of:\n"
        "  answer        — providing a concrete value for the asked question\n"
        "  question_back — asking the agent something or seeking clarification,\n"
        "                  NOT giving a value (e.g. 'should I send the name?',\n"
        "                  'what do you mean?', 'how do I tell you?')\n"
        "  abandon       — cancelling the whole action\n\n"
        "Output JSON only:\n"
        '{"kind": "answer"|"question_back"|"abandon", '
        '"slot": <one of the fillable slots, or null>, '
        '"value": <the value, or null>}\n'
        "Only set slot/value when kind is 'answer'. If unsure, choose question_back."
    )

    try:
        data = generate_json(MODEL_DEFAULT, system, user_text, max_tokens=200)
    except Exception as exc:
        # Model failure is NOT a license to fabricate an answer.
        print(f"[Agent] fill_slot error: {exc}")
        action.last_question_back = True
        action.turn_count += 1
        return action

    kind = (data.get("kind") or "").lower()

    if kind == "abandon":
        return None

    if kind == "answer":
        slot  = data.get("slot")
        value = data.get("value")
        valid = set(action.required_slots) | set(action.optional_slots)
        if slot in valid and not _is_empty(value):
            action.slots[slot] = value
            action.last_question_back = False
            _sanitize_slots(action)
        else:
            # Model claimed "answer" but couldn't name a real slot/value.
            # Don't dump raw text — treat as a non-answer and re-ask.
            action.last_question_back = True
        action.turn_count += 1
        return action

    # question_back, or any unrecognized kind — leave slots untouched, re-ask.
    action.last_question_back = True
    action.turn_count += 1
    return action


# ── Confirmation phrasing ────────────────────────────────────
def _summarize_result(action: ActiveAction, result) -> str:
    tool = action.tool_name
    if tool == "create_file" and isinstance(result, dict):
        return f"file written to {result.get('path')}"
    if tool == "read_file" and isinstance(result, str):
        snippet = result.strip().replace("\n", " ")[:200]
        return f"file contents: {snippet}"
    if tool in ("copy_file", "move_file") and isinstance(result, dict):
        verb = "copied" if tool == "copy_file" else "moved"
        return f"{verb} to {result.get('destination')}"
    if tool == "list_directory" and isinstance(result, dict):
        sample = ", ".join(e["name"] for e in (result.get("entries") or [])[:6])
        return (f"{result.get('count', 0)} entries in {result.get('path')}"
                + (f" — top: {sample}" if sample else ""))
    if tool == "search_files" and isinstance(result, list):
        if not result:
            return "no matches found"
        sample = "; ".join(r.get("name", "") for r in result[:5])
        return f"{len(result)} match(es). Top: {sample}"
    if tool == "web_search" and isinstance(result, list):
        titles = "; ".join(r.get("title", "") for r in result[:3])
        return f"{len(result)} results. Top: {titles}"
    return str(result)[:200]


def _voice_confirmation(action: ActiveAction, envelope: dict) -> str:
    if envelope.get("success"):
        res_summary = _summarize_result(action, envelope.get("result"))
        system = (
            f"You just performed {action.action_type}. Result: {res_summary}. "
            "Confirm to Ghost casually in 1 sentence, like a friend who just did it. "
            "If the result includes a file path, say where it was saved so he can "
            "find it. No 'I have successfully'. No formal language."
        )
        prompt = "Confirm casually."
        fallback = _summarize_result(action, envelope.get("result"))
    else:
        err = envelope.get("error", "something broke")
        system = (
            f"You tried to {action.action_type} but it failed: {err}. "
            "Tell Ghost casually in 1 sentence what went wrong and offer to retry "
            "or try another way. No formal language."
        )
        prompt = "Tell him it failed, casually."
        fallback = f"Couldn't do it — {err}."
    try:
        return generate_text(MODEL_DEFAULT, system, prompt, max_tokens=60, temperature=0.7)
    except Exception as exc:
        print(f"[Agent] confirmation error: {exc}")
        return fallback


# Cheap pre-filter: a turn with none of these words is almost certainly chat,
# so we skip the (blocking, ~1-2s) classifier round-trip entirely.
_ACTION_HINTS = (
    "create", "make", "write", "save", "open", "launch", "start",
    "run", "execute", "search", "google", "look up", "find", "read",
    "fetch", "download", "file", "folder", "note", "screenshot", "delete",
    "copy", "duplicate", "move", "rename", "paste",
    "list", "show", "what's in", "whats in", "contents of", "browse",
    "locate", "where is", "where's", "look for",
)


def has_active_action() -> bool:
    """True if an agent action is mid-clarification (not yet executed and
    not stale). brain.py uses this to make sure a user's reply to an open
    agent question isn't hijacked by a different router (e.g. the control
    hint check seeing 'E:' and treating it as a fresh file_operation)."""
    with _lock:
        if _active_action is None:
            return False
        return time.time() - _active_action.started_at <= ACTION_TIMEOUT


def should_handle_as_action(user_text: str) -> bool:
    """True if an action is already open, or the classifier flags this turn
    as an action request. Chat turns with no action hint skip the classifier
    so they don't eat a model round-trip."""
    with _lock:
        if _active_action is not None:
            return True

    low = (user_text or "").lower()
    if not any(h in low for h in _ACTION_HINTS):
        return False   # obvious chat — no classifier call

    info = classify_intent(user_text)
    print(f"[INTENT] type={info['intent']} "
          f"action_type={info['action_type']} "
          f"confidence={info['confidence']:.2f}")
    return info["intent"] == "action"


# ── Main entry ───────────────────────────────────────────────
def handle_action_turn(user_text: str) -> str | None:
    """Drive one turn of the agent loop.
    Returns:
      str  — G's response (a clarifying question or a confirmation)
      None — not actionable / abandoned → caller falls back to normal chat.
    """
    global _active_action
    with _lock:
        action = _active_action

        # Expire a stale action
        if action is not None and time.time() - action.started_at > ACTION_TIMEOUT:
            print("[AGENT] active action timed out — clearing")
            _active_action = None
            action = None

        if action is None:
            # New action — re-classify (cached) to get the action_type
            info = classify_intent(user_text)
            if info["intent"] != "action":
                return None
            action_type = info["action_type"]

            # ── Fast-track for control.py actions ─────────
            # open_app, file_operation, pc_control are NOT slot-filling
            # actions — their executors in control.py take the original
            # user phrase and do their own parsing (websites, target apps,
            # destination paths, etc.). Wire them through directly so the
            # classifier path can actually execute instead of dropping to
            # chat with "no tool wired". This is the agent's branch that
            # the brain.py classifier-router doesn't have for open_app.
            if action_type in ("open_app", "file_operation", "pc_control"):
                if not _CONTROL_ENABLED():
                    return "Control's off. Flip it on first."
                import control
                print(f"[AGENT] state=executing action_type={action_type} "
                      f"(fast-track to control.execute_*)")
                if action_type == "open_app":
                    return control.execute_open_app(user_text)
                if action_type == "file_operation":
                    return control.execute_file_objective(user_text)
                if action_type == "pc_control":
                    # Vision disabled in active path (2026-05-30).
                    # The previous version called the stubbed
                    # execute_visual_objective and returned its
                    # hardcoded refusal string ("I don't have a way
                    # to do that yet — vision is off..."). That
                    # string was getting SPOKEN to the user every
                    # time a pc_control intent slipped past the
                    # orchestrator, breaking G's character entirely.
                    # 2026-06-08: return None so brain falls through
                    # to chat. G responds in-character about why it
                    # can't do that, instead of robotic refusal.
                    print("[AGENT] pc_control (vision disabled) "
                          "-> returning None for chat fall-through")
                    return None

            tool = _ACTION_TOOL.get(action_type)
            if tool is None:
                print(f"[AGENT] state=planning action_type={action_type} "
                      f"(no tool wired) — deferring to chat")
                return None
            print(f"[AGENT] state=planning action_type={action_type}")
            action = plan_action(user_text, action_type)
            _active_action = action
        else:
            # Continuing — fill the slot from the user's answer
            updated = fill_slot_from_response(action, user_text)
            if updated is None:
                print("[AGENT] action aborted by user")
                _active_action = None
                return None
            action = updated
            _active_action = action

        # Reject an implausible value (e.g. a filename that's a whole sentence)
        invalid_q = _validate_slots(action)
        if invalid_q:
            print(f"[AGENT] state=clarifying (invalid slot, turn {action.turn_count})")
            action.last_question = invalid_q
            return invalid_q

        # Still missing a required slot → ask
        missing = _missing_required(action)
        if missing:
            print(f"[AGENT] state=clarifying slot={missing[0]} (turn {action.turn_count})")
            return next_clarification(action)

        # All required slots filled → execute.
        # Clear state BEFORE voicing so a slow/failed confirmation can never
        # leave a finished action wedged open.
        print(f"[AGENT] state=executing tool={action.tool_name} slots={_clean_slots(action)}")
        envelope = execute_tool(action.tool_name, _clean_slots(action))
        _active_action = None

        if envelope.get("success"):
            _close_matching_commitment(action.action_type)

        return _voice_confirmation(action, envelope)


def _close_matching_commitment(action_type: str) -> None:
    """If a commitment was logged in the last 5 min, the action we just ran
    likely fulfilled it — mark it done so it doesn't dangle as 'pending'."""
    try:
        recent = get_recent_commitments(within_seconds=300)
        if recent:
            cid = recent[0]["id"]
            update_commitment_status(cid, "done")
            print(f"[AGENT] closed commitment {cid} ('{recent[0].get('name')}') "
                  f"after {action_type}")
    except Exception as exc:
        print(f"[Agent] commitment close error: {exc}")
