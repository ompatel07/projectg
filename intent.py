"""
intent.py — Phase 2 Step A: intent classifier for Agentic G.

Decides whether a user turn is plain conversation or an action request,
and if action, what kind. Runs on every non-trivial turn before G
generates a response, so brain.py can route to the agent loop (Step C)
instead of normal chat.

Uses the summarize-role model (MODEL_SUMMARIZE) at temperature 0 with JSON
output, via vertex_llm (which picks Vertex rawPredict for Claude or the
genai client for Gemini). Results are cached for 2 seconds to avoid
duplicate model calls when the same turn is classified twice in quick
succession.
"""

import time

# Classification uses MODEL_DEFAULT (Llama 3.3 70B Instruct Turbo on
# Together) instead of MODEL_SUMMARIZE, because the summarize model is
# typically a "thinking" variant (gpt-oss-120b) that burns hidden
# reasoning tokens before emitting the tiny JSON tag the classifier
# needs. At max_tokens=512 it works on simple inputs but truncates on
# multi-step asks like "open paint and draw a square" — empty content
# → fallback to chat → action silently dropped. A non-thinking model
# classifies reliably at max_tokens=80 with no overhead.
from config import MODEL_DEFAULT as _CLASSIFY_MODEL
from vertex_llm import generate_json

# Valid action types the classifier may emit (kept in sync with tools.py
# action namespace — see brain.py for action_type → tool routing).
ACTION_TYPES = {
    "file_create", "file_read", "file_copy", "file_move",
    "file_list", "file_search", "file_operation",
    "pc_control",
    "web_search", "web_fetch", "open_app", "run_command",
    "screenshot", "unknown_action",
}

_INTENT_PROMPT = """Classify this user message. Output JSON only:
{"intent": "chat" | "action", "action_type": string | null, "confidence": 0-1}

action_type can be: file_create, file_read, file_copy, file_move, file_list, file_search, file_operation, pc_control, web_search, web_fetch, open_app, run_command, screenshot, unknown_action
If intent is chat, action_type is null.

An "action" is a request for G to DO something on the machine or the web —
create/read/copy/move/rename a file, list what's in a folder, find/locate a
file by name on the PC, search or fetch the web, open an app, run a command,
take a screenshot, OR drive the cursor through a GUI to accomplish a visual
task. Plain conversation, questions, opinions, and small talk are "chat".
When unsure, prefer "chat".

Use file_operation (rather than file_create/copy/move/list) when the request
references a SPECIFIC OS LOCATION the user names — a drive letter (E:, D:),
a known folder by name (Project G workspace, my Downloads, that pictures
folder), or asks G to "open" something in Explorer. file_operation is the
real-PC route; the more specific file_* types are for in-workspace actions
without an OS-level location.

Use pc_control when the request needs G to VISUALLY interact with whatever
is on the screen — click a button in an app, fill out a form, navigate a
menu, scroll a page, send a message in some UI, change a setting via its
window, press a keyboard shortcut inside an app. Anything that requires
LOOKING at the screen and DRIVING the cursor / keyboard through a GUI.
If the task could be done with a filesystem call instead, prefer
file_operation; pc_control is for genuine visual / GUI interaction.

These are ALL pc_control (NOT chat):
  "open a new tab"            -> pc_control  (Ctrl+T inside the browser)
  "open a new tab in chrome"  -> pc_control
  "close this tab"            -> pc_control  (Ctrl+W)
  "close the tab"             -> pc_control
  "switch to the next tab"    -> pc_control
  "scroll down"               -> pc_control
  "scroll up to the top"      -> pc_control
  "click the send button"     -> pc_control
  "click X"                   -> pc_control
  "type my email in this box" -> pc_control
  "press enter"               -> pc_control
  "press escape"              -> pc_control
  "refresh the page"          -> pc_control  (Ctrl+R)
  "go back"                   -> pc_control  (Alt+Left)
  "save this file"            -> pc_control  (Ctrl+S inside the app)
  "find on the page"          -> pc_control  (Ctrl+F)
  "select all"                -> pc_control  (Ctrl+A)
  "minimize this window"      -> pc_control
  "maximize this"             -> pc_control
  "analyze the screen"        -> pc_control
  "what's on my screen"       -> pc_control
  "look at screen 2"          -> pc_control

Things that LOOK like chat but are still pc_control (because they
require operating the GUI):
  "can you click that"        -> pc_control
  "do that for me"            -> pc_control  (after a prior screen action)
  "okay now click submit"     -> pc_control

When in doubt between chat and pc_control on something that mentions a
button, link, tab, field, menu, scroll, click, press, type into — pick
pc_control. Chatting about a UI is not the same as operating it: if the
user wants something to HAPPEN on screen, it's pc_control."""

# ── 2-second result cache ────────────────────────────────────
_cache_text: str | None = None
_cache_result: dict | None = None
_cache_ts: float = 0.0
_CACHE_TTL = 2.0


def _default(reason: str = "") -> dict:
    """Safe fallback — treat as chat so G always responds."""
    return {"intent": "chat", "action_type": None, "confidence": 0.0,
            "_fallback": reason} if reason else \
           {"intent": "chat", "action_type": None, "confidence": 0.0}


def classify_intent(user_text: str) -> dict:
    """
    Return {"intent": "chat"|"action", "action_type": str|None, "confidence": float}.
    Falls back to chat on any error. Caches the last result for 2 seconds.
    """
    global _cache_text, _cache_result, _cache_ts

    text = (user_text or "").strip()
    if not text:
        return _default()

    # Cache hit: same text within TTL
    if (_cache_text == text and _cache_result is not None
            and time.time() - _cache_ts < _CACHE_TTL):
        return _cache_result

    try:
        # Non-thinking model, 80 tokens is plenty.
        data = generate_json(_CLASSIFY_MODEL, _INTENT_PROMPT, text, max_tokens=80)
        result = _normalize(data)
    except Exception as exc:
        # Critical to LOG this loudly — when classify falls back, brain.py
        # routes to chat, and the chat model is free to hallucinate a fake
        # "done" for the action the user actually asked for. Anything
        # mysterious here (rate limits, schema rejection, parse errors) needs
        # to be visible in the live console, not buried.
        import sys, traceback
        print(f"[Intent] classify ERROR — falling back to chat: "
              f"{exc.__class__.__name__}: {exc}", file=sys.stderr, flush=True)
        traceback.print_exc(file=sys.stderr)
        result = _default(str(exc))

    _cache_text, _cache_result, _cache_ts = text, result, time.time()
    return result


def _normalize(data) -> dict:
    """Coerce model output into the strict contract, defaulting safely.

    Tolerates non-dict input (Gemini occasionally returns a top-level
    array) — _parse_json already coerces, but this layer is the safety
    net so a bad shape can NEVER crash to chat-default silently."""
    if not isinstance(data, dict):
        return _default(f"non-dict response: {type(data).__name__}")

    intent = data.get("intent")
    if intent not in {"chat", "action"}:
        return _default("bad intent value")

    action_type = data.get("action_type")
    if intent == "chat":
        action_type = None
    elif action_type not in ACTION_TYPES:
        action_type = "unknown_action"

    try:
        confidence = float(data.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0
    confidence = max(0.0, min(1.0, confidence))

    return {"intent": intent, "action_type": action_type, "confidence": confidence}
