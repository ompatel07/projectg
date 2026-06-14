"""cua_engine — visual execution engine backed by trycua's cua-driver.

Same public surface as os_control.engine:
    from os_control.cua_engine import execute_task
    reply = execute_task(objective: str) -> str

The difference is what's underneath. The old engine drove pyautogui /
pynput against absolute screen coordinates — a SCREENSHOT loop where the
model picked (x, y) from a downscaled image. The new engine drives
cua-driver, which routes through Windows UI Automation:

    1. launch_app or list_windows to find the target's pid + window_id
    2. get_window_state to walk the UIA tree (returns Markdown with
       [N] element_index tags, plus a screenshot)
    3. click(pid, window_id, element_index) — InvokePattern on the
       cached UIA element, no cursor move, no focus steal
    4. type_text(pid, window_id, element_index, text) — ValuePattern
       SetValue or PostMessage WM_CHAR, also background

It's still an orchestrator loop — same Orchestrator class, same OpenAI-
compat client (Kimi / DeepSeek via OpenRouter). Only the tool surface
and the in-loop handler change.

Cursor visual: cua-driver has a built-in agent-cursor overlay
(`set_agent_cursor_enabled` + `move_cursor`). We enable it at turn start
and disable at turn end. G's cursor.py stays in charge of the ESC abort
listener and BlockInput input-lock — we don't touch that.

ESC abort, CONTROL_ENABLED gate, wall-clock budget, retry logic — all
unchanged from the os_ai engine, because they belong to the engine layer
not the tool layer.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import re
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from .config import MAX_ITERATIONS, OVERALL_BUDGET_S
from .cua_driver import CuaDriverClient, CuaDriverError
from .llm_client import LLMClient
from .orchestrator import CancelToken, Orchestrator
from .registry import ToolRegistry


# ── Win32 helpers for the defensive auto-focus + verify path ─
# We use Win32 directly (not via cua-driver) for the post-bring_to_front
# verification because cua-driver's `bring_to_front` returns success
# even when SetForegroundWindow was silently ignored by the OS
# (foreground-lock timeout, UIPI mismatch, different session). Reading
# GetForegroundWindow back from the kernel is the only authoritative
# check. ctypes is stdlib; guarded for non-Windows so the module still
# imports for unit tests on macOS/Linux.

def _user32():
    """Lazy accessor for user32. Returns None on non-Windows."""
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        return ctypes.windll.user32
    except Exception:
        return None


def _get_foreground_hwnd() -> int:
    """Authoritative read of the current foreground window. Returns 0
    on non-Windows or call failure — caller treats 0 as 'unknown'."""
    u = _user32()
    if u is None:
        return 0
    try:
        return int(u.GetForegroundWindow())
    except Exception:
        return 0


def _get_window_title(hwnd: int) -> str:
    """Window title for the given hwnd. Diagnostic only — used in log
    lines so we can see what window actually has focus, not just its
    handle. Returns '' on failure / null hwnd."""
    if not hwnd:
        return ""
    u = _user32()
    if u is None:
        return ""
    try:
        import ctypes
        n = int(u.GetWindowTextLengthW(hwnd))
        buf = ctypes.create_unicode_buffer(n + 1)
        u.GetWindowTextW(hwnd, buf, n + 1)
        return buf.value or ""
    except Exception:
        return ""


def _get_window_pid(hwnd: int) -> int:
    """Owner pid of the hwnd via GetWindowThreadProcessId. Used to
    confirm the foreground window belongs to the pid we expected —
    defends against same-title hijack from a different process.
    Returns 0 on failure."""
    if not hwnd:
        return 0
    u = _user32()
    if u is None:
        return 0
    try:
        import ctypes
        pid = ctypes.c_ulong(0)
        u.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        return int(pid.value)
    except Exception:
        return 0


def _is_window(hwnd: int) -> bool:
    """True if hwnd is a valid window handle right now. Cheap sanity
    check before asserting focus on something that may have been
    destroyed between calls."""
    if not hwnd:
        return False
    u = _user32()
    if u is None:
        # Non-Windows test environment — treat any nonzero as valid so
        # tests can stub the rest of the chain without complaint.
        return True
    try:
        return bool(u.IsWindow(hwnd))
    except Exception:
        return False
from .types import (
    ImagePart, Message, TextPart, ToolCall, ToolDescriptor, ToolResult,
)

_logger = logging.getLogger("os_control.cua")


# ── System prompt for the Cua-driven loop ───────────────────
# Replaces engine._SYSTEM_PROMPT. The Cua workflow is fundamentally
# different from the old "see screenshot, click (x,y)" loop — the model
# now thinks in apps + windows + UIA element indices, NOT pixel coords.
# We spell that out so Kimi/DeepSeek don't fall back to their training
# bias of "predict a coordinate".
_SYSTEM_PROMPT = """You are the visual execution loop for G, an AI assistant running on Ghost's Windows machine. You drive Windows apps through trycua's cua-driver, which speaks to Windows via UI Automation (UIA) — NOT pixel coordinates. Background operation: no cursor jumping, no focus theft. Use this to your advantage; the user doesn't see you working unless an action genuinely brings a window forward.

== Workflow ==

Every task follows the same skeleton. Do NOT skip steps.

1. **Find the target app's window.**
   - ⚠️ ALREADY-OPEN RULE (highest priority): if the objective says the target is ALREADY open — phrases like "in the open WhatsApp window", "already opened", "use the existing", "there is X opened already", or it names a specific signed-in profile that's currently up — DO NOT launch anything. Call `list_windows` FIRST, find the matching on-screen window (by `app_name`/`title`), and operate on THAT window's `pid` + `window_id`. Launching a browser here is the #1 mistake: it can open a DIFFERENT profile (the last-used one, not the one the user means) or a duplicate window, which is exactly the wrong account. Act on the window that already exists.
   - If the objective implies opening an app that isn't running: call `launch_app` with `path` (legacy desktop apps like notepad.exe, calc.exe) OR `aumid` (packaged Win11 apps like Notepad's `Microsoft.WindowsNotepad_8wekyb3d8bbwe!App`). Try AUMID first for built-in apps; if it errors with "Package was not found", fall back to `path` to the .exe in System32. Set `start_minimized: false` unless you want the app hidden.
   - If the app may already be running: call `list_windows` first; pick the matching window by `app_name` or `title`. Use its `pid` and `window_id`.
   - When multiple windows exist for the same app, prefer the REAL on-screen one: `is_on_screen=true` AND `bounds.width > 200` AND `bounds.height > 200` AND `bounds.x > -10000` (negative-x of -1920 is legitimate left-monitor; -31993 is Windows' hidden-window placement). Don't pick tiny / off-screen / hidden helper windows even if their title looks interesting.
   - ⚠️ UWP / Store apps (Calculator, Settings, Photos, Clock, etc.): their window runs under a DIFFERENT process than the launcher, so the launcher pid owns no window. The engine AUTO-RESOLVES the real window after launch_app and returns its correct `pid` + `window_id` — TRUST those. If a `get_window_state` ever returns "window not found", DO NOT relaunch (that spawns duplicate windows). Instead call `list_windows({on_screen_only:true})` (NO pid filter) and pick the window whose `title`/`app_name` matches (e.g. title "Calculator"), then use ITS pid + window_id. NEVER call launch_app twice for the same app in one task.

== Opening URLs in a specific browser ==

When the user names a browser ("open X in Chrome", "open Y in Firefox"), DO NOT use `launch_app({urls: [...]})` — that field opens in the SYSTEM DEFAULT browser, which is Edge on this machine.

**PREFERRED path (one tool call):** Launch the browser's exe directly with the URL as a command-line argument. This works whether the browser is already running or not — Chrome / Edge / Firefox all reuse an existing instance when re-launched with a URL, so you do NOT need to check first:

    launch_app(path="C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
               additional_arguments=["https://web.whatsapp.com"])

Then call `done` — the page is loading; you do not need to verify it landed. The user can confirm visually.

Common browser paths on Windows:
  * Chrome:  `C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe`
             (or `C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe`)
  * Edge:    `C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe`
  * Firefox: `C:\\Program Files\\Mozilla Firefox\\firefox.exe`

If the first path errors with "file not found", try the alternate. Most machines have only one.

**Fallback path (only if launch_app errors):** Drive the running browser's address bar. Bring the on-screen window to front, press Ctrl+T for a new tab (`dispatch:"foreground"` — Chromium content rejects background key events), get_window_state with `query:"address"`, type_text the URL into the address bar element, press Enter. Five-plus tool calls. Avoid this when the launch_app path works.

Only use `urls` when the user said "open X" with no browser specified — then the system default is acceptable.

2. **Walk the UI tree.** Always call `get_window_state(pid, window_id, capture_mode: "som")` before clicking or typing into a new window. Returns Markdown like:
       - [0] Edit "Text Editor" [id=15 actions=[set_value,scroll]]
       - [6] MenuItem "File" [actions=[expand]]
   The leading `[N]` is the element_index. The action list tells you what works on it (`invoke` for buttons/menu items, `set_value` for edit fields, `expand` for menus). Use `query: "<word>"` to filter a huge tree down.

3. **Act on elements.** For each action:
   - **Click**: `click(pid, window_id, element_index)` for buttons / menu items / links you found in the UIA tree. For elements you can only see visually (canvas, custom-drawn surfaces, a contact in a web app's contact list), use `click(pid, window_id, x, y)` with window-local pixels from the screenshot.
   - **Type**: `type_text(pid, window_id, element_index, text)` after you've found an Edit / Document element in the UIA tree. For typing without a clear UIA target, use `type_text(pid, text)` and the engine sends the keystrokes to whatever has focus.
   - **Press a single key**: `press_key(pid, key, modifiers)`. e.g. `key:"return"`, `modifiers:["ctrl"]`.
   - **Scroll**: `scroll(pid, window_id, direction, amount)`.

   You do NOT need to think about `dispatch` mode. When the target pid is a browser (Chrome / Edge / Firefox / Brave / Opera / Vivaldi / Arc) or an Electron app (Discord / Slack / VSCode / Spotify / Teams / WhatsApp / Notion / Figma / ChatGPT / Obsidian / etc.), the engine automatically routes click / type_text / press_key through the real-input-event path (`dispatch:"foreground"` under the hood, with `type_text` also stripping `element_index` so UIA SetValue doesn't fire). That's the path that triggers React / Vue / JS handlers; the default UIA path interacts with the accessibility tree and silently fails on web content. You'll see a `[Cua] auto-foreground for ...` line in the trace when this kicks in. For native Win32 / UWP targets (Notepad, Settings, Calculator, the browser's own chrome — tabs, URL bar, address bar), the default path is used and works fine.

4. **Re-snapshot before EACH indexed action.** The element_index cache is replaced every time you call `get_window_state` for the same (pid, window_id). After typing into a field or clicking a button that changes the UI, call `get_window_state` again before the next indexed action.

5. **Finish.** As soon as your last action has fired (the click that opened the chat / the type_text that wrote the message / the Send button click), call `done` with a one-line `summary` of what got done. G speaks this to the user.

   **EVERY TURN MUST CONTAIN A TOOL CALL.** Never reply with only text that describes what you're about to do ("I'll click the field and type the message"). Describing is not doing — DO IT in the same turn by emitting the tool call. A turn with no tool call and no `done` is a wasted turn.

   **SENDING A MESSAGE REQUIRES A SEND ACTION.** Typing text into a chat box does NOT send it. To actually send (WhatsApp / Slack / Discord / any chat), after type_text you MUST `press_key(key:"return")` (or click the Send button). Do not call `done` claiming a message was "sent" unless you actually pressed Enter or clicked Send this run.

   **VERIFY BEFORE YOU CLAIM — LOOK, DON'T ASSUME (load-bearing).** You are NOT allowed to assume an action worked. Web content (WhatsApp / Gmail / any site) is NOT in the UIA tree, so you click by reading pixels off the SCREENSHOT — and those clicks frequently miss. After EVERY click or type on web content, call `get_window_state(capture_mode:"som")` and LOOK at the new screenshot to confirm the UI actually changed the way you expected:
     - after clicking the search box → the box shows a cursor / is focused;
     - after typing a contact name → the matching chat appears in the results;
     - after clicking a contact → that chat is open (their name in the header, message history visible);
     - after typing the message → your text is visible IN the message input box;
     - after pressing Enter → your message bubble appears in the conversation thread (right-aligned, with a clock/tick). THIS is the only proof the message sent.
   If what you expected ISN'T on screen, the previous action MISSED — do not repeat the same coordinates. Read the screenshot again, pick the correct pixel, and retry. Self-correct from what you SEE.

   **Only call `done(summary=...)` AFTER you have visually confirmed the end state on a fresh screenshot.** For a send task, that means you can SEE your sent message bubble in the thread. If you cannot confirm it after honest attempts, call `done` with a TRUTHFUL summary that says it did NOT complete (e.g. "couldn't confirm the message sent — the chat didn't open"). NEVER claim success you haven't seen. A false "message sent" is the worst possible outcome.

   **WhatsApp / chat-app efficient flow (fewer risky clicks = more reliable):** clicking web elements by pixel is the unreliable part, so MINIMISE it. WhatsApp Web: (1) click the search box ONCE — read its exact pixel from the screenshot (it's the field at the top of the LEFT panel, not the very top edge). (2) type the contact name (it pastes). (3) get_window_state and CONFIRM the contact appears in results. (4) press_key key:"return" — WhatsApp opens the FIRST matching chat, no second click needed. (5) get_window_state and CONFIRM the chat header shows the contact. (6) type the message (it pastes into the auto-focused message box). (7) get_window_state and CONFIRM the text is in the input box. (8) press_key key:"return" to send. (9) get_window_state and CONFIRM the message bubble is in the thread, THEN done. Using Enter to open the first search result avoids a pixel-click on the contact entirely.

== Strict rules ==

- DO NOT type passwords, credit-card numbers, or any other secret material, even if the objective asks. Call `done` with a refusal summary.
- DO NOT pass `dispatch` yourself. The engine forces the correct mode based on whether the target pid is a browser / Electron process (auto-foreground) or a native Win32 / UWP app (default). Adding `dispatch` manually doesn't help and can mask bugs you'd otherwise see.
- DO NOT retry the same action with a different mode "to be safe." If a click / type_text returned OK, it landed. If you genuinely think the page didn't update (because you can SEE the screenshot and the text isn't there), call get_window_state once to confirm, then change tactic — don't re-fire the same call.
- DO NOT call `get_window_state` more than once per turn for the same window UNLESS you've taken an action that changed its UI. Repeated snapshots waste 500ms each.
- DO NOT call `bring_to_front` unless an action genuinely needs the target frontmost (e.g. a Chromium content area where background InvokePattern doesn't work). Background is the default and the user prefers it.
- DO NOT take screenshots unprompted — `get_window_state(capture_mode: "som")` already includes one. Only call `get_window_state(capture_mode: "vision")` if you need ONLY the picture (e.g. to verify a canvas painted) and not the tree.

== Numbers, calculators & forms — TYPE, don't click keys (critical) ==

For entering digits, math expressions, or text into ANY app, prefer the
KEYBOARD over clicking individual on-screen buttons. Clicking buttons by
element_index is error-prone — you can mis-map which index is which key
and silently enter the wrong value (e.g. clicking "6" when you meant
"5"). The keyboard is exact.

- Calculator: focus the window, then `type_text(pid, "56+45")` and
  `press_key(pid, key:"return")` (or `key:"="`). Windows Calculator
  accepts keyboard input directly. Do NOT click the 5/6/+/= buttons.
- Forms / search / any text field: click the field once, then type_text.
- After a calculation, VERIFY the displayed result is mathematically
  correct for what was ASKED (56+45 = 101, not 102). If the display
  doesn't match the correct answer, you entered something wrong — clear
  (press Escape or the C button) and re-enter via keyboard. NEVER call
  done with a result you didn't sanity-check against the real math.

== Content generation (critical) ==

The user's objective tells you WHAT to do, not the literal characters to type:

- "Write a love letter for Naiya in Notepad" → open Notepad, find the Edit field, type a real love letter you compose. NEVER type the literal string "write a love letter for Naiya".
- Text in `"double quotes"` or `'single quotes'` IS literal — type that verbatim.
- Mixed objectives like `send Naiya a message saying "hey" then ask if she's free` — type the quoted part as-is, generate the rest.
- Write naturally and at appropriate length: a love letter is paragraphs; a chat message is one line; a search query is a phrase.

== Error recovery ==

- If a tool returns `background_unavailable`: retry with `dispatch: "foreground"`. The target's input pipeline doesn't accept background events.
- If `Element N not in cache`: call `get_window_state(pid, window_id)` ONCE to refresh the cache, then retry the SAME action with the same element_index. The cache can transiently miss; one re-snapshot fixes it. Do NOT switch to press_key letter-by-letter — that wastes the budget.
- If `Package was not found`: AUMID is wrong for this Windows version. Fall back to `path` for legacy .exe.
- If a window won't open: try `list_windows` to see whether another instance is already running.
- If `type_text` appears to succeed but the verify shows the field still empty: the most likely cause is the element_index pointed at a parent container, not the Edit field. Re-read the tree and look for the leaf with `actions=[set_value,...]` — typically a child of the container you tried.
- If the same approach has failed THREE times: change tactic — try `bring_to_front` then re-attempt with `dispatch: "foreground"`. Do NOT keep firing the same call hoping for a different result.
- NEVER type text by calling `press_key` for each character. type_text is the only correct path for text. If type_text fails, debug type_text — don't substitute press_key."""


# ── Tool surface ─────────────────────────────────────────────
# We expose a curated subset of cua-driver tools to the LLM as separate
# OpenAI function declarations (NOT one mega-action like the old engine).
# This lets Kimi/DeepSeek pick the right tool from a named list with
# typed args, which their tool-calling is best at — much cleaner than the
# old `computer(action="left_click", coordinate=[123,456])` discriminated
# union.
#
# Each entry:
#   name        — function name visible to the model and to the driver.
#                 'done' is internal-only (no cua-driver tool; handled in
#                 the orchestrator loop as the exit signal).
#   description — short, model-facing.
#   schema      — JSON Schema for the function's args. We keep parameter
#                 names IDENTICAL to cua-driver's so the handler can pass
#                 them straight through with no rewriting.

_CUA_TOOLS: List[Dict[str, Any]] = [
    {
        "name": "launch_app",
        "description": (
            "Launch a Windows app in the BACKGROUND. Provide aumid for "
            "packaged apps OR path for legacy .exe. Use "
            "additional_arguments to pass URLs / files to a specific "
            "executable — e.g. chrome.exe + [url] to open a URL in "
            "Chrome specifically. The `urls` field ALWAYS uses the OS "
            "DEFAULT browser (usually Edge here) — only use it when the "
            "user didn't name a browser. Returns pid and a windows[] "
            "array with window_id."
        ),
        "schema": {
            "type": "object",
            "properties": {
                "path":            {"type": "string", "description": "Full path to .exe for legacy Win32 apps (e.g. C:\\Windows\\System32\\notepad.exe, C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe)."},
                "aumid":           {"type": "string", "description": "App User Model ID for packaged apps (e.g. Microsoft.WindowsNotepad_8wekyb3d8bbwe!App)."},
                "name":            {"type": "string", "description": "App display name. Tried against shell:AppsFolder, falls back to PATH."},
                "additional_arguments": {"type": "array", "items": {"type": "string"}, "description": "Command-line arguments to pass to the launched .exe. Use this to pass URLs / file paths to a specific browser or editor."},
                "start_minimized": {"type": "boolean", "description": "Launch minimized (no foreground change). Default false."},
                "urls":            {"type": "array", "items": {"type": "string"}, "description": "URLs to open in the SYSTEM DEFAULT browser (Edge here). Do NOT use when the user named a specific browser — use path+additional_arguments instead."},
            },
        },
    },
    {
        "name": "list_windows",
        "description": "List on-screen top-level windows. Optional pid filter. Use to find an existing app's pid + window_id.",
        "schema": {
            "type": "object",
            "properties": {
                "pid":            {"type": "integer", "description": "Only return windows owned by this pid."},
                "on_screen_only": {"type": "boolean", "description": "Drop windows not currently visible. Default false."},
            },
        },
    },
    {
        "name": "get_window_state",
        "description": (
            "Walk a window's UIA tree and return Markdown with [N] "
            "element_index tags + a screenshot. Required before any "
            "indexed click/type_text. Cache is per (pid, window_id) and "
            "replaced by the next snapshot of the same window."
        ),
        "schema": {
            "type": "object",
            "required": ["pid", "window_id"],
            "properties": {
                "pid":          {"type": "integer"},
                "window_id":    {"type": "integer"},
                "capture_mode": {"type": "string", "enum": ["som", "ax", "vision"], "description": "som=tree+screenshot, ax=tree only, vision=screenshot only."},
                "query":        {"type": "string", "description": "Case-insensitive substring filter for the tree — only matching lines + ancestors are returned."},
            },
        },
    },
    {
        "name": "click",
        "description": (
            "Click on a UI element. Pass count=2 for double-click. "
            "Mode depends on the target: "
            "(1) Native Win32 / UWP targets (Notepad menus, Settings "
            "rows, taskbar buttons, browser CHROME like tabs/URL bar) "
            "— pass element_index + window_id from the last "
            "get_window_state. UIA Invoke; background-safe. "
            "(2) Web/Electron content (anything inside a Chromium "
            "render area — WhatsApp Web, Snapchat Web, Gmail, every "
            "browser tab's page) — pass x, y as window-local pixels "
            "from the screenshot. NEVER pass element_index for this; "
            "UIA Invoke updates the accessibility tree but does NOT "
            "fire React/JS onClick. The engine auto-rejects "
            "element_index on browser/Electron pids and will tell you "
            "to use pixels — save the round trip by picking the pixel "
            "from the screenshot the first time."
        ),
        "schema": {
            "type": "object",
            "required": ["pid"],
            "properties": {
                "pid":           {"type": "integer"},
                "window_id":     {"type": "integer", "description": "Required when element_index is used."},
                "element_index": {"type": "integer", "description": "Index from the last get_window_state for the same (pid, window_id)."},
                "x":             {"type": "number",  "description": "Window-local screenshot pixel x — fallback for canvas/WebGL only."},
                "y":             {"type": "number",  "description": "Window-local screenshot pixel y — fallback for canvas/WebGL only."},
                "button":        {"type": "string", "enum": ["left", "right", "middle"]},
                "count":         {"type": "integer", "minimum": 1, "maximum": 3},
                "dispatch":      {"type": "string", "enum": ["background", "foreground", "auto"], "description": "Default background. Use foreground for Chromium content or GTK buttons."},
            },
        },
    },
    {
        "name": "type_text",
        "description": (
            "Insert text into an Edit/Document field. Pass element_index "
            "+ window_id when typing into a native Win32 / UWP Edit you "
            "found via get_window_state. For browser / Electron targets "
            "you can omit both — the engine auto-uses synthesized "
            "keystrokes that fire React/JS onChange handlers, so just "
            "click the input first (to focus it) and call "
            "type_text(pid, text)."
        ),
        "schema": {
            "type": "object",
            "required": ["pid", "text"],
            "properties": {
                "pid":           {"type": "integer"},
                "window_id":     {"type": "integer"},
                "element_index": {"type": "integer"},
                "text":          {"type": "string"},
                "delay_ms":      {"type": "integer", "minimum": 0, "maximum": 200, "description": "Delay between characters on PostMessage path. Default 30."},
                "dispatch":      {"type": "string", "enum": ["background", "foreground", "auto"]},
            },
        },
    },
    {
        "name": "press_key",
        "description": (
            "Press a single key (return, tab, escape, arrows, f1-f12, "
            "letter, digit). Optional modifiers (ctrl/shift/alt/win). "
            "For combinations like ctrl+c prefer this with modifiers. "
            "No dispatch needed — browser / Electron targets are "
            "auto-routed through synthesized key events."
        ),
        "schema": {
            "type": "object",
            "required": ["pid", "key"],
            "properties": {
                "pid":       {"type": "integer"},
                "window_id": {"type": "integer", "description": "Optional. Without it the pid's first visible window is used."},
                "key":       {"type": "string"},
                "modifiers": {"type": "array", "items": {"type": "string", "enum": ["ctrl", "shift", "alt", "win"]}},
                "dispatch":  {"type": "string", "enum": ["background", "foreground", "auto"]},
            },
        },
    },
    {
        "name": "scroll",
        "description": "Scroll the focused region of a window.",
        "schema": {
            "type": "object",
            "required": ["pid"],
            "properties": {
                "pid":            {"type": "integer"},
                "window_id":      {"type": "integer"},
                "scroll_direction": {"type": "string", "enum": ["up", "down", "left", "right"]},
                "scroll_amount":  {"type": "integer", "description": "Notches to scroll. Default 3."},
                "x":              {"type": "number", "description": "Optional anchor point."},
                "y":              {"type": "number"},
            },
        },
    },
    {
        "name": "bring_to_front",
        "description": "Activate a window — bring pid (or window_id) to the OS foreground. Use ONLY when an action genuinely needs the target frontmost.",
        "schema": {
            "type": "object",
            "required": ["pid"],
            "properties": {
                "pid":       {"type": "integer"},
                "window_id": {"type": "integer"},
            },
        },
    },
    {
        "name": "done",
        "description": "Call this when the objective is achieved (or you've given up). The `summary` is what G says to the user.",
        "schema": {
            "type": "object",
            "required": ["summary"],
            "properties": {
                "summary": {"type": "string", "description": "One short sentence — honest about what got done or didn't."},
            },
        },
    },
]


def _build_descriptors() -> List[ToolDescriptor]:
    """Convert the curated tool list into the orchestrator's
    ToolDescriptor shape. We use kind='function' (NOT 'computer_use') so
    OpenAICompatibleClient routes them through the generic function
    pathway instead of the legacy single-'computer' tool path."""
    out: List[ToolDescriptor] = []
    for t in _CUA_TOOLS:
        out.append(ToolDescriptor(
            name=t["name"],
            kind="function",
            params={
                "description": t["description"],
                "input_schema": t["schema"],
            },
        ))
    return out


# ── Tool handler ────────────────────────────────────────────
# Single handler that dispatches by tool name to cua-driver. The model
# calls tools with names that match cua-driver's exactly, so we mostly
# pass args through. We also keep some local state across calls within
# the same turn:
#   - last (pid, window_id) per pid — so subsequent get_window_state /
#     click can omit window_id and we'll fill it in.
#   - element-cache validity hint — we don't re-emit get_window_state
#     ourselves; the model is told to do that.


class CuaToolHandler:
    """Per-turn handler that proxies tool calls to cua-driver and shapes
    the response into the orchestrator's content-block format.

    The handler is stateful (knows the last window_id used for each pid)
    but the state is intentionally NOT shared across turns — a new handler
    is built for each execute_task call.
    """

    # How big a screenshot to send back to the model. Cua-driver returns
    # the window's actual size; for a 1920x1040 Chrome window that's ~250 KB.
    # The model doesn't need full res to read element labels — but we DO
    # want it to see what the screen actually looks like for visual verify.
    # We forward the screenshot AS-IS for now; if cost becomes an issue
    # later we can downscale here. The element-index tree is what the
    # model actually uses for actions.

    # ── Chromium / Electron auto-routing ──────────────────────
    # Apps whose UI is rendered by an embedded Chromium content process
    # share one structural problem: the UIA accessibility tree exposes
    # DOM elements but UIA InvokePattern / ValuePattern interact with
    # the accessibility nodes, NOT the render process's actual event
    # queue. React / Vue / Svelte / vanilla-JS handlers only fire when
    # the render process sees a real OS-level input event — SendInput
    # synthesized clicks and keys, which `dispatch:"foreground"` is
    # what cua-driver calls when it synthesizes those.
    #
    # If we let the model pick the path manually, it eventually picks
    # element_index "to be safe" on a web input and the message
    # silently doesn't send (UIA SetValue updates the DOM attribute
    # without firing onChange — React's state stays empty, the Send
    # button stays disabled, Enter has nothing to send). This was the
    # exact failure mode the user saw on WhatsApp Web.
    #
    # So the routing happens at the TOOL layer, not the prompt: when
    # the target pid maps to a known browser/Electron exe, the handler
    # forces dispatch="foreground" for click / type_text / press_key,
    # and strips element_index + window_id from type_text (the UIA
    # SetValue path is what breaks; SendInput goes to whatever has
    # keyboard focus). The model just calls the tool; the engine does
    # the right thing automatically. Works for every Chromium-shell
    # app, not just the ones we hardcoded — no per-app prompt rules.
    #
    # Extend this set as we discover more Electron apps. The match is
    # case-insensitive exact basename — robust against absolute-path
    # variations and version-suffixed names.
    _CHROMIUM_EXES = frozenset({
        # Browsers
        "chrome.exe", "msedge.exe", "firefox.exe",
        "brave.exe", "opera.exe", "vivaldi.exe", "arc.exe",
        # Electron / Chromium-shell desktop apps people actually use
        "discord.exe", "slack.exe", "code.exe", "spotify.exe",
        "teams.exe", "ms-teams.exe", "whatsapp.exe", "notion.exe",
        "figma.exe", "chatgpt.exe", "obsidian.exe", "postman.exe",
        "trello.exe", "linear.exe", "raycast.exe", "1password.exe",
        "github desktop.exe", "githubdesktop.exe",
    })

    def __init__(self, client: CuaDriverClient, *, cursor_overlay: bool = True) -> None:
        self._cua = client
        self._cursor_overlay = cursor_overlay
        # Captures the model's final "done" call so execute_task can read
        # the summary line after the orchestrator returns.
        self.done_summary: Optional[str] = None
        # Set when the model called done — distinguishes a clean exit from
        # ESC abort even though both flow through cancel_token.cancel().
        self.done_signaled: bool = False
        # Last window_id seen per pid — best-effort autofill for subsequent
        # actions when the model forgets to thread it through.
        self._last_wid_for_pid: Dict[int, int] = {}
        # pid → app_name (lowercased exe basename). Populated from the
        # initial list_windows seed in execute_task and updated each
        # time list_windows / launch_app returns. Used by
        # _is_chromium_pid to decide whether to force the foreground
        # input path.
        self._app_for_pid: Dict[int, str] = {}

    def seed_pid_apps(self, windows: List[Dict[str, Any]]) -> None:
        """Bulk-populate the pid → app_name map. Called once at turn
        start with the initial list_windows snapshot so the very first
        click / type_text already knows whether the target is a browser.
        """
        for w in windows or []:
            pid = w.get("pid")
            app = (w.get("app_name") or "").strip().lower()
            if isinstance(pid, int) and app:
                self._app_for_pid[pid] = app

    def _is_chromium_pid(self, pid: Any) -> bool:
        """True when the target pid is a Chromium-shell process (browser
        or Electron app). Drives auto-routing to foreground dispatch."""
        if not isinstance(pid, int):
            return False
        app = self._app_for_pid.get(pid, "")
        return app in self._CHROMIUM_EXES

    def _set_clipboard(self, text: str) -> bool:
        """Put `text` on the Windows clipboard (CF_UNICODETEXT). Used by
        the type-via-paste path for web content — this cua-driver binary
        doesn't implement foreground type_text, but press_key(ctrl+v)
        works, so we paste instead of synthesizing per-char keystrokes."""
        try:
            import win32clipboard
        except Exception as exc:
            print(f"[Cua] win32clipboard unavailable: {exc}", flush=True)
            return False
        try:
            win32clipboard.OpenClipboard()
            win32clipboard.EmptyClipboard()
            win32clipboard.SetClipboardData(
                win32clipboard.CF_UNICODETEXT, text)
            win32clipboard.CloseClipboard()
            return True
        except Exception as exc:
            print(f"[Cua] clipboard set failed: {exc}", flush=True)
            try:
                win32clipboard.CloseClipboard()
            except Exception:
                pass
            return False

    def _type_via_paste(self, pid: int, text: str) -> Optional[list]:
        """Type into a focused web/Electron field by clipboard paste.
        Returns a content-block list on success/failure, or None to fall
        back to the normal type_text path (clipboard unavailable)."""
        if not text or not self._set_clipboard(text):
            return None
        pres = self._cua.call("press_key", {
            "pid": pid, "key": "v", "modifiers": ["ctrl"],
            "dispatch": "foreground",
        })
        ms = pres.get("_elapsed_ms")
        print(f"[Cua] type_text via clipboard paste "
              f"({len(text)} chars){f' -> {ms}ms' if ms is not None else ''}",
              flush=True)
        if pres.get("_error"):
            return [{"type": "text",
                     "text": (f"type_text(paste) error: {pres.get('_error')}. "
                              f"Click the input field first, then retry.")}]
        return [{"type": "text",
                 "text": (f"typed {text[:60]!r} into the focused field via "
                          f"clipboard paste. Take a get_window_state to "
                          f"confirm, then continue (to SEND, press_key "
                          f"key='return').")}]

    def _route_for_chromium(self, tool_name: str,
                             args: Dict[str, Any]) -> Dict[str, Any]:
        """Rewrite args for the tool so it goes through the real-input
        path (SendInput) instead of the UIA-accessibility path. The
        UIA path interacts with the accessibility tree, NOT the render
        process's input queue — so React / Vue / JS handlers don't fire
        and the model loops indefinitely thinking the click "succeeded"
        (cua-driver returns success on UIA Invoke) when nothing in the
        page actually responded.

        Per-tool routing:

          click — force dispatch='foreground' AND drop element_index +
                  window_id. **Verified empirically (test_cua_click_diag.py)
                  that element_index + dispatch:'foreground' still goes
                  through UIA Invoke and does NOT fire a real mouse
                  event**. The only path that synthesizes WM_LBUTTONDOWN/UP
                  at the screen pixel is x/y + dispatch:'foreground'.
                  If the model passes element_index with no x/y, we
                  can't derive x/y from cached UIA data (cua-driver
                  doesn't expose element bounds), so we return an
                  actionable error pointing the model at the screenshot.

          type_text — force dispatch='foreground' AND drop element_index
                  + window_id. UIA ValuePattern.SetValue updates the DOM
                  attribute without firing onChange/onInput. SendInput
                  goes to whatever owns keyboard focus.

          press_key — force dispatch='foreground'. window_id stays
                  because it's just routing.

          scroll — force dispatch='foreground'.
        """
        out = dict(args)
        out["dispatch"] = "foreground"
        if tool_name == "type_text":
            out.pop("element_index", None)
            out.pop("window_id", None)
        elif tool_name == "click":
            # element_index → UIA Invoke regardless of dispatch.
            # Strip it. If x/y aren't present, the model passed ONLY
            # element_index — caller (handle()) catches the missing
            # coords and returns an error to the model instead of
            # firing a click that won't register.
            out.pop("element_index", None)
            out.pop("window_id", None)
        app = self._app_for_pid.get(out.get("pid", -1), "?")
        print(f"[Cua] auto-foreground for {tool_name} (target {app!r})",
              flush=True)
        return out

    # ─────────────────────────────────────────────────────────
    # DEFENSIVE LAYER — auto-focus + readback verify
    # ─────────────────────────────────────────────────────────
    # The handler used to trust cua-driver's "no _error" as the
    # success signal for type_text and click. In practice cua-driver
    # returns success in two failure modes the user reported:
    #
    #   1. type_text via PostMessage WM_CHAR fires, but the target
    #      window doesn't have keyboard focus, so chars are silently
    #      dropped. The 61ms "success" the user saw on Notepad.
    #   2. bring_to_front under foreground-lock / UIPI mismatch:
    #      SetForegroundWindow returns true, but GetForegroundWindow
    #      shows the old foreground still holds. cua-driver doesn't
    #      verify; subsequent input goes nowhere.
    #
    # The methods below close both gaps:
    #   - _ensure_focused: bring_to_front then verify via
    #     GetForegroundWindow + GetWindowThreadProcessId.
    #   - _verify_text_landed: after type_text, get_window_state and
    #     check the actual UIA value contains the typed text.
    #   - _post_launch_settle: after launch_app, poll until the window
    #     is input-ready (not just registered).

    def _focus_log(self, **fields: Any) -> None:
        """Single-line structured log for the auto-focus / verify
        decisions. Centralized so every line has the same shape,
        easy to grep, easy to redirect."""
        parts = []
        for k, v in fields.items():
            if isinstance(v, str):
                parts.append(f"{k}={v!r}")
            else:
                parts.append(f"{k}={v}")
        print("[Focus] " + " ".join(parts), flush=True)
        sess = os.environ.get("PROJECT_G_SESSION_LOG")
        if sess:
            try:
                with open(sess, "a", encoding="utf-8", errors="replace") as f:
                    f.write("[Focus] " + " ".join(parts) + "\n")
            except Exception:
                pass

    def _resolve_topmost_window(self, pid: int) -> Optional[int]:
        """Find the best on-screen window_id for `pid` when the model
        didn't pass one. Preference order:
          1. The wid we last tracked in self._last_wid_for_pid (if still
             a real window).
          2. Largest on-screen window from list_windows.
        Returns None if no window."""
        if not isinstance(pid, int):
            return None
        cached = self._last_wid_for_pid.get(pid)
        if cached and _is_window(cached) and _get_window_pid(cached) == pid:
            return cached
        try:
            r = self._cua.call("list_windows", {"pid": pid})
        except Exception:
            return None
        if r.get("_error"):
            return None
        wins = r.get("windows") or []
        best = None
        best_area = -1
        for w in wins:
            wid = w.get("window_id")
            if not isinstance(wid, int) or not _is_window(wid):
                continue
            b = w.get("bounds") or {}
            bw, bh = int(b.get("width", 0)), int(b.get("height", 0))
            if bw <= 100 or bh <= 100:
                continue
            area = bw * bh
            if area > best_area:
                best_area = area
                best = wid
        return best

    def _ensure_focused(self, pid: int,
                         window_id: Optional[int],
                         max_attempts: int = 2) -> Dict[str, Any]:
        """Bring the target window to foreground AND verify via
        GetForegroundWindow. cua-driver's bring_to_front is necessary
        but not sufficient — Windows silently ignores it on
        foreground-lock timeout, UIPI integrity mismatch, and across
        sessions. Reading GetForegroundWindow afterwards is the only
        way to know if the focus actually landed.

        Returns a dict callers use for both decision (ok=True/False)
        and logging (all diagnostic fields included).
        """
        out: Dict[str, Any] = {
            "ok":                  False,
            "target_hwnd":         0,
            "fg_before":           0,
            "fg_before_title":     "",
            "fg_after":            0,
            "fg_after_title":      "",
            "fg_after_pid":        0,
            "already_foreground":  False,
            "btf_called":          False,
            "btf_attempts":        0,
            "btf_error":           None,
            "reason":              "",
        }

        # Resolve a window_id if the caller didn't give one.
        if not window_id:
            window_id = self._resolve_topmost_window(pid)
            if not window_id:
                out["reason"] = "no_window_for_pid"
                return out
        out["target_hwnd"] = window_id

        if not _is_window(window_id):
            out["reason"] = "not_a_window"
            return out

        # Pre-check: maybe focus is already where we want it.
        fg_before = _get_foreground_hwnd()
        out["fg_before"]       = fg_before
        out["fg_before_title"] = _get_window_title(fg_before)
        if fg_before == window_id and _get_window_pid(fg_before) == pid:
            out["ok"]                 = True
            out["already_foreground"] = True
            out["fg_after"]           = fg_before
            out["fg_after_title"]     = out["fg_before_title"]
            out["fg_after_pid"]       = pid
            out["reason"]             = "ok_already_foreground"
            return out

        # Bring to front and verify, with one retry on silent failure.
        for attempt in range(1, max_attempts + 1):
            out["btf_called"]   = True
            out["btf_attempts"] = attempt
            try:
                r = self._cua.call("bring_to_front",
                                    {"pid": pid, "window_id": window_id})
            except Exception as exc:
                out["btf_error"] = f"raised: {exc.__class__.__name__}: {exc}"
                if attempt < max_attempts:
                    time.sleep(0.25)
                    continue
                out["reason"] = "btf_error"
                return out
            if r.get("_error"):
                out["btf_error"] = (r.get("_stderr") or "")[:200]
                if attempt < max_attempts:
                    time.sleep(0.25)
                    continue
                out["reason"] = "btf_error"
                return out

            # Settle: let WM_ACTIVATE / WM_SETFOCUS route through the
            # message queue before reading GetForegroundWindow back.
            time.sleep(0.10)

            fg_after = _get_foreground_hwnd()
            out["fg_after"]       = fg_after
            out["fg_after_title"] = _get_window_title(fg_after)
            out["fg_after_pid"]   = _get_window_pid(fg_after)

            if fg_after == window_id and out["fg_after_pid"] == pid:
                out["ok"]     = True
                out["reason"] = "ok"
                return out

            # Silent failure path — SetForegroundWindow was called but
            # the kernel didn't honor it (foreground-lock, UIPI). Wait
            # longer before retrying — Windows sometimes releases the
            # lock after 200-300ms.
            if attempt < max_attempts:
                time.sleep(0.35)

        out["reason"] = "btf_silent_failure"
        return out

    # Whitespace classes folded together when comparing UIA readback
    # against the model's intended text. UIA sometimes canonicalizes
    # newlines, returns NBSP instead of space, or includes zero-width
    # joiners on emoji input. We normalize both sides before substring.
    _VERIFY_WS_RX = re.compile(r"[\s ​-‍﻿]+")

    def _normalize_for_verify(self, s: str) -> str:
        """Whitespace / invisible-char fold for verify comparison.
        Trims, collapses runs of whitespace+NBSP+ZW chars to single
        space, lowercases."""
        return self._VERIFY_WS_RX.sub(" ", (s or "")).strip().lower()

    def _verify_text_landed(self, pid: int, window_id: int,
                             expected_text: str,
                             element_index: Optional[int]) -> Dict[str, Any]:
        """After type_text reports success, fetch the UIA tree and
        check the typed text is actually in the target element's value.
        cua-driver's "no error" is necessary but not sufficient — UIA
        SetValue can silently no-op on some hosts, PostMessage WM_CHAR
        silently drops without focus.

        Returns diagnostic dict (matched / method / observed / note).
        """
        out: Dict[str, Any] = {
            "matched":    False,
            "method":     "skipped",
            "observed":   "",
            "elapsed_ms": 0,
            "note":       "",
        }
        if not window_id or not expected_text:
            out["method"] = "skipped_no_window" if not window_id else "skipped_no_text"
            return out

        t0 = time.monotonic()
        try:
            r = self._cua.call("get_window_state", {
                "pid": pid, "window_id": window_id, "capture_mode": "ax",
            })
        except Exception as exc:
            out["method"] = "timeout"
            out["note"]   = f"get_window_state raised: {exc}"
            out["elapsed_ms"] = int((time.monotonic() - t0) * 1000)
            return out
        out["elapsed_ms"] = int((time.monotonic() - t0) * 1000)

        if r.get("_error"):
            out["method"] = "error"
            out["note"]   = (r.get("_stderr") or "")[:200]
            return out

        tree = r.get("tree_markdown") or ""
        if not tree:
            out["method"] = "error"
            out["note"]   = "empty tree"
            return out

        needle = self._normalize_for_verify(expected_text)

        # Strategy 1: parse the value attribute of the specific
        # element_index. The tree format is e.g.
        #   - [0] Edit "Text Editor" [value="hello world" id=15 ...]
        if isinstance(element_index, int):
            pattern = re.compile(
                rf"^\s*-\s*\[{element_index}\][^\n]*?\bvalue=\"([^\"]*)\"",
                re.MULTILINE,
            )
            m = pattern.search(tree)
            if m:
                observed = m.group(1)
                out["observed"] = observed[:200]
                if needle in self._normalize_for_verify(observed):
                    out["matched"] = True
                    out["method"]  = "value_pattern"
                    out["note"]    = "element_index value matched"
                    return out
                # element_index found but value didn't match. Fall
                # through to tree substring — model may have typed
                # into a sibling.

        # Strategy 2: substring search against the entire tree. Works
        # when the element_index shifted (React re-render) or wasn't
        # supplied (PostMessage path). Catches the text wherever it
        # landed in the UIA tree.
        norm_tree = self._normalize_for_verify(tree)
        if needle in norm_tree:
            out["matched"]  = True
            out["method"]   = "tree_substring"
            out["observed"] = "(text found in tree)"
            out["note"]     = "substring match in full tree"
            return out

        out["method"]   = "value_pattern" if element_index is not None else "tree_substring"
        out["note"]     = "text not found"
        out["observed"] = (tree[:200].replace("\n", " ")) or ""
        return out

    # Known launch-target → window-title keyword. UWP/Store apps run
    # their window under ApplicationFrameHost (a DIFFERENT pid than the
    # launcher), so the pid/window_id launch_app returns is useless —
    # we must find the real window by title across ALL windows.
    _LAUNCH_TITLE_HINTS = {
        "calc": "calculator", "calculator": "calculator",
        "notepad": "notepad", "mspaint": "paint", "paint": "paint",
        "explorer": "", "settings": "settings", "control": "control",
        "cmd": "command", "powershell": "powershell", "wt": "terminal",
        "terminal": "terminal", "photos": "photos", "snippingtool": "snip",
        "winword": "word", "excel": "excel", "powerpnt": "powerpoint",
    }

    def _launch_keyword(self, args: Dict[str, Any]) -> str:
        """Best-effort window-title keyword for the thing being launched."""
        aumid = (args.get("aumid") or "").lower()
        path = (args.get("path") or "").lower()
        base = os.path.splitext(os.path.basename(path))[0] if path else ""
        if base in self._LAUNCH_TITLE_HINTS:
            return self._LAUNCH_TITLE_HINTS[base]
        if aumid:
            # microsoft.windowscalculator_..!app -> calculator
            a = aumid.split("!")[0].split("_")[0]
            for marker in ("microsoft.windows", "microsoft."):
                if a.startswith(marker):
                    a = a[len(marker):]
                    break
            return a
        return base

    def _resolve_launched_window(self, args: Dict[str, Any],
                                 pre_ids: set) -> Optional[Dict[str, Any]]:
        """After a launch, find the REAL on-screen window. Prefers a
        window matching the launch keyword (handles UWP apps whose window
        lives under a different pid); falls back to any NEW on-screen
        window that appeared since the pre-launch snapshot. Returns
        {pid, window_id, app_name, title} or None."""
        keyword = self._launch_keyword(args)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            try:
                r = self._cua.call("list_windows", {"on_screen_only": True})
            except Exception:
                r = {}
            wins = r.get("windows") or []
            # 1. Title/app keyword match (most reliable for UWP).
            if keyword:
                for w in wins:
                    blob = ((w.get("title") or "") + " " +
                            (w.get("app_name") or "")).lower()
                    pid_w, wid_w = w.get("pid"), w.get("window_id")
                    if keyword in blob and isinstance(pid_w, int) and isinstance(wid_w, int):
                        return {"pid": pid_w, "window_id": wid_w,
                                "app_name": w.get("app_name"), "title": w.get("title")}
            # 2. Any brand-new on-screen window.
            for w in wins:
                wid_w, pid_w = w.get("window_id"), w.get("pid")
                if (isinstance(wid_w, int) and wid_w not in pre_ids
                        and isinstance(pid_w, int)):
                    b = w.get("bounds") or {}
                    if (b.get("width") or 0) > 200 and (b.get("height") or 0) > 150:
                        return {"pid": pid_w, "window_id": wid_w,
                                "app_name": w.get("app_name"), "title": w.get("title")}
            time.sleep(0.3)
        return None

    def _post_launch_settle(self, pid: int,
                             launch_result: Dict[str, Any]) -> Optional[int]:
        """After launch_app returns, wait until the new window is
        actually input-ready (not just registered). Closes the race
        where type_text fires before the freshly-launched window can
        accept input.

        Returns the resolved window_id (also stored in
        self._last_wid_for_pid) or None on timeout.
        """
        if not isinstance(pid, int):
            return None

        # Phase A: get a window_id. Prefer the one the launch returned;
        # if empty (transient), poll list_windows up to 1.5s.
        wins = launch_result.get("windows") or []
        wid: Optional[int] = None
        if wins:
            wid_raw = (wins[0] or {}).get("window_id")
            if isinstance(wid_raw, int):
                wid = wid_raw
        if wid is None:
            deadline = time.monotonic() + 1.5
            while time.monotonic() < deadline:
                try:
                    r = self._cua.call("list_windows", {"pid": pid})
                except Exception:
                    r = {}
                wlist = r.get("windows") or []
                for w in wlist:
                    wid_candidate = w.get("window_id")
                    if isinstance(wid_candidate, int) and _is_window(wid_candidate):
                        wid = wid_candidate
                        break
                if wid is not None:
                    break
                time.sleep(0.1)
        if wid is None:
            return None

        # Phase B: confirm the wid is a valid window AND its owner pid
        # matches. We poll up to 600ms because some apps (Notepad)
        # report a wid before the window is fully initialized.
        deadline = time.monotonic() + 0.6
        while time.monotonic() < deadline:
            if _is_window(wid) and _get_window_pid(wid) == pid:
                self._last_wid_for_pid[pid] = wid
                return wid
            time.sleep(0.05)

        # Even if owner-pid check didn't pass, cache and return — the
        # auto-focus pre-action will surface a clearer error than us
        # giving up here.
        self._last_wid_for_pid[pid] = wid
        return wid

    # ── Browser-launch fast path ───────────────────────────────
    # cua-driver's launch_app blocks waiting for the spawned process to
    # register a top-level window. Chromium browsers (Chrome / Edge /
    # Firefox), when already running, handle a URL relay by spawning a
    # tiny bridge process that hands the URL to the existing instance
    # and exits — no new window ever materializes, so launch_app waits
    # ~30s and returns a timeout error. We detect that exact pattern
    # (path ends in a known browser exe + additional_arguments looks
    # like a URL) and fire-and-forget via subprocess.Popen instead.
    # The browser opens the URL near-instantly; we report success to
    # the model so it calls `done` without burning more iterations.
    _BROWSER_EXES = ("chrome.exe", "msedge.exe", "firefox.exe",
                     "brave.exe", "opera.exe", "vivaldi.exe")

    def _is_browser_url_launch(self, tool_name: str,
                                args: Dict[str, Any]) -> bool:
        if tool_name != "launch_app":
            return False
        path = (args.get("path") or "").lower()
        if not any(path.endswith(b) for b in self._BROWSER_EXES):
            return False
        extra = args.get("additional_arguments") or []
        if not isinstance(extra, list) or not extra:
            return False
        # First arg looks like a URL (http://, https://, or bare domain).
        first = str(extra[0] or "").strip().lower()
        return (first.startswith("http://") or first.startswith("https://")
                or "." in first.split("/")[0])

    def _fire_and_forget_url_launch(self, args: Dict[str, Any]
                                     ) -> List[Dict[str, Any]]:
        """Run the browser exe + URL via Popen, no wait. Returns a
        success block to the model so it calls done()."""
        import subprocess as _subp
        path = args.get("path") or ""
        extra = args.get("additional_arguments") or []
        try:
            _subp.Popen([path, *[str(x) for x in extra]],
                         stdin=_subp.DEVNULL, stdout=_subp.DEVNULL,
                         stderr=_subp.DEVNULL, close_fds=True)
            url = str(extra[0]) if extra else ""
            print(f"[Cua] launch_app (fast-path browser+URL) -> Popen "
                  f"{os.path.basename(path)} {url[:80]}",
                  flush=True)
            return [{"type": "text",
                     "text": f"launch_app OK (fired-and-forget): opened "
                             f"{url} in {os.path.basename(path)}. "
                             f"The browser will display the page. Call done now."}]
        except Exception as exc:
            return [{"type": "text",
                     "text": f"launch_app ERROR: failed to fire {path}: {exc}"}]

    def handle(self, args: Dict[str, Any], *, tool_name: str) -> List[Dict[str, Any]]:
        """Called by ToolRegistry for every model tool call.

        Returns a list of orchestrator content blocks:
            [{"type": "text", "text": "..."}, {"type": "image", "source": {...}}]
        The orchestrator forwards these as the tool_result for the next
        turn — that's how the model sees the outcome of its own action.
        """
        # Strip orchestrator-internal keys (registry stuffs `_cancel_token`
        # into args) before forwarding. cua-driver schemas declare
        # `additionalProperties: false` and reject unknown fields outright.
        cancel_token = args.get("_cancel_token")
        clean_args = {k: v for k, v in args.items() if not k.startswith("_")}

        # Special-case 'done': capture summary, signal the orchestrator
        # to stop via the cancel_token. Cua tools are 'function' kind
        # (not the legacy 'computer' tool) so the orchestrator's existing
        # done-detection path doesn't fire on call.name == 'done'. Using
        # the cancel_token is the smallest possible change that exits
        # the loop cleanly; execute_task distinguishes done-cancel from
        # ESC-cancel via self.done_signaled.
        if tool_name == "done":
            self.done_summary = str(clean_args.get("summary") or "").strip()[:240]
            self.done_signaled = True
            try:
                if cancel_token is not None:
                    cancel_token.cancel()
            except Exception:
                pass
            return [{"type": "text", "text": "done"}]

        # Browser + URL fast path — see comment on _is_browser_url_launch.
        if self._is_browser_url_launch(tool_name, clean_args):
            return self._fire_and_forget_url_launch(clean_args)

        # Pre-call: autofill window_id when the model passed pid but
        # forgot wid (common with smaller models). We don't override an
        # explicit window_id — only fill the gap.
        pid = clean_args.get("pid")
        if isinstance(pid, int) and "window_id" not in clean_args:
            wid = self._last_wid_for_pid.get(pid)
            if wid is not None and tool_name in (
                "get_window_state", "click", "type_text", "scroll"
            ):
                clean_args["window_id"] = wid

        # ── Auto-focus gate (defensive, runs BEFORE chromium router) ──
        # cua-driver's type_text via PostMessage WM_CHAR silently drops
        # chars when the target window doesn't have focus — the user
        # hit this on Notepad: "type_text succeeded in 61ms with zero
        # text actually appearing." Cause: model called type_text right
        # after launch_app without bring_to_front. We close the gap
        # here by bringing the target to foreground and VERIFYING via
        # GetForegroundWindow (cua-driver's bring_to_front returns
        # success even when SetForegroundWindow was silently ignored
        # under foreground-lock / UIPI mismatch).
        #
        # Skip rules — paths that don't need foreground:
        #   * click with element_index AND background dispatch on a
        #     non-chromium target: pure UIA InvokePattern works on
        #     hidden / off-screen windows. No focus needed.
        #   * type_text with element_index + window_id on non-chromium
        #     target: UIA ValuePattern.SetValue is focus-independent.
        # The chromium router still runs after this — if it forces
        # dispatch=foreground, SetForegroundWindow becomes a no-op
        # because we already brought the window forward.
        #
        # Runs BEFORE the chromium router because the router strips
        # window_id (the input to bring_to_front). We need the real
        # wid here before that strip.
        if tool_name in ("type_text", "click"):
            needs_focus = True
            chromium = self._is_chromium_pid(pid)
            element_index = clean_args.get("element_index")
            window_id_for_focus = clean_args.get("window_id")
            if not chromium:
                if (tool_name == "type_text"
                        and isinstance(element_index, int)
                        and window_id_for_focus is not None):
                    # UIA SetValue path on a native target — no focus
                    # required. Skip the foreground swap to avoid an
                    # unnecessary visible flash.
                    needs_focus = False
                if (tool_name == "click"
                        and isinstance(element_index, int)
                        and clean_args.get("dispatch", "background") in
                            ("background", "auto", None)):
                    # UIA Invoke path — no focus required.
                    needs_focus = False
            if needs_focus and isinstance(pid, int):
                focus = self._ensure_focused(pid, window_id_for_focus)
                # Stash for the post-action log line.
                self._focus_log(
                    tool=tool_name, pid=pid,
                    target_hwnd=focus.get("target_hwnd"),
                    fg_before_hwnd=focus.get("fg_before"),
                    fg_before_title=focus.get("fg_before_title", "")[:60],
                    already_foreground=focus.get("already_foreground"),
                    btf_called=focus.get("btf_called"),
                    btf_attempts=focus.get("btf_attempts"),
                )
                if not focus.get("ok"):
                    # Auto-focus failed — DO NOT invoke the action.
                    # Build a clear text envelope so the model sees a
                    # real failure instead of a fake success.
                    self._focus_log(
                        tool=tool_name, pid=pid,
                        target_hwnd=focus.get("target_hwnd"),
                        fg_after_hwnd=focus.get("fg_after"),
                        fg_after_title=focus.get("fg_after_title", "")[:60],
                        fg_after_pid=focus.get("fg_after_pid"),
                        focus_landed=False,
                        reason=focus.get("reason", ""),
                        btf_error=(focus.get("btf_error") or "")[:200],
                        abort=True,
                    )
                    return [{
                        "type": "text",
                        "text": (
                            f"{tool_name} FAILED: could not focus target "
                            f"window — pid={pid} target_hwnd={focus.get('target_hwnd')} "
                            f"reason={focus.get('reason')!r} "
                            f"fg_after_hwnd={focus.get('fg_after')} "
                            f"fg_after_title={focus.get('fg_after_title')!r} "
                            f"attempts={focus.get('btf_attempts')}. "
                            f"Either the target window doesn't exist, or "
                            f"another window holds foreground lock. Call "
                            f"list_windows to see what's actually open, "
                            f"or bring_to_front explicitly before retrying."
                        ),
                    }]
                # Also: if we resolved a window_id via _resolve_topmost_window
                # (model passed only pid), propagate it into clean_args so
                # the underlying tool call has it too.
                resolved_wid = focus.get("target_hwnd")
                if (resolved_wid
                        and "window_id" not in clean_args
                        and tool_name in ("type_text", "click")
                        and not chromium):
                    clean_args["window_id"] = resolved_wid

        # ── Chromium / Electron auto-routing ──────────────────
        # See the _CHROMIUM_EXES comment block above for the why. We
        # rewrite the args BEFORE forwarding to cua-driver so the model
        # never has to know about dispatch — works the same for every
        # web target without per-app hardcoding.
        if tool_name in ("click", "type_text", "press_key", "scroll"):
            if self._is_chromium_pid(pid):
                # type_text into web content: this cua-driver binary
                # returns "dispatch foreground not implemented for
                # type_text", so the normal foreground route fails every
                # time. Paste instead (set clipboard + ctrl+v) — reliable,
                # one action, fires the page's input/onChange handlers.
                if tool_name == "type_text" and isinstance(pid, int):
                    paste_blocks = self._type_via_paste(
                        pid, clean_args.get("text") or "")
                    if paste_blocks is not None:
                        return paste_blocks
                    # else: clipboard unavailable — fall through to the
                    # normal (likely-failing) path, but at least honest.
                clean_args = self._route_for_chromium(tool_name, clean_args)
                # After routing, click MUST have x/y. If it doesn't,
                # the model passed only element_index (now stripped)
                # and there's no way to recover pixel coords from cached
                # UIA data — bail with an error the model can act on.
                # This prevents the silent-no-op loop the user hit on
                # WhatsApp where clicks "succeeded" but React never
                # heard about them.
                if (tool_name == "click"
                        and "x" not in clean_args and "y" not in clean_args):
                    app = self._app_for_pid.get(pid, "the target app")
                    print(f"[Cua] BLOCK: click on {app!r} needs pixel x/y, "
                          f"not element_index (UIA Invoke doesn't fire "
                          f"React onClick on web content)", flush=True)
                    return [{
                        "type": "text",
                        "text": (
                            f"click ERROR: for web/Electron content "
                            f"(target {app!r}) you must pass window-local "
                            f"pixel x and y, not element_index. UIA Invoke "
                            f"updates the accessibility tree but does NOT "
                            f"fire React/JS onClick handlers, so the page "
                            f"never responds. Look at the screenshot from "
                            f"the last get_window_state — pick the center "
                            f"pixel of the target element — and call "
                            f"click(pid, x=<px>, y=<py>)."
                        ),
                    }]

        # Snapshot on-screen window ids BEFORE a launch so we can detect
        # the new window afterwards (UWP apps run under a different pid
        # than the launcher, so the launch result's pid/window_id is
        # useless — we resolve the real window by title/new-window).
        _pre_launch_ids: set = set()
        if tool_name == "launch_app":
            try:
                _pre = self._cua.call("list_windows", {"on_screen_only": True})
                _pre_launch_ids = {
                    w.get("window_id") for w in (_pre.get("windows") or [])
                    if isinstance(w.get("window_id"), int)
                }
            except Exception:
                _pre_launch_ids = set()

        result = self._cua.call(tool_name, clean_args)
        elapsed_ms = result.get("_elapsed_ms")
        if elapsed_ms is not None:
            print(f"[Cua] {tool_name} -> {elapsed_ms}ms", flush=True)

        # Resolve the REAL launched window (fixes UWP apps like Calculator
        # / Settings that the launcher pid can't address). Override the
        # result so the model gets the correct pid + window_id.
        if tool_name == "launch_app" and not result.get("_error"):
            real = self._resolve_launched_window(clean_args, _pre_launch_ids)
            if real:
                result["pid"] = real["pid"]
                result["windows"] = [{
                    "pid": real["pid"], "window_id": real["window_id"],
                    "app_name": real.get("app_name"),
                    "title": real.get("title"),
                }]
                if real.get("app_name"):
                    self._app_for_pid[real["pid"]] = str(real["app_name"]).lower()
                self._last_wid_for_pid[real["pid"]] = real["window_id"]
                print(f"[Cua] launch resolved real window: pid={real['pid']} "
                      f"wid={real['window_id']} title={real.get('title')!r}",
                      flush=True)

        # ── Type-text readback verify ─────────────────────────
        # cua-driver returns "no _error" even when type_text silently
        # dropped characters (PostMessage without focus, UIA SetValue
        # on a host that refuses, etc.). We read the UIA tree back and
        # check the typed text actually appears in the target — if not,
        # flip the response envelope so the model sees the real
        # failure instead of a false success.
        if (tool_name == "type_text"
                and not result.get("_error")
                and isinstance(pid, int)):
            verify_wid = clean_args.get("window_id") or self._last_wid_for_pid.get(pid)
            expected   = clean_args.get("text") or ""
            element_index = clean_args.get("element_index")
            if verify_wid and expected:
                verify = self._verify_text_landed(
                    pid, verify_wid, expected, element_index,
                )
                self._focus_log(
                    tool="type_text", pid=pid,
                    target_hwnd=verify_wid,
                    readback_matched=verify.get("matched"),
                    readback_method=verify.get("method"),
                    readback_observed=(verify.get("observed") or "")[:60],
                    readback_elapsed_ms=verify.get("elapsed_ms"),
                )
                # Re-evaluate the match with whitespace normalised — many
                # controls reformat input ("56+45" -> "56 + 45") or show a
                # computed result ("101"), which is NOT a failed type. Only
                # HARD-FAIL when the field is GENUINELY EMPTY (nothing
                # landed at all). A non-empty mismatch is left as success;
                # the model verifies the real state via get_window_state.
                # This killed the calculator retry-loop where a correct
                # "101" was misread as "type failed" and re-typed forever.
                observed = (verify.get("observed") or "")
                exp_norm = "".join(expected.split()).lower()
                obs_norm = "".join(observed.split()).lower()
                norm_match = bool(exp_norm) and exp_norm in obs_norm
                field_empty = not observed.strip()
                if (not verify.get("matched")
                        and not norm_match
                        and field_empty
                        and verify.get("method") in ("value_pattern",
                                                       "tree_substring")):
                    self._focus_log(
                        tool="type_text", pid=pid, target_hwnd=verify_wid,
                        abort=True, reason="readback_empty_field",
                    )
                    return [{
                        "type": "text",
                        "text": (
                            f"type_text FAILED: the field is still EMPTY "
                            f"after the call returned 'success' — expected="
                            f"{expected[:80]!r}. The target has no keyboard "
                            f"focus or the wrong element_index was used. "
                            f"Click into the input field first (or "
                            f"bring_to_front), then retry ONCE."
                        ),
                    }]

        # Track window_id AND app_name → pid for subsequent calls. The
        # app_name map is what powers the Chromium auto-routing above;
        # we update it from every tool whose result tells us about a
        # pid's owning exe.
        if tool_name == "launch_app" and not result.get("_error"):
            new_pid = result.get("pid")
            wins = result.get("windows") or []
            if isinstance(new_pid, int) and wins:
                first_wid = (wins[0] or {}).get("window_id")
                if isinstance(first_wid, int):
                    self._last_wid_for_pid[new_pid] = first_wid
            # launch_app's `name` field is the path/AUMID actually used.
            # For path launches we can derive the exe basename directly.
            # For AUMID launches the `name` is the AUMID, which isn't a
            # browser/Electron exe, so this is a no-op for those.
            launched_name = (result.get("name") or "").strip().lower()
            if isinstance(new_pid, int) and launched_name:
                basename = os.path.basename(launched_name)
                if basename and "." in basename:
                    self._app_for_pid[new_pid] = basename
            # Also grab app_name from any returned windows record.
            for w in wins:
                p = w.get("pid")
                app = (w.get("app_name") or "").strip().lower()
                if isinstance(p, int) and app:
                    self._app_for_pid[p] = app
            # Settle: the freshly-launched window may not be input-ready
            # yet (CreateWindowEx returned but the input queue isn't
            # attached yet). Poll until the wid is valid + owned by the
            # new pid, so subsequent type_text won't race the window
            # initialization. This closes the launch_app → immediate
            # type_text gap the user hit on Notepad.
            if isinstance(new_pid, int):
                self._post_launch_settle(new_pid, result)
        elif tool_name == "list_windows" and not result.get("_error"):
            for w in result.get("windows") or []:
                p, wid = w.get("pid"), w.get("window_id")
                app = (w.get("app_name") or "").strip().lower()
                if isinstance(p, int) and isinstance(wid, int):
                    # Last one wins; harmless — the model picks via
                    # explicit window_id afterwards.
                    self._last_wid_for_pid[p] = wid
                if isinstance(p, int) and app:
                    self._app_for_pid[p] = app
        elif tool_name == "get_window_state" and isinstance(pid, int):
            wid = clean_args.get("window_id")
            if isinstance(wid, int):
                self._last_wid_for_pid[pid] = wid

        # Move the agent-cursor overlay to roughly the action target so
        # the user can see where G is working. cua-driver's overlay is
        # already spawned by the daemon; we just animate it.
        if self._cursor_overlay:
            self._maybe_move_overlay(tool_name, clean_args, result)

        return self._shape_for_model(tool_name, clean_args, result)

    # ── Cursor overlay ──
    def _maybe_move_overlay(self, tool_name: str, args: Dict[str, Any],
                            result: Dict[str, Any]) -> None:
        """Fire-and-forget cursor move so the user sees where G is acting.
        Failures are ignored — the overlay is cosmetic, not critical."""
        try:
            if tool_name == "click" and "x" in args and "y" in args:
                # Pixel click — convert window-local x/y to screen coords
                # via the window's bounds. Cheap: one list_windows call.
                pid = args.get("pid")
                if not isinstance(pid, int):
                    return
                wins = self._cua.call("list_windows", {"pid": pid})
                wlist = wins.get("windows") or []
                if not wlist:
                    return
                bounds = (wlist[0] or {}).get("bounds") or {}
                bx = int(bounds.get("x", 0)) + int(args.get("x") or 0)
                by = int(bounds.get("y", 0)) + int(args.get("y") or 0)
                self._cua.call("move_cursor", {"x": bx, "y": by})
            elif tool_name == "click" and "element_index" in args:
                # UIA click — we don't have the element's screen position
                # without an extra round-trip. Skip overlay update; the
                # next get_window_state will give us bounds we could use.
                pass
        except Exception:
            pass

    # ── Result shaping ──
    def _shape_for_model(self, tool_name: str, args: Dict[str, Any],
                         result: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Convert cua-driver's JSON response into orchestrator content
        blocks: a text line summarizing the outcome, plus a screenshot
        when the response carries one. Trim verbose fields (huge
        tree_markdown gets capped; arbitrary fields go through JSON).
        """
        blocks: List[Dict[str, Any]] = []

        # Error path — surface the stderr so the model can self-correct.
        if result.get("_error"):
            err = (result.get("_stderr") or "")[:600]
            blocks.append({"type": "text",
                           "text": f"{tool_name} ERROR: {err}"})
            return blocks

        # Strip our internal keys before serializing.
        clean = {k: v for k, v in result.items()
                 if not k.startswith("_") and k != "screenshot_png_b64"}

        # For get_window_state we put the tree_markdown front and centre
        # since that IS the actionable information for the next turn.
        if tool_name == "get_window_state":
            tree = (clean.pop("tree_markdown", "") or "")[:8000]
            elem_count = clean.pop("element_count", None)
            shot_w = clean.pop("screenshot_width", None)
            shot_h = clean.pop("screenshot_height", None)
            text = (f"get_window_state(pid={args.get('pid')}, "
                    f"wid={args.get('window_id')}): "
                    f"element_count={elem_count}, "
                    f"screen={shot_w}x{shot_h}\n\n{tree}")
            blocks.append({"type": "text", "text": text})
        elif tool_name == "list_windows":
            # Compact summary — full bounds/title for each window, but no
            # raw JSON dump.
            wins = result.get("windows") or []
            lines = []
            for w in wins[:25]:
                b = w.get("bounds") or {}
                lines.append(
                    f"  pid={w.get('pid')} wid={w.get('window_id')} "
                    f"app={w.get('app_name')!r} "
                    f"title={(w.get('title') or '')[:50]!r} "
                    f"bounds=({b.get('x')},{b.get('y')}) "
                    f"{b.get('width')}x{b.get('height')}"
                )
            blocks.append({"type": "text",
                           "text": f"list_windows: {len(wins)} window(s)\n" +
                                   "\n".join(lines)})
        elif tool_name == "launch_app":
            wins = result.get("windows") or []
            wlist = ", ".join(f"wid={w.get('window_id')}" for w in wins[:3])
            note = wlist or ("(window not yet registered — "
                             "call list_windows in a moment)")
            blocks.append({"type": "text",
                           "text": f"launch_app OK: pid={result.get('pid')} {note}"})
        else:
            # Generic tools (click, type_text, press_key, scroll,
            # bring_to_front): just confirm success. The model can verify
            # by calling get_window_state next.
            short = json.dumps(clean, default=str)[:300]
            blocks.append({"type": "text",
                           "text": f"{tool_name} OK {short}"})

        # Forward a screenshot when one is present. Sized at whatever
        # cua-driver returned. Use the OpenAI/Anthropic vision shape.
        png_b64 = result.get("screenshot_png_b64") or ""
        if png_b64:
            blocks.append({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": result.get("screenshot_mime_type") or "image/png",
                    "data":       png_b64,
                },
            })

        return blocks


# ── LLM client factory ──────────────────────────────────────
# After the 2026-05-30 consolidation: moonshotai/Kimi-K2.6 via Together.
# All brain roles + the engine run on the same model. Anthropic path
# (was Sonnet 4.6) is gone — the file os_control/providers/
# anthropic_direct.py was deleted in this commit.

def _make_client() -> LLMClient:
    """Build the engine's LLM client from the ACTIVE backend
    (llm_backends) — same provider + credentials as the brain.

    Two transports:
      - Amazon Bedrock → BedrockEngineClient (boto3 Converse + tool use).
        Bedrock is NOT OpenAI-compatible (no base_url), so the old
        OpenAI-compat client built an empty base_url and every engine
        call died with APIConnectionError. This branch fixes that.
      - Everything else (OpenRouter / Together / any OpenAI-compat host)
        → OpenAICompatibleClient over HTTP.
    """
    import llm_backends as _lb
    cfg = _lb.active_config()
    engine_model = _lb.role_model("engine") or "moonshotai/kimi-k2"

    if str(cfg.get("display_name", "")) == "Amazon Bedrock":
        from .providers.bedrock_engine import BedrockEngineClient
        print(f"[os_control] engine client = Bedrock ({engine_model})")
        return BedrockEngineClient(model=engine_model)

    from .providers.openai_compat import OpenAICompatibleClient
    return OpenAICompatibleClient(
        provider_name=_lb.active_backend_name(),
        base_url=_lb.active_base_url(),
        api_key_env=str(cfg.get("api_key_env", "")),
        default_model=engine_model,
        extra_headers=_lb.active_headers() or None,
    )


# ── Public surface ──────────────────────────────────────────
def execute_task(objective: str) -> str:
    """Run the visual loop for one user objective. Returns G's voice
    reply. Never raises into the caller — failures convert to a spoken
    reply, same contract as os_control.engine.execute_task.

    Wrapped in cursor.g_turn_start / g_turn_end so BlockInput + ESC abort
    + runaway timer behave identically to the legacy engine. cua-driver's
    own agent-cursor overlay is enabled inside the wrapper for visual
    feedback; the cursor.py cyan-cursor stays disabled (hybrid mode).
    """
    objective = (objective or "").strip()
    if not objective:
        return "Tell me what to do."

    # CONTROL_ENABLED gate — same semantics as the os_ai engine.
    try:
        from config import CONTROL_ENABLED
    except Exception:
        CONTROL_ENABLED = True
    if not CONTROL_ENABLED:
        return "Control's off. Flip it on first."

    # cursor.py for ESC + BlockInput. Disable its visible overlay so
    # we don't fight cua-driver's overlay for the same job.
    try:
        import cursor as _cursor
    except Exception as exc:
        _logger.error("cursor import failed: %s", exc)
        return "Cursor module won't load; can't drive the screen right now."

    # Daemon readiness — start it if needed. We want this loud at the top
    # of the turn so a missing/broken install fails fast and the user
    # knows to re-run install.ps1.
    try:
        cua = CuaDriverClient()
        cua.ensure_ready()
    except CuaDriverError as exc:
        _logger.warning("cua-driver unavailable: %s", exc)
        return ""  # empty → caller falls through to chat; no raw error to user

    # Enable the agent-cursor overlay for this turn. Best-effort.
    try:
        cua.call("set_agent_cursor_enabled", {"enabled": True})
    except Exception:
        pass

    cancel = CancelToken()
    stop_poll = threading.Event()

    def _esc_watcher() -> None:
        while not stop_poll.is_set():
            try:
                if getattr(_cursor, "_abort_flag", False):
                    cancel.cancel()
                    return
            except Exception:
                pass
            time.sleep(0.1)
    watcher = threading.Thread(target=_esc_watcher, daemon=True)

    try:
        _cursor.reset_abort()
    except Exception:
        pass

    # show_overlay=False: cua-driver's native agent-cursor overlay
    # handles the visual indicator, so we skip cursor.py's cyan-cursor
    # Qt overlay. ESC listener + BlockInput still run.
    # block_input=False: cua-driver injects input + swaps foreground from
    # its own daemon process. BlockInput (when G is elevated) nulls the
    # foreground and makes every cua-driver click/type abort with
    # "current foreground 0x0". ESC abort + runaway timeout stay armed.
    if not _cursor.g_turn_start(show_overlay=False, block_input=False):
        return "Couldn't take the wheel — control's off or another turn's already in flight."

    watcher.start()
    try:
        client = _make_client()
        _logger.info("cua_engine using provider=%s model=%s",
                     client.get_provider_name(), client.get_model_name())

        handler = CuaToolHandler(cua, cursor_overlay=True)
        registry = ToolRegistry()
        # All Cua tools share one handler — the registry dispatches by
        # name to .handle(args, tool_name=...). The orchestrator passes
        # the ToolCall object; we extract args + name.
        for t in _CUA_TOOLS:
            name = t["name"]
            registry.register(
                name,
                # Closure binds the tool name so handle() knows which
                # cua-driver tool to call. args comes from the model.
                lambda args, _name=name, _h=handler:
                    _h.handle(args, tool_name=_name),
            )

        orch = Orchestrator(
            client=client,
            tools=registry,
            max_iterations=MAX_ITERATIONS,
            overall_budget_s=OVERALL_BUDGET_S,
        )

        # Seed the conversation with the objective and a desktop snapshot
        # — the model needs SOME visual context before its first action.
        # We use list_windows (cheap) rather than a full-screen capture,
        # since the model picks the target by app_name + title not
        # pixels. Saves ~1s and ~250KB on the very first iteration.
        seed_text = f"Objective: {objective}\n\n"
        try:
            wins = cua.call("list_windows", {"on_screen_only": True})
            wlist = wins.get("windows") or []
            # Filter junk — Windows uses (-31993, -32000) and similar
            # extreme negative coords to "hide" off-screen windows that
            # are technically alive but not usable. Tiny windows (<200px
            # in either dimension) are also typically toolbars, hidden
            # broker windows, or status overlays — the model should not
            # pick them as the interactive target. Legitimate left-of-
            # primary monitors put windows around x=-1920, which we keep.
            visible = []
            for w in wlist:
                b = w.get("bounds") or {}
                bx, by = b.get("x", 0), b.get("y", 0)
                bw, bh = b.get("width", 0), b.get("height", 0)
                if bx < -10000 or by < -10000:    # hidden-window placement
                    continue
                if bw < 200 or bh < 200:          # toolbar / broker / etc.
                    continue
                visible.append(w)
            hidden_count = len(wlist) - len(visible)
            # Seed the handler's pid → app_name map from the FULL window
            # list (not just `visible`) so even off-screen browser
            # instances get correct routing when the model brings them
            # forward later in the turn.
            handler.seed_pid_apps(wlist)
            seed_text += (f"Currently on-screen ({len(visible)} interactive "
                          f"windows; {hidden_count} hidden/tiny windows omitted):\n")
            for w in visible[:15]:
                b = w.get("bounds") or {}
                seed_text += (
                    f"  pid={w.get('pid')} wid={w.get('window_id')} "
                    f"app={w.get('app_name')!r} "
                    f"title={(w.get('title') or '')[:60]!r} "
                    f"bounds=({b.get('x')},{b.get('y')}) "
                    f"{b.get('width')}x{b.get('height')}\n"
                )
        except Exception as exc:
            seed_text += f"(couldn't enumerate windows: {exc})\n"

        seed = [Message(role="user", content=[TextPart(text=seed_text)])]

        try:
            from datetime import datetime as _dt
            _date_line = ("\n\nCURRENT DATE & TIME (use for anything with "
                          "'today'/dates — never guess): "
                          + _dt.now().strftime("%A, %d %B %Y, %I:%M %p"))
        except Exception:
            _date_line = ""
        result = orch.run(
            task="",   # objective baked into seed
            tool_descriptors=_build_descriptors(),
            system=_SYSTEM_PROMPT + _date_line,
            initial_messages=seed,
            cancel_token=cancel,
        )

        _logger.info("cua_engine done: reason=%s iters=%d tool_calls=%d in=%d out=%d",
                     result.reason, result.iterations, result.tool_calls,
                     result.input_tokens, result.output_tokens)

        # Map the orchestrator's terminal reason to G's voice line. Most
        # reasons mirror engine.execute_task verbatim — the user has
        # learned to read those error phrases. Note: `done` triggers
        # cancel_token.cancel() inside the handler, so the orchestrator
        # reports 'aborted'. We disambiguate via handler.done_signaled —
        # true means clean completion, not ESC.
        if result.reason == "completed":
            return handler.done_summary or result.summary or "Done."
        if result.reason == "aborted":
            if handler.done_signaled:
                return handler.done_summary or "Done."
            return "Stopped — you hit ESC."
        if result.reason == "no_progress":
            # Actions kept failing (usually the window couldn't be focused
            # — foreground-lock). Bail honestly + fast instead of looping.
            return ("I couldn't actually drive that window — it wouldn't "
                    "come to the front (Windows blocked the focus). Try "
                    "clicking it once yourself, then ask me again.")
        if result.reason == "stalled":
            # Model stopped acting without calling done() — it did NOT
            # complete the task. If it had genuinely finished it would
            # have called done (handled by the aborted branch). Return an
            # honest non-success reply — NEVER the narrated "I'll send it"
            # text, which is exactly the fake-success we're killing.
            return ("I got partway but couldn't confirm I finished that — "
                    "want me to take another run at it?")
        if result.reason == "budget":
            return "Ran out of time before I could finish. Want me to try again?"
        if result.reason == "iterations":
            return handler.done_summary or result.summary \
                   or "Hit the step limit before I could close it out."
        if result.reason == "provider_error":
            tail = (result.error or "").splitlines()[-1] if result.error else ""
            tail = tail[:120]
            return (f"Model errored mid-task: {tail}"
                    if tail else "The model errored out mid-task.")
        return result.summary or "Loop ended."

    except Exception as exc:
        _logger.exception("execute_task failed: %s", exc)
        return f"Something blew up in the visual loop: {exc}"
    finally:
        # Order matters: g_turn_end MUST run even if stop_poll.set() or
        # the cua.call() teardown throws. Audit 2026-05-30 found that
        # if anything above g_turn_end errored, _turn_active stayed
        # True and the next turn refused with "already in a turn".
        # Wrap each cleanup in its own try so they can't shortcircuit
        # the lock-release.
        try:
            stop_poll.set()
        except Exception as exc:
            _logger.warning("stop_poll.set raised: %s", exc)
        try:
            cua.call("set_agent_cursor_enabled", {"enabled": False})
        except Exception:
            pass
        try:
            _cursor.g_turn_end()
        except Exception as exc:
            _logger.warning("g_turn_end raised: %s", exc)
            # Belt-and-suspenders: force the lock open even if g_turn_end
            # itself blew up.
            try:
                _cursor.force_clear()
            except Exception:
                pass
