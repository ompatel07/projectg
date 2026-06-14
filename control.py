"""
control.py — Objective orchestrator.

Three routes, one shared pending pattern for filesystem confirmations:

  Filesystem ── execute_file_objective("open g workspace in E"):
    Parse with the reason model → fs_tools find/open/copy/move/list.
    Ambiguous matches or vague destinations hold a PendingConfirm so the
    next user turn ("yeah", "the second one", "just root") resolves it.

  App ── execute_open_app("open chrome"):
    HARD WHITELIST. Eight specific bare app names launch via
    fs_tools.open_app (os.startfile). Everything else — multi-word
    phrases, websites, sentences with qualifiers — is REFUSED and
    routed to execute_visual_objective so the visual engine handles
    it via the OS GUI. No fuzzy matching, no substring matching, no
    website mapping, no extraction.

  Visual GUI ── execute_visual_objective("open a new tab in chrome"):
    Pass-through to os_control.execute_task — the extracted execution
    engine (see os_control/) is the ONLY visual control path. No SoM
    fallback, no UI-TARS, no homemade grounding. If the engine fails,
    G says so honestly.

Routing:
  brain.py calls has_pending() first. If True the next turn goes to
  handle_pending() which resumes the filesystem confirmation. Otherwise
  the matched intent runs the corresponding execute_*_objective() fresh.
"""

import os
import threading
import time
from dataclasses import dataclass, field

from config import CONTROL_ENABLED, MODEL_REASON, SYSTEM_PROMPT
from fs_tools import (
    copy_item, create_folder, find_file, find_folder,
    list_folder, move_item, open_app, open_path, _drive_root,
)
from vertex_llm import generate_json, generate_text

PENDING_TIMEOUT = 120.0   # seconds — abandons stale confirmations

# High-stakes verbs/keywords. Any objective containing one of these
# forces a preflight confirmation before the engine touches the screen.
_HIGH_STAKES_WORDS = (
    "delete", "remove", "uninstall", "format", "wipe", "erase",
    "submit", "send", "post", "publish", "share",
    "buy", "purchase", "pay", "checkout", "subscribe",
    "close account", "permanent", "discard", "drop",
)


# ── State ────────────────────────────────────────────────────
@dataclass
class PendingConfirm:
    """An objective held awaiting a user reply."""
    kind:         str              # 'pick_match' | 'confirm_match' | 'ask_destination'
    operation:    str              # 'open' | 'copy' | 'move' | 'list' | 'create'
    candidates:   list = field(default_factory=list)
    chosen_path:  str | None = None
    destination:  str | None = None
    drive:        str = "E:"
    target_name:  str = ""
    started_at:   float = 0.0


_pending: PendingConfirm | None = None
_lock = threading.Lock()


# ── Pending dispatcher (filesystem only — visual engine handles its own
#    state internally so there's no per-step confirm pause to resume) ──
def has_pending() -> bool:
    """True if a filesystem confirmation is live and not yet expired."""
    with _lock:
        return (_pending is not None
                and time.time() - _pending.started_at <= PENDING_TIMEOUT)


def handle_pending(text: str) -> str:
    """Resume the filesystem confirmation. brain.py calls this when
    has_pending() is True."""
    return execute_file_objective(text)


def clear_pending() -> None:
    """Force-clear filesystem pending state (used by abort / 'stop')."""
    global _pending
    with _lock:
        _pending = None


# ── Model helpers ────────────────────────────────────────────
_PARSE_PROMPT = """Parse the user's filesystem objective into structured fields.

Output JSON only:
{
  "operation":   "open"|"copy"|"move"|"list"|"create",
  "target_name": <file/folder name to act on, or null>,
  "target_kind": "file"|"folder"|"unknown",
  "destination": <for copy/move only: where to put it (drive letter, path, or descriptor like "root"/"anywhere"), else null>,
  "drive":       "C:"|"D:"|"E:"|...   (where to look for the target; default "E:" if unstated)
}

Examples:
"open g workspace folder in E"        -> {"operation":"open","target_name":"g workspace","target_kind":"folder","destination":null,"drive":"E:"}
"copy testfile.txt to D"              -> {"operation":"copy","target_name":"testfile.txt","target_kind":"file","destination":"D:","drive":"E:"}
"make a folder called notes in E"     -> {"operation":"create","target_name":"notes","target_kind":"folder","destination":null,"drive":"E:"}
"list whats inside project g on E"    -> {"operation":"list","target_name":"project g","target_kind":"folder","destination":null,"drive":"E:"}
"move report.pdf to documents"        -> {"operation":"move","target_name":"report.pdf","target_kind":"file","destination":"Documents","drive":"E:"}
"""


def _parse_objective(text: str) -> dict | None:
    try:
        return generate_json(MODEL_REASON, _PARSE_PROMPT, text, max_tokens=300)
    except Exception as exc:
        print(f"[Control] parse error: {exc}")
        return None


def _classify_reply(text: str, p: PendingConfirm) -> dict:
    """Decide whether the user just said yes / no / picked one / gave a destination."""
    cand_str = (
        "; ".join(f"{i+1}. {c['name']}" for i, c in enumerate(p.candidates[:5]))
        if p.candidates else "(none)"
    )
    system = (
        f"The agent is waiting on a user reply (kind={p.kind}, operation={p.operation}).\n"
        f"Candidates shown to the user: {cand_str}\n\n"
        "Classify the reply. Output JSON only:\n"
        '{"kind": "yes"|"no"|"pick"|"destination"|"unclear", '
        '"index": <0-based int when kind=pick, else null>, '
        '"destination": <string when kind=destination, else null>}\n'
        "Rules:\n"
        "- 'yeah', 'yes', 'that one', 'do it' → kind=yes.\n"
        "- 'no', 'nope', 'cancel', 'forget it', 'stop' → kind=no.\n"
        "- A number (1, 2, first, second) or a candidate name → kind=pick with the 0-based index.\n"
        "- Anywhere placement words ('root', 'anywhere', 'just D', 'D drive', 'Documents') → kind=destination with the value.\n"
        "- Anything else → kind=unclear."
    )
    try:
        return generate_json(MODEL_REASON, system, text, max_tokens=120)
    except Exception as exc:
        print(f"[Control] classify_reply error: {exc}")
        return {"kind": "unclear"}


# Phrases that, if they appear in the model's output, mean it parroted
# the meta-instruction back instead of generating G's spoken line.
# When this happens we discard the model output and speak a derived
# fallback — the meta-prompt must NEVER reach the user's ears.
_VOICE_META_LEAKS = (
    "confirm casually", "tell ghost", "ask ghost", "one short line",
    "one short sentence", "as g would", "in g's voice", "in your voice",
    "no preamble", "no quotes", "no lists", "say it casually",
    "casually to ghost", "tell him casually", "tell him it failed",
    "ask him casually", "ask him by number", "tell ghost casually",
)


# Where the instruction's factual portion ends and the stage-direction
# starts. Order matters — match longest first to get the cleanest cut.
_VOICE_CUT_MARKERS = (
    ". Confirm casually to Ghost", ". Confirm casually", ". Confirm to Ghost",
    ". Confirm to ghost", ". Confirm",
    ". Tell Ghost casually", ". Tell Ghost", ". Tell him casually",
    ". Tell him", ". Ask Ghost casually", ". Ask Ghost", ". Ask him",
    " Confirm casually", " Tell Ghost", " Ask Ghost", " Tell him", " Ask him",
)


# Trailing stage-direction phrases stripped from "Tell Ghost X casually"
# style instructions. Order matters — longest first so the strip is clean.
_VOICE_TAIL_DIRECTIONS = (
    ", casually one line", " casually one line",
    ", casually, one line", ", casually. one line",
    ". one short line", " one short line",
    ". one line", " — one line", ", one line", " one line",
    ", casually", " casually",
    " — only mention the name", " (be specific about why)",
)


# Stage-direction words that may appear at the START of the tail after
# the "Tell/Ask Ghost " prefix has been stripped — e.g.
# "Ask Ghost casually where to..." → tail = "casually where to...".
# Without this the leftover "casually" leaks into the spoken line.
_VOICE_TAIL_LEADING_FILLER = (
    "casually ", "casually, ", "honestly ", "naturally ",
)


def _derive_fallback(instruction: str) -> str:
    """Reshape the instruction into something G could actually speak —
    factual portion only, stage directions stripped. Used as the safe
    failure path so a model error / meta-echo never leaks raw stage
    direction. Two patterns are handled:

      (a) factual prefix + trailing direction
          'You just launched X. Confirm casually...' → 'Launched X.'
      (b) pure stage direction
          'Tell Ghost he didn't say which app, casually one line.'
          → 'Hmm — he didn't say which app.'
    """
    if not instruction:
        return "Okay."
    s = instruction.strip()
    low = s.lower()

    # Pattern (b): pure stage-direction form. Pull the meat between the
    # "Tell Ghost"/"Ask Ghost" prefix and the trailing direction.
    LEADING = ("tell ghost ", "ask ghost ", "confirm to ghost ")
    for prefix in LEADING:
        if low.startswith(prefix):
            tail = s[len(prefix):]
            # Strip leftover stage-direction adverbs at the tail's head
            # ('Ask Ghost casually where to...' → tail starts 'casually').
            tlow = tail.lower()
            for filler in _VOICE_TAIL_LEADING_FILLER:
                if tlow.startswith(filler):
                    tail = tail[len(filler):]
                    tlow = tail.lower()
                    break
            for end in _VOICE_TAIL_DIRECTIONS:
                idx = tlow.find(end)
                if idx >= 0:
                    tail = tail[:idx]
                    break
            tail = tail.rstrip(" .,;:")
            if tail:
                # 'he didn't say which app' → 'He didn't say which app.'
                tail = tail[0].upper() + tail[1:]
                if tail[-1] not in ".!?":
                    tail = tail + "."
                return tail
            return "Okay."

    # Pattern (a): cut at the first ". Confirm/Tell/Ask Ghost..." marker.
    for marker in _VOICE_CUT_MARKERS:
        idx = s.find(marker)
        if idx >= 0:
            s = s[:idx].rstrip(" .,;:")
            break
    s = s.strip()
    if not s:
        return "Okay."
    # 'You just launched X' / 'You opened X' → 'Launched X' / 'Opened X'.
    # We preserve interior casing (paths, names) — only uppercase the new
    # first letter. str.capitalize() would also lowercase 'C:\\Foo' which is wrong.
    if s.lower().startswith("you just "):
        rest = s[len("you just "):]
        s = rest[0].upper() + rest[1:] if rest else rest
    elif s.lower().startswith("you tried to "):
        rest = s[len("you tried to "):]
        s = "Tried to " + rest
    elif s.lower().startswith("you "):
        rest = s[len("you "):]
        s = rest[0].upper() + rest[1:] if rest else rest
    if s and s[-1] not in ".!?":
        s = s + "."
    return s or "Okay."


def _looks_like_echo(model_output: str, instruction: str,
                     prefix_chars: int = 30) -> bool:
    """True iff the model's output is suspiciously close to the raw
    instruction (verbatim or near-verbatim echo). Catches the case
    where the model dutifully repeats the meta-instruction WITHOUT
    using any of the specific phrases _VOICE_META_LEAKS scans for.

    Heuristics:
      1. First N chars of output match first N chars of instruction
         after lowercasing + stripping whitespace.
      2. Output contains a long contiguous substring (>= 40 chars) of
         the instruction — a classic copy-paste leak.
    """
    out = (model_output or "").strip().lower()
    ins = (instruction or "").strip().lower()
    if not out or not ins:
        return False
    # 1) Prefix match
    n = min(prefix_chars, len(out), len(ins))
    if n >= 12 and out[:n] == ins[:n]:
        return True
    # 2) Long substring match — common for echo of the middle of the
    # instruction. We sample windows from the instruction.
    if len(ins) >= 40:
        for start in range(0, len(ins) - 40, 10):
            window = ins[start:start + 40]
            if window in out:
                return True
    return False


def _voice(instruction: str) -> str:
    """Have G phrase a one-line spoken response in his voice.

    `instruction` is META — describes the situation to the voice model.
    It MUST NOT reach the user's ears as-is. Three guards:

      1. Prompt structure puts the WHOLE situation (and all stage-
         direction wording) in SYSTEM as context. The USER message is
         just a tiny trigger ("Now speak."). Putting the situation in
         SYSTEM tells the model it's BACKGROUND, not content to echo —
         the previous design (situation in USER) had it parroted back
         word-for-word by some models.
      2. Output is screened against _VOICE_META_LEAKS — specific
         stage-direction phrases. Catches the obvious echoes.
      3. _looks_like_echo prefix + substring overlap check. Catches
         "verbatim copy of the situation" echoes that don't contain
         any of the specific meta-phrases.

    Any failure mode → speak the derived fallback (instruction with the
    stage direction stripped). The raw instruction NEVER reaches TTS.
    """
    fallback = _derive_fallback(instruction)
    sys = (
        f"{SYSTEM_PROMPT}\n\n"
        "VOICE TASK CONTEXT (do NOT echo any of this):\n"
        f"  {instruction}\n\n"
        "OUTPUT INSTRUCTIONS (hard rules — these apply to YOUR reply, "
        "they are NOT things G says):\n"
        " * Output the ONE short sentence G would actually say in the "
        "situation above. Natural, casual, in G's voice.\n"
        " * Do NOT repeat, quote, or paraphrase the situation.\n"
        " * Do NOT include stage directions like 'confirm casually', "
        "'tell Ghost', 'one short line', 'as G would say'.\n"
        " * Do NOT start your reply with the same words as the situation.\n"
        " * No quotes, no preamble, no lists, no meta-commentary.\n"
        " * Just the spoken line itself."
    )
    user = "Now speak as G."

    try:
        raw = generate_text(MODEL_REASON, sys, user,
                             max_tokens=120, temperature=0.6) or ""
    except Exception as exc:
        print(f"[Control] _voice error: {exc} — using derived fallback")
        return fallback

    result = raw.strip().strip('"').strip("'").strip()
    if not result:
        return fallback

    low = result.lower()
    if any(p in low for p in _VOICE_META_LEAKS):
        print(f"[Control] _voice meta-leak detected; using derived fallback. raw={result[:120]!r}")
        return fallback

    # Last guard: verbatim/near-verbatim copy of the instruction. Catches
    # models that parrot the situation cleanly enough to dodge the
    # phrase-based leak list (e.g. just "You just launched the chrome app.").
    if _looks_like_echo(result, instruction):
        print(f"[Control] _voice verbatim echo detected; using derived fallback. raw={result[:120]!r}")
        return fallback

    return result


# ── Destination normalization ────────────────────────────────
_ANY_ROOT_WORDS = {"anywhere", "root", "the root", "just root", "default", "drive root"}


def _normalize_destination(text: str, default_drive: str) -> str | None:
    """Resolve a spoken destination into a real path. Returns None if it's
    too vague to act on (caller asks for clarification)."""
    if not text:
        return None
    t = text.strip().lower().rstrip(".")
    # explicit drive letter ("D", "D:", "just D", "D drive", "the D drive")
    for letter in "abcdefghijklmnopqrstuvwxyz":
        if t in (letter, f"{letter}:", f"{letter}:\\", f"just {letter}",
                 f"{letter} drive", f"the {letter} drive", f"{letter}: drive"):
            return f"{letter.upper()}:\\"
    if t in _ANY_ROOT_WORDS:
        return _drive_root(default_drive)
    # already an absolute path
    if os.path.isabs(text) or (len(text) > 1 and text[1] == ":"):
        return os.path.normpath(text)
    return None


# ── Entry point ──────────────────────────────────────────────
def execute_file_objective(text: str) -> str:
    """Run one turn against the user's text. Returns G's spoken reply."""
    global _pending
    with _lock:
        # Expire stale pending
        if _pending and time.time() - _pending.started_at > PENDING_TIMEOUT:
            print("[CONTROL] pending confirmation timed out — clearing")
            _pending = None

        if _pending is not None:
            return _resume(text)
        return _start(text)


# ── New objective ────────────────────────────────────────────
def _start(text: str) -> str:
    global _pending

    parsed = _parse_objective(text)
    if not parsed:
        return _voice("Tell Ghost you couldn't parse what he wants done — ask him to say it again, casually.")

    op   = (parsed.get("operation") or "").lower()
    name = (parsed.get("target_name") or "").strip()
    dest = parsed.get("destination") or None
    drv  = (parsed.get("drive") or "E:").strip()

    print(f"[CONTROL] start op={op} target={name!r} dest={dest!r} drive={drv}")

    if op not in {"open", "copy", "move", "list", "create"}:
        return _voice(f"Tell Ghost you don't know how to '{op}' yet, casually.")

    # create — straight to action, no find needed
    if op == "create":
        if not name and not dest:
            return _voice("Tell Ghost he didn't say what to create — ask casually.")
        path = dest if (dest and (os.path.isabs(dest) or (len(dest) > 1 and dest[1] == ":")))               else os.path.join(_drive_root(drv), name)
        r = create_folder(path)
        if r["success"] and os.path.isdir(path):
            return _voice(f"You created the folder at {path}. Confirm to Ghost casually, one line.")
        return _voice(f"Creating the folder at {path} failed: {r.get('error')}. Tell him casually.")

    # open / copy / move / list — all need a target. Find it.
    if not name:
        return _voice("Tell Ghost he didn't say which file or folder — ask which one casually.")

    # Try folders first, fall back to files (most user phrasing is folder-ish)
    folders = (find_folder(name, drv).get("result") or [])
    files   = (find_file(name, drv).get("result") or []) if not folders else []
    cands   = folders or files
    kind    = "folder" if folders else "file"

    if not cands:
        return _voice(f"Tell Ghost you couldn't find anything called '{name}' on {drv}, casually — maybe the name's off.")

    top = cands[0]
    strong_sole = (len(cands) == 1 and top["score"] >= 0.9)

    if strong_sole:
        # Confident enough — proceed straight to action
        return _execute_with_target(op, top["path"], dest, drv, name)

    # Ambiguous or weak — store pending and ask
    if len(cands) == 1:
        _pending = PendingConfirm(
            kind="confirm_match", operation=op, candidates=cands,
            chosen_path=top["path"], destination=dest, drive=drv,
            target_name=name, started_at=time.time(),
        )
        print(f"[CONTROL] state=confirm_match top={top['name']!r} score={top['score']}")
        return _voice(
            f"Found one {kind} that looks close: '{top['name']}' at {top['path']} "
            f"(match {top['score']:.0%}). Ask Ghost casually if that's the one."
        )

    # Multiple candidates
    listing = "; ".join(
        f"{i+1}) {c['name']}  —  {os.path.dirname(c['path'])}  (match {c['score']:.0%})"
        for i, c in enumerate(cands[:5])
    )
    _pending = PendingConfirm(
        kind="pick_match", operation=op, candidates=cands,
        chosen_path=top["path"], destination=dest, drive=drv,
        target_name=name, started_at=time.time(),
    )
    print(f"[CONTROL] state=pick_match count={len(cands)}")
    return _voice(
        f"Found {len(cands)} {kind}s matching '{name}': {listing}. "
        "Ask Ghost casually which one — by number or by name."
    )


# ── Resume a pending question ────────────────────────────────
def _resume(text: str) -> str:
    global _pending
    p = _pending
    cls = _classify_reply(text, p)
    kind = (cls.get("kind") or "").lower()
    print(f"[CONTROL] resume pending={p.kind} reply_kind={kind}")

    if kind == "no":
        _pending = None
        return _voice("Tell Ghost okay, dropping it, casually one line.")

    if p.kind == "pick_match":
        if kind == "yes":
            chosen = p.chosen_path
        elif kind == "pick":
            try:
                idx = int(cls.get("index") or 0)
            except (TypeError, ValueError):
                idx = 0
            if not (0 <= idx < len(p.candidates)):
                return _voice("Tell Ghost that number's out of range — ask him to pick again, casually.")
            chosen = p.candidates[idx]["path"]
        else:
            return _voice("Tell Ghost you didn't catch which one — ask him by number or name, casually.")
        _pending = None
        return _execute_with_target(p.operation, chosen, p.destination, p.drive, p.target_name)

    if p.kind == "confirm_match":
        if kind == "yes":
            _pending = None
            return _execute_with_target(p.operation, p.chosen_path, p.destination, p.drive, p.target_name)
        # unclear / no → drop it
        _pending = None
        return _voice("Tell Ghost okay, leaving it then, casually.")

    if p.kind == "ask_destination":
        raw = (cls.get("destination") or text).strip()
        resolved = _normalize_destination(raw, p.drive)
        if not resolved:
            return _voice(
                f"Tell Ghost you couldn't tell where to put it from '{raw}' — "
                "ask for a drive letter or a full path, casually."
            )
        _pending = None
        return _execute_with_target(p.operation, p.chosen_path, resolved, p.drive, p.target_name)

    _pending = None
    return _voice("Tell Ghost something got confused — ask him to start the request over, casually.")


# ── Execute (after target + destination are pinned) ──────────
def _execute_with_target(op: str, src_path: str, dest: str | None,
                         drv: str, name: str) -> str:
    global _pending

    if op == "open":
        r = open_path(src_path)
        if r["success"] and os.path.exists(src_path):
            return _voice(f"You opened {src_path}. Tell Ghost casually, one short line.")
        return _voice(f"Opening {src_path} failed: {r.get('error')}. Tell him casually.")

    if op == "list":
        r = list_folder(src_path)
        if not r["success"]:
            return _voice(f"Listing {src_path} failed: {r.get('error')}. Tell him casually.")
        names = r["result"]
        sample = ", ".join(names[:6]) if names else "nothing"
        return _voice(
            f"You listed {src_path}. {len(names)} items inside. Sample: {sample}. "
            "Tell Ghost casually, one line."
        )

    if op in ("copy", "move"):
        if not dest:
            # Need destination — hold pending and ask
            _pending = PendingConfirm(
                kind="ask_destination", operation=op,
                chosen_path=src_path, destination=None, drive=drv,
                target_name=name, started_at=time.time(),
            )
            print(f"[CONTROL] state=ask_destination for {op}")
            return _voice(
                f"Ask Ghost casually where to {op} '{os.path.basename(src_path)}' — "
                "a drive letter, a folder, or 'just root'. One short line."
            )

        dst_resolved = _normalize_destination(dest, drv) or dest
        # If still not a real path, try treating it as a folder name on the drive
        if not os.path.isabs(dst_resolved):
            f = find_folder(dst_resolved, drv).get("result") or []
            if f and f[0]["score"] >= 0.85:
                dst_resolved = f[0]["path"]
            else:
                return _voice(
                    f"Tell Ghost you couldn't resolve '{dest}' as a destination "
                    "on the drive — ask for a clearer location, casually."
                )

        if op == "copy":
            r = copy_item(src_path, dst_resolved)
        else:
            r = move_item(src_path, dst_resolved)

        if r["success"] and os.path.exists(r["result"]["dst"]):
            return _voice(
                f"You {op}-ed {src_path} to {r['result']['dst']}. "
                "Tell Ghost casually, one line."
            )
        return _voice(
            f"{op.title()} from {src_path} to {dst_resolved} failed: "
            f"{r.get('error')}. Tell him casually."
        )

    return _voice(f"Tell Ghost you don't know how to '{op}' yet, casually.")


# ═════════════════════════════════════════════════════════════
# Launch an app — HARD WHITELIST + website shortcuts
# ═════════════════════════════════════════════════════════════
#
# Eight specific bare app names are allowed to launch deterministically.
# ANYTHING ELSE — a multi-word phrase, a sentence with qualifiers, a
# misspelling — is refused and routed to the visual engine.
#
# Exception: known website names are handled here directly via
# os.startfile(url) which opens in the default browser. No cua-driver,
# no visual engine — just a single os.startfile call.

_OPEN_APP_WHITELIST = frozenset({
    "notepad", "chrome", "edge", "firefox",
    "discord", "spotify", "vscode", "explorer",
})

# Website shortcuts: if any of these words appear in the user's input,
# open the URL directly in the default browser.
_WEB_SHORTCUTS: dict = {
    "youtube":   "https://youtube.com",
    "google":    "https://google.com",
    "gmail":     "https://mail.google.com",
    "github":    "https://github.com",
    "netflix":   "https://netflix.com",
    "twitter":   "https://x.com",
    "reddit":    "https://reddit.com",
    "instagram": "https://instagram.com",
    "whatsapp":  "https://web.whatsapp.com",
    "wikipedia": "https://wikipedia.org",
    "amazon":    "https://amazon.com",
    "linkedin":  "https://linkedin.com",
}

# The ONLY normalization allowed: strip ONE leading open-verb token
# (so the deterministic fast-path in brain.py — which fires on text
# like "open chrome" — works) and ONE leading article. Beyond that,
# the string must EXACTLY equal a whitelist entry. No politeness
# stripping, no rightmost-verb scanning, no website mapping.
_OPEN_APP_LEADING_VERBS = (
    "open up ", "open ", "launch ", "fire up ", "boot up ",
    "start ", "run ", "bring up ", "pull up ",
)
_OPEN_APP_LEADING_ARTICLES = ("the ", "a ", "an ", "my ")


def _normalize_for_whitelist(text: str) -> str:
    """Lowercase + trim + strip ONE leading verb token + ONE leading
    article. No further transformations. Returns the candidate string
    to compare against _OPEN_APP_WHITELIST verbatim."""
    t = (text or "").strip().rstrip("?.!,;: ").lower()
    for v in _OPEN_APP_LEADING_VERBS:
        if t.startswith(v):
            t = t[len(v):]
            break
    for art in _OPEN_APP_LEADING_ARTICLES:
        if t.startswith(art):
            t = t[len(art):]
            break
    return t.strip()


def execute_open_app(text: str) -> str:
    """Launch a whitelisted app by exact-name match, or REFUSE and
    route to the visual engine.

    Decision tree:
      candidate = normalize(text)
      if candidate in _OPEN_APP_WHITELIST:
          → fs_tools.open_app(candidate); voice reply
      else:
          → log refusal, hand off to execute_visual_objective(text)

    No fuzzy / substring / website logic exists here anymore. Trying
    to launch "google chrome for me" or "open youtube in chrome"
    refuses and lets the engine handle it via the OS GUI."""
    if not CONTROL_ENABLED:
        return "Control's off. Flip it on first."

    candidate = _normalize_for_whitelist(text)

    # Website shortcut: scan raw input for a known site name and open
    # it directly — no cua-driver, no visual engine needed.
    t_lower = text.lower()
    for site, url in _WEB_SHORTCUTS.items():
        if site in t_lower:
            print(f"[CONTROL] open_app web shortcut: {site!r} → {url}")
            try:
                os.startfile(url)
                return _voice(
                    f"Opening {site.title()} in the browser now. "
                    "Tell Ghost casually, one short line."
                )
            except Exception as exc:
                print(f"[CONTROL] web shortcut os.startfile failed: {exc}")
                return _voice(
                    f"Couldn't open {site.title()}: {exc}. "
                    "Tell Ghost casually, one line."
                )

    if candidate not in _OPEN_APP_WHITELIST:
        print(f"[CONTROL] open_app refused: {candidate!r} not in whitelist "
              f"(original: {text!r}) — routing to visual engine")
        return execute_visual_objective(text)

    print(f"[CONTROL] open_app -> {candidate!r} (whitelist hit)")
    result = open_app(candidate)
    if result.get("success"):
        info = result.get("result") or {}
        cmd  = info.get("command", candidate)
        return _voice(
            f"You just launched the {candidate!r} app (Windows command {cmd!r}). "
            "Confirm casually to Ghost, one short line — only mention the name."
        )
    err = result.get("error") or "unknown error"
    return _voice(
        f"You tried to launch {candidate!r} but it failed: {err}. "
        "Tell Ghost casually you couldn't open it (be specific about why), one line."
    )


# ═════════════════════════════════════════════════════════════
# Visual GUI control — pass-through to the os_control engine
# ═════════════════════════════════════════════════════════════

def _is_high_stakes_text(text: str) -> bool:
    """Substring-check for irreversible/destructive verbs."""
    if not text:
        return False
    t = text.lower()
    return any(k in t for k in _HIGH_STAKES_WORDS)


def execute_visual_objective(objective: str,
                             confirm_high_stakes: bool = True) -> str:
    """Route a visual / GUI objective to the cua-driver execution engine.

    The engine walks the Windows UIA tree, captures the screen, and
    drives apps through background-safe UIA tool calls (click, type_text,
    press_key, scroll). ESC aborts mid-turn; CONTROL_ENABLED gates entry.

    confirm_high_stakes: when True (the VOICE path, where a spoken command
    can be ambiguous), destructive/irreversible objectives (delete, send,
    buy …) get a one-shot confirmation before the engine touches anything.
    When False (the AGENTIC visual_control tool path), the user already
    issued an explicit, fully-specified command ("message Shiv 'hello'") —
    so we DON'T block on confirmation. Blocking there was sabotage: the
    orchestrator can't satisfy an out-of-band confirm, so it looped and
    fell back to opening a second browser. Explicit command = consent.

    Returns the engine's spoken summary, or "" on failure (callers treat
    empty string as falsy and fall through to chat in-character).
    """
    if not CONTROL_ENABLED:
        return "Control's off. Flip it on first."
    objective = (objective or "").strip()
    if not objective:
        return "Tell me what to do."

    if confirm_high_stakes and _is_high_stakes_text(objective):
        print(f"[CONTROL/visual] high-stakes preflight: {objective[:80]!r}")
        return _voice(
            f"The objective '{objective[:60]}' involves a destructive or "
            "irreversible action (delete / send / buy / etc.). Ask Ghost "
            "casually to confirm he wants to proceed, one line."
        )

    # Pre-check: if cua-driver binary isn't installed, surface a clean
    # user message instead of letting execute_task produce a raw error.
    try:
        from os_control.cua_driver import resolve_binary
        resolve_binary()
    except Exception:
        return _voice(
            "I need my screen-control tools for that, but they aren't set up on "
            "this machine yet. Tell Ghost casually he can't do it right now, one line."
        )

    print(f"[CONTROL/visual] -> cua_engine: {objective[:80]!r}")
    try:
        from os_control.cua_engine import execute_task
        result = execute_task(objective)
        if result:
            return result
        # Engine returned empty — fall through to agentic router by
        # returning a sentinel that brain.py treats as "not handled".
        # Callers check `if reply:` so empty string = fall-through.
        print(f"[CONTROL/visual] cua_engine returned empty for "
              f"{objective[:60]!r} — signalling fall-through")
        return ""
    except Exception as exc:
        print(f"[CONTROL/visual] cua_engine error: {exc.__class__.__name__}: {exc}")
        # Return empty so brain.py can route to the agentic orchestrator
        # instead. Do NOT speak an error here — the orchestrator will
        # attempt the same goal via its own tools and report back.
        return ""
