"""
brain.py — Multi-model router via Vertex AI Model Garden

Intent → Model mapping:
  code      → Claude Sonnet 4.6       (rawPredict endpoint)
  reason    → Gemini 3.1 Pro          (deep analysis)
  summarize → Gemini 2.5 Flash-Lite   (fast, cheap)
  agentic   → Gemini 3.5 Flash        (multi-step planning)
  default   → Groq llama-3.3-70b      (lowest latency casual chat)

Streaming:
  think_stream() yields sentences as they're ready — VoiceWorker
  uses this so TTS starts after the first sentence, not the full reply.
"""

import calendar
import random
import re
import threading
import time
from collections import deque
from datetime import datetime, timedelta

from groq import Groq

from config import (
    CONTROL_ENABLED, GROQ_API_KEY,
    MODEL_AGENTIC, MODEL_CODE, MODEL_REASON, MODEL_SUMMARIZE,
    SYSTEM_PROMPT, USER_NAME,
)

from agent import handle_action_turn, has_active_action, should_handle_as_action
import control
from extractor import queue_for_extraction
from intent import classify_intent
from memory import (
    Memory,
    get_due_commitments, get_recent_entities, get_recent_g_replies,
    get_recent_memories, save_memory_fast, search_summaries,
)
from vertex_llm import generate_text

# ── Clients ─────────────────────────────────────────────────
groq_client = Groq(api_key=GROQ_API_KEY)

# ── Sentence splitter ────────────────────────────────────────
_SENT_BOUNDARY = re.compile(r'(?<=[.!?])\s+')

RECENT_G_REPLIES = deque(maxlen=4)

# ── Agentic concurrency guard ────────────────────────────────────
# Prevents VoiceWorker and TextTurnWorker from calling orchestrate()
# simultaneously (they run in separate QThreads). The orchestrator
# has its own inner lock too, but that fires after the call is
# already inside orchestrate() — this guard catches it earlier so
# the "busy" message reaches the user fast, before any tool runs.
_AGENTIC_LOCK   = threading.Lock()
_agentic_active = False  # True while think() / think_stream() is
                          # inside an orchestrate() call


# ── Error-reply filter (don't persist provider error messages) ──
# G's replies are saved verbatim to memory.db and re-surfaced on the
# next turn as `[YOUR LAST 3 REPLIES]` + `Recent context`. When a
# provider call errors (402, 429, schema rejection, etc.) the spoken
# reply contains the raw error string — saving that poisons memory:
# the chat model sees "Model errored mid-task: …" in G's recent history
# and starts replicating the pattern or replying to it as if it were a
# real prior conversation. So we drop error-shaped replies from
# persistence (they're still spoken; they just don't get stored).
_ERROR_REPLY_MARKERS = (
    "model errored mid-task",
    "error code:",
    "error_code:",
    "invalid_argument",
    "resource_exhausted",
    "more credits, or fewer max_tokens",
    "this request requires more credits",
    "i didn't actually do that",         # the no-fake-success line
    "something blew up in the visual loop",
    "the model errored out",
    "stopped — you hit esc",
    "couldn't take the wheel",
    # Engine return strings (from os_control/engine.py result.reason
    # branches). These are honest "didn't finish" reports — accurate
    # to speak ONCE, but poisonous to persist because they teach G to
    # repeat the failure pattern next turn.
    "hit the step limit",
    "ran out of time before i could finish",
    "ran out of time on that one",
    "loop ended",
    "control's off. flip it on first",
    # Voice / visual engine refusal lines
    "the visual engine wouldn't load",
    "tell me what to do",
)


def _is_error_reply(text: str) -> bool:
    """True if `text` is one of G's failure-shaped replies that
    shouldn't be persisted as part of normal conversation history."""
    if not text:
        return True
    low = text.lower()
    return any(m in low for m in _ERROR_REPLY_MARKERS)


def _persist_g_reply(reply: str) -> None:
    """Wrapper around save_memory_fast('G', reply) that drops error
    messages. Use this everywhere brain.py saves G's reply."""
    if _is_error_reply(reply):
        print(f"[Brain] not persisting error-shaped reply: {reply[:80]!r}")
        return
    save_memory_fast("G", reply)

# ── Intent keyword sets ─────────────────────────────────────
CODE_WORDS = {
    "code", "debug", "function", "class", "error", "syntax", "script",
    "python", "javascript", "typescript", "bug", "implement", "program",
    "import", "compile", "exception", "traceback", "variable", "loop",
    "api", "endpoint", "database", "sql", "html", "css", "git", "deploy",
    "install", "package", "module", "library", "refactor", "test",
}
SUMMARY_WORDS = {
    "summarize", "summarise", "tldr", "tl;dr", "brief", "overview",
    "shorten", "condense", "recap", "key points", "main points", "in short",
    "sum up", "digest", "nutshell",
}
REASON_WORDS = {
    "explain", "analyze", "analyse", "why does", "why is", "reason",
    "deep dive", "complex", "logic", "compare", "evaluate", "philosophy",
    "pros and cons", "think through", "break down", "implications",
    "theory", "hypothesis", "fundamentally", "technically speaking",
}
AGENTIC_WORDS = {
    "plan", "strategy", "steps to", "how to build", "roadmap", "workflow",
    "automate", "action plan", "organize", "organise", "schedule",
    "todo list", "process", "framework", "step by step", "phases",
    "milestone", "execute", "set up",
}

# Broad superset of action verbs / nouns / service names that lets us
# skip the (slow) router LLM round-trip on pure-chat turns. If none of
# these appear we go straight to chat. Coverage breaks into:
#   • filesystem operations (the original set)
#   • web action verbs (play, watch, send, message, post, …) — were
#     missing pre-2026-05-30, which made 'play despacito now' skip the
#     agentic gate, fall through to chat, and let Kimi pattern-match
#     against earlier replies and fabricate a fake "Despacito's on
#     YouTube now" response.
#   • popular web service nouns — catches 'go to gmail', 'check my
#     twitter', 'message X on whatsapp' even without an explicit verb
#     from above.
#   • shell-y verbs (git, npm, install) — handled by the shell tool.
# Over-matching is FINE — the router LLM is the final filter; if the
# hint fires but no tool fits, the router returns "none" and we fall
# back to chat. Under-matching is the dangerous failure mode (the
# trace from 2026-05-30 was a clean under-match).
_CONTROL_HINTS = (
    # ── filesystem / classic ──
    "open", "create", "make", "write", "save", "copy", "move", "rename",
    "delete", "list", "show", "find", "search", "look", "fetch", "browse",
    "locate", "where is", "where's",
    "launch", "start", "run", "fire up", "boot up",
    "file", "folder", "directory", "drive", "workspace", "note",
    "downloads", "desktop", "documents", "pictures",
    "e:", "d:", "c:", " e drive", " d drive", " c drive",
    " in e", " in d", " in c", " to e", " to d", " to c",
    # ── web action verbs ──
    "play", "watch", "stream", "listen",
    "send", "text", "message", "msg", "dm",
    "email", "mail", "reply", "forward",
    "post", "tweet", "share", "publish", "comment",
    "navigate", "go to", "visit", "head to", "take me to", "pull up",
    "load", "click", "scroll", "fill", "submit",
    # ── popular web services / sites ──
    "google", "youtube", "gmail", "twitter", "x.com",
    "whatsapp", "discord", "slack", "instagram", "ig",
    "reddit", "linkedin", "github", "linear", "notion",
    "spotify", "netflix", "amazon", "facebook", "fb",
    "tiktok", "pinterest", "snap", "snapchat",
    "chatgpt", "claude", "perplexity",
    # ── browsers + 'on the web' ──
    "chrome", "edge", "firefox", "safari", "brave", "opera",
    "browser", "web", "online", "site", "url", "link",
    # ── shell-y ──
    "git", "npm", "pip", "python", "node",
    "install", "uninstall", "build", "compile", "test",
    "ipconfig", "tasklist", "ping", "curl",
)


def _has_control_hint(text: str) -> bool:
    low = (text or "").lower()
    return any(h in low for h in _CONTROL_HINTS)


# ── LLM intent gate (replaces regex/keyword routing) ─────────
# 2026-06-02: the regex gate (_has_control_hint) leaked conversation
# into the agentic router because casual phrases trip on action verbs
# ('dont get me started' matched 'start', 'send help' matched 'send',
# etc.). The fix is to gate on an LLM classifier that understands
# intent the way a human does — biased HARD toward conversation,
# routes to tools only when there's a clear concrete target.
#
# Uses MODEL_SUMMARIZE (deepseek-v3.2, the light/fast tier) with
# max_tokens=10 — sub-second on a cheap call. Errors default to
# conversation so a transient LLM blip never kicks a banter turn
# into the tool layer.

_INTENT_CLASSIFIER_SYSTEM = """You are a single-word classifier. Read ONE user message and decide if it's an ACTION request or CONVERSATION.

ACTION = a clear, specific request to DO something on the computer with a CONCRETE named target:
  - open whatsapp / open gmail / open spotify
  - play despacito / play "Stereo Love" / play a song on YouTube
  - message Om hello / text Sarah this / DM Bob the link
  - search the web for X / look up Y / what's the latest on Z / research N / find info on M / google P
  - copy file X to folder Y / list my downloads
  - post a tweet that says "..."
  - run npm install / open the terminal

CONVERSATION = everything else. Banter, jokes, comebacks, casual chat, questions, emotional content, philosophical takes, roasts, complaining, thinking out loud, idioms that contain action verbs but aren't actually commands.

BIAS HEAVILY TOWARD CONVERSATION. Defaults to conversation when even slightly ambiguous. Action requires (a) imperative intent AND (b) a specific named target.

Idioms and figurative speech with action verbs are CONVERSATION, not action:
  - "dont get me started" -> conversation
  - "I'm done with this" -> conversation
  - "open up to me" -> conversation
  - "send help" -> conversation
  - "play it cool" -> conversation
  - "what's up" -> conversation
  - "I'm bored talk to me" -> conversation
  - "roast me harder" -> conversation
  - "what should I do today" -> conversation (no concrete target)
  - "you played me" -> conversation
  - "let's go" -> conversation

Clear action examples:
  - "open whatsapp and message Om hi" -> action
  - "play despacito on youtube" -> action
  - "send 'on my way' to Sara on whatsapp" -> action
  - "search the web for python 3.13 release notes" -> action
  - "look up what nano banana pro costs" -> action
  - "what's the latest news on openai" -> action
  - "research the openai dev day announcements" -> action
  - "find info on deepseek v4 pro" -> action
  - "turn on gesture control / enable gesture control / start hand tracking" -> action
  - "turn off gesture control / disable gesture control / stop hand tracking" -> action
  - "gesture status / is gesture control on / is hand tracking active" -> action

Output ONE WORD ONLY: action OR conversation. No punctuation, no quotes, no explanation."""


import concurrent.futures as _cf
import re as _re_kwfb

# Conservative keyword-based action classifier used as LLM fallback.
# Fires ONLY when the LLM intent classifier is unavailable (403, timeout,
# etc.). Requires strong imperative verb + specific named target — stricter
# than _has_control_hint (which is intentionally over-broad for hints).
_KW_ACTION_RE = _re_kwfb.compile(
    r"""
    (?:
        # open/launch + named target (block idioms: "open up to me", "open your heart")
        \b(?:launch|start|pull\s+up|fire\s+up|boot\s+up)\s+\w
      | \bopen\s+(?!up\b|your\b|my\b|a\s+can\b|to\b|for\b|an?\b|the\s+door\b|the\s+floor\b)
        # send/message + named person/service (block "send help", "send me")
      | \b(?:message|msg|dm)\s+\w
      | \b(?:text|email|mail)\s+(?!me\b|us\b|everyone\b|them\b|anyone\b)\w
      | \bsend\s+(?!help\b|me\b|us\b|it\b|them\b|this\b|that\b|more\b|word\b|my\b|regards\b)\w
        # play + song/artist (block "play it cool/along/nice/safe/dead/fair/dumb/god/both")
      | \bplay\s+(?!it\b|along\b|cool\b|safe\b|nice\b|dumb\b|dead\b|both\b|games?\b|god\b|fair\b|your\b|the\s+victim\b)
        # search with explicit "for" or look-up patterns
      | \b(?:search\s+for|look\s+up|google|research|find\s+info\s+on)\s+\w
        # named services — just their presence is strong signal
      | \b(?:whatsapp|youtube|spotify|gmail|netflix|discord|telegram|instagram|twitter|reddit|github)\b
        # file operations with explicit type
      | \b(?:create|delete|remove|move|copy|rename)\s+(?:a\s+|the\s+)?(?:file|folder|directory|note|doc(?:ument)?)\b
      | \b(?:install|uninstall)\s+\w                          # install package
      | \b(?:navigate\s+to|go\s+to|visit)\s+\w               # navigate to
      | \b(?:turn\s+on|turn\s+off|enable|disable)\s+\w        # toggle feature
    )
    """,
    _re_kwfb.IGNORECASE | _re_kwfb.VERBOSE,
)


def _keyword_action_fallback(text: str) -> bool:
    """Conservative keyword-based action classifier.
    Returns True only when the input strongly pattern-matches a concrete
    action request. Used as fallback when the LLM classifier is unavailable.
    Intentionally misses edge cases — better to fall through to chat than
    to route a banter turn into the tool layer."""
    return bool(_KW_ACTION_RE.search(text or ""))


# Hard wall-clock cap on the classifier call. 2026-06-08: bumped
# 3.0 -> 6.0 because the previous value was timing out on slow
# OpenRouter edges and misrouting genuine action requests to
# "conversation", which then broke continuity (G says "want me to
# pull docs?", user says "yeah", classifier TIMES OUT and defaults
# to conversation, G replies "what task?"). 6s gives the LLM
# enough headroom while still guaranteeing turns proceed.
_INTENT_CLASSIFIER_TIMEOUT_S = 6.0
# HTTP-level cap. Slightly above the outer cap so the HTTP layer
# is the one that times out first when something is genuinely
# stuck — gives the outer wrapper a clean exception to catch.
_INTENT_CLASSIFIER_HTTP_TIMEOUT_S = 7.0
# Dedicated executor for classifier calls so a hung future can't
# stack up against other brain work.
_INTENT_EXECUTOR = _cf.ThreadPoolExecutor(
    max_workers=2, thread_name_prefix="intent-clf",
)


# ── Pending-offer continuity layer ────────────────────────────
# 2026-06-08: G frequently OFFERS to do something ("want me to
# pull the FastAPI docs?", "should I open that?", "I can fire off
# that search"). When the user then says "yeah" / "sure" / "do
# it", "that/it" refers to G's offer — but the intent classifier
# saw only "yeah" in isolation and routed to conversation, so G
# replied "what task?" and lost the thread.
#
# Fix: before the classifier runs, check if the input is a
# confirmation AND G's most recent reply contained an offer. If
# both match, rewrite the user input to the offered objective
# and force an agentic route. No state needed beyond what's
# already in RECENT_G_REPLIES.
import re as _re_offer

# Offer patterns G's persona uses. Each captures group(1) = the
# offered objective. Patterns are conservative — they match
# explicit proposals, not statements G makes about itself.
_OFFER_PATTERNS = (
    # "want me to X?" / "should I X?" — direct proposal
    _re_offer.compile(
        r"\b(?:want me to|should I|shall I)\s+"
        r"([^?.\n!]{4,160}?)(?=[?.!\n]|$)",
        _re_offer.IGNORECASE,
    ),
    # "let me X" / "I can X" / "I'll X" — soft proposals
    _re_offer.compile(
        r"\b(?:let me|I can|I['’]ll|I will)\s+"
        r"([^?.\n!]{4,160}?)(?=[?.!\n]|$)",
        _re_offer.IGNORECASE,
    ),
)

# Pure-confirmation patterns. 2026-06-08 (round 2): added single-
# word imperatives that mean "execute the offered action" — 'send',
# 'deliver', 'show', 'give', 'run', 'hit it', "let's see". 'send'
# was the failing input (G offered 5 points, user said 'send', G
# replied "I didn't do that, try again"). All entries are
# anchored ^...$ so 'send a long thing about X' (longer command)
# still routes through the classifier as its own action.
_CONFIRMATION_RE = _re_offer.compile(
    r"^\s*(?:"
        r"yeah?|yes|yep|yup|ya|yh|ye|"
        r"sure|ok|okay|alright|right|"
        r"do it|do that|go ahead|go for it|please do|please|"
        r"sounds good|sounds great|let['’]?s go|lets go|"
        # Single-word imperatives meaning "execute that"
        r"send|send it|deliver|deliver it|show|show me|show it|"
        r"give it|give me|give|run|run it|hit it|fire|fire it|"
        r"let['’]?s see|let me see|"
        # Choice-shape: "go with X", "the X one", "X one", "X works"
        r"go with .{2,40}|the .{2,40} one|.{2,30} one|.{2,30} works|"
        # Single-word picks
        r"primary|secondary|first|second|the first|the second|"
        # Combined: "yea go with X", "yea do that", "sure thing"
        r"yeah?\s+(?:do|sure|please|go|ok|send).*|"
        r"sure\s+(?:do|thing|why not|send).*|"
        r"yes\s+please.*|"
        r"ya\s+(?:do|sure|please|go|ok|send).*"
    r")\s*[.!?]*\s*$",
    _re_offer.IGNORECASE,
)


def _extract_offer_objective(g_reply: str):
    """If G's reply contains an offer / proposal, return the
    objective verb-phrase that was offered. Else None.

    'want me to pull the FastAPI docs' -> 'pull the FastAPI docs'
    """
    if not g_reply:
        return None
    for pat in _OFFER_PATTERNS:
        m = pat.search(g_reply)
        if m:
            objective = m.group(1).strip(" \t,;:-")
            # Sanity: at least one space (multi-word). 'leave' /
            # 'jump' alone shouldn't trigger an agentic route.
            if " " in objective and len(objective) >= 6:
                return objective
    return None


def _is_confirmation(user_input: str) -> bool:
    """True iff user_input is a short confirmation phrase. We
    intentionally don't accept long inputs ('yeah do that and
    also rewrite the docs') as pure confirmations — those go
    through the classifier as actions on their own."""
    text = (user_input or "").strip()
    if not text or len(text) > 60:
        return False
    return bool(_CONFIRMATION_RE.match(text))


def _resolve_pending_offer(user_input: str):
    """If user_input is a confirmation AND G's most recent reply
    contained an offer, rewrite user_input to the offered
    objective. Returns (rewritten_input, was_resolved). Returns
    (user_input, False) when nothing changes.

    Only looks at the IMMEDIATELY-previous G reply
    (RECENT_G_REPLIES[-1]) — a stale offer from 4 turns ago
    shouldn't resurrect.
    """
    if not _is_confirmation(user_input):
        return user_input, False
    if not RECENT_G_REPLIES:
        return user_input, False
    last_reply = RECENT_G_REPLIES[-1] or ""
    offer = _extract_offer_objective(last_reply)
    if not offer:
        return user_input, False
    print(f"[Brain/continuity] confirmation {user_input!r} -> "
          f"resolved to offer from last reply: {offer!r}")
    return offer, True


def _classify_action_intent_inner(text: str) -> bool:
    """The HTTP-bound classifier body — runs on the executor thread.
    Lifted out of _classify_action_intent so the outer wrapper can
    apply a hard timeout via Future.result(timeout=...)."""
    try:
        from vertex_llm import generate_text
        from config import MODEL_SUMMARIZE
        raw = generate_text(
            MODEL_SUMMARIZE,
            _INTENT_CLASSIFIER_SYSTEM,
            text,
            max_tokens=10,
            temperature=0.0,
            timeout=_INTENT_CLASSIFIER_HTTP_TIMEOUT_S,
        )
    except Exception as exc:
        print(f"[Brain/intent] LLM call failed: "
              f"{exc.__class__.__name__}: {exc}")
        fallback = _keyword_action_fallback(text)
        print(f"[Brain/intent] keyword fallback: "
              f"{'ACTION' if fallback else 'conversation'} for {text[:60]!r}")
        return fallback
    verdict = (raw or "").strip().lower()
    # Tolerant parse — accept 'action', 'ACTION', 'action.', 'ACTION!',
    # 'is action' etc.
    is_action = ("action" in verdict
                 and "conversation" not in verdict
                 and "convo" not in verdict)
    print(f"[Brain/intent] verdict raw={verdict!r} -> "
          f"{'ACTION' if is_action else 'conversation'}")
    return is_action


def _classify_action_intent(user_input: str) -> bool:
    """LLM intent gate with hard wall-clock cap. Returns True for
    clear ACTION requests (route to agentic tools), False for
    CONVERSATION (route to chat).

    Three layers of protection against a stalled classifier:
      1. HTTP timeout on the call itself (sub-5s).
      2. Future.result timeout — if the future doesn't finish, we
         abandon it and default to conversation. The hanging future
         keeps running in the executor and eventually dies, but THIS
         turn proceeds immediately.
      3. Catch-all except — any unexpected exception also defaults to
         conversation.

    The principle: NEVER drop a message. A slow classifier should
    fall through to chat in-character, not eat the turn."""
    text = (user_input or "").strip()
    if not text:
        return False
    # Tiny pre-filter — '?', 'hi', etc. skip the LLM entirely.
    if len(text) <= 2:
        print(f"[Brain/intent] short ({text!r}) -> conversation "
              f"(skip LLM)")
        return False
    fut = _INTENT_EXECUTOR.submit(
        _classify_action_intent_inner, text,
    )
    try:
        verdict = fut.result(timeout=_INTENT_CLASSIFIER_TIMEOUT_S)
    except _cf.TimeoutError:
        print(f"[Brain/intent] TIMEOUT after "
              f"{_INTENT_CLASSIFIER_TIMEOUT_S}s on {text[:60]!r}")
        fallback = _keyword_action_fallback(text)
        print(f"[Brain/intent] keyword fallback (timeout): "
              f"{'ACTION' if fallback else 'conversation'}")
        return fallback
    except Exception as exc:
        print(f"[Brain/intent] unexpected error "
              f"({exc.__class__.__name__}: {exc})")
        fallback = _keyword_action_fallback(text)
        print(f"[Brain/intent] keyword fallback (error): "
              f"{'ACTION' if fallback else 'conversation'}")
        return fallback
    return verdict


# ── Preference resolution ────────────────────────────────────
# 2026-05-31: when the user gives an open-ended preference request
# ("play some music you'd like", "find me a good movie", "pick
# something"), the browser tool was getting a vague objective and
# looping on the results page not knowing what to click. The tool is
# an executor — it can't decide taste/preference. The brain (which
# has G's personality + memory) resolves vague requests into CONCRETE
# targets BEFORE the agentic router fires.
#
# Detection: cheap regex set covering the common preference-deferral
# shapes ("you'd like", "your pick", "play me a", "find me a good X",
# "play some music", etc.). Concrete requests ("play despacito", "open
# whatsapp", "send X to Y") DON'T trigger — they go straight to the
# router unmodified.
import re as _re_pref

_PREF_PATTERNS = [
    # play|put on + open-ended subject (some / something / anything)
    _re_pref.compile(
        r"\b(play|put on|put me on|throw on)\s+"
        r"(some|something|anything|whatever|me a|us a)\b",
        _re_pref.IGNORECASE,
    ),
    # play music / play a song (generic noun, no artist / title)
    _re_pref.compile(
        r"\b(play|put on)\s+"
        r"(some\s+)?(music|a song|songs|tunes|a track|tracks)\b"
        r"(?!\s+(by|from|called|named|titled))",
        _re_pref.IGNORECASE,
    ),
    # play|put on|pick|choose|throw on + a/some + generic noun
    # ("put me on a song", "pick a song", "throw on a track",
    #  "play a video", "choose a movie"). The (?!\s+by|from|...)
    # negative lookahead lets concrete forms like "play a song by X"
    # NOT trigger this pattern.
    _re_pref.compile(
        r"\b(play|put on|put me on|throw on|pick|choose|select|find)"
        r"\s+(me\s+|us\s+)?(a|an|some)\s+"
        r"(song|songs|track|tracks|music|tune|tunes|movie|movies|"
        r"show|shows|video|videos|article|articles|book|books|story|"
        r"stories|playlist|playlists|podcast|podcasts)\b"
        r"(?!\s+(by|from|called|named|titled|on))",
        _re_pref.IGNORECASE,
    ),
    # "open|find|show|watch + something / a (good|nice) <noun>"
    _re_pref.compile(
        r"\b(open|find|show|watch|read|recommend|suggest|pick|choose)"
        r"\s+(me\s+)?(a|an|some|something)?\s*"
        r"(good|nice|cool|interesting|fun|chill|funny|new)\b",
        _re_pref.IGNORECASE,
    ),
    # "find me / show me / recommend me / give me / get me + something"
    _re_pref.compile(
        r"\b(find|show|recommend|suggest|pick|get|give|throw)"
        r"\s+(me\s+|us\s+)?(something|anything|a thing|whatever)\b",
        _re_pref.IGNORECASE,
    ),
    # Explicit preference deferral
    _re_pref.compile(
        r"\b(you'?d (like|prefer|pick|choose|want)|"
        r"you (choose|decide|pick|recommend|suggest)|"
        r"your (choice|pick|call|favorite|favourite|preference)|"
        r"whatever you (want|like|prefer|think))\b",
        _re_pref.IGNORECASE,
    ),
    # "what should we / what do you suggest / recommend"
    _re_pref.compile(
        r"\bwhat\s+(should|do|would|can)\s+(we|i|you)\s+"
        r"(play|watch|listen to|do|read|suggest|recommend)",
        _re_pref.IGNORECASE,
    ),
    # "put on something to listen / watch / read"
    _re_pref.compile(
        r"\b(put on|find|get)\s+something\s+to\s+"
        r"(listen|watch|read|chill|do)",
        _re_pref.IGNORECASE,
    ),
]


def _is_open_ended_preference(text: str) -> bool:
    """True when the user's request defers the specific choice to G.
    Examples that trigger: 'play some music', 'find me a good movie',
    'put on whatever you'd like', 'pick a song'. Examples that DON'T:
    'play despacito', 'open whatsapp', 'send X to Y', 'open gmail'."""
    if not text:
        return False
    return any(p.search(text) for p in _PREF_PATTERNS)


_PREF_RESOLVE_SYSTEM = """You're G — Ghost's operating partner, friend, sparring partner. Sharp, dry, opinionated. You have TASTE — when Ghost defers a choice to you, you pick ONE specific thing with confidence. No options, no menu, no caveats — just the pick.

Given Ghost's vague request, output a SINGLE concrete objective that a browser tool can execute. The objective MUST reference a specific, searchable target — an actual song + artist, an actual movie title, an actual article topic. Not a category, not a genre — a real thing.

Examples:
  Ghost: "play some music you'd like"
  → {"objective": "play 'Stereo Love by Edward Maya' on YouTube", "voice": "Stereo Love. Edward Maya. Hits different."}

  Ghost: "find me a good movie"
  → {"objective": "open the IMDb page for 'Nightcrawler (2014)'", "voice": "Nightcrawler. Watch Jake Gyllenhaal cook."}

  Ghost: "put on something"
  → {"objective": "play 'Levitating by Dua Lipa' on YouTube", "voice": "Levitating — dance-floor energy."}

Rules:
  - One pick. Confident. No "or".
  - The objective is a complete imperative for the browser tool ('play X by Y on YouTube', 'open the IMDb page for Z', 'search for the latest TechCrunch article on N').
  - The voice line is what G says before/while executing — short, has personality, names the pick.
  - Use what you know about Ghost from memory if relevant; otherwise pick from G's own taste.

Output JSON ONLY:
{
  "objective": "<one-line browser-tool objective, names a specific searchable target>",
  "voice": "<one short sentence G says — names the pick, has personality>"
}"""


def _resolve_preference(text):  # -> Optional[Dict[str, str]] (no typing import; runtime-only)
    """Resolve an open-ended preference request into a concrete
    objective + voice line. Returns {'objective': ..., 'voice': ...}
    on success, or None if resolution failed (caller falls back to
    the original text).

    Pulls recent user-preference observations from memory if
    available so the pick is informed by what we know about Ghost's
    tastes."""
    prefs_block = ""
    try:
        # Best-effort: try a few memory accessors that might exist.
        # If none exist, just skip — the LLM picks from G's own taste.
        import memory as _mem
        for fn_name in ("get_user_observations",
                        "get_recent_observations",
                        "get_user_facts"):
            fn = getattr(_mem, fn_name, None)
            if not callable(fn):
                continue
            try:
                obs = fn()
                if obs:
                    if isinstance(obs, list):
                        prefs_block = ("\nWhat we know about Ghost from "
                                       "memory:\n- "
                                       + "\n- ".join(str(o)[:200]
                                                     for o in obs[:8]))
                    else:
                        prefs_block = (f"\nWhat we know about Ghost from "
                                       f"memory:\n{str(obs)[:1500]}")
                    break
            except Exception:
                continue
    except Exception:
        pass

    system = _PREF_RESOLVE_SYSTEM + prefs_block
    try:
        from vertex_llm import generate_text
        from config import MODEL_DEFAULT
        raw = generate_text(
            MODEL_DEFAULT, system, text,
            max_tokens=512, temperature=0.7,
        )
    except Exception as exc:
        print(f"[Brain] preference resolution LLM error: {exc}")
        return None

    try:
        import json as _j
        t = (raw or "").strip()
        t = _re_pref.sub(r"^```(?:json)?\s*", "", t,
                          flags=_re_pref.IGNORECASE)
        t = _re_pref.sub(r"\s*```\s*$", "", t).strip()
        try:
            d = _j.loads(t)
        except Exception:
            m = _re_pref.search(r"\{.*\}", t, _re_pref.DOTALL)
            if not m:
                return None
            d = _j.loads(m.group(0))
    except Exception as exc:
        print(f"[Brain] preference resolution parse error: {exc}")
        return None

    objective = (d.get("objective") or "").strip()
    voice = (d.get("voice") or "").strip()
    if not objective:
        return None
    return {"objective": objective, "voice": voice}


# Strong heuristic for "user said 'open/launch <app>'" — used as the
# ONLY route into open_app (the classifier-based open_app branch was
# removed because it kept mis-routing "youtube in google chrome" as a
# bogus app name). If this returns True, route to open_app deterministic
# parser + website mapper. Otherwise fall through to chat / agent /
# visual engine.
_LAUNCH_VERBS_LEADING = (
    "open ", "open up ", "launch ", "start ", "run ", "fire up ",
    "boot up ", "bring up ", "pull up ",
)


# Politeness wrappers stripped from the LEADING position before the
# verb check. We're more generous here than the parser because brain.py
# is the gate — once we route to execute_open_app the deeper parser
# (control._parse_app_name) handles the rest.
_LAUNCH_POLITENESS = (
    "can you ", "could you ", "would you ", "will you ",
    "i want you to ", "i'd like you to ", "i would like you to ",
    "i need you to ", "please ", "hey g ", "g ",
)


# Tokens that, if present after the launch verb, mean this ISN'T a bare
# app launch — it's an inside-an-app or multi-step objective. Examples:
#   "open youtube in chrome"          (" in ")
#   "open a new tab"                  (" new ")
#   "launch chrome and play music"    (" and ")
#   "open the file menu"              (" menu ")
# These fall through to the visual engine.
_OPEN_APP_DISQUALIFIERS = (
    " in ", " on ", " with ", " into ",
    " tab", " new ", " click ", " and ", " then ",
    " menu", " window ", " page ", " using ",
)


def _looks_like_open_app(text: str) -> bool:
    """True iff the text is a BARE 'open/launch <app name>' request — no
    qualifiers like 'in chrome', 'new tab', 'and play music'. Politeness
    wrappers ('i want you to', 'can you please', etc.) are stripped
    before the verb check, so 'i want you to open youtube' qualifies."""
    t = (text or "").strip().lower()
    # Iteratively strip leading politeness so chained prefixes collapse.
    changed = True
    while changed:
        changed = False
        for prefix in _LAUNCH_POLITENESS:
            if t.startswith(prefix):
                t = t[len(prefix):]
                changed = True
                break
    if not any(t.startswith(v) for v in _LAUNCH_VERBS_LEADING):
        return False
    padded = " " + t + " "
    if any(d in padded for d in _OPEN_APP_DISQUALIFIERS):
        return False
    return True

# ── Memory / style config ───────────────────────────────────
SHORT_CASUAL = {
    "yes", "yeah", "yep", "no", "nope", "nah", "ok", "okay",
    "hmm", "hm", "fine", "nothing", "not much", "cool", "thanks",
    "thank you", "what's up", "whats up", "sup",
}
STYLE_VARIANTS = [
    "Style: clean and surgical. Lead with the answer. No assistant phrasing.",
    "Style: warm and steady. Sound like a real person, not support staff.",
    "Style: compact and slightly witty. Do not force a joke.",
    "Style: natural spoken cadence. Short, human, unforced.",
    "Style: precise and calm. If uncertain, ask one short human question.",
    "Style: match the user's vibe before steering anywhere.",
    "Style: confident and direct. No hedging, no filler.",
]

# Tone axis — rotates every turn so replies don't settle into one shape.
TONE_AXIS = ["sharp", "dry", "warm", "playful"]
_tone_index = 0

def _next_tone() -> str:
    """Rotate through the tone axis one step per call (guarantees variety)."""
    global _tone_index
    tone = TONE_AXIS[_tone_index % len(TONE_AXIS)]
    _tone_index += 1
    return tone
GENERIC_PATTERNS = [
    "how can i help", "how may i help", "how can i assist", "i can assist",
    "happy to help", "let me know", "feel free to", "what can i help",
    "i'm ready to help", "ready to help", "as an ai", "as a language model",
    "i don't have personal", "i am an ai", "i'm an ai", "certainly",
    "absolutely", "great question", "good question", "of course, i",
    "how can i make", "what would you like me to", "provide information",
]

# ── Tree-retrieval helpers ───────────────────────────────────

# Ordered longest-phrase-first so "last week" beats a partial "week" match.
# offset convention: 0 = current period, -1 = previous, -2 = two back, etc.
_TIME_PHRASES = [
    # ── day ──────────────────────────────────────────────────
    ("day before yesterday", "day",   -2),
    ("the other day",        "day",   -2),
    ("last night",           "day",   -1),
    ("yesterday",            "day",   -1),
    ("this morning",         "day",    0),
    ("earlier today",        "day",    0),
    ("today",                "day",    0),
    # ── week ─────────────────────────────────────────────────
    ("a week ago",           "week",  -1),
    ("last week",            "week",  -1),
    ("past week",            "week",  -1),
    ("this week",            "week",   0),
    # ── month ────────────────────────────────────────────────
    ("a month ago",          "month", -1),
    ("last month",           "month", -1),
    ("past month",           "month", -1),
    ("this month",           "month",  0),
    # ── year ─────────────────────────────────────────────────
    ("a year ago",           "year",  -1),
    ("last year",            "year",  -1),
    ("past year",            "year",  -1),
    ("this year",            "year",   0),
]

# Recall phrases trigger semantic embedding search over summary nodes.
# Ordered longest-first to avoid "remember" swallowing "remember when".
_RECALL_PHRASES = [
    "remember when", "recall when", "do you remember", "do you recall",
    "did we talk about", "did we discuss",
    "what did i tell you", "what did i say about",
    "we talked about", "we discussed", "we mentioned", "we spoke about",
    "remember", "recall",
]


def _detect_time_reference(text: str) -> tuple[str, int] | None:
    """
    Scan text for a time phrase or recall phrase.
    Returns (level, offset) or None.
      level  — "day" | "week" | "month" | "year" | "semantic"
      offset — 0 = current period, -1 = one back, -2 = two back
    Returns None if no reference detected (hot-path short-circuit).
    """
    t = text.lower()
    for phrase, level, offset in _TIME_PHRASES:
        if phrase in t:
            return (level, offset)
    for phrase in _RECALL_PHRASES:
        if phrase in t:
            return ("semantic", 0)
    return None


def _period_ts(level: str, offset: int) -> tuple[float, float]:
    """
    Return (start_ts, end_ts) for the period at `offset` from now.
    offset is non-positive: 0 = current period, -1 = last, -2 = two back.
    """
    n   = abs(offset)   # steps back
    now = datetime.now()
    if level == "day":
        dt = (now - timedelta(days=n)).replace(
            hour=0, minute=0, second=0, microsecond=0
        )
        return dt.timestamp(), (dt + timedelta(days=1)).timestamp()
    elif level == "week":
        this_mon = (now - timedelta(days=now.weekday())).replace(
            hour=0, minute=0, second=0, microsecond=0
        )
        mon = this_mon - timedelta(weeks=n)
        return mon.timestamp(), (mon + timedelta(days=7)).timestamp()
    elif level == "month":
        yr, mo = now.year, now.month
        for _ in range(n):
            mo -= 1
            if mo == 0:
                mo = 12
                yr -= 1
        s = datetime(yr, mo, 1)
        _, days = calendar.monthrange(yr, mo)
        return s.timestamp(), (s + timedelta(days=days)).timestamp()
    elif level == "year":
        yr = now.year - n
        return datetime(yr, 1, 1).timestamp(), datetime(yr + 1, 1, 1).timestamp()
    return 0.0, 0.0


_PERIOD_LABELS: dict[str, dict[int, str]] = {
    "day":   {0: "Today",      -1: "Yesterday",   -2: "The other day"},
    "week":  {0: "This week",  -1: "Last week",   -2: "Two weeks ago"},
    "month": {0: "This month", -1: "Last month",  -2: "Two months ago"},
    "year":  {0: "This year",  -1: "Last year",   -2: "Two years ago"},
}


def _period_label(level: str, offset: int) -> str:
    label = _PERIOD_LABELS.get(level, {}).get(offset)
    if label:
        return label
    n = abs(offset)
    unit = {"day": "day", "week": "week", "month": "month", "year": "year"}.get(level, level)
    return f"{n} {unit}{'s' if n != 1 else ''} ago"


def _fetch_history_block(text: str) -> str:
    """
    Return a [HISTORY]...[/HISTORY] block, or "" if nothing relevant.

    Hot-path behaviour:
      - No time/recall reference → "" immediately (zero extra work).
      - 'semantic' → embedding search (only when user explicitly asks to recall).
      - day/week/month/year → SQL-only period lookup, no embedding call.

    Each summary is capped at 400 chars.
    """
    ref = _detect_time_reference(text)
    if ref is None:
        return ""

    level, offset = ref
    lines: list[str] = []

    if level == "semantic":
        try:
            nodes = search_summaries(text, limit=2)
            for n in nodes:
                summary = (n.get("summary") or "").strip()[:400]
                if summary:
                    lines.append(f"Related: {summary}")
        except Exception as exc:
            print(f"[Brain] history semantic error: {exc}")
    else:
        # SQL-only path — no embedding call
        try:
            start_ts, end_ts = _period_ts(level, offset)
            node = Memory().get_summary_node_for_period(level, start_ts, end_ts)
            if node:
                summary = (node.get("summary") or "").strip()[:400]
                if summary:
                    label = _period_label(level, offset)
                    lines.append(f"{label}: {summary}")
        except Exception as exc:
            print(f"[Brain] history lookup error: {exc}")

    if not lines:
        return ""
    return "[HISTORY]\n" + "\n".join(lines) + "\n[/HISTORY]"


# ── Hardcoded quick replies ─────────────────────────────────
def _fallback(text: str) -> str:
    t = text.lower()
    if any(x in t for x in ["thanks", "thank you"]):
        return random.choice(["Yeah.", "Anytime.", "Good.", "Done."])
    if any(x in t for x in ["how are you", "you good", "what's up", "whats up"]):
        return random.choice(["Stable. Sharp.", "Running clean.", "Calm. You?", "Good."])
    if any(x in t for x in ["who are you", "what are you"]):
        return random.choice(["G.", "G. I think fast and speak straight."])
    return random.choice(["Say it.", "Go on.", "I'm here.", "Talk to me."])


def _quick(user_input: str) -> str:
    t = " ".join(user_input.strip().lower().replace("?", "").replace(".", "").split())
    if t in {"hi", "hey", "hello", "yo", "sup"}:
        return random.choice(["Hey.", "Yo.", "There he is.", "Online."])
    if t in {"how are you", "how r u", "you good", "whats up", "what's up", "you okay"}:
        return _fallback(t)
    if t in {"nothing", "not much", "idk", "i don't know", "i dont know"}:
        return random.choice(["Fair.", "Alright.", "Cool.", "Noted."])
    if t in {"thank you", "thanks", "thanks bro", "ty"}:
        return _fallback(t)
    if any(p in t for p in ["i want to talk", "talk to me", "can we talk", "lets talk"]):
        return random.choice(["Talk.", "Say it messy. That's fine.", "I'm listening."])
    return ""


# ── Intent classifier ───────────────────────────────────────
def classify(user_input: str) -> str:
    t = user_input.lower()
    if any(k in t for k in CODE_WORDS):
        return "code"
    if any(k in t for k in SUMMARY_WORDS):
        return "summarize"
    if any(k in t for k in REASON_WORDS):
        return "reason"
    if any(k in t for k in AGENTIC_WORDS):
        return "agentic"
    return "default"


# ── API callers ─────────────────────────────────────────────
def _route(intent: str, system: str, user_text: str) -> tuple[str, str]:
    """Returns (reply, model_label). Falls back to Groq on error.
    generate_text routes Claude models through Vertex rawPredict and Gemini
    through the genai client, picked automatically by model name."""
    try:
        if intent == "code":
            return generate_text(MODEL_CODE, system, user_text,
                                  max_tokens=200, temperature=0.78), f"vertex:{MODEL_CODE}"
        elif intent == "reason":
            return generate_text(MODEL_REASON, system, user_text,
                                  max_tokens=200, temperature=0.78), f"vertex:{MODEL_REASON}"
        elif intent == "summarize":
            return generate_text(MODEL_SUMMARIZE, system, user_text,
                                  max_tokens=150, temperature=0.78), f"vertex:{MODEL_SUMMARIZE}"
        elif intent == "agentic":
            return generate_text(MODEL_AGENTIC, system, user_text,
                                  max_tokens=300, temperature=0.78), f"vertex:{MODEL_AGENTIC}"
        else:
            # Groq for default — lowest latency for casual chat
            resp = groq_client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user_text},
                ],
                max_tokens=120,
                temperature=0.78,
            )
            return resp.choices[0].message.content.strip(), "groq:llama-3.3-70b-versatile"
    except Exception as exc:
        print(f"[Brain: {intent} model failed ({exc}), falling back to groq]")
        try:
            resp = groq_client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user_text},
                ],
                max_tokens=120,
                temperature=0.78,
            )
            return resp.choices[0].message.content.strip(), "groq:fallback"
        except Exception:
            return _fallback(user_text), "fallback"


# ── Memory helpers ──────────────────────────────────────────
def _build_mem_block(entities: list[dict], user_text: str = "") -> str:
    """
    Build the context block to prepend to G's system prompt.

    Two distinct composition modes, switched by whether retrieved
    KNOWLEDGE is in play:

    A. Standard (no knowledge): [MEMORY CONTEXT] entities + recent +
       commitments + history. Same as before.

    B. Knowledge-grounded (auto-inject fired or explicit doc-ref):
       The KNOWLEDGE block sits at the TOP — first thing the model
       reads, authoritative source. Stale PROJECT/COMMITMENT/THING
       entries unrelated to the current turn are SUPPRESSED so the
       chat path can't grab the wholesaler/dentist project clutter
       and bleed it into a doc-question answer. Recent conversation
       stays for flow; the gate is specifically on entity-memory
       clutter and surfaced commitments due.

    The two regressions this prevents are real ones from the chat
    history: "what does the doc say about Martyr's Day?" -> "still on
    those refurbished iPhone dealers" (stale PROJECT bleed), and
    "tell me about Martyr's Day" -> "World Water Day, March 22"
    (wrong-adjacent-entry pulled because doc text was buried under
    other context).
    """
    # ── Step 1: knowledge retrieval FIRST (so we know to prune) ──
    knowledge_block = ""
    knowledge_present = False
    knowledge_explicit_ref = False
    try:
        from agentic import knowledge_search as _ks
        result = _ks.retrieve_for_brain(user_text)
        hits = result.get("hits") or []
        knowledge_explicit_ref = bool(result.get("explicit_ref"))
        if hits:
            knowledge_block = _ks.format_for_mem_block(hits)
            knowledge_present = True
            print(f"[Brain] knowledge auto-inject: {len(hits)} chunk(s) "
                  f"(top score {hits[0]['score']:.2f}"
                  f"{', explicit-ref' if knowledge_explicit_ref else ''})")
        elif knowledge_explicit_ref and result.get("top_misses"):
            misses = result["top_misses"]
            top_str = ", ".join(
                f"{(h.get('source_title') or '?')[:40]} "
                f"chunk#{h.get('chunk_index', 0)} "
                f"score {h.get('score', 0.0):.2f}"
                for h in misses
            )
            knowledge_block = (
                "[KNOWLEDGE SEARCHED — the user explicitly referenced a "
                "stored document. I searched the store but no chunks "
                "scored high enough to confidently inject. Closest "
                f"hits: {top_str}. Tell the user you checked the doc "
                "and that specific topic doesn't appear (or appears "
                "only marginally); offer to search again with a "
                "different phrasing or list what's stored. DON'T deny "
                "the doc exists.]"
            )
            knowledge_present = True   # gate the prune-stale rule
            print(f"[Brain] knowledge searched (explicit ref) — "
                  f"no above-threshold hits; top miss "
                  f"{misses[0].get('score', 0.0):.2f}")
    except Exception as exc:
        # Knowledge is best-effort context; never let it break the
        # turn. Log the cause, keep going.
        print(f"[Brain] knowledge retrieval error: {exc}")

    # When KNOWLEDGE is on the page, mute the stale-entity dump so
    # past projects can't bleed into the doc answer. Recent
    # conversation + G's last replies still pass through (those
    # carry CURRENT context, not stale clutter).
    suppress_stale = knowledge_present

    lines: list[str] = []
    user_text_lower = (user_text or "").lower()

    # ── Entities from DB (always populated after first extraction) ──
    try:
        db_entities = get_recent_entities(limit=6)
        for ent in db_entities:
            name  = ent.get("name", "")
            state = (ent.get("state") or "").strip()
            etype = ent.get("type", "thing")
            if not (name and state):
                continue
            etype_u = etype.upper()
            # ── Stale-clutter gate ──
            # When KNOWLEDGE is present, entity tags PROJECT /
            # COMMITMENT / THING that ARE NOT MENTIONED in the
            # current user message are stale to this turn and get
            # dropped. PERSON / DECISION are kept — they're more
            # likely to be relevant background.
            if suppress_stale and etype_u in ("PROJECT", "COMMITMENT", "THING"):
                if name.lower() not in user_text_lower:
                    continue
            lines.append(f"[{etype_u}] {name}: {state}")
    except Exception as exc:
        print(f"[Brain] entity lookup error: {exc}")

    # ── Conflict detection from current-turn extraction (sync path) ──
    for ent in entities:
        old_state = ent.get("old_state")
        state     = (ent.get("state") or "").strip()
        name      = ent.get("name", "")
        if old_state and state and old_state.strip() != state:
            lines.append(
                f"  STATE CONFLICT for '{name}': was \"{old_state[:100]}\" -> now \"{state[:100]}\""
            )

    # ── G's own last replies — anti-repetition ───────────────
    try:
        g_replies = get_recent_g_replies(3)
        if len(g_replies) >= 2:
            lines.append("[YOUR LAST 3 REPLIES]")
            for i, r in enumerate(g_replies, 1):
                lines.append(f"{i}. {r[:200]}")
            lines.append(
                "These are your own recent words. Don't repeat patterns. If you've "
                "asked the same kind of question twice, change tactics this turn. "
                "If you've been probing, stop. Match Ghost's energy."
            )
    except Exception as exc:
        print(f"[Brain] g-replies error: {exc}")

    # ── Recent turns — fast SQL, zero network calls ──────────
    try:
        recent = get_recent_memories(10)
        if recent:
            lines.append("Recent context:")
            for m in recent:
                lines.append(f"  {m[:200]}")
    except Exception as exc:
        print(f"[Brain] recent memory error: {exc}")

    # ── Commitments due ───────────────────────────────────────
    # get_due_commitments() is rate-limited at the SQL layer — it
    # already filters out commitments surfaced within the last 30 min,
    # so we don't need to gate again here. After surfacing the ones
    # that DID come through, we stamp last_surfaced_at on them via
    # mark_commitments_surfaced() so the next turn won't see them again
    # for ~30 min. This is the fix for the "Eid greeting parroted every
    # turn" bug — without the stamp, the query returned the same
    # commitment on every call and the model dutifully mentioned it.
    #
    # Knowledge-grounded turns SUPPRESS commitment surfacing —
    # when the user asks about the doc, an unrelated "(write love
    # poem) due in 2hr" reminder is exactly the kind of noise
    # that distracts the model from the doc content.
    commit_lines: list[str] = []
    surfaced_ids: list[int] = []
    if suppress_stale:
        # Skip the commitment query entirely — preserves the
        # surfaced-at rate limit (since we don't stamp anything),
        # so the commitment will surface naturally on the next
        # non-knowledge turn.
        pass
    else:
        try:
            due = get_due_commitments()
            now = time.time()
            for c in due:
                name = c.get("name", "")
                ts   = c.get("deadline_ts")
                cid  = c.get("id")
                if isinstance(cid, int):
                    surfaced_ids.append(cid)
                if ts:
                    diff = ts - now
                    if diff < 0:
                        mins = int(-diff / 60)
                        rel  = f"OVERDUE {mins}min ago" if mins < 60 else f"OVERDUE {int(-diff/3600)}hr ago"
                    elif diff < 3600:
                        rel = f"{int(diff/60)}min"
                    elif diff < 86400:
                        rel = f"{int(diff/3600)}hr"
                    else:
                        rel = f"{int(diff/86400)}d"
                    commit_lines.append(f"- {name} (due {rel})")
                else:
                    commit_lines.append(f"- {name} (no deadline set)")
            if surfaced_ids:
                try:
                    from memory import mark_commitments_surfaced
                    mark_commitments_surfaced(surfaced_ids)
                except Exception as exc:
                    # Non-fatal — failing to stamp just means we'll mention
                    # this commitment again next turn (the old bug returns,
                    # but only until extraction next runs).
                    print(f"[Brain] mark_commitments_surfaced error: {exc}")
        except Exception as exc:
            print(f"[Brain] commitments error: {exc}")

    # ── History block from summary tree ──────────────────────
    history_block = _fetch_history_block(user_text) if user_text else ""

    if not lines and not commit_lines and not history_block and not knowledge_present:
        return ""

    # ── Step 2: build the entity-memory section (pruned per gate) ──
    memory_section = ""
    if lines or commit_lines or history_block:
        memory_section = "[MEMORY CONTEXT]\n" + "\n".join(lines)
        if commit_lines:
            memory_section += "\n\n[COMMITMENTS DUE]\n" + "\n".join(commit_lines)
        if history_block:
            memory_section += "\n\n" + history_block
        if len(memory_section) > 2000:
            memory_section = memory_section[:2000] + "\n...[truncated]"

    # ── Step 3: compose KNOWLEDGE FIRST (when present) ──
    # This is the structural fix. Before: KNOWLEDGE was appended
    # at the BOTTOM, after entity-memory, so it read like a footnote.
    # Now: it sits at the TOP as the authoritative source for any
    # factual claim about the stored doc, with entity-memory (already
    # pruned of stale clutter) trailing for conversational flow.
    if knowledge_present:
        block = knowledge_block
        if memory_section:
            block += "\n\n" + memory_section
    else:
        block = memory_section

    # ── Debug: print what's being injected ───────────────────
    print(f"\n{'='*60}\n[Brain:mem_block]\n{block}\n[/Brain:mem_block]\n{'='*60}\n")

    return block


def _is_generic(reply: str) -> bool:
    t = reply.lower()
    return any(p in t for p in GENERIC_PATTERNS)


# ── Forget command detection ────────────────────────────────
# User commands that mean "clear what you're tracking" — when one
# matches we dismiss recent commitments instead of running the normal
# think() path. Without this, "forget that" had no path through the
# system at all and G kept mentioning the same poisoned commitment
# every turn (the "Eid greeting" bug, 2026-05-30).
#
# Returns a tuple (matched: bool, nuclear: bool) where nuclear=True
# means "forget ALL of that" — dismiss EVERY pending commitment, not
# just recent ones.
_FORGET_NUCLEAR_PATTERNS = (
    "forget all of that", "forget all of it", "forget everything",
    "clear all of that", "clear everything",
)
_FORGET_RECENT_PATTERNS = (
    "forget that", "forget about that", "forget it",
    "forget about it", "drop it", "drop that",
    "never mind that", "never mind about that",
    "scrap that", "scrap it",
)


def _classify_forget(user_text: str) -> tuple[bool, bool]:
    """(matched, nuclear). nuclear → dismiss all pending; otherwise just
    the recently-extracted ones."""
    t = (user_text or "").lower().strip().rstrip(".!?")
    # Match nuclear patterns first since "forget all of that" also
    # contains the substring "forget that".
    for p in _FORGET_NUCLEAR_PATTERNS:
        if p in t:
            return True, True
    for p in _FORGET_RECENT_PATTERNS:
        if p in t:
            return True, False
    return False, False


# ── Main entry point ────────────────────────────────────────
def think(user_input: str) -> str:
    # ── 0z. Full-path logging: turn received ──────────────────
    # Every brain entry prints this. If you ever see a message arrive
    # and NO downstream log line follow, the message died inside
    # think() — start tracing from the very next stage.
    print(f"[Brain] >>> turn received: {(user_input or '')[:120]!r}")

    # ── 0a. Defensive: drop any stuck cursor turn-lock from prior turn.
    # Vision is disabled in the active path (agentic/router.py:_VISION_
    # ENABLED), but if anything historic leaked _turn_active=True the
    # next browser/filesystem turn that DOES need the lock would refuse
    # with "already in a turn". Idempotent — no-op when lock is clean.
    try:
        import cursor as _cursor_safety
        _cursor_safety.force_clear()
    except Exception as _fc_exc:
        print(f"[Brain] cursor.force_clear failed (non-fatal): {_fc_exc}")

    # ── 0. Forget command — dismiss commitments and short-circuit ──
    # Has to come BEFORE _quick / extraction so we can clear the DB
    # before anything else tries to read commitments from it.
    forget_matched, forget_nuclear = _classify_forget(user_input)
    if forget_matched:
        try:
            from memory import (
                dismiss_recent_commitments, dismiss_all_pending_commitments,
            )
            if forget_nuclear:
                n = dismiss_all_pending_commitments()
                reply = (f"Done. Cleared {n} commitment{'s' if n != 1 else ''}."
                         if n else "Already nothing tracked.")
            else:
                n = dismiss_recent_commitments(within_seconds=1800)
                reply = (f"Got it. Dropped {n} recent commitment"
                         f"{'s' if n != 1 else ''}."
                         if n else "Nothing recent to drop.")
        except Exception as exc:
            print(f"[Brain] forget handler error: {exc}")
            reply = "Got it."
        print(f"[Brain: forget nuclear={forget_nuclear}]")
        RECENT_G_REPLIES.append(reply)
        raw_id = save_memory_fast("user", user_input)
        _persist_g_reply(reply)
        # Don't queue this for extraction — it has no entities to learn.
        return reply

    quick = _quick(user_input)
    if quick:
        print("[Brain: quick]")
        RECENT_G_REPLIES.append(quick)
        raw_id = save_memory_fast("user", user_input)
        _persist_g_reply(quick)
        queue_for_extraction(user_input, raw_id)
        return quick

    # ── 1. Non-blocking save ──────────────────────────────────
    raw_id = save_memory_fast("user", user_input)

    # ── 2. Queue for background extraction ───────────────────
    queue_for_extraction(user_input, raw_id)

    # ── 2a. Control layer (PART 5 fs + PART 6 visual) ────────
    # A pending confirmation (fs OR visual) owns the next turn no matter what.
    if control.has_pending():
        print("[CONTROL] resuming pending confirmation")
        reply = control.handle_pending(user_input)
        RECENT_G_REPLIES.append(reply)
        _persist_g_reply(reply)
        return reply

    # Deterministic open-app fast path. Fires BEFORE the classifier so a
    # network-flaky classify_intent can't drop "open chrome" into chat
    # where G would hallucinate "Edge is open" without launching anything.
    # No model call here — pure text-shape match → fs_tools.open_app.
    if not has_active_action() and _looks_like_open_app(user_input):
        if CONTROL_ENABLED:
            print("[CONTROL] routing open_app (deterministic fast path)")
            reply = control.execute_open_app(user_input)
        else:
            reply = "Control's off. Flip it on first."
        if reply:  # empty = visual engine unavailable → fall through to agentic
            RECENT_G_REPLIES.append(reply)
            _persist_g_reply(reply)
            return reply

    # ── Agentic router (NEW — 2026-05-30, hardened 2026-05-31) ────
    # The agentic backbone owns any action-shaped task end-to-end:
    #   - tier='tool'   → a registered tool handler ran (filesystem,
    #                     shell, browser, …). Summary is the tool's
    #                     voice line.
    #   - tier='vision' → router fell back to control.execute_visual_
    #                     objective which gates CONTROL_ENABLED + runs
    #                     the Cua engine. Summary is the engine's done
    #                     summary (e.g. "Opened Notepad and wrote a
    #                     poem on love.").
    # In BOTH cases the returned `summary` is the canonical reply for
    # this turn. We MUST short-circuit and return it — no fall-through
    # to the legacy intent classifier. The fall-through was a real bug
    # (2026-05-31): after a successful agentic execution, the legacy
    # classifier re-ran the input, classified it as chat with
    # confidence 0.00, and generated a "I didn't actually do that"
    # fallback that contradicted the engine's actual success.
    #
    # `_r is None` is the only path that falls through — that means the
    # router raised before returning anything (catastrophic, rare). The
    # legacy classifier below stays as a safety net for THAT case only.

    # Continuity layer: confirmation of G's previous-turn offer
    # rewrites the input to that offer + forces an agentic route.
    # See _resolve_pending_offer for the rule.
    _resolved_input, _resolved_offer = _resolve_pending_offer(user_input)
    if _resolved_offer:
        user_input = _resolved_input
        _force_agentic = True
    else:
        _force_agentic = False

    # LLM intent gate (replaces the keyword/regex check). Biased
    # toward conversation — banter never reaches the agentic layer.
    if not has_active_action() and (_force_agentic or _classify_action_intent(user_input)):
        # Preference resolution: if the user gave G an open-ended
        # taste request, pick a SPECIFIC target first so the browser
        # tool has something concrete to execute. The voice line G
        # speaks goes into RECENT_G_REPLIES so chat-context stays
        # coherent.
        routing_input = user_input
        if _is_open_ended_preference(user_input):
            try:
                resolved = _resolve_preference(user_input)
            except Exception as exc:
                print(f"[Brain] preference resolution crashed: {exc}")
                resolved = None
            if resolved and resolved.get("objective"):
                print(f"[Brain] preference resolved: {user_input!r} -> "
                      f"{resolved['objective']!r}")
                routing_input = resolved["objective"]
                if resolved.get("voice"):
                    RECENT_G_REPLIES.append(resolved["voice"])
            else:
                print(f"[Brain] preference detected but resolution "
                      f"returned nothing — passing through raw input")

        print(f"[Brain] -> orchestrator (input: "
              f"{routing_input[:80]!r})")
        global _agentic_active
        _orch_blocked = False
        with _AGENTIC_LOCK:
            if _agentic_active:
                _orch_blocked = True
            else:
                _agentic_active = True
        if _orch_blocked:
            print("[Brain] agentic already running — returning busy reply")
            _busy = "already handling something — give me a second."
            RECENT_G_REPLIES.append(_busy)
            _persist_g_reply(_busy)
            return _busy
        try:
            # 2026-06-08: switched from single-shot router to the
            # REASON->ACT->OBSERVE orchestrator. Single-step tasks
            # still complete fast (1-2 REASON turns). Multi-step
            # tasks ("search X then save to file") now actually
            # chain instead of stopping after the first tool.
            from agentic.orchestrator import orchestrate as _agentic_route
            _r = _agentic_route(routing_input)
        except Exception as exc:
            print(f"[Brain] orchestrator raised: {exc} — falling back")
            _r = None
        finally:
            with _AGENTIC_LOCK:
                _agentic_active = False
        if _r:
            print(f"[Brain] router returned: tier={_r.get('tier')!r} "
                  f"tool={_r.get('tool')!r} "
                  f"success={_r.get('success')} "
                  f"summary={'<none>' if not _r.get('summary') else repr(_r.get('summary')[:80])}")
        if _r and _r.get("summary"):
            print(f"[Brain] short-circuiting on router summary")
            reply = _r["summary"]
            RECENT_G_REPLIES.append(reply)
            _persist_g_reply(reply)
            return reply
        # If the orchestrator attempted but failed with an API error,
        # return a concise in-character message instead of falling to
        # chat — the chat model might hallucinate completion despite the
        # "you did NOT do this" guard when the same API key is exhausted.
        if _r and not _r.get("summary") and _r.get("error"):
            _orch_err = str(_r["error"]).lower()
            _api_fail = any(s in _orch_err for s in (
                "403", "permissiondenied", "rate limit", "key limit",
                "quota", "billing", "exceeded",
            ))
            if _api_fail:
                print(f"[Brain] orchestrator API failure detected "
                      f"({_r['error'][:80]}) — emitting graceful fallback")
                reply = ("my AI routing hit a snag — try again in a sec "
                         "and I'll pick it right back up")
                RECENT_G_REPLIES.append(reply)
                _persist_g_reply(reply)
                return reply
        print(f"[Brain] router had no summary -> falling through to chat")

    # Fresh objective: hint pre-filter so pure chat avoids the classify
    # round-trip; if hints fire, classify and route file_operation or
    # pc_control. NOTE: open_app is NOT routed via the classifier — the
    # deterministic _looks_like_open_app fast-path above is the only
    # entry into execute_open_app, because the classifier kept mis-
    # routing strings like "youtube in google chrome" as bogus apps.
    # Anything that looks like a multi-step / inside-an-app objective
    # falls through to pc_control (visual engine) or chat.
    if not has_active_action() and _has_control_hint(user_input):
        _info = classify_intent(user_input)
        _atype = _info.get("action_type")
        if _atype == "file_operation":
            if CONTROL_ENABLED:
                print("[CONTROL] routing fresh file_operation objective")
                reply = control.execute_file_objective(user_input)
            else:
                reply = "Control's off. Flip it on first."
            RECENT_G_REPLIES.append(reply)
            _persist_g_reply(reply)
            return reply
        if _atype == "pc_control":
            # 2026-06-02: silent fall-through to chat. The old behavior
            # spoke a robotic "I can't do that one yet — nothing in my
            # tool set fits..." line that shattered the persona on any
            # near-action turn the agentic router couldn't place. Now
            # we log + fall through; G responds in-character downstream.
            print("[CONTROL] pc_control: no tool matches — fall through "
                  "to chat (silent)")
            # Intentional: no `reply = ...`, no `return reply`.

    # ── 2b. Agentic routing (Phase 2 Step C) ─────────────────
    if should_handle_as_action(user_input):
        agent_reply = handle_action_turn(user_input)
        if agent_reply is not None:
            RECENT_G_REPLIES.append(agent_reply)
            _persist_g_reply(agent_reply)
            return agent_reply
        # abandoned / not truly actionable → fall through to chat

    # ── 3. Memory block — SQL only, no network ────────────────
    mem_block = _build_mem_block([], user_input)

    # ── 4. Route ──────────────────────────────────────────────
    intent = classify(user_input)
    print(f"[Brain: {intent}]")
    system = _build_system(mem_block, user_input=user_input)
    # Belt-and-suspenders no-fake-completion guard: if the user's message
    # contains action-y verbs and we ended up in the chat path (because
    # intent classify failed / no route matched), warn the chat model
    # HARD not to claim it executed anything.
    if _has_control_hint(user_input):
        system += (
            "\n\nCRITICAL: The user's last message looked like an action request "
            "(launch / open / create / click / send / run / copy / move / find …) "
            "but NO tool was executed for this turn — likely classifier failed or "
            "no route matched. You did NOT do whatever they asked. Do NOT say "
            "'done', 'opened', 'launched', 'sent', 'created', or any completion "
            "phrasing. Say 'I didn't actually do that' or 'try saying it again' "
            "instead. Faking success here is a hard violation."
        )
    print(f"[Brain] -> chat (_route intent={intent!r})")
    try:
        reply, model_used = _route(intent, system, user_input)
    except Exception as exc:
        # NEVER drop a message. If the chat LLM call blows up, emit a
        # short in-character holler so the user knows something tripped
        # and can retry, instead of getting silence.
        print(f"[Brain] chat _route raised: "
              f"{exc.__class__.__name__}: {exc} — emitting fallback")
        reply = "yo something tripped on my end — try that again"
        model_used = "fallback"
    print(f"[Brain] chat returned: model={model_used} "
          f"len={len(reply or '')}")

    if _is_generic(reply):
        print("[Brain: rewriting generic reply]")
        try:
            reply, _ = _route(
                "default",
                "Rewrite this reply to sound like G — sharp, direct, human. 1-2 sentences max. No assistant language.",
                f"Original: {reply}\nUser said: {user_input}\nRewrite:",
            )
        except Exception:
            reply = _fallback(user_input)

    # ── 5. Non-blocking save G reply ─────────────────────────
    RECENT_G_REPLIES.append(reply)
    _persist_g_reply(reply)
    return reply


# ── Streaming pipeline (for VoiceWorker) ────────────────────

def _is_short_followup(text: str) -> bool:
    """True iff the user's input is a short follow-up that clearly
    belongs to the IMMEDIATELY previous turn — not a fresh topic.

    Catches things like 'how long', 'why', 'really?', 'and?',
    'then?', 'so?', 'huh?', 'wait what'. These should NEVER
    trigger memory callbacks ('since you mentioned X earlier...') —
    the model otherwise reaches for the heaviest entity in memory
    context, which is exactly the Naiya-hijack we saw on 'how
    long'."""
    t = (text or "").strip().lower().rstrip("?.!")
    if not t or len(t) > 40:
        return False
    # Single-word and two-word follow-ups
    short_starters = {
        "why", "how", "what", "when", "where", "who", "huh",
        "really", "and", "then", "so", "ok", "okay", "right",
        "wait", "hold on", "for real", "no way", "and then",
        "how long", "how come", "how about", "how much",
        "what about", "what for", "what next", "why not",
        "and you", "and now",
    }
    return t in short_starters or len(t.split()) <= 3


def _build_system(mem_block: str = "", user_input: str = "") -> str:
    tone  = _next_tone()
    style = random.choice(STYLE_VARIANTS)
    avoid = ""
    if RECENT_G_REPLIES:
        recent = "\n".join(f"- {r}" for r in RECENT_G_REPLIES)
        avoid = f"\nAvoid sounding like these recent replies:\n{recent}"
    try:
        from datetime import datetime as _dt
        _now_str = _dt.now().strftime("%A, %d %B %Y, %I:%M %p")
    except Exception:
        _now_str = ""
    system = (
        f"Tone for this response: {tone}\n\n"
        f"{SYSTEM_PROMPT}\n\nUser's name: {USER_NAME}\n\n"
        f"Current date & time (use this if asked, never guess): {_now_str}\n\n"
        f"{style}{avoid}"
    )
    if mem_block:
        system += f"\n\n{mem_block}"
    # GROUNDING RULES — fire as soon as a KNOWLEDGE block (either
    # retrieved chunks or the "searched, no hits" hint) is in play.
    # Load-bearing: without these, the model treated KNOWLEDGE as
    # one more source among many and let stale entity-memory bleed
    # into doc answers ("still on those refurbished iPhone dealers"
    # to a Martyr's Day question; "World Water Day, March 22" to
    # the same question, pulled from an adjacent entry in the same
    # chunk). The fix: KNOWLEDGE is THE source for any factual
    # claim about the doc, and the model must NOT substitute
    # adjacent / similar entries when locating the specific item.
    if "[KNOWLEDGE" in mem_block:
        system += (
            "\n\nGROUNDING RULES (load-bearing — the user fed a "
            "document and you have retrieved chunks above):\n"
            "\n"
            "1. The [KNOWLEDGE …] block is the SOLE source of truth "
            "for any factual claim about the document on this turn. "
            "Read every chunk before answering. Do not pull facts "
            "about the doc from training or memory.\n"
            "\n"
            "2. Locate the SPECIFIC item the user asked about. If "
            "they asked about Martyr's Day and the chunk lists "
            "Republic Day + World Water Day + Martyrs' Day in a "
            "sequence, answer about MARTYRS' DAY — never a nearby "
            "entry just because it shares the chunk. Match the "
            "specific name, not the neighborhood.\n"
            "\n"
            "3. If the specific item is NOT in the retrieved "
            "chunks, say so plainly: 'that's not in the document'. "
            "NEVER fill the gap from training, projects, or "
            "entity-memory. Honest gap beats a confident wrong "
            "answer.\n"
            "\n"
            "4. Do NOT reference unrelated [PROJECT], [COMMITMENT], "
            "[THING] entries (wholesalers, dentists, scraping "
            "projects, etc.) in this answer. The doc is what's "
            "relevant; everything else is noise this turn."
        )
    if "[COMMITMENTS DUE]" in mem_block:
        system += (
            "\n\nIf the COMMITMENTS DUE block is non-empty, surface the single most "
            "relevant commitment naturally in your response — one mention, then move on. "
            "Do not list them all. Pick the most urgent or relevant one only."
        )
    if "[HISTORY]" in mem_block:
        system += (
            "\n\nIf a [HISTORY] block is present, use it to ground your response in "
            "past context. Don't quote it verbatim — reference it naturally, as if "
            "you actually remember."
        )
    # 2026-06-08 — anti-hijack rule for short follow-ups. Without
    # this, the model reaches for the heaviest entity in memory
    # context (e.g. 'since you mentioned Naiya earlier...') even
    # when the user said 'how long' clearly about a pending task.
    if _is_short_followup(user_input):
        system += (
            "\n\nIMPORTANT CONTEXT RULE — the user's input "
            f"{user_input!r} is a SHORT FOLLOW-UP referring to the "
            "IMMEDIATELY previous exchange (whatever you and they "
            "were just discussing). Stay strictly on THAT topic. "
            "Do NOT introduce unrelated memory callbacks. Do NOT "
            "ask about people or topics from earlier in the "
            "conversation that aren't part of the current thread. "
            "Answer the follow-up directly in the immediate "
            "context. If the previous turn was you committing to "
            "an action ('pulling the docs', 'looking it up'), "
            "acknowledge progress on THAT, not a topic switch."
        )
    return system


def _split_sentences(text: str) -> list[str]:
    parts = _SENT_BOUNDARY.split(text.strip())
    return [p.strip() for p in parts if p.strip()]


# ── Reasoning stripper ─────────────────────────────────────────
# 2026-06-08: a reasoning model (DeepSeek v4-pro) leaked its chain-
# of-thought into G's spoken output verbatim: "My previous response
# was a summary of Exa.ai... the user's latest message is just 'yo
# bro'... Gear 1 or 2 territory, not emotional..." Nothing was
# catching this because (a) the model didn't use <think> tags,
# (b) no stripper existed at all. This catches three formats:
#   1. <think>...</think>  (DeepSeek's tagged reasoning)
#   2. <thinking>...</thinking>  (Anthropic-style)
#   3. UNTAGGED reasoning preamble — heuristic: lines that talk
#      ABOUT the user / system / response instead of speaking TO
#      the user. These are usually the FIRST lines of the model's
#      output before the real reply.

# Patterns whose presence (even mid-sentence) means "this line is
# internal reasoning, drop it". Case-insensitive substring match.
_REASONING_LINE_MARKERS = (
    "my previous response",
    "the user's latest message",
    "the user's message",
    "the user is asking",
    "the user just said",
    "the user said",
    "i should deliver",
    "i should respond",
    "i'll keep it",
    "i need to respond",
    "let me think",
    "let me consider",
    "let me craft",
    "let me write",
    # Internal G persona language
    "gear 1",
    "gear 2",
    "gear 3",
    "gear one",
    "gear two",
    "gear three",
    "register",  # "Gear 1 register / Gear 2 register"
    "in-character",
    "in character",
    # Common DeepSeek/CoT preambles
    "first, i",
    "step 1",
    "step 2",
    "first let me",
    "okay, the user",
    "okay, so",
    "alright, the user",
)


def _is_reasoning_line(line: str) -> bool:
    """Heuristic: does this line read as internal reasoning rather
    than an actual reply? Triggers on:
      - any of the substring markers above
      - lines starting with the model meta-talking ('The user',
        'My response', 'I will/should/need')
    Conservative — only flips for lines that clearly self-narrate.
    Short replies that just happen to start with 'I' (e.g. "I got
    you, bro.") will NOT trigger.
    """
    if not line:
        return False
    lower = line.lower().strip()
    if not lower:
        return False
    # Direct substring marker hits
    for m in _REASONING_LINE_MARKERS:
        if m in lower:
            return True
    # Sentence-shape: "The user [verb]", "My [noun]", "I should/need/will/'ll/must"
    # Only when the SENTENCE STARTS that way — mid-sentence "I should"
    # is fine in a real reply.
    starts = (
        "the user ", "the user's ", "their message", "their question",
        "my previous", "my response", "my reply",
        "i should ", "i need to ", "i must ", "i'll respond",
        "i'll keep ", "i'll make ", "i'll deliver ", "i will respond",
    )
    for s in starts:
        if lower.startswith(s):
            return True
    return False


_THINK_BLOCK_RE = re.compile(
    r"<\s*think(?:ing)?\s*>.*?<\s*/\s*think(?:ing)?\s*>",
    re.IGNORECASE | re.DOTALL,
)
_OPEN_THINK_RE  = re.compile(
    r"<\s*think(?:ing)?\s*>",
    re.IGNORECASE,
)
_CLOSE_THINK_RE = re.compile(
    r"<\s*/\s*think(?:ing)?\s*>",
    re.IGNORECASE,
)


def _strip_reasoning(text: str) -> str:
    """Full-pass reasoning strip on a complete text. Used for non-
    streaming paths. Returns the text with reasoning blocks
    removed."""
    if not text:
        return text
    # 1. Strip tagged blocks (full + dangling open/close)
    cleaned = _THINK_BLOCK_RE.sub("", text)
    cleaned = _OPEN_THINK_RE.sub("", cleaned)
    cleaned = _CLOSE_THINK_RE.sub("", cleaned)
    # 2. Strip reasoning-shaped lines
    out_lines = []
    for line in cleaned.split("\n"):
        if _is_reasoning_line(line):
            continue
        out_lines.append(line)
    return "\n".join(out_lines).strip()


class _StreamingReasoningFilter:
    """Stateful filter for streaming output. Drops reasoning chunks
    in real time. Two states:
      - 'pre': haven't seen any clean reply text yet. We may be in
        the middle of a reasoning preamble. Buffer chunks; once a
        sentence emerges that's NOT reasoning-shaped, flip to
        'open' and emit it. Reasoning sentences are silently
        dropped.
      - 'open': we've seen real reply text. From here we just
        stream chunks through, only stripping <think> tags if we
        spot a late one.
    """
    def __init__(self):
        self._state = "pre"
        self._buf = ""
        self._inside_think_tag = False

    def push(self, chunk: str) -> str:
        """Push a streaming chunk. Returns any text that's safe to
        yield NOW (could be empty)."""
        if not chunk:
            return ""
        # First, deal with explicit <think> tags — they can open in
        # one chunk and close in another, so track state across pushes.
        text = chunk
        out = ""
        while text:
            if self._inside_think_tag:
                m = _CLOSE_THINK_RE.search(text)
                if not m:
                    return out  # still inside, drop everything
                text = text[m.end():]
                self._inside_think_tag = False
            else:
                m = _OPEN_THINK_RE.search(text)
                if not m:
                    out += text
                    text = ""
                else:
                    out += text[:m.start()]
                    text = text[m.end():]
                    self._inside_think_tag = True

        if not out:
            return ""

        if self._state == "open":
            return out  # past the preamble — stream straight through

        # state == 'pre': accumulate until a sentence boundary, then
        # decide if THAT sentence is reasoning. Drop if so; emit if not.
        self._buf += out
        safe_out = ""
        while True:
            m = _SENT_BOUNDARY.search(self._buf)
            if not m:
                break
            sentence = self._buf[:m.end()].strip()
            self._buf = self._buf[m.end():]
            if not sentence:
                continue
            if _is_reasoning_line(sentence):
                # Drop and keep waiting for clean output.
                continue
            # First clean sentence — flip state, emit it + anything
            # remaining in buffer.
            self._state = "open"
            safe_out = sentence + " " + self._buf
            self._buf = ""
            break
        return safe_out

    def flush(self) -> str:
        """End-of-stream: return any remaining buffered text iff
        it's not reasoning."""
        residue = self._buf.strip()
        self._buf = ""
        if not residue:
            return ""
        if _is_reasoning_line(residue):
            return ""
        return residue


def _groq_stream_sentences(system: str, user_text: str):
    """Stream from Groq and yield complete sentences as they arrive.
    Runs each chunk through _StreamingReasoningFilter so chain-of-
    thought / 'Gear 1/2/3' / model self-narration never reaches the
    user."""
    stream = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user_text},
        ],
        max_tokens=120,
        temperature=0.78,
        stream=True,
    )
    rfilter = _StreamingReasoningFilter()
    buffer = ""
    for chunk in stream:
        token = chunk.choices[0].delta.content or ""
        safe = rfilter.push(token)
        if not safe:
            continue
        buffer += safe
        # Yield each complete sentence
        while True:
            m = _SENT_BOUNDARY.search(buffer)
            if m:
                sentence = buffer[:m.end()].strip()
                buffer = buffer[m.end():]
                if sentence and not _is_reasoning_line(sentence):
                    yield sentence
            else:
                break
    # End of stream — flush any residual non-reasoning text.
    tail = rfilter.flush()
    if tail:
        buffer += tail
    if buffer.strip() and not _is_reasoning_line(buffer.strip()):
        yield buffer.strip()


# ── Screen-sight (anti-hallucination) ─────────────────────────
# "what do you see on my screen" used to route to chat, where the model
# read STALE memory entities ([THING] whatsapp: opened, [PERSON] shiv:
# contacted...) left over from earlier turns and CONFABULATED a screen
# it never looked at. A friend asking "what's on my screen" must get the
# TRUTH. This intercepts screen questions and answers from a LIVE window
# enumeration (session_context.open_windows) — grounded, never invented.
_SCREEN_QUERY_PATTERNS = (
    "what do you see on my screen", "what do you see on screen",
    "what do you see", "what can you see",
    "what's on my screen", "whats on my screen", "what is on my screen",
    "what's on screen", "whats on screen",
    "look at my screen", "look at the screen", "see my screen",
    "what am i looking at", "what's open", "whats open",
    "what windows are open", "what apps are open", "what is open",
    "can you see my screen", "do you see my screen", "read my screen",
    "what's currently open", "whats currently open",
)


def _is_screen_query(text: str) -> bool:
    """True for questions asking what's currently on the user's screen."""
    t = " ".join((text or "").lower().split())
    return any(p in t for p in _SCREEN_QUERY_PATTERNS)


def _answer_screen_query(user_input: str) -> str:
    """Answer a 'what's on my screen' question from the ACTUAL open
    windows — never from memory. Falls back to an honest 'can't see'
    rather than inventing."""
    windows = []
    try:
        from agentic import session_context as _sctx
        windows = _sctx.open_windows(limit=14)
    except Exception as exc:
        print(f"[Brain/screen] open_windows failed: {exc}")
    if not windows:
        return ("Can't pull your window list this second — and I'm not "
                "gonna make one up. Try me again?")
    win_list = "\n".join(f"- {w}" for w in windows)
    print(f"[Brain/screen] grounded answer from {len(windows)} real window(s)")
    system = (
        SYSTEM_PROMPT
        + "\n\nGROUND TRUTH — these are the ACTUAL application windows open "
        "on Ghost's screen RIGHT NOW, from a live enumeration. Answer his "
        "question about his screen using ONLY this list. Do NOT invent apps, "
        "browser tabs, chats, conversations, or anything not present here. If "
        "something he mentions isn't in the list, tell him straight it's not "
        "open. Short, natural, your voice — name the notable ones.\n\n"
        f"OPEN WINDOWS:\n{win_list}"
    )
    try:
        from vertex_llm import generate_text
        from config import MODEL_DEFAULT
        reply = generate_text(
            MODEL_DEFAULT, system, user_input,
            max_tokens=220, temperature=0.5,
        )
        if reply and reply.strip():
            return reply.strip()
    except Exception as exc:
        print(f"[Brain/screen] LLM phrasing failed: {exc}")
    # Deterministic fallback — still grounded in real windows.
    top = "; ".join(windows[:6])
    return f"Right now you've got: {top}."


# ── Self-awareness (G knows its own capabilities) ─────────────
# "which MCP servers are you on?", "what tools do you have?", "what
# can you do?" used to get dismissed ("not relevant, what's the
# question?") because chat had no view of G's own runtime. This
# answers from a LIVE capability snapshot — grounded, never invented.
_SELF_QUERY_PATTERNS = (
    "what can you do", "what are you capable", "your capabilities",
    "what tools do you have", "which tools", "list your tools",
    "how many tools", "what mcp", "which mcp", "mcp servers",
    "what skills", "your skills", "what have you learned",
    "what did you learn", "what model are you", "which model",
    "what's your config", "what backend", "what are your tools",
    "what can you control", "what apps can you",
)


def _is_self_query(text: str) -> bool:
    t = " ".join((text or "").lower().split())
    return any(p in t for p in _SELF_QUERY_PATTERNS)


def _answer_self_query(user_input: str) -> str:
    """Answer a question about G's OWN capabilities from a live snapshot
    of the registry/MCP/skills/config — grounded, never invented."""
    try:
        from agentic.self_awareness import snapshot
        import json as _j
        snap = snapshot()
    except Exception as exc:
        print(f"[Brain/self] snapshot failed: {exc}")
        return ("Can't read my own capability map this second — try again.")
    snap_str = _j.dumps(snap, default=str)[:2200]
    system = (
        SYSTEM_PROMPT
        + "\n\nGROUND TRUTH — this is YOUR OWN live capability snapshot "
        "(tools, MCP servers, self-built skills, web connections, models). "
        "Answer the user's question about yourself using ONLY this data. "
        "Be specific and real (name actual servers/skills/counts). Don't "
        "invent capabilities you don't have. Short, your voice.\n\n"
        f"SNAPSHOT:\n{snap_str}"
    )
    try:
        from vertex_llm import generate_text
        from config import MODEL_DEFAULT
        reply = generate_text(MODEL_DEFAULT, system, user_input,
                              max_tokens=240, temperature=0.5)
        if reply and reply.strip():
            return reply.strip()
    except Exception as exc:
        print(f"[Brain/self] LLM phrasing failed: {exc}")
    # Deterministic fallback.
    return (f"I've got {snap.get('tool_count', 0)} tools "
            f"({len(snap.get('learned_skills', []))} I built myself), "
            f"MCP servers: {', '.join(str(s) for s in snap.get('mcp_servers', [])[:6])}.")


# ── Swarm trigger (multi-agent hard reasoning) ────────────────
_SWARM_PATTERNS = (
    "use the swarm", "swarm this", "think hard about", "think deeply about",
    "multiple perspectives", "multiple angles", "different angles",
    "debate this", "from every angle", "the swarm", "deep think",
    "really think about",
)


def _is_swarm_query(text: str) -> bool:
    t = " ".join((text or "").lower().split())
    return any(p in t for p in _SWARM_PATTERNS)


def reset_conversation() -> None:
    """New-chat / reset: clear the in-context conversation so G starts
    fresh and STOPS referencing a previous task (the 'keeps asking about
    bluetooth' problem). Clears recent replies, session action memory,
    and any half-open agent action. The durable memory.db is untouched —
    long-term facts survive; only the live thread resets."""
    try:
        RECENT_G_REPLIES.clear()
    except Exception:
        pass
    try:
        from agentic import session_context as _sc
        _sc.clear()
    except Exception:
        pass
    try:
        import agent as _agent
        _agent._active_action = None
    except Exception:
        pass
    print("[Brain] conversation reset — fresh chat context")


# ── Sub-agent trigger (spawn workers for a complex multi-part job) ──
_SUBAGENT_PATTERNS = (
    "use sub agents", "use subagents", "spawn agents", "spawn sub",
    "sub-agents", "break this into parts", "break it into parts",
    "do all of these", "delegate this", "split this job", "split the task",
)


def _is_subagent_query(text: str) -> bool:
    t = " ".join((text or "").lower().split())
    return any(p in t for p in _SUBAGENT_PATTERNS)


def _orch_emit_adapter(tool_label: str):
    """Build an emit(stage,status,...) that pushes events to the live
    Mind view via the orchestrator's stage listener (set by shell.py).
    Used so swarm + sub-agent activity is VISIBLE in the panel."""
    def _emit(stage, status, *, reasoning="", result_summary=None, extra=None):
        try:
            import time as _t
            from agentic import orchestrator as _orch
            if _orch._stage_listener:
                _orch._stage_listener({
                    "run_id": tool_label, "stage": stage, "status": status,
                    "reasoning": reasoning, "tool": tool_label, "args": None,
                    "result_summary": result_summary, "extra": extra or {},
                    "t_ms": int(_t.time() * 1000),
                })
        except Exception:
            pass
    return _emit


# ── Proactive agency (does half the job without being asked) ───
# After G finishes an agentic task, it proactively offers the single
# most useful NEXT step — phrased as an offer ("want me to ...?"), so
# the existing pending-offer continuity (_resolve_pending_offer) turns
# a "yeah" into immediate execution. Returns "" to stay quiet (most
# trivial tasks need no follow-up).
_PROACTIVE_SYSTEM = """You are G. A task just completed for Ghost. If
there's an OBVIOUS, genuinely useful NEXT step a sharp partner would
offer, reply with ONE short offer in G's voice, phrased as "want me
to <next step>?" (≤16 words). If there's no clearly useful next step,
reply with exactly: NONE. Don't force it — NONE is the right answer
most of the time. Never repeat what was just done."""


def _proactive_offer(goal: str, result_summary: str) -> str:
    """One short next-step offer after a completed task, or '' to skip."""
    try:
        from vertex_llm import generate_text
        from config import MODEL_DEFAULT
        out = generate_text(
            MODEL_DEFAULT, _PROACTIVE_SYSTEM,
            f"Task: {goal}\nResult: {result_summary}\nProactive next-step offer?",
            max_tokens=40, temperature=0.6,
        )
    except Exception:
        return ""
    out = (out or "").strip().strip('"')
    if not out or "none" in out.lower()[:6] or len(out) > 120:
        return ""
    return out


def think_stream(user_input: str):
    """Generator yielding sentences one at a time for the voice pipeline.
    TTS can start after the first sentence — no need to wait for full reply."""

    # ── Full-path logging: turn received ──────────────────────
    print(f"[Brain/stream] >>> turn received: "
          f"{(user_input or '')[:120]!r}")

    # Defensive: drop any stuck cursor turn-lock from prior turn —
    # same guard as think(). See its comment for context.
    try:
        import cursor as _cursor_safety
        _cursor_safety.force_clear()
    except Exception as _fc_exc:
        print(f"[Brain/stream] cursor.force_clear failed (non-fatal): {_fc_exc}")

    # Forget command — same handler as think(). Has to short-circuit
    # before anything else so the DB is cleared before extraction reads
    # it again.
    forget_matched, forget_nuclear = _classify_forget(user_input)
    if forget_matched:
        try:
            from memory import (
                dismiss_recent_commitments, dismiss_all_pending_commitments,
            )
            if forget_nuclear:
                n = dismiss_all_pending_commitments()
                reply = (f"Done. Cleared {n} commitment{'s' if n != 1 else ''}."
                         if n else "Already nothing tracked.")
            else:
                n = dismiss_recent_commitments(within_seconds=1800)
                reply = (f"Got it. Dropped {n} recent commitment"
                         f"{'s' if n != 1 else ''}."
                         if n else "Nothing recent to drop.")
        except Exception as exc:
            print(f"[Brain] forget handler error: {exc}")
            reply = "Got it."
        print(f"[Brain: forget nuclear={forget_nuclear}]")
        RECENT_G_REPLIES.append(reply)
        raw_id = save_memory_fast("user", user_input)
        _persist_g_reply(reply)
        yield reply
        return

    quick = _quick(user_input)
    if quick:
        print("[Brain: quick]")
        RECENT_G_REPLIES.append(quick)
        raw_id = save_memory_fast("user", user_input)
        _persist_g_reply(quick)
        queue_for_extraction(user_input, raw_id)
        yield quick
        return

    # ── Screen-sight: answer "what's on my screen" from REAL windows ──
    # Must run before chat routing so the model can't confabulate the
    # screen from stale memory entities. Grounded in a live enumeration.
    if _is_screen_query(user_input):
        print("[Brain/stream: screen-query -> grounded window report]")
        reply = _answer_screen_query(user_input)
        RECENT_G_REPLIES.append(reply)
        raw_id = save_memory_fast("user", user_input)
        _persist_g_reply(reply)
        for sentence in _split_sentences(reply):
            yield sentence
        return

    # ── Self-awareness: answer "what can you do / which MCP / tools" ──
    # from a live capability snapshot, before chat can dismiss it.
    if _is_self_query(user_input):
        print("[Brain/stream: self-query -> grounded capability report]")
        reply = _answer_self_query(user_input)
        RECENT_G_REPLIES.append(reply)
        raw_id = save_memory_fast("user", user_input)
        _persist_g_reply(reply)
        for sentence in _split_sentences(reply):
            yield sentence
        return

    # ── Swarm: multi-agent panel for explicit hard-reasoning asks ──
    if _is_swarm_query(user_input):
        print("[Brain/stream: swarm -> multi-agent reasoning]")
        try:
            from agentic.swarm import run_swarm
            # Push the swarm's perspectives into the live Mind view so the
            # multi-agent split is VISIBLE (the orchestrator's stage
            # listener — set by shell.py — drives that panel).
            def _swarm_emit(stage, status, *, reasoning="",
                            result_summary=None, extra=None):
                try:
                    import time as _t
                    from agentic import orchestrator as _orch
                    if _orch._stage_listener:
                        _orch._stage_listener({
                            "run_id": "swarm", "stage": stage, "status": status,
                            "reasoning": reasoning, "tool": "swarm", "args": None,
                            "result_summary": result_summary, "extra": extra or {},
                            "t_ms": int(_t.time() * 1000),
                        })
                except Exception:
                    pass
            reply = run_swarm(user_input, emit=_swarm_emit).get("answer") or ""
        except Exception as exc:
            print(f"[Brain/stream] swarm failed: {exc}")
            reply = ""
        if reply:
            RECENT_G_REPLIES.append(reply)
            raw_id = save_memory_fast("user", user_input)
            _persist_g_reply(reply)
            for sentence in _split_sentences(reply):
                yield sentence
            return
        # swarm failed -> fall through to normal path

    # ── Sub-agents: spawn workers for an explicit complex multi-part job ──
    if _is_subagent_query(user_input):
        print("[Brain/stream: sub-agents -> spawn workers]")
        try:
            from agentic.subagents import run_subagents
            reply = run_subagents(
                user_input, emit=_orch_emit_adapter("subagents")
            ).get("answer") or ""
        except Exception as exc:
            print(f"[Brain/stream] sub-agents failed: {exc}")
            reply = ""
        if reply:
            RECENT_G_REPLIES.append(reply)
            raw_id = save_memory_fast("user", user_input)
            _persist_g_reply(reply)
            for sentence in _split_sentences(reply):
                yield sentence
            return

    # ── 1. Non-blocking save ──────────────────────────────────
    raw_id = save_memory_fast("user", user_input)

    # ── 2. Queue for background extraction ───────────────────
    queue_for_extraction(user_input, raw_id)

    # ── 2a. Control layer (PART 5 fs + PART 6 visual) ────────
    if control.has_pending():
        print("[CONTROL] resuming pending confirmation")
        reply = control.handle_pending(user_input)
        RECENT_G_REPLIES.append(reply)
        _persist_g_reply(reply)
        for sentence in _split_sentences(reply):
            yield sentence
        return

    # Deterministic open-app fast path — see think() for rationale.
    if not has_active_action() and _looks_like_open_app(user_input):
        if CONTROL_ENABLED:
            print("[CONTROL] routing open_app (deterministic fast path)")
            reply = control.execute_open_app(user_input)
        else:
            reply = "Control's off. Flip it on first."
        if reply:  # empty = visual engine unavailable → fall through to agentic
            RECENT_G_REPLIES.append(reply)
            _persist_g_reply(reply)
            for sentence in _split_sentences(reply):
                yield sentence
            return

    # Continuity layer: if the user is confirming an offer G made
    # in its previous reply ("yeah do that" -> the offer), rewrite
    # the input to the offered objective and force an agentic
    # route. Skipped when the classifier would already say ACTION;
    # the resolver only fires for confirmations (which the
    # classifier mis-routes as conversation).
    _resolved_input, _resolved_offer = _resolve_pending_offer(user_input)
    if _resolved_offer:
        user_input = _resolved_input
        _force_agentic = True
    else:
        _force_agentic = False

    # Agentic router owns ANY tier with a summary (tool OR vision) —
    # see the longer comment in think(). Fall-through to the legacy
    # classifier only happens when the router itself raised, which is
    # the catastrophic case. Without this short-circuit the legacy
    # path re-classifies the SAME input as chat and produces a
    # fallback that lies about the engine's actual result.
    # LLM intent gate (replaces the keyword/regex check). Biased
    # toward conversation — banter never reaches the agentic layer.
    if not has_active_action() and (_force_agentic or _classify_action_intent(user_input)):
        # Preference resolution — same flow as think(); see there for
        # rationale. The voice line is yielded first so streaming TTS
        # can play it while the browser tool does its work.
        routing_input = user_input
        if _is_open_ended_preference(user_input):
            try:
                resolved = _resolve_preference(user_input)
            except Exception as exc:
                print(f"[Brain/stream] preference resolution crashed: "
                      f"{exc}")
                resolved = None
            if resolved and resolved.get("objective"):
                print(f"[Brain/stream] preference resolved: "
                      f"{user_input!r} -> {resolved['objective']!r}")
                routing_input = resolved["objective"]
                if resolved.get("voice"):
                    RECENT_G_REPLIES.append(resolved["voice"])
                    for sentence in _split_sentences(resolved["voice"]):
                        yield sentence
            else:
                print(f"[Brain/stream] preference detected but "
                      f"resolution returned nothing — passing raw")

        print(f"[Brain/stream] -> orchestrator (input: "
              f"{routing_input[:80]!r})")
        global _agentic_active
        _orch_blocked_s = False
        with _AGENTIC_LOCK:
            if _agentic_active:
                _orch_blocked_s = True
            else:
                _agentic_active = True
        if _orch_blocked_s:
            print("[Brain/stream] agentic already running — returning busy reply")
            _busy_s = "already handling something — give me a second."
            RECENT_G_REPLIES.append(_busy_s)
            _persist_g_reply(_busy_s)
            yield _busy_s
            return
        try:
            # 2026-06-08: REASON->ACT->OBSERVE multi-step engine.
            from agentic.orchestrator import orchestrate as _agentic_route
            _r = _agentic_route(routing_input)
        except Exception as exc:
            print(f"[Brain/stream] orchestrator raised: {exc}")
            _r = None
        finally:
            with _AGENTIC_LOCK:
                _agentic_active = False
        if _r:
            print(f"[Brain/stream] router returned: "
                  f"tier={_r.get('tier')!r} tool={_r.get('tool')!r} "
                  f"success={_r.get('success')} "
                  f"summary={'<none>' if not _r.get('summary') else repr(_r.get('summary')[:80])}")
        if _r and _r.get("summary"):
            print(f"[Brain/stream] short-circuiting on router summary")
            reply = _r["summary"]
            RECENT_G_REPLIES.append(reply)
            _persist_g_reply(reply)
            for sentence in _split_sentences(reply):
                yield sentence
            # ── Proactive agency ── offer the next step on a SUCCESSFUL
            # task. Phrased as an offer so a "yeah" auto-executes it via
            # the pending-offer continuity. Skipped on failures + when
            # there's no useful follow-up.
            try:
                if _r.get("success"):
                    offer = _proactive_offer(routing_input, reply)
                    if offer:
                        RECENT_G_REPLIES.append(offer)
                        _persist_g_reply(offer)
                        for sentence in _split_sentences(offer):
                            yield sentence
            except Exception as _po_exc:
                print(f"[Brain/stream] proactive offer skipped: {_po_exc}")
            return
        # API failure guard — same as in think(). Prevents the chat
        # model from hallucinating completion when the whole API key
        # is exhausted and the orchestrator returned summary=None.
        if _r and not _r.get("summary") and _r.get("error"):
            _orch_err = str(_r["error"]).lower()
            _api_fail = any(s in _orch_err for s in (
                "403", "permissiondenied", "rate limit", "key limit",
                "quota", "billing", "exceeded",
            ))
            if _api_fail:
                print(f"[Brain/stream] orchestrator API failure detected "
                      f"({_r['error'][:80]}) — emitting graceful fallback")
                reply = ("my AI routing hit a snag — try again in a sec "
                         "and I'll pick it right back up")
                RECENT_G_REPLIES.append(reply)
                _persist_g_reply(reply)
                yield reply
                return
        print(f"[Brain/stream] router had no summary -> falling through "
              f"to chat")

    # See think() for why open_app is NOT routed from the classifier.
    if not has_active_action() and _has_control_hint(user_input):
        _info = classify_intent(user_input)
        _atype = _info.get("action_type")
        if _atype == "file_operation":
            if CONTROL_ENABLED:
                print("[CONTROL] routing fresh file_operation objective")
                reply = control.execute_file_objective(user_input)
            else:
                reply = "Control's off. Flip it on first."
            RECENT_G_REPLIES.append(reply)
            _persist_g_reply(reply)
            for sentence in _split_sentences(reply):
                yield sentence
            return
        if _atype == "pc_control":
            # 2026-06-02: silent fall-through to chat. See mirror
            # branch in think() — the robotic refusal broke G's
            # persona on near-action turns; G now responds in-
            # character via the chat path below.
            print("[CONTROL/stream] pc_control: no tool matches — "
                  "fall through to chat (silent)")
            # Intentional: no `reply`, no yield, no return.

    # ── 2b. Agentic routing (Phase 2 Step C) ─────────────────
    if should_handle_as_action(user_input):
        agent_reply = handle_action_turn(user_input)
        if agent_reply is not None:
            RECENT_G_REPLIES.append(agent_reply)
            _persist_g_reply(agent_reply)
            for sentence in _split_sentences(agent_reply):
                yield sentence
            return
        # abandoned / not truly actionable → fall through to chat

    # ── 3. Memory block — SQL only, no network ────────────────
    mem_block = _build_mem_block([], user_input)

    # ── 4. Route + stream ─────────────────────────────────────
    intent = classify(user_input)
    print(f"[Brain: {intent} (stream)]")
    system = _build_system(mem_block, user_input=user_input)
    # No-fake-completion guard — see think() for the rationale.
    if _has_control_hint(user_input):
        system += (
            "\n\nCRITICAL: The user's last message looked like an action request "
            "(launch / open / create / click / send / run / copy / move / find …) "
            "but NO tool was executed for this turn — likely classifier failed or "
            "no route matched. You did NOT do whatever they asked. Do NOT say "
            "'done', 'opened', 'launched', 'sent', 'created', or any completion "
            "phrasing. Say 'I didn't actually do that' or 'try saying it again' "
            "instead. Faking success here is a hard violation."
        )

    collected: list[str] = []

    print(f"[Brain/stream] -> chat (intent={intent!r})")
    if intent == "default":
        try:
            for sentence in _groq_stream_sentences(system, user_input):
                collected.append(sentence)
                yield sentence
        except Exception as exc:
            # Never drop a message — emit a short holler instead of
            # silence if the streaming chat call blows up.
            print(f"[Brain/stream] groq stream raised: "
                  f"{exc.__class__.__name__}: {exc}")
            fallback = "yo something tripped on my end — try that again"
            collected.append(fallback)
            yield fallback
    else:
        try:
            reply, model_used = _route(intent, system, user_input)
        except Exception as exc:
            print(f"[Brain/stream] chat _route raised: "
                  f"{exc.__class__.__name__}: {exc}")
            reply = "yo something tripped on my end — try that again"
            model_used = "fallback"
        print(f"[Brain/stream] chat returned: model={model_used} "
              f"len={len(reply or '')}")
        for sentence in _split_sentences(reply):
            collected.append(sentence)
            yield sentence

    # ── 5. Non-blocking save G reply ─────────────────────────
    full_reply = " ".join(collected)
    if full_reply:
        RECENT_G_REPLIES.append(full_reply)
        _persist_g_reply(full_reply)
