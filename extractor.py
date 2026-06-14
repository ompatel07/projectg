"""
extractor.py — Entity extraction for Project G memory system.

Queue-based architecture — one batched Gemini call every 10 seconds instead
of one call per turn. Eliminates 429 storms on high-turn-rate sessions.

Public API
----------
queue_for_extraction(user_message, raw_id)  — instant append, no network
extract_and_store(user_message, raw_id)     — direct single-turn (legacy)
"""

import json
import re
import threading
import time
from datetime import datetime

from llm_backends import role_model  # all roles resolve to claude-sonnet-4-6
from memory import Memory
from vertex_llm import generate_text

# Resolved at call-time so a runtime backend flip (LLM_BACKEND change)
# is picked up without restart — _extract_model() always returns the
# active backend's 'extract' role model.
def _extract_model() -> str:
    return role_model("extract") or "meta-llama/Llama-3.3-70B-Instruct-Turbo"


_BATCH_INTERVAL  = 10    # seconds between batch runs
_MAX_BATCH       = 20    # cap per LLM call (safety)


# ── Retry helper ──────────────────────────────────────────────

def _backoff_call(fn, *args, **kwargs):
    """
    Call fn() with exponential backoff on transient network OR rate-limit errors.
    Retries at 1s, 2s, 4s then raises. Non-retryable errors re-raise immediately.

    Retryable:
      - 429 / quota / resource_exhausted   (rate limit)
      - Server disconnected / EOF / SSL / connection reset / timeout
        (transient network — exactly the failures that were dropping the
        intent classifier to chat and causing G to hallucinate "done")
    """
    delays = [1, 2, 4]
    last_exc = None
    for attempt, delay in enumerate(delays):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            msg = str(exc).lower()
            rate_limited = (
                "429" in msg or "quota" in msg
                or "resource_exhausted" in msg or "resourceexhausted" in msg
            )
            transient_net = any(h in msg for h in (
                "server disconnect", "eof", "ssl", "connection reset",
                "connection abort", "connection refused", "remote end closed",
                "broken pipe", "timed out", "timeout", "name resolution",
                "temporarily unavailable", "deadline exceeded",
            ))
            if rate_limited or transient_net:
                last_exc = exc
                kind = "rate limit" if rate_limited else "network"
                print(f"[Extractor] {kind} error (attempt {attempt + 1}/3), retrying in {delay}s: {str(exc)[:90]}")
                time.sleep(delay)
            else:
                raise
    raise last_exc


# ── Prompts ───────────────────────────────────────────────────

_SINGLE_SYSTEM_PROMPT = """\
Extract entities worth tracking long-term from the user's message.
Output JSON only, no preamble.

Schema:
{
  "entities": [
    {
      "name": "string (canonical, lowercase if generic)",
      "type": "person | project | commitment | decision | thing",
      "state": "free-text current state, one sentence max",
      "context": "short excerpt from the message"
    }
  ]
}

Rules:
- Only extract entities significant enough to matter days or weeks later
- Ignore filler, small talk, transient mentions
- For people: name + relationship/status
- For projects: name + current phase/status
- For commitments: the user explicitly committed to a CONCRETE action with a
  clear subject AND ideally a deadline. The commitment NAME must summarize
  the action (verb + object), not be a deictic pronoun ("this", "that",
  "it", "something"). Examples:
    OK     -> "call mom on saturday", "ship the auth PR by friday"
    NOT OK -> "look at this", "investigate the issue", "do something",
              "check that"
  If you can't write a one-sentence concrete action + subject, DON'T
  extract it as a commitment.
- For decisions: what changed (from X to Y format)
- For things: only if recurring or notable
- NEVER extract transient computer/app actions or UI state as entities.
  Opening an app, sending a message, clicking, navigating, "whatsapp
  opened", "chrome active", "message sent to X", "youtube open" are
  EPHEMERAL commands — not durable facts. Skip them entirely. (A PERSON
  the user actually knows can still be extracted, but their state must be
  a real relationship/fact, never "contacted via WhatsApp" or "received
  a message".)
- If nothing significant, return {"entities": []}
"""

_BATCH_SYSTEM_PROMPT = """\
Extract entities worth tracking long-term from a batch of user messages.
Each message header shows its raw_id — copy that exact integer onto every entity from that message.
Output JSON only, no preamble.

Schema:
{
  "entities": [
    {
      "raw_id": <integer>,
      "name": "string (canonical, lowercase if generic)",
      "type": "person | project | commitment | decision | thing",
      "state": "free-text current state, one sentence max",
      "context": "short excerpt from the source message"
    }
  ]
}

Rules:
- Only extract entities significant enough to matter days or weeks later
- Ignore filler, small talk, transient mentions
- For people: name + relationship/status
- For projects: name + current phase/status
- For commitments: the user explicitly committed to a CONCRETE action with a
  clear subject AND ideally a deadline. The commitment NAME must summarize
  the action (verb + object), not be a deictic pronoun ("this", "that",
  "it", "something"). Examples:
    OK     -> "call mom on saturday", "ship the auth PR by friday"
    NOT OK -> "look at this", "investigate the issue", "do something",
              "check that"
  If you can't write a one-sentence concrete action + subject, DON'T
  extract it as a commitment.
- For decisions: what changed (from X to Y format)
- For things: only if recurring or notable
- NEVER extract transient computer/app actions or UI state as entities.
  Opening an app, sending a message, clicking, navigating, "whatsapp
  opened", "chrome active", "message sent to X", "youtube open" are
  EPHEMERAL commands — not durable facts. Skip them entirely. (A PERSON
  the user actually knows can still be extracted, but their state must be
  a real relationship/fact, never "contacted via WhatsApp" or "received
  a message".)
- Copy the exact raw_id integer from the message header for each entity
- If nothing significant in the entire batch, return {"entities": []}
"""


# ── Post-LLM commitment validator ────────────────────────────
# Belt-and-suspenders for the prompt rule above: even when the model
# slips a vague commitment through, we drop it here before it can poison
# COMMITMENTS DUE forever. Cure the disease (better prompt) AND patch
# the symptom (validator) — vague commitments persist for weeks otherwise.

_VAGUE_COMMITMENT_TOKENS = (
    "this", "that", "it", "something", "stuff", "things",
    "the issue", "the thing", "the problem", "the matter",
    "unspecified", "unclear", "unknown",
)
# These verbs alone are too generic — must be paired with a real subject.
_VAGUE_COMMITMENT_VERBS = (
    "look at", "look into", "check", "investigate", "see about",
    "deal with", "handle", "figure out", "think about",
)
# Whitelist of action verbs that a real commitment name must START with.
# A commitment is a "verb + object" sentence (per the prompt), and if the
# first word isn't an action verb we're probably looking at a noun phrase
# like "Eid greeting" or "birthday message" — those describe a thing,
# not a committed action. Bug fix 2026-05-30: "Eid greeting" slipped past
# the deictic + state checks because its words are concrete (just not a
# commitment). Requiring a leading verb closes that gap.
_COMMITMENT_ACTION_VERBS = frozenset({
    # Communication
    "call", "text", "message", "email", "ping", "dm", "ring",
    "send", "reply", "respond", "answer", "forward", "share",
    "tell", "ask", "remind", "follow", "followup",
    "confirm", "cancel", "reschedule", "notify",
    # Writing / preparation
    "write", "draft", "compose", "type", "note", "log", "record",
    "prepare", "plan", "outline", "design", "sketch",
    # Building / fixing
    "build", "ship", "deploy", "release", "merge", "push",
    "fix", "patch", "update", "upgrade", "refactor", "rewrite",
    "implement", "code", "make", "create", "set",
    # Reviewing / reading
    "read", "review", "audit", "check", "verify",
    "watch", "study", "learn", "research", "look",
    # Logistics
    "buy", "order", "pay", "book", "schedule", "arrange",
    "pick", "drop", "deliver", "return", "ship",
    "submit", "file", "post", "upload", "download", "install",
    # Meet / move
    "meet", "visit", "go", "attend", "join", "host", "invite",
    "drive", "walk", "fly", "travel",
    # Generic action
    "do", "finish", "complete", "start", "begin", "wrap",
    "handle", "take", "give", "get", "grab", "fetch",
    "find", "search",
})


def _is_vague_commitment(name: str, state: str | None) -> bool:
    """True if this 'commitment' is too vague to be worth storing.
    Drops:
      - empty / whitespace names
      - pure deictic names ('this', 'that', 'it', 'something')
      - vague-verb + deictic combos ('look at this')
      - states that explicitly admit vagueness ('an unspecified issue')
      - noun-phrase names with NO action verb anywhere
        ('Eid greeting', 'birthday message', 'the meeting')
    """
    n = (name or "").strip().lower()
    s = (state or "").strip().lower()
    if not n:
        return True
    if n in {"this", "that", "it", "something"}:
        return True
    # Whole name is just a vague-verb + deictic combo, e.g. "look at this"
    for verb in _VAGUE_COMMITMENT_VERBS:
        if n == verb or n.startswith(verb + " "):
            remainder = n[len(verb):].strip()
            if not remainder or remainder in _VAGUE_COMMITMENT_TOKENS:
                return True
    for tok in ("unspecified", "unclear", "unknown", "tbd", "to be determined"):
        if tok in s:
            return True
    # Require the FIRST token to be an action verb. The prompt asks for
    # "verb + object" commitment names, so the first word should always
    # be the verb ('call mom', 'send eid greeting'). Checking only the
    # first slot avoids the noun-disguised-as-verb trap that 'birthday
    # message' falls into — "message" can be a verb ('message Sarah')
    # but as the SECOND word of a phrase that starts with a noun, it's
    # the noun sense. A leading 'to' ('to send X') is allowed for the
    # rare case the LLM emits infinitives.
    tokens = [t.strip(",.;:'\"-()[]") for t in n.replace("-", " ").split() if t]
    if tokens and tokens[0] == "to" and len(tokens) > 1:
        tokens = tokens[1:]
    if not tokens or tokens[0] not in _COMMITMENT_ACTION_VERBS:
        return True
    return False


# ── JSON parser ───────────────────────────────────────────────

def _parse_json(text: str) -> dict:
    """Strip markdown fences, parse JSON. ALWAYS returns a dict. If the
    model returns a top-level array (Gemini sometimes does), unwrap the
    first dict element so callers don't crash on .get()."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    text = text.strip()

    def _coerce(obj):
        if isinstance(obj, dict):
            return obj
        if isinstance(obj, list) and obj and isinstance(obj[0], dict):
            return obj[0]
        return {}

    try:
        return _coerce(json.loads(text))
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if m:
            try:
                return _coerce(json.loads(m.group()))
            except json.JSONDecodeError:
                pass
    return {}


# ── Deadline parser ───────────────────────────────────────────

def _parse_deadline(context: str) -> float | None:
    """
    Ask Gemini to extract a deadline datetime from a commitment context string.
    Fires a small, cheap prompt with temperature=0. Returns Unix timestamp or None.
    Runs inside the background batch worker — latency doesn't matter.
    """
    today = datetime.now().strftime("%Y-%m-%d %H:%M")
    sys_prompt = (
        f"Today is {today}. "
        "Extract a deadline datetime from a commitment context string. "
        "Output JSON ONLY: "
        '{"deadline": "YYYY-MM-DDTHH:MM:SS" or null}. '
        "No prose, no markdown fences."
    )
    user_prompt = f'Commitment: "{context}"'
    try:
        raw = _backoff_call(
            generate_text,
            _extract_model(), sys_prompt, user_prompt,
            max_tokens=512, temperature=0.0,
        )
        parsed = _parse_json(raw or "")
        dl = parsed.get("deadline")
        if dl and isinstance(dl, str) and dl.lower() not in ("null", "none", ""):
            return datetime.fromisoformat(dl).timestamp()
    except Exception as exc:
        print(f"[Extractor] deadline parse error: {exc}")
    return None


# ── Store helper ──────────────────────────────────────────────

def _store_entity(mem: Memory, raw_id: int, name: str, etype: str,
                  state: str | None, context: str | None) -> dict | None:
    """Upsert one entity into DB and link to raw_id. Returns stored dict or None."""
    name = (name or "").strip()
    if not name:
        return None
    valid_types = {"person", "project", "commitment", "decision", "thing"}
    if etype not in valid_types:
        etype = "thing"
    # Drop vague commitments before they get into the DB. A vague
    # commitment with no deadline shows up in COMMITMENTS DUE forever
    # because get_due_commitments includes NULL deadlines.
    if etype == "commitment" and _is_vague_commitment(name, state):
        print(f"[Extractor] dropping vague commitment: name={name!r} state={state!r}")
        return None
    try:
        existing  = mem.get_entity_state(name)
        old_state = existing["state"] if existing else None
        eid       = mem.get_or_create_entity(name, etype, state)
        mem.link_mention(eid, raw_id, context)
        print(f"[Extractor] {etype}: '{name}' -> entity {eid}")
        return {
            "entity_id": eid,
            "name":      name,
            "type":      etype,
            "state":     state,
            "old_state": old_state,
            "context":   context,
        }
    except Exception as exc:
        print(f"[Extractor] store error for '{name}': {exc}")
        return None


# ── Queue ─────────────────────────────────────────────────────

_queue: list[tuple[str, int]] = []   # (user_message, raw_id)
_queue_lock = threading.Lock()


def queue_for_extraction(user_message: str, raw_id: int) -> None:
    """
    Push a user turn onto the extraction queue. Returns immediately.
    The background worker drains the queue every _BATCH_INTERVAL seconds.
    """
    if not user_message or not user_message.strip():
        return
    with _queue_lock:
        _queue.append((user_message.strip(), raw_id))
    print(f"[Extractor] queued raw_id={raw_id} (queue={len(_queue)})")


# ── Batch worker ──────────────────────────────────────────────

def _single_extract(user_message: str) -> list[dict]:
    """Call the active backend's extract model for a single message.
    Returns raw entity list."""
    try:
        raw = _backoff_call(
            generate_text,
            _extract_model(), _SINGLE_SYSTEM_PROMPT, user_message.strip(),
            max_tokens=2048, temperature=0.1,
        )
    except Exception as exc:
        print(f"[Extractor] single LLM error after retries: {exc}")
        return []
    parsed = _parse_json(raw or "")
    entities = parsed.get("entities", [])
    return entities if isinstance(entities, list) else []


def _process_batch(batch: list[tuple[str, int]]) -> None:
    """
    Send batch to the active backend's extract model in one call, parse
    response, store entities. Falls back to single-prompt schema for
    batches of 1.
    """
    if len(batch) == 1:
        # Single item — use simpler prompt for better accuracy
        msg, raw_id = batch[0]
        mem = Memory()
        for ent in _single_extract(msg):
            name    = ent.get("name", "")
            etype   = ent.get("type", "thing")
            state   = (ent.get("state") or "").strip() or None
            context = (ent.get("context") or "").strip() or None
            result  = _store_entity(mem, raw_id, name, etype, state, context)
            if result and etype == "commitment" and context:
                ts = _parse_deadline(context)
                if ts:
                    mem.set_entity_deadline(result["entity_id"], ts)
                    print(f"[Extractor] deadline set for '{name}': {ts}")
        return

    # Multi-turn batch — one API call
    batch_text = "\n\n".join(
        f"[Message raw_id={raw_id}]\n{msg}"
        for msg, raw_id in batch
    )

    try:
        raw_json = _backoff_call(
            generate_text,
            _extract_model(), _BATCH_SYSTEM_PROMPT, batch_text,
            max_tokens=4096, temperature=0.1,
        )
    except Exception as exc:
        print(f"[Extractor] batch LLM error after retries: {exc}")
        return

    parsed   = _parse_json(raw_json or "")
    entities = parsed.get("entities", [])
    if not isinstance(entities, list):
        return

    valid_ids = {raw_id for _, raw_id in batch}
    mem = Memory()

    for ent in entities:
        try:
            eid_raw = int(ent.get("raw_id", 0))
        except (TypeError, ValueError):
            continue
        if eid_raw not in valid_ids:
            continue

        name    = ent.get("name", "")
        etype   = ent.get("type", "thing")
        state   = (ent.get("state") or "").strip() or None
        context = (ent.get("context") or "").strip() or None
        result  = _store_entity(mem, eid_raw, name, etype, state, context)
        if result and etype == "commitment" and context:
            ts = _parse_deadline(context)
            if ts:
                mem.set_entity_deadline(result["entity_id"], ts)
                print(f"[Extractor] deadline set for '{name}': {ts}")


def _run_batch_worker() -> None:
    """Daemon thread: wake every _BATCH_INTERVAL seconds, drain queue."""
    while True:
        time.sleep(_BATCH_INTERVAL)

        with _queue_lock:
            if not _queue:
                continue
            batch = _queue[:_MAX_BATCH]
            del _queue[:_MAX_BATCH]

        print(f"[Extractor] batch: processing {len(batch)} turn(s)...")
        try:
            _process_batch(batch)
        except Exception as exc:
            print(f"[Extractor] batch worker error: {exc}")


# ── Start background worker on import ────────────────────────

_batch_thread = threading.Thread(
    target=_run_batch_worker, daemon=True, name="extractor-batch"
)
_batch_thread.start()
print(f"[Extractor] batch worker started (interval={_BATCH_INTERVAL}s, model={_extract_model()})")


# ── Legacy direct API ─────────────────────────────────────────

def extract_and_store(user_message: str, raw_id: int) -> list[dict]:
    """
    Direct synchronous extraction. Prefer queue_for_extraction() on the hot path.
    Kept for backward-compatibility and manual/test use.
    """
    if not user_message or not user_message.strip():
        return []
    entities = _single_extract(user_message)
    mem      = Memory()
    stored   = []
    for ent in entities:
        name    = ent.get("name", "")
        etype   = ent.get("type", "thing")
        state   = (ent.get("state") or "").strip() or None
        context = (ent.get("context") or "").strip() or None
        result  = _store_entity(mem, raw_id, name, etype, state, context)
        if result:
            if etype == "commitment" and context:
                ts = _parse_deadline(context)
                if ts:
                    mem.set_entity_deadline(result["entity_id"], ts)
                    print(f"[Extractor] deadline set for '{name}': {ts}")
            stored.append(result)
    return stored
