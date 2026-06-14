"""Universal MCP-result post-processor.

Every MCP tool returns raw API output — search snippets, GitHub
issues, calendar events, whatever the server emits. That raw output
is INPUT, not the voice line G speaks. This module digests it through
G's brain (with the personality prompt in scope) and produces a
clean, in-character response that answers the user's actual question.

Single function: process_mcp_result(objective, tool_name, raw_text).

It applies to ALL MCP tools — no per-tool code. Adding a new MCP
server later (GitHub, Linear, Notion, …) automatically gets the same
treatment because the router runs this layer on any tool flagged
with `post_process=True` (mcp_integration sets that flag on every
tool it registers).

Returns:
  - on success: a string — the cleaned voice line to speak.
  - on failure / empty input: None — caller falls back to the raw
    summary the handler produced (better than silence).
"""
from __future__ import annotations

from typing import Optional


def _log(msg: str) -> None:
    print(f"[MCP/process] {msg}", flush=True)


# Cap on the raw text we send to the processor LLM. Exa returns ~18k
# chars on a 5-result web_search; that's worth processing but we
# don't need to ship every token. Empirically 8000 chars covers the
# top results, citations, and snippets while keeping the LLM call
# under a couple of seconds on deepseek-v4-pro.
_RAW_CAP_CHARS = 8000

# Hard wall-clock cap on the processor call. Beyond this we abandon
# the post-processing and fall back to the raw summary so the user
# isn't left in silence by a slow brain call.
_PROCESS_TIMEOUT_S = 25.0


_PROCESSOR_SYSTEM_OVERLAY = """\

A TOOL JUST RAN on Ghost's behalf and returned raw output. Your job is to read that output and tell Ghost what he asked about IN YOUR OWN VOICE.

Rules for this turn ONLY (override no_fluff-brevity if the question needs depth — see register rules in your main persona):

  1. NEVER dump raw output. No bullet lists of URLs. No "Title: ... URL: ... Published: ..." API-shaped lines. No "based on the search results" / "the tool returned" preamble.

  2. Answer the question first, then add what's interesting. If Ghost asked "what's the latest on X", the answer goes in sentence one. Sources / dates / extra context follow if useful.

  3. If the raw output is irrelevant, empty, or doesn't actually answer the question — say so honestly. "Couldn't find anything solid on that, want me to try a different angle?" Never invent. Never paper over a thin result with confident bullshit.

  4. Length follows the register, same as always. Casual lookup → short conversational answer. Research / depth question → engaged paragraphs. Don't one-line a deep question. Don't paragraph a casual one.

  5. Don't quote URLs verbatim unless Ghost specifically asked for sources. He can read them in the result panel; your job is the human read on what they say.

  6. Stay in character. You're G. Sharp, dry, opinionated, his brother. Talk like one.

Output: just the response. No headers, no quoting the question, no announcing what you're about to do. Just answer."""


def _truncate(text: str) -> str:
    """Head + tail truncation — many tool results put the most
    relevant content up front, but citations / metadata can land at
    the bottom. Keep both ends if we have to cut."""
    if len(text) <= _RAW_CAP_CHARS:
        return text
    head_size = _RAW_CAP_CHARS - 800
    tail_size = 600
    head = text[:head_size]
    tail = text[-tail_size:]
    return (
        head
        + f"\n\n[... {len(text) - head_size - tail_size:,} chars "
        + "truncated for token economy ...]\n\n"
        + tail
    )


def process_mcp_result(objective: str,
                       tool_name: str,
                       raw_text: str,
                       ) -> Optional[str]:
    """Send raw MCP output through G's brain and return a clean,
    in-character voice line. Returns None on empty input or LLM
    failure — caller falls back to the handler's own summary."""
    if not raw_text or not raw_text.strip():
        _log(f"empty raw_text for {tool_name!r} — skipping post-process")
        return None
    if not objective or not objective.strip():
        # No user context to anchor the answer to. We could still
        # summarise, but without the question the result is ambiguous —
        # let the handler's raw head do the job.
        _log(f"no objective for {tool_name!r} — skipping post-process")
        return None

    capped = _truncate(raw_text)
    user_prompt = (
        f"GHOST ASKED:\n{objective.strip()}\n\n"
        f"TOOL CALLED: {tool_name}\n\n"
        f"RAW TOOL OUTPUT (may be truncated):\n{capped}\n\n"
        f"Tell Ghost what he asked about, in your voice. Answer the "
        f"question first, then add what's interesting. Match the "
        f"register — casual question → short answer; depth question → "
        f"engaged paragraphs. Don't dump raw fields. Don't invent."
    )

    try:
        # Persona system prompt + the processing overlay so G stays
        # in character across the entire chain (router-classified,
        # tool-executed, result-processed, finally-spoken).
        from config import SYSTEM_PROMPT as _PERSONA
        from config import MODEL_REASON, MODEL_DEFAULT
        from vertex_llm import generate_text
        system = _PERSONA + "\n\n" + _PROCESSOR_SYSTEM_OVERLAY
        # max_tokens=3000: deepseek-v4-pro is a reasoning model and
        # burns 500-2000 hidden thinking tokens before emitting
        # visible content. At 700 we hit finish_reason=length with
        # zero visible output (the empty-return bug observed
        # 2026-06-04). 3000 leaves room for thinking + a substantive
        # answer.
        reply = generate_text(
            MODEL_REASON,
            system,
            user_prompt,
            max_tokens=3000,
            temperature=0.6,
            timeout=_PROCESS_TIMEOUT_S,
        )
        cleaned = (reply or "").strip()
        if not cleaned:
            # Reasoning model burned the budget on thinking with
            # nothing visible left. Fall back to the lighter default
            # model — non-thinking, emits visible content directly.
            _log(f"{tool_name!r}: reasoning model returned empty, "
                 f"retrying with MODEL_DEFAULT")
            reply = generate_text(
                MODEL_DEFAULT,
                system,
                user_prompt,
                max_tokens=1200,
                temperature=0.6,
                timeout=_PROCESS_TIMEOUT_S,
            )
            cleaned = (reply or "").strip()
    except Exception as exc:
        _log(f"LLM failed for {tool_name!r}: "
             f"{exc.__class__.__name__}: {exc}")
        return None

    if not cleaned:
        _log(f"both processors returned empty for {tool_name!r}")
        return None
    _log(f"{tool_name!r}: {len(raw_text):,} raw -> "
         f"{len(cleaned):,} processed chars")
    return cleaned
