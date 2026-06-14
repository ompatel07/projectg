"""Retrieval surface for the knowledge store.

Two ways the rest of G reaches retrieved knowledge:

  1. `knowledge_search` Tool — registered in REGISTRY so the
     orchestrator (REASON path) can call it MULTIPLE times within
     a single task. Each call accepts a focused query string,
     runs embed -> top-k cosine -> returns chunks WITH source
     attribution. The model is encouraged to issue several
     targeted sub-queries rather than one shallow pull.

  2. `retrieve_for_brain(user_text)` — called from brain.py's
     mem_block builder on EACH conversational turn. Derives the
     topical query from the user's message (NOT the full prompt
     framing — task-framing words like "work on this, reference
     the book" would dilute the embedding signal). Filters by a
     relevance threshold so casual chat ("how are you") doesn't
     trigger knowledge injection.

Every chunk returned carries its source metadata. The orchestrator
ground-truth verifier can then check claims against the source —
foundation for the content-truth check the brief reserved for v2.
"""
from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional

from . import knowledge_store as store
from . import knowledge_embed as embed_mod


# ── Tunables ───────────────────────────────────────────────────
# Below this cosine the chunk is considered too off-topic to be
# worth burning prompt tokens on. 0.30 picked empirically:
# OpenAI text-embedding-3-small puts loosely-related content
# around 0.20-0.35, real-on-topic around 0.45-0.75.
AUTO_INJECT_THRESHOLD = 0.30
AUTO_INJECT_TOP_K     = 4
TOOL_DEFAULT_K        = 6

# Minimum user-message length to trigger auto-injection. Short
# replies ("yes", "ok", "no") are conversational and shouldn't
# burn an embedding call.
AUTO_INJECT_MIN_QUERY_CHARS = 12


# ── Query derivation ───────────────────────────────────────────
# Words that indicate the user is FRAMING a task, not asking for
# specific content. They dilute embeddings; strip them when
# deriving a retrieval query from the raw user message.
_FRAMING_PATTERNS = [
    # Multi-word framings — keep these first so they strip whole
    # phrases rather than letting later patterns chew them up.
    r"\b(?:work on this|reference the book|using the book|"
    r"based on (?:the )?(?:book|doc|document|notes|knowledge|file|pdf)|"
    r"according to (?:the )?(?:book|doc|document|notes|knowledge|file|pdf)|"
    r"in (?:the )?(?:book|doc|document|notes|knowledge|file|pdf)|"
    r"check (?:the )?(?:book|doc|document|notes|knowledge|file|pdf)|"
    r"what does (?:the )?(?:book|doc|document|notes|knowledge|file|pdf) say (?:about)?|"
    r"from (?:the )?(?:book|doc|document|notes|knowledge|file|pdf)|"
    # Bare "the document/book/PDF/file" references — the user is
    # pointing at the stored doc, not asking about the concept
    # 'document'. Strip so the embedding gets the actual topic.
    r"(?:the |my |your )?(?:book|doc|document|notes|knowledge|file|pdf)|"
    # Generic conversational verbs that dilute embeddings.
    r"look up|consult|read|tell me|explain|help me|"
    r"give me|write me|i want|i need|can you|could you|"
    r"please|let's|do this|here's)\b",
]
_FRAMING_RE = re.compile("|".join(_FRAMING_PATTERNS), re.IGNORECASE)

# Detector for EXPLICIT doc references — "the document", "the book",
# "the PDF I gave you", "in your notes", etc. When this fires AND
# the store is non-empty, the user clearly INTENDS retrieval. We
# lower the threshold (less strict) AND surface a "searched but
# nothing matched" signal to the brain when no chunks hit, so G
# can honestly say "the doc doesn't cover that" instead of "you
# dropped that out of nowhere."
_EXPLICIT_DOC_REF_RE = re.compile(
    r"\b(?:the|my|your)\s+(?:book|doc|document|notes|knowledge|file|pdf)\b"
    r"|\b(?:in|from)\s+(?:the\s+)?(?:book|doc|document|notes|knowledge|file|pdf)\b"
    r"|\b(?:i\s+(?:gave|fed|shared)|you\s+have)\b.*?\b(?:book|doc|document|notes|file|pdf)\b"
    r"|\b(?:what\s+does\s+(?:the|it|this))\s+(?:book|doc|document|notes|file|pdf)?\s*say\b",
    re.IGNORECASE,
)


def derive_query(user_text: str) -> str:
    """Strip task-framing words so the residual is the actual
    topic. E.g. 'reference the book and tell me about chloroplasts'
    -> 'about chloroplasts'. If stripping leaves an empty string,
    return the original (no-op fallback)."""
    stripped = _FRAMING_RE.sub(" ", user_text or "").strip()
    # Strip bracketed placeholders left over from test templates,
    # e.g. "[martyrs day]" -> "martyrs day". User pastes these
    # surprisingly often; the brackets only hurt the embedding.
    stripped = re.sub(r"[\[\]\{\}]", " ", stripped)
    stripped = re.sub(r"\s+", " ", stripped).strip()
    return stripped or (user_text or "").strip()


def references_stored_doc(user_text: str) -> bool:
    """True iff the user's message explicitly points at stored
    knowledge ('the doc', 'the book I gave you', 'in your notes',
    'what does the document say', etc.). Used to lower the
    auto-inject threshold + surface a 'searched-but-empty' hint."""
    return bool(_EXPLICIT_DOC_REF_RE.search(user_text or ""))


# ── Search ─────────────────────────────────────────────────────
def search(query: str,
           k: int = TOOL_DEFAULT_K,
           kinds: Optional[List[str]] = None,
           source_ids: Optional[List[str]] = None,
           ) -> List[Dict[str, Any]]:
    """Run an embed + top-k cosine. Returns [] silently when the
    store is empty or the embedding backend is unavailable —
    callers can branch on len(result) without try/except."""
    if not query or not query.strip():
        return []
    if store.is_empty():
        return []
    try:
        qvec = embed_mod.embed_one(query)
    except Exception as exc:
        print(f"[Knowledge/search] embed failed: {exc}")
        return []
    try:
        return store.search(qvec, k=k, kinds=kinds, source_ids=source_ids)
    except Exception as exc:
        print(f"[Knowledge/search] store search failed: {exc}")
        return []


# Threshold used when the user explicitly references the stored
# doc ("the book", "the PDF I fed you", etc.). Much more
# permissive — the intent is clear, so a marginal-but-related
# chunk is still worth injecting.
EXPLICIT_REF_THRESHOLD = 0.15


# ── Auto-inject for brain mem_block ────────────────────────────
def retrieve_for_brain(user_text: str,
                       k: int = AUTO_INJECT_TOP_K,
                       threshold: float = AUTO_INJECT_THRESHOLD,
                       ) -> Dict[str, Any]:
    """Called from brain._build_mem_block. Returns a dict shape:
      {"hits": [...above-threshold chunks...],
       "explicit_ref": bool,   # user said 'the document' / 'the book' etc
       "top_misses": [...]     # only when explicit_ref + no hits above threshold
      }
    so brain.py can tell G honestly when a doc-reference query
    found nothing useful (instead of replying as if no doc were
    ever fed). Always returns a dict — never raises."""
    empty = {"hits": [], "explicit_ref": False, "top_misses": []}
    if not user_text or len(user_text.strip()) < AUTO_INJECT_MIN_QUERY_CHARS:
        return empty
    if store.is_empty():
        return empty
    if not embed_mod.is_available():
        return empty
    explicit = references_stored_doc(user_text)
    # Lower the bar when the user explicitly points at the store.
    active_threshold = EXPLICIT_REF_THRESHOLD if explicit else threshold
    # When explicit, pull more candidates too — gives the brain
    # better odds of seeing the right chunk even if scores are low.
    active_k = max(k, 6) if explicit else k
    query = derive_query(user_text)
    hits = search(query, k=active_k)
    above = [h for h in hits if h.get("score", 0.0) >= active_threshold]
    # If the user clearly referenced the doc but nothing cleared
    # even the lowered bar, surface the top-3 misses so brain.py
    # can render a "searched store, closest hits were N/N/N" hint.
    top_misses: List[Dict[str, Any]] = []
    if explicit and not above:
        top_misses = hits[:3]
    return {"hits": above,
            "explicit_ref": explicit,
            "top_misses": top_misses}


def format_for_mem_block(hits: List[Dict[str, Any]]) -> str:
    """Render retrieved chunks for inclusion in the brain's
    [MEMORY CONTEXT] block. Each chunk gets source attribution
    so the model knows where the content came from (and the
    user-facing summary later can cite it)."""
    if not hits:
        return ""
    lines = ["[KNOWLEDGE — retrieved from your store, treat as grounded]"]
    for h in hits:
        src = h.get("source_title") or h.get("source_id") or "?"
        chunk_idx = h.get("chunk_index", 0)
        score = h.get("score", 0.0)
        text = (h.get("text") or "").strip()
        if len(text) > 600:
            text = text[:600] + "..."
        lines.append(
            f"[{src} · chunk {chunk_idx} · score {score:.2f}]\n{text}"
        )
    return "\n".join(lines)


# ── Tool registration (orchestrator surface) ───────────────────
def _knowledge_search_handler(args: Dict[str, Any]) -> Dict[str, Any]:
    """Tool envelope. Args:
      query  (REQUIRED, str)
      k      (int, default 6)
      kind   ('content'|'summary'|'all', default 'all')
    Returns chunks with source metadata."""
    query = (args.get("query") or "").strip()
    if not query:
        return {"success": False, "result": None,
                "error":  "knowledge_search: 'query' is required",
                "summary": None}
    try:
        k = int(args.get("k", TOOL_DEFAULT_K))
    except (TypeError, ValueError):
        k = TOOL_DEFAULT_K
    kind = (args.get("kind") or "all").lower()
    kinds: Optional[List[str]] = None
    if kind in ("content", "summary"):
        kinds = [kind]

    if store.is_empty():
        return {
            "success": True, "error": None,
            "result":  {"hits": [], "text": "(knowledge store is empty)"},
            "summary": "Nothing in the knowledge store yet.",
        }
    if not embed_mod.is_available():
        return {
            "success": False, "result": None,
            "error":  ("no embedding key set; add OPENAI_API_KEY to .env"),
            "summary": None,
        }

    hits = search(query, k=k, kinds=kinds)
    # Build a flat text payload REASON can read directly via the
    # `[gist: ...] raw_text` heuristic in _format_history. Keep
    # the structured `hits` for any downstream code that wants
    # to look at scores / source_ids.
    if not hits:
        return {
            "success": True, "error": None,
            "result":  {"hits": [], "text": (
                f"(no chunks above relevance threshold for query "
                f"{query!r})")},
            "summary": "No matching knowledge for that query.",
        }
    text = format_for_mem_block(hits)
    return {
        "success": True, "error": None,
        "result":  {"hits": hits, "text": text},
        "summary": (f"Found {len(hits)} relevant chunk(s) "
                    f"(top score {hits[0]['score']:.2f})."),
    }


_KNOWLEDGE_SEARCH_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "query": {
            "type": "string",
            "description": (
                "The specific topic / question to retrieve about. "
                "Write a focused phrase, NOT the user's original "
                "framing. E.g. 'photosynthesis Calvin cycle steps' "
                "not 'tell me about photosynthesis from the book'."
            ),
        },
        "k": {
            "type": "integer",
            "default": 6,
            "description": "How many chunks to retrieve. Default 6.",
        },
        "kind": {
            "type": "string",
            "enum": ["all", "content", "summary"],
            "default": "all",
            "description": (
                "'content' for raw chunks, 'summary' for per-section "
                "summaries (whole-doc questions), 'all' for both."
            ),
        },
    },
    "required": ["query"],
}


def register_knowledge_search_tool() -> None:
    """Register `knowledge_search` in the live REGISTRY. Called
    at agentic package import."""
    from .registry import Tool, register
    register(Tool(
        name="knowledge_search",
        description=(
            "Search G's PERSISTENT knowledge store — documents the "
            "user has fed via the Knowledge page (PDFs, pasted text, "
            "URLs). Call this MULTIPLE times in a task when you need "
            "different pieces of information from the same source; "
            "each query should be a FOCUSED topic, not the user's "
            "raw framing. Returns chunks with source attribution. "
            "Use when the user references 'the book', 'my notes', "
            "'the doc I gave you', or when grounded reference is "
            "explicitly needed. The store is empty when nothing has "
            "been ingested — the tool returns a clear empty signal "
            "in that case (don't loop on it)."
        ),
        input_schema=_KNOWLEDGE_SEARCH_SCHEMA,
        handler=_knowledge_search_handler,
        post_process=False,    # native tool; we shape our own summary
        is_skill=False,
    ))
