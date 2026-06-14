"""Single embedding function for the knowledge store.

Provider-agnostic by design: the call sits behind ONE function
(`embed`) gated by ONE env var (`EMBEDDING_API_KEY`, falls back to
`OPENAI_API_KEY`). Swapping providers later means changing this
file only; no callers know which backend is live.

Default model: text-embedding-3-small (1536 dims, $0.02/1M
tokens — cents per book). Override with `EMBEDDING_MODEL` env
var.

A failed embedding call must NOT crash the orchestrator — callers
get an exception they can wrap; the ingest pipeline marks the
source `failed` and continues serving prior content.
"""
from __future__ import annotations

import os
import time
from typing import List, Sequence


DEFAULT_MODEL = "text-embedding-3-small"
# OpenAI accepts up to 2048 inputs per request; we batch at 96 to
# keep individual HTTP roundtrips well under the request timeout.
BATCH_SIZE = 96


def _get_api_key() -> str:
    k = (os.environ.get("EMBEDDING_API_KEY")
         or os.environ.get("OPENAI_API_KEY") or "").strip()
    if not k:
        raise RuntimeError(
            "No embedding key set. Add OPENAI_API_KEY (or "
            "EMBEDDING_API_KEY) to .env. text-embedding-3-small "
            "is ~$0.02/1M tokens; a typical book costs pennies."
        )
    return k


def _get_model() -> str:
    return (os.environ.get("EMBEDDING_MODEL") or DEFAULT_MODEL).strip()


def embed(texts: Sequence[str]) -> List[List[float]]:
    """Embed a list of strings. Returns a list of float vectors,
    parallel to `texts`. Batches transparently. Raises on hard
    auth / network failure — caller decides what to do."""
    if not texts:
        return []
    # Lazy import — OpenAI SDK isn't a hard dependency of the
    # rest of G. If it's missing we surface a clear hint.
    try:
        from openai import OpenAI
    except Exception as exc:
        raise RuntimeError(
            f"openai SDK not importable: {exc}. "
            f"Install with `pip install openai`."
        )
    client = OpenAI(api_key=_get_api_key())
    model = _get_model()
    out: List[List[float]] = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = list(texts[i:i + BATCH_SIZE])
        # OpenAI client retries internally for transient 5xx; we
        # add one outer retry to ride out the rare cold connection
        # without a hard fail.
        last_exc: Exception = RuntimeError("no attempt made")
        for attempt in range(2):
            try:
                resp = client.embeddings.create(input=batch, model=model)
                out.extend([d.embedding for d in resp.data])
                break
            except Exception as exc:
                last_exc = exc
                if attempt == 0:
                    time.sleep(0.7)
                    continue
                raise RuntimeError(
                    f"embedding call failed for batch {i}-{i+len(batch)} "
                    f"of {len(texts)} after retry: {exc}"
                ) from last_exc
    return out


def embed_one(text: str) -> List[float]:
    """Convenience for the query-side (knowledge_search) — embed
    a single string. Same call shape, single result."""
    vecs = embed([text])
    if not vecs:
        raise RuntimeError("embed() returned empty result for non-empty input")
    return vecs[0]


def is_available() -> bool:
    """Cheap pre-check the Knowledge page can show: 'embedding
    key present?'. Doesn't make a network call."""
    return bool((os.environ.get("EMBEDDING_API_KEY")
                 or os.environ.get("OPENAI_API_KEY") or "").strip())
