"""Persistent RAG knowledge store for Project G.

Single-file sqlite-vec database under g_workspace/knowledge/. Mirrors
the Vault's storage spirit: zero-server, restart-survives, walked at
boot. Two ordinary tables (sources + chunks) plus one sqlite-vec
virtual table (vec_chunks) holding the embeddings.

Public surface:
  open()                       — open / create the store (singleton)
  source_exists(content_hash)  — dedupe check before ingest
  add_source(...)              — register a source row, return id
  add_chunks(source_id, [...]) — insert chunks + embeddings together
  finalize_source(source_id)   — set num_chunks / num_words / status
  list_sources()               — for the Knowledge page volume + cards
  read_source(source_id)       — title + chunks (paginated)
  search(query_vec, k, ...)    — top-k cosine similarity
  stats()                      — volume headline: sources/chunks/words/bytes

Schema:
  sources    source_id TEXT PRIMARY KEY (short content-hash slug)
             title TEXT, type ('file'|'text'|'url'), origin TEXT,
             ingested_at INT (epoch s), num_chunks, num_words,
             content_hash TEXT UNIQUE, status TEXT
  chunks     chunk_id INTEGER PK AUTOINCREMENT, source_id FK,
             chunk_index INT, text TEXT, word_count INT,
             kind ('content'|'summary')
  vec_chunks (sqlite-vec virtual)  chunk_id, embedding FLOAT[1536]

The embedding dim is fixed to 1536 (text-embedding-3-small default).
Swapping the model means re-ingesting; the brief asked for ONE
function behind ONE env var, not per-source dim juggling.
"""
from __future__ import annotations

import hashlib
import sqlite3
import struct
import time
from pathlib import Path
from threading import RLock
from typing import Any, Dict, List, Optional, Sequence, Tuple

import sqlite_vec


# ── Storage location ───────────────────────────────────────────
_KNOWLEDGE_DIR = (Path(__file__).resolve().parent.parent
                  / "g_workspace" / "knowledge")
_DB_PATH = _KNOWLEDGE_DIR / "knowledge.db"

# Fixed by text-embedding-3-small. If you swap models with different
# dims, also bump this AND wipe the store (the vec0 vtable's column
# type is fixed at creation).
EMBEDDING_DIM = 1536

_lock = RLock()
_conn: Optional[sqlite3.Connection] = None


# ── Helpers ────────────────────────────────────────────────────
def _floats_to_blob(vec: Sequence[float]) -> bytes:
    """Pack a Python list of floats into the raw little-endian
    float32 blob sqlite-vec expects."""
    return struct.pack(f"<{len(vec)}f", *vec)


def content_hash(text: str) -> str:
    """Short, stable id for dedupe + source_id. SHA-256 head."""
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:24]


# ── Connection ─────────────────────────────────────────────────
def open() -> sqlite3.Connection:
    """Get the singleton store connection. Creates the DB +
    schema on first call. Safe to call repeatedly."""
    global _conn
    with _lock:
        if _conn is not None:
            return _conn
        _KNOWLEDGE_DIR.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(
            str(_DB_PATH),
            check_same_thread=False,   # bridge slots may call from any thread
            isolation_level=None,      # autocommit
        )
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        conn.enable_load_extension(False)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        _init_schema(conn)
        _conn = conn
        return _conn


def close() -> None:
    """Close the singleton. Mostly for tests; production keeps it
    open for the process lifetime."""
    global _conn
    with _lock:
        if _conn is not None:
            try:
                _conn.close()
            except Exception:
                pass
            _conn = None


def _init_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(f"""
        CREATE TABLE IF NOT EXISTS sources (
            source_id     TEXT PRIMARY KEY,
            title         TEXT NOT NULL,
            type          TEXT NOT NULL,
            origin        TEXT,
            ingested_at   INTEGER NOT NULL,
            num_chunks    INTEGER DEFAULT 0,
            num_words     INTEGER DEFAULT 0,
            content_hash  TEXT UNIQUE NOT NULL,
            status        TEXT DEFAULT 'ready'
        );
        CREATE INDEX IF NOT EXISTS idx_sources_ingested_at
            ON sources(ingested_at DESC);

        CREATE TABLE IF NOT EXISTS chunks (
            chunk_id     INTEGER PRIMARY KEY AUTOINCREMENT,
            source_id    TEXT NOT NULL,
            chunk_index  INTEGER NOT NULL,
            text         TEXT NOT NULL,
            word_count   INTEGER NOT NULL DEFAULT 0,
            kind         TEXT NOT NULL DEFAULT 'content',
            FOREIGN KEY (source_id) REFERENCES sources(source_id)
                ON DELETE CASCADE
        );
        CREATE INDEX IF NOT EXISTS idx_chunks_source
            ON chunks(source_id, chunk_index);

        CREATE VIRTUAL TABLE IF NOT EXISTS vec_chunks
        USING vec0(
            chunk_id  INTEGER PRIMARY KEY,
            embedding FLOAT[{EMBEDDING_DIM}]
        );
    """)


# ── Source ops ─────────────────────────────────────────────────
def source_exists(hash_: str) -> Optional[str]:
    """If a source with this content_hash exists, return its
    source_id. Else None. Used by the ingest pipeline to dedupe
    BEFORE the embedding spend."""
    conn = open()
    row = conn.execute(
        "SELECT source_id FROM sources WHERE content_hash = ?",
        (hash_,),
    ).fetchone()
    return row[0] if row else None


def add_source(*,
               title: str,
               type_: str,
               origin: str,
               content_hash_: str,
               status: str = "ingesting") -> str:
    """Insert a new source row. source_id = head of content_hash.
    Returns the source_id. Raises if the content_hash already
    exists (caller should source_exists first)."""
    conn = open()
    source_id = content_hash_[:12]
    conn.execute(
        """INSERT INTO sources
           (source_id, title, type, origin, ingested_at,
            content_hash, status)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (source_id, title, type_, origin, int(time.time()),
         content_hash_, status),
    )
    return source_id


def add_chunks(source_id: str,
               chunks: List[Dict[str, Any]],
               embeddings: List[Sequence[float]]) -> None:
    """Insert N chunks with their embeddings. `chunks` is a list of
    {chunk_index, text, word_count, kind?} dicts. `embeddings` is
    the parallel list of float vectors (EMBEDDING_DIM each)."""
    if len(chunks) != len(embeddings):
        raise ValueError(
            f"chunks ({len(chunks)}) != embeddings ({len(embeddings)})"
        )
    conn = open()
    with conn:
        for ch, vec in zip(chunks, embeddings):
            cur = conn.execute(
                """INSERT INTO chunks
                   (source_id, chunk_index, text, word_count, kind)
                   VALUES (?, ?, ?, ?, ?)""",
                (source_id, ch["chunk_index"], ch["text"],
                 ch.get("word_count", 0), ch.get("kind", "content")),
            )
            chunk_id = cur.lastrowid
            conn.execute(
                "INSERT INTO vec_chunks(chunk_id, embedding) VALUES (?, ?)",
                (chunk_id, _floats_to_blob(vec)),
            )


def finalize_source(source_id: str) -> None:
    """Recompute num_chunks + num_words from the chunks table and
    mark the source 'ready'. Called once all chunks for a source
    have been added."""
    conn = open()
    row = conn.execute(
        """SELECT COUNT(*), COALESCE(SUM(word_count), 0)
           FROM chunks WHERE source_id = ?""",
        (source_id,),
    ).fetchone()
    num_chunks, num_words = (row[0] or 0), (row[1] or 0)
    conn.execute(
        """UPDATE sources
           SET num_chunks = ?, num_words = ?, status = 'ready'
           WHERE source_id = ?""",
        (num_chunks, num_words, source_id),
    )


def mark_status(source_id: str, status: str) -> None:
    """Update a source's status. Used to flag a failed ingest so
    the page can show it without burning silently."""
    open().execute(
        "UPDATE sources SET status = ? WHERE source_id = ?",
        (status, source_id),
    )


def delete_source(source_id: str) -> None:
    """Best-effort wipe. ON DELETE CASCADE handles chunks; we
    manually delete vec_chunks rows by chunk_id."""
    conn = open()
    with conn:
        rows = conn.execute(
            "SELECT chunk_id FROM chunks WHERE source_id = ?",
            (source_id,),
        ).fetchall()
        for (cid,) in rows:
            conn.execute("DELETE FROM vec_chunks WHERE chunk_id = ?", (cid,))
        conn.execute("DELETE FROM chunks  WHERE source_id = ?", (source_id,))
        conn.execute("DELETE FROM sources WHERE source_id = ?", (source_id,))


# ── Read ops ───────────────────────────────────────────────────
def list_sources() -> List[Dict[str, Any]]:
    """All sources, newest first. Shape matches what the JS
    Knowledge page expects: source_id, title, type, origin,
    ingested_at, num_chunks, num_words, status."""
    rows = open().execute(
        """SELECT source_id, title, type, origin, ingested_at,
                  num_chunks, num_words, status
           FROM sources ORDER BY ingested_at DESC"""
    ).fetchall()
    return [
        {"source_id": r[0], "title": r[1], "type": r[2],
         "origin": r[3], "ingested_at": r[4],
         "num_chunks": r[5], "num_words": r[6], "status": r[7]}
        for r in rows
    ]


def read_source(source_id: str,
                limit: int = 200) -> Optional[Dict[str, Any]]:
    """Source row + its chunk list (capped at `limit` chunks).
    Returns None if the source_id is unknown."""
    conn = open()
    src = conn.execute(
        """SELECT source_id, title, type, origin, ingested_at,
                  num_chunks, num_words, status
           FROM sources WHERE source_id = ?""",
        (source_id,),
    ).fetchone()
    if not src:
        return None
    chunks = conn.execute(
        """SELECT chunk_index, text, word_count, kind
           FROM chunks WHERE source_id = ?
           ORDER BY chunk_index LIMIT ?""",
        (source_id, limit),
    ).fetchall()
    return {
        "source_id":   src[0],
        "title":       src[1],
        "type":        src[2],
        "origin":      src[3],
        "ingested_at": src[4],
        "num_chunks":  src[5],
        "num_words":   src[6],
        "status":      src[7],
        "chunks": [
            {"chunk_index": c[0], "text": c[1],
             "word_count": c[2], "kind": c[3]}
            for c in chunks
        ],
    }


def stats() -> Dict[str, Any]:
    """Volume headline: sources/chunks/words/disk_bytes."""
    conn = open()
    n_sources, = conn.execute(
        "SELECT COUNT(*) FROM sources"
    ).fetchone()
    n_chunks, = conn.execute(
        "SELECT COUNT(*) FROM chunks"
    ).fetchone()
    n_words, = conn.execute(
        "SELECT COALESCE(SUM(num_words), 0) FROM sources"
    ).fetchone()
    try:
        size_bytes = _DB_PATH.stat().st_size
    except Exception:
        size_bytes = 0
    return {
        "sources":    n_sources,
        "chunks":     n_chunks,
        "words":      n_words,
        "size_bytes": size_bytes,
    }


# ── Search ─────────────────────────────────────────────────────
def search(query_vec: Sequence[float],
            k: int = 6,
            kinds: Optional[Sequence[str]] = None,
            source_ids: Optional[Sequence[str]] = None,
            ) -> List[Dict[str, Any]]:
    """Top-k cosine search over vec_chunks. Filters apply post-hoc
    (sqlite-vec's MATCH clause doesn't yet support JOINed filters
    cleanly, and our store is small enough that retrieving 4*k and
    filtering down is cheap).

    Returns a list of dicts in DESCENDING similarity order:
      [{
        chunk_id, source_id, source_title, source_type, source_origin,
        chunk_index, kind, text, word_count, score (0..1),
      }, ...]
    score is (1 - distance/2) for vec0's L2 metric on normalized
    OpenAI embeddings — close enough to cosine to be useful as a
    threshold without renormalising.
    """
    if k <= 0:
        return []
    conn = open()
    # sqlite-vec requires `k = ?` in the WHERE clause for KNN
    # (a parameterized `LIMIT ?` is rejected with "A LIMIT or
    # 'k = ?' constraint is required"). Over-pull and post-filter
    # in Python so we can apply kinds/source_ids filters cleanly.
    pull = max(k * 4, k + 8)
    rows = conn.execute(
        """SELECT v.chunk_id, v.distance,
                  c.source_id, c.chunk_index, c.text,
                  c.word_count, c.kind,
                  s.title, s.type, s.origin
           FROM vec_chunks v
           JOIN chunks  c ON c.chunk_id  = v.chunk_id
           JOIN sources s ON s.source_id = c.source_id
           WHERE v.embedding MATCH ? AND k = ?
           ORDER BY v.distance""",
        (_floats_to_blob(query_vec), pull),
    ).fetchall()
    out: List[Dict[str, Any]] = []
    for r in rows:
        chunk_id, dist, source_id, chunk_idx, text, wc, kind, \
            title, type_, origin = r
        if kinds and kind not in kinds:
            continue
        if source_ids and source_id not in source_ids:
            continue
        # vec0 uses L2 by default. With unit-normalized embeddings
        # (OpenAI returns these), L2^2 = 2 - 2*cosine, so
        # cosine = 1 - L2^2 / 2. dist returned by vec0 is L2
        # (already sqrt'd), so we square it first.
        cosine = max(0.0, min(1.0, 1.0 - (dist * dist) / 2.0))
        out.append({
            "chunk_id":      chunk_id,
            "source_id":     source_id,
            "source_title":  title,
            "source_type":   type_,
            "source_origin": origin,
            "chunk_index":   chunk_idx,
            "kind":          kind,
            "text":          text,
            "word_count":    wc,
            "score":         round(cosine, 4),
        })
        if len(out) >= k:
            break
    return out


def is_empty() -> bool:
    """True iff the store has no sources. Used by the auto-inject
    helper to skip the embedding API hit when there's nothing to
    retrieve from."""
    conn = open()
    row = conn.execute(
        "SELECT 1 FROM sources LIMIT 1"
    ).fetchone()
    return row is None
