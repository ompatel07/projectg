"""
memory.py — Persistent memory for Project G

Schema
------
  raw      — every conversation turn, with Gemini text-embedding-004 vector
  entity   — named things G tracks (people, projects, concepts) + their current state
  mention  — links an entity to the raw turn where it was mentioned

Embeddings are stored as little-endian float32 BLOBs and searched with
cosine similarity in pure NumPy (no vector DB dependency).

Backward-compatible module-level functions are provided so brain.py and
g_app.py need no changes.
"""

import json
import os
import sqlite3
import struct
import threading
import time
from typing import Optional

import numpy as np
from openai import OpenAI

from config import MEMORY_PATH, OPENAI_API_KEY

# ── DB path ─────────────────────────────────────────────────
os.makedirs(MEMORY_PATH, exist_ok=True)
_DB_PATH = os.path.join(MEMORY_PATH, "memory.db")

# ── OpenAI embedding client ──────────────────────────────────
# text-embedding-3-small is 1536-dim. Default quota is 3000 RPM — way more
# than the previous Vertex partner-model bucket that kept 429ing.
_EMBED_MODEL = "text-embedding-3-small"
_EMBED_DIM   = 1536
_oai         = OpenAI(api_key=OPENAI_API_KEY)

# Serialize background embeds — keeps bursty add_raw_fast() threads from
# pounding the API in parallel even though OpenAI's quota is large.
_embed_sem = threading.Semaphore(1)

# ── DDL ──────────────────────────────────────────────────────
_DDL = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS raw (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT    NOT NULL DEFAULT 'default',
    role       TEXT    NOT NULL,          -- 'user' | 'G' | 'task'
    content    TEXT    NOT NULL,
    embedding  BLOB,                      -- little-endian float32 × 768
    ts         REAL    NOT NULL
);

CREATE TABLE IF NOT EXISTS entity (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    name            TEXT    NOT NULL UNIQUE,
    type            TEXT    NOT NULL,          -- 'person' | 'project' | 'concept' | ...
    state           TEXT,                      -- free-text or JSON current state
    deadline_ts     REAL,                      -- Unix timestamp of commitment deadline
    status          TEXT    DEFAULT 'pending', -- 'pending' | 'done' | 'cancelled'
    updated_at      REAL    NOT NULL,
    -- Last time _build_mem_block surfaced this commitment in
    -- [COMMITMENTS DUE]. Used by get_due_commitments() to suppress
    -- recently-surfaced commitments so a single pending commitment
    -- doesn't get parroted by G every single turn (the "Eid greeting"
    -- bug — fixed 2026-05-30). NULL = never surfaced (always eligible).
    last_surfaced_at REAL
);

CREATE TABLE IF NOT EXISTS mention (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    entity_id  INTEGER NOT NULL REFERENCES entity(id) ON DELETE CASCADE,
    raw_id     INTEGER NOT NULL REFERENCES raw(id)    ON DELETE CASCADE,
    context    TEXT,                      -- short excerpt or note
    ts         REAL    NOT NULL
);

CREATE TABLE IF NOT EXISTS summary_node (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    level       TEXT    NOT NULL,              -- 'day' | 'week' | 'month' | 'year'
    period_start REAL   NOT NULL,              -- unix ts of period start
    period_end  REAL    NOT NULL,              -- unix ts of period end
    summary     TEXT    NOT NULL,              -- gemini-generated summary
    parent_id   INTEGER REFERENCES summary_node(id) ON DELETE SET NULL,
    embedding   BLOB,                          -- for semantic search
    raw_count   INTEGER DEFAULT 0,             -- raw turns rolled up
    entity_refs TEXT,                          -- JSON list of entity ids
    created_at  REAL    NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_raw_ts        ON raw(ts DESC);
CREATE INDEX IF NOT EXISTS idx_raw_role      ON raw(role);
CREATE INDEX IF NOT EXISTS idx_mention_eid   ON mention(entity_id);
CREATE INDEX IF NOT EXISTS idx_mention_rid   ON mention(raw_id);
CREATE INDEX IF NOT EXISTS idx_summary_level  ON summary_node(level);
CREATE INDEX IF NOT EXISTS idx_summary_period ON summary_node(period_start, period_end);
CREATE INDEX IF NOT EXISTS idx_summary_parent ON summary_node(parent_id);
"""


# ── Helpers ──────────────────────────────────────────────────

def _to_blob(values) -> bytes:
    """Pack float list → little-endian float32 BLOB."""
    arr = np.array(values, dtype="<f4")
    return arr.tobytes()


def _from_blob(blob: bytes) -> np.ndarray:
    """Unpack little-endian float32 BLOB → NumPy array."""
    return np.frombuffer(blob, dtype="<f4")


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom < 1e-9:
        return 0.0
    return float(np.dot(a, b) / denom)


# ── Memory class ─────────────────────────────────────────────

class Memory:
    def __init__(self, db_path: str = _DB_PATH):
        self.db_path = db_path
        self._init_db()

    # ── Setup ────────────────────────────────────────────────

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.executescript(_DDL)
        self._migrate()

    def _migrate(self):
        """Add new columns to existing DBs without breaking fresh installs."""
        new_cols = [
            "ALTER TABLE entity ADD COLUMN deadline_ts REAL",
            "ALTER TABLE entity ADD COLUMN status TEXT DEFAULT 'pending'",
            # Rate-limit column for commitment surfacing — added 2026-05-30
            # to stop the "Eid greeting parroted every turn" bug.
            "ALTER TABLE entity ADD COLUMN last_surfaced_at REAL",
        ]
        with self._conn() as conn:
            for stmt in new_cols:
                try:
                    conn.execute(stmt)
                except Exception:
                    pass  # column already exists — safe to ignore

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    # ── Embedding ────────────────────────────────────────────

    def _embed(self, text: str) -> Optional[np.ndarray]:
        """Embed text with OpenAI text-embedding-3-small (1536-dim).
        Retries on 429 / rate-limit with exponential backoff. Returns None
        on empty input or terminal failure."""
        if not text or not text.strip():
            return None
        delays = [1, 2, 4]
        for attempt, delay in enumerate(delays):
            try:
                resp = _oai.embeddings.create(
                    model=_EMBED_MODEL,
                    input=text.strip(),
                )
                return np.array(resp.data[0].embedding, dtype="<f4")
            except Exception as exc:
                msg = str(exc).lower()
                retryable = "429" in msg or "rate" in msg or "timeout" in msg
                if retryable and attempt < len(delays) - 1:
                    print(f"[Memory] embed rate limit (attempt {attempt+1}/3), retrying in {delay}s...")
                    time.sleep(delay)
                else:
                    print(f"[Memory] embed error: {exc}")
                    return None
        return None

    # ── Core methods ─────────────────────────────────────────

    def add_raw(self, role: str, content: str, session_id: str = "default") -> int:
        """
        Store a conversation turn with its embedding.
        Returns the new row id.
        """
        vec = self._embed(content)
        blob = _to_blob(vec) if vec is not None else None
        ts = time.time()
        with self._conn() as conn:
            cur = conn.execute(
                "INSERT INTO raw (session_id, role, content, embedding, ts) VALUES (?,?,?,?,?)",
                (session_id, role, content, blob, ts),
            )
            return cur.lastrowid

    def _embed_and_update(self, raw_id: int, content: str):
        """Background worker: compute embedding and write it back to DB.
        Acquires _embed_sem to serialize concurrent threads (single model)."""
        with _embed_sem:
            try:
                vec = self._embed(content)
                if vec is not None:
                    blob = _to_blob(vec)
                    with self._conn() as conn:
                        conn.execute(
                            "UPDATE raw SET embedding = ? WHERE id = ?", (blob, raw_id)
                        )
            except Exception as exc:
                print(f"[Memory] background embed error: {exc}")

    def add_raw_fast(self, role: str, content: str, session_id: str = "default") -> int:
        """
        Save a turn immediately (no blocking embed).
        Embedding runs in a daemon thread — available for semantic search
        within ~300 ms. Returns the new row id right away.
        """
        ts = time.time()
        with self._conn() as conn:
            cur = conn.execute(
                "INSERT INTO raw (session_id, role, content, embedding, ts) VALUES (?,?,?,?,?)",
                (session_id, role, content, None, ts),
            )
            raw_id = cur.lastrowid
        threading.Thread(
            target=self._embed_and_update, args=(raw_id, content), daemon=True
        ).start()
        return raw_id

    def get_or_create_entity(self, name: str, type: str, state: Optional[str] = None) -> int:
        """
        Return entity id for `name`, creating it if it doesn't exist.
        If it exists and `state` is provided, update the state.
        """
        ts = time.time()
        with self._conn() as conn:
            row = conn.execute(
                "SELECT id FROM entity WHERE name = ? COLLATE NOCASE", (name,)
            ).fetchone()
            if row:
                eid = row["id"]
                if state is not None:
                    conn.execute(
                        "UPDATE entity SET state = ?, updated_at = ? WHERE id = ?",
                        (state, ts, eid),
                    )
                return eid
            cur = conn.execute(
                "INSERT INTO entity (name, type, state, updated_at) VALUES (?,?,?,?)",
                (name, type, state, ts),
            )
            return cur.lastrowid

    def link_mention(self, entity_id: int, raw_id: int, context: Optional[str] = None):
        """
        Record that `entity_id` was mentioned in raw turn `raw_id`.
        """
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO mention (entity_id, raw_id, context, ts) VALUES (?,?,?,?)",
                (entity_id, raw_id, context, time.time()),
            )

    def search_raw(self, query: str, limit: int = 5) -> list[dict]:
        """
        Semantic search over raw turns using cosine similarity.
        Returns list of dicts: {id, role, content, ts, score}.
        Falls back to most-recent turns if embeddings are unavailable.
        """
        q_vec = self._embed(query)

        with self._conn() as conn:
            rows = conn.execute(
                "SELECT id, role, content, embedding, ts FROM raw ORDER BY ts DESC LIMIT 500"
            ).fetchall()

        if not rows:
            return []

        # If embedding failed, return most-recent
        if q_vec is None:
            return [
                {"id": r["id"], "role": r["role"], "content": r["content"],
                 "ts": r["ts"], "score": 0.0}
                for r in rows[:limit]
            ]

        scored = []
        for r in rows:
            if r["embedding"] is None:
                continue
            vec = _from_blob(r["embedding"])
            if vec.shape[0] != q_vec.shape[0]:
                continue
            score = _cosine(q_vec, vec)
            scored.append((score, dict(r)))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            {**item, "score": round(score, 4)}
            for score, item in scored[:limit]
        ]

    def get_entity_state(self, name: str) -> Optional[dict]:
        """
        Return current state dict for entity `name`, or None if not found.
        """
        with self._conn() as conn:
            row = conn.execute(
                "SELECT id, name, type, state, updated_at FROM entity WHERE name = ? COLLATE NOCASE",
                (name,),
            ).fetchone()
        if row is None:
            return None
        return dict(row)

    def get_entity_history(self, name: str) -> list[dict]:
        """
        Return all raw turns where `name` was mentioned, newest first.
        """
        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT r.id, r.role, r.content, r.ts, m.context
                FROM   mention  m
                JOIN   entity   e ON m.entity_id = e.id
                JOIN   raw      r ON m.raw_id    = r.id
                WHERE  e.name = ? COLLATE NOCASE
                ORDER  BY r.ts DESC
                """,
                (name,),
            ).fetchall()
        return [dict(r) for r in rows]

    # Suppression window for surfaced commitments. After
    # _build_mem_block surfaces a commitment, it gets a last_surfaced_at
    # stamp; subsequent get_due_commitments() calls hide it until the
    # window expires. Chosen value (30 minutes) is long enough that G
    # doesn't parrot the same commitment turn-after-turn but short
    # enough that genuinely overdue work resurfaces in normal use.
    SURFACE_SUPPRESS_S = 1800   # 30 minutes

    def get_due_commitments(self) -> list[dict]:
        """
        Return pending commitments that are overdue or due within the next 2 hours,
        plus any commitments with no deadline set (so G can surface them).

        Rate-limited: commitments surfaced within the last
        SURFACE_SUPPRESS_S seconds are suppressed. This is the fix for
        the "Eid greeting parroted every turn" bug — a single pending
        commitment without a deadline used to come through the query on
        every think() call, so the model mentioned it in every reply.
        With the suppression filter, once we've surfaced a commitment
        we wait 30 minutes before re-surfacing it.

        Override behavior: commitments that are OVERDUE (deadline_ts in
        the past) bypass the suppression — if you're behind on
        something, G should keep raising it.
        """
        horizon = time.time() + 7200          # 2 hours forward
        suppress_cutoff = time.time() - self.SURFACE_SUPPRESS_S
        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT id, name, type, state, deadline_ts, status,
                       updated_at, last_surfaced_at
                FROM   entity
                WHERE  type = 'commitment'
                  AND  (status IS NULL OR status = 'pending')
                  AND  (deadline_ts IS NULL OR deadline_ts <= ?)
                  AND  (
                        -- Never surfaced before → always eligible
                        last_surfaced_at IS NULL
                        -- Surfaced long enough ago that the suppression
                        -- window has expired
                        OR last_surfaced_at < ?
                        -- Overdue commitments bypass suppression
                        OR (deadline_ts IS NOT NULL AND deadline_ts < ?)
                       )
                ORDER  BY deadline_ts ASC
                LIMIT  6
                """,
                (horizon, suppress_cutoff, time.time()),
            ).fetchall()
        return [dict(r) for r in rows]

    def mark_commitments_surfaced(self, ids: list[int]) -> None:
        """Record that we just included these commitments in a memory
        block. Called by _build_mem_block right after assembling
        [COMMITMENTS DUE] so the suppression window starts ticking.
        No-op if `ids` is empty."""
        if not ids:
            return
        now = time.time()
        with self._conn() as conn:
            # IN-list with a parametrized placeholder per id — safer
            # than string-joining, handles arbitrary list sizes.
            placeholders = ",".join("?" for _ in ids)
            conn.execute(
                f"UPDATE entity SET last_surfaced_at = ? "
                f"WHERE id IN ({placeholders})",
                (now, *ids),
            )

    def dismiss_recent_commitments(self, within_seconds: float = 1800) -> int:
        """Mark recently-touched pending commitments as cancelled. Used
        by the 'forget that' / 'forget all of that' user command so the
        user can actually shake a commitment that's hijacking replies.

        Returns the number of commitments dismissed. `within_seconds`
        defaults to 30 minutes — wide enough to catch whatever was
        extracted from the last few turns, narrow enough not to nuke
        ancient genuine commitments the user still wants.
        """
        cutoff = time.time() - within_seconds
        with self._conn() as conn:
            cur = conn.execute(
                """
                UPDATE entity
                SET    status = 'cancelled', updated_at = ?
                WHERE  type = 'commitment'
                  AND  (status IS NULL OR status = 'pending')
                  AND  updated_at >= ?
                """,
                (time.time(), cutoff),
            )
            return cur.rowcount or 0

    def dismiss_all_pending_commitments(self) -> int:
        """Nuclear option — cancel every pending commitment. Triggered
        by 'forget all of that' (vs 'forget that' which only clears
        recent ones). Returns count dismissed."""
        with self._conn() as conn:
            cur = conn.execute(
                """
                UPDATE entity
                SET    status = 'cancelled', updated_at = ?
                WHERE  type = 'commitment'
                  AND  (status IS NULL OR status = 'pending')
                """,
                (time.time(),),
            )
            return cur.rowcount or 0

    def update_commitment_status(self, entity_id: int, status: str) -> None:
        """Mark a commitment as done, cancelled, etc."""
        with self._conn() as conn:
            conn.execute(
                "UPDATE entity SET status = ?, updated_at = ? WHERE id = ?",
                (status, time.time(), entity_id),
            )

    def get_recent_commitments(self, within_seconds: float = 300) -> list[dict]:
        """Pending commitments touched within the last `within_seconds`,
        newest first. Used by the agent to close out a commitment it just
        fulfilled via a tool call."""
        cutoff = time.time() - within_seconds
        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT id, name, type, state, status, updated_at
                FROM   entity
                WHERE  type = 'commitment'
                  AND  (status IS NULL OR status = 'pending')
                  AND  updated_at >= ?
                ORDER  BY updated_at DESC
                """,
                (cutoff,),
            ).fetchall()
        return [dict(r) for r in rows]

    def set_entity_deadline(self, entity_id: int, deadline_ts: float) -> None:
        """Store a parsed deadline (Unix timestamp) on an entity."""
        with self._conn() as conn:
            conn.execute(
                "UPDATE entity SET deadline_ts = ? WHERE id = ?",
                (deadline_ts, entity_id),
            )

    # ── Summary tree ─────────────────────────────────────────

    def create_summary(self, level: str, period_start: float, period_end: float,
                       summary: str, parent_id: Optional[int] = None,
                       raw_count: int = 0,
                       entity_refs: Optional[list] = None) -> int:
        """
        Insert a new summary node, embed the text, return node id.
        Embedding is synchronous here — rollup runs in background anyway.
        """
        vec  = self._embed(summary)
        blob = _to_blob(vec) if vec is not None else None
        refs = json.dumps(entity_refs or [])
        ts   = time.time()
        with self._conn() as conn:
            cur = conn.execute(
                """
                INSERT INTO summary_node
                    (level, period_start, period_end, summary, parent_id,
                     embedding, raw_count, entity_refs, created_at)
                VALUES (?,?,?,?,?,?,?,?,?)
                """,
                (level, period_start, period_end, summary, parent_id,
                 blob, raw_count, refs, ts),
            )
            return cur.lastrowid

    def get_summaries(self, level: str, since: Optional[float] = None,
                      limit: int = 10) -> list[dict]:
        """Fetch summary nodes by level, newest-period first."""
        with self._conn() as conn:
            if since is not None:
                rows = conn.execute(
                    """
                    SELECT id, level, period_start, period_end, summary,
                           parent_id, raw_count, entity_refs, created_at
                    FROM   summary_node
                    WHERE  level = ? AND period_start >= ?
                    ORDER  BY period_start DESC LIMIT ?
                    """,
                    (level, since, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT id, level, period_start, period_end, summary,
                           parent_id, raw_count, entity_refs, created_at
                    FROM   summary_node
                    WHERE  level = ?
                    ORDER  BY period_start DESC LIMIT ?
                    """,
                    (level, limit),
                ).fetchall()
        return [dict(r) for r in rows]

    def get_summaries_in_range(self, level: str, start_ts: float,
                               end_ts: float) -> list[dict]:
        """Return summary nodes whose period falls within [start_ts, end_ts)."""
        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT id, level, period_start, period_end, summary,
                       parent_id, raw_count, entity_refs, created_at
                FROM   summary_node
                WHERE  level = ? AND period_start >= ? AND period_end <= ?
                ORDER  BY period_start ASC
                """,
                (level, start_ts, end_ts),
            ).fetchall()
        return [dict(r) for r in rows]

    def search_summaries(self, query: str, level: Optional[str] = None,
                         limit: int = 5) -> list[dict]:
        """Cosine-similarity search over summary embeddings."""
        q_vec = self._embed(query)
        with self._conn() as conn:
            if level:
                rows = conn.execute(
                    """SELECT id, level, period_start, period_end, summary, embedding
                       FROM summary_node WHERE level = ? ORDER BY created_at DESC LIMIT 500""",
                    (level,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """SELECT id, level, period_start, period_end, summary, embedding
                       FROM summary_node ORDER BY created_at DESC LIMIT 500"""
                ).fetchall()
        if not rows:
            return []
        if q_vec is None:
            return [dict(r) for r in rows[:limit]]
        scored = []
        for r in rows:
            if r["embedding"] is None:
                continue
            vec = _from_blob(r["embedding"])
            if vec.shape[0] != q_vec.shape[0]:
                continue
            scored.append((_cosine(q_vec, vec), dict(r)))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [{**item, "score": round(s, 4)} for s, item in scored[:limit]]

    def link_to_parent(self, child_id: int, parent_id: int) -> None:
        """Set parent_id on a summary node."""
        with self._conn() as conn:
            conn.execute(
                "UPDATE summary_node SET parent_id = ? WHERE id = ?",
                (parent_id, child_id),
            )

    def get_summary_node_for_period(self, level: str, period_start: float,
                                    period_end: float) -> Optional[dict]:
        """Return an existing node for an exact period, or None (idempotency check)."""
        with self._conn() as conn:
            row = conn.execute(
                """SELECT id, level, period_start, period_end, summary, raw_count
                   FROM summary_node
                   WHERE level = ? AND period_start = ? AND period_end = ?""",
                (level, period_start, period_end),
            ).fetchone()
        return dict(row) if row else None

    def has_raw_turns_in_range(self, start_ts: float, end_ts: float) -> bool:
        """True if any non-task raw turns exist in [start_ts, end_ts)."""
        with self._conn() as conn:
            n = conn.execute(
                "SELECT COUNT(*) FROM raw WHERE ts >= ? AND ts < ? AND role != 'task'",
                (start_ts, end_ts),
            ).fetchone()[0]
        return n > 0

    def has_summaries_in_range(self, level: str, start_ts: float,
                               end_ts: float) -> bool:
        """True if any summary nodes of given level exist in [start_ts, end_ts)."""
        with self._conn() as conn:
            n = conn.execute(
                """SELECT COUNT(*) FROM summary_node
                   WHERE level = ? AND period_start >= ? AND period_end <= ?""",
                (level, start_ts, end_ts),
            ).fetchone()[0]
        return n > 0

    def get_raw_turns_between(self, start_ts: float, end_ts: float) -> list[dict]:
        """Return all user/G turns in [start_ts, end_ts), oldest first."""
        with self._conn() as conn:
            rows = conn.execute(
                """SELECT id, role, content, ts FROM raw
                   WHERE ts >= ? AND ts < ? AND role != 'task'
                   ORDER BY ts ASC""",
                (start_ts, end_ts),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_entity_ids_for_period(self, start_ts: float, end_ts: float) -> list[int]:
        """Return distinct entity IDs mentioned in turns within [start_ts, end_ts)."""
        with self._conn() as conn:
            rows = conn.execute(
                """SELECT DISTINCT m.entity_id
                   FROM mention m JOIN raw r ON m.raw_id = r.id
                   WHERE r.ts >= ? AND r.ts < ?""",
                (start_ts, end_ts),
            ).fetchall()
        return [r[0] for r in rows]

    def get_entities_by_ids(self, entity_ids: list[int]) -> list[dict]:
        """Fetch name/type/state for a list of entity IDs."""
        if not entity_ids:
            return []
        ph = ",".join("?" * len(entity_ids))
        with self._conn() as conn:
            rows = conn.execute(
                f"SELECT id, name, type, state FROM entity WHERE id IN ({ph})",
                entity_ids,
            ).fetchall()
        return [dict(r) for r in rows]

    def get_recent_g_replies(self, limit: int = 3) -> list[str]:
        """Return G's own most-recent replies, oldest-first, for anti-repetition.
        Matches role 'G' case-insensitively."""
        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT content FROM raw
                WHERE  role = 'G' COLLATE NOCASE
                ORDER  BY ts DESC
                LIMIT  ?
                """,
                (limit,),
            ).fetchall()
        return [r[0] for r in reversed(rows)]   # oldest → newest

    def get_recent_entities(self, limit: int = 6) -> list[dict]:
        """
        Return the most-recently updated entities that have a state.
        Fast SQL-only call — no network needed.
        """
        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT name, type, state
                FROM   entity
                WHERE  state IS NOT NULL AND state != ''
                ORDER  BY updated_at DESC
                LIMIT  ?
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    # ── Convenience ──────────────────────────────────────────

    def recent(self, n: int = 10) -> list[dict]:
        """Return the n most-recent raw turns."""
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT id, role, content, ts FROM raw ORDER BY ts DESC LIMIT ?", (n,)
            ).fetchall()
        return [dict(r) for r in rows]

    def count(self) -> int:
        with self._conn() as conn:
            return conn.execute("SELECT COUNT(*) FROM raw").fetchone()[0]

    def tasks(self) -> list[str]:
        """Return all task entries."""
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT content FROM raw WHERE role = 'task' ORDER BY ts DESC"
            ).fetchall()
        return [r[0] for r in rows]


# ── Singleton ────────────────────────────────────────────────
_mem = Memory()


# ── Backward-compatible module-level API ─────────────────────
# (brain.py and g_app.py import these directly)

def save_memory(role: str, content: str, category: str = "conversation") -> int:
    return _mem.add_raw(role, content)


def save_memory_fast(role: str, content: str) -> int:
    """Non-blocking save — embedding happens in background thread."""
    return _mem.add_raw_fast(role, content)


def get_relevant_memories(query: str, n: int = 3) -> list[str]:
    results = _mem.search_raw(query, limit=n)
    return [f"{r['role']}: {r['content']}" for r in results]


def get_recent_memories(n: int = 5) -> list[str]:
    rows = _mem.recent(n)
    return [f"{r['role']}: {r['content']}" for r in rows]


def save_task(task: str, deadline: str = "") -> int:
    content = f"Task: {task}" + (f" | Deadline: {deadline}" if deadline else "")
    return _mem.add_raw("task", content)


def get_pending_tasks() -> list[str]:
    return _mem.tasks()


def search_raw(query: str, limit: int = 5) -> list[dict]:
    return _mem.search_raw(query, limit=limit)


def get_entity_state(name: str) -> Optional[dict]:
    return _mem.get_entity_state(name)


def get_recent_entities(limit: int = 6) -> list[dict]:
    """Return most-recently updated entities with state. SQL-only, no network."""
    return _mem.get_recent_entities(limit)


def get_recent_g_replies(limit: int = 3) -> list[str]:
    """Return G's own recent replies (oldest-first) for anti-repetition."""
    return _mem.get_recent_g_replies(limit)


def get_due_commitments() -> list[dict]:
    """Return pending commitments due within 2 hours (or with no deadline)."""
    return _mem.get_due_commitments()


def update_commitment_status(entity_id: int, status: str) -> None:
    """Mark a commitment as done / cancelled."""
    _mem.update_commitment_status(entity_id, status)


def get_recent_commitments(within_seconds: float = 300) -> list[dict]:
    """Pending commitments touched in the last `within_seconds`, newest first."""
    return _mem.get_recent_commitments(within_seconds)


def mark_commitments_surfaced(ids: list[int]) -> None:
    """Stamp last_surfaced_at on the given commitments so they're
    suppressed from get_due_commitments() for the next 30 minutes."""
    _mem.mark_commitments_surfaced(ids)


def dismiss_recent_commitments(within_seconds: float = 1800) -> int:
    """User said 'forget that' — cancel pending commitments touched
    in the last `within_seconds`. Returns count dismissed."""
    return _mem.dismiss_recent_commitments(within_seconds)


def dismiss_all_pending_commitments() -> int:
    """User said 'forget all of that' — cancel every pending commitment.
    Returns count dismissed."""
    return _mem.dismiss_all_pending_commitments()


def set_entity_deadline(entity_id: int, deadline_ts: float) -> None:
    """Store a parsed deadline timestamp on an entity."""
    _mem.set_entity_deadline(entity_id, deadline_ts)


def create_summary(level: str, period_start: float, period_end: float,
                   summary: str, parent_id: Optional[int] = None,
                   raw_count: int = 0, entity_refs: Optional[list] = None) -> int:
    return _mem.create_summary(level, period_start, period_end, summary,
                               parent_id, raw_count, entity_refs)


def get_summaries(level: str, since: Optional[float] = None,
                  limit: int = 10) -> list[dict]:
    return _mem.get_summaries(level, since=since, limit=limit)


def search_summaries(query: str, level: Optional[str] = None,
                     limit: int = 5) -> list[dict]:
    return _mem.search_summaries(query, level=level, limit=limit)


def memory_count() -> int:
    return _mem.count()
