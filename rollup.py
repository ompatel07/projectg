"""
rollup.py — Summary tree for Project G long-term memory.

Compresses raw conversation turns into a 4-level hierarchy:
  Day  →  Week  →  Month  →  Year

Each level is a Gemini-generated prose summary stored in summary_node.
All rollup functions are idempotent — safe to call any time.

Public API
----------
rollup_day(target_date)           — summarise one day of raw turns
rollup_week(week_monday)          — summarise 7 day nodes
rollup_month(year, month)         — summarise 4-5 week nodes
rollup_year(year)                 — summarise 12 month nodes
run_scheduled_rollups()           — scan for anything missing, run it
start_rollup_scheduler()          — start background daemon (call once at boot)
"""

import calendar
import json
import threading
import time
from datetime import datetime, timedelta
from typing import Optional

from config import MODEL_SUMMARIZE
from memory import Memory, _DB_PATH
from vertex_llm import generate_text


# ── Summarisation prompts ─────────────────────────────────────

_DAY_PROMPT = (
    "Summarize this day of conversation between Ghost and G. "
    "Focus on: what was discussed, decisions made, commitments, mood, anything significant. "
    "Skip filler and small talk. 200 words max. Plain prose, no bullets."
)

_WEEK_PROMPT = (
    "Summarize this week from daily summaries between Ghost and G. "
    "Focus on: themes across the week, decisions made, commitments, notable patterns, mood shifts. "
    "250 words max. Plain prose, no bullets."
)

_MONTH_PROMPT = (
    "Summarize this month from weekly summaries between Ghost and G. "
    "Focus on: major themes, key decisions, completed and outstanding commitments, trajectory. "
    "300 words max. Plain prose, no bullets."
)

_YEAR_PROMPT = (
    "Summarize this year from monthly summaries between Ghost and G. "
    "Focus on: major milestones, shifts, key decisions, long-term patterns, what defined the year. "
    "350 words max. Plain prose, no bullets."
)


# ── Date helpers ──────────────────────────────────────────────

def _day_range(dt: datetime) -> tuple[float, float]:
    start = dt.replace(hour=0, minute=0, second=0, microsecond=0)
    return start.timestamp(), (start + timedelta(days=1)).timestamp()


def _week_range(monday: datetime) -> tuple[float, float]:
    start = monday.replace(hour=0, minute=0, second=0, microsecond=0)
    return start.timestamp(), (start + timedelta(days=7)).timestamp()


def _month_range(year: int, month: int) -> tuple[float, float]:
    start = datetime(year, month, 1)
    _, days = calendar.monthrange(year, month)
    return start.timestamp(), (start + timedelta(days=days)).timestamp()


def _year_range(year: int) -> tuple[float, float]:
    return datetime(year, 1, 1).timestamp(), datetime(year + 1, 1, 1).timestamp()


def _to_monday(dt: datetime) -> datetime:
    """Return the Monday of the week containing dt."""
    return (dt - timedelta(days=dt.weekday())).replace(
        hour=0, minute=0, second=0, microsecond=0
    )


# ── Summarisation call ────────────────────────────────────────

def _summarize(instruction: str, content: str) -> Optional[str]:
    """Summarize via the summarize-role model (Claude Haiku, Vertex rawPredict).
    Returns text or None."""
    try:
        text = generate_text(MODEL_SUMMARIZE, instruction, content,
                             max_tokens=512, temperature=0.2)
        return text or None
    except Exception as exc:
        print(f"[Rollup] summarize error: {exc}")
        return None


# ── Rollup functions ──────────────────────────────────────────

def rollup_day(target_date: datetime) -> Optional[int]:
    """
    Summarise one day of raw conversation turns.
    Idempotent — skips if day node already exists.
    Returns new node id or None if skipped/failed.
    """
    mem = Memory()
    start_ts, end_ts = _day_range(target_date)

    if mem.get_summary_node_for_period("day", start_ts, end_ts):
        return None  # already done

    turns = mem.get_raw_turns_between(start_ts, end_ts)
    if not turns:
        return None  # nothing to summarise

    entity_ids = mem.get_entity_ids_for_period(start_ts, end_ts)
    entities   = mem.get_entities_by_ids(entity_ids) if entity_ids else []

    turns_text = "\n".join(f"[{t['role']}] {t['content']}" for t in turns)
    entity_text = ""
    if entities:
        entity_text = "\n\nActive entities today:\n" + "\n".join(
            f"- {e['name']} ({e['type']}): {e.get('state') or 'no state'}"
            for e in entities
        )

    content = f"Raw turns:\n{turns_text}{entity_text}"
    summary = _summarize(_DAY_PROMPT, content)
    if not summary:
        return None

    node_id = mem.create_summary(
        level="day",
        period_start=start_ts,
        period_end=end_ts,
        summary=summary,
        raw_count=len(turns),
        entity_refs=entity_ids,
    )
    label = target_date.strftime("%Y-%m-%d")
    print(f"[Rollup] day {label} -> node {node_id} ({len(turns)} turns)")
    return node_id


def rollup_week(week_monday: datetime) -> Optional[int]:
    """
    Summarise one week from its 7 day nodes.
    Idempotent. Returns new node id or None.
    """
    mem = Memory()
    start_ts, end_ts = _week_range(week_monday)

    if mem.get_summary_node_for_period("week", start_ts, end_ts):
        return None

    day_nodes = mem.get_summaries_in_range("day", start_ts, end_ts)
    if not day_nodes:
        return None

    content = "\n\n".join(
        f"[{datetime.fromtimestamp(d['period_start']).strftime('%A %Y-%m-%d')}]\n{d['summary']}"
        for d in day_nodes
    )
    summary = _summarize(_WEEK_PROMPT, content)
    if not summary:
        return None

    entity_refs: list[int] = []
    for d in day_nodes:
        try:
            entity_refs.extend(json.loads(d.get("entity_refs") or "[]"))
        except Exception:
            pass
    entity_refs = list(set(entity_refs))

    node_id = mem.create_summary(
        level="week",
        period_start=start_ts,
        period_end=end_ts,
        summary=summary,
        raw_count=sum(d.get("raw_count", 0) for d in day_nodes),
        entity_refs=entity_refs,
    )
    for d in day_nodes:
        mem.link_to_parent(d["id"], node_id)

    label = week_monday.strftime("%Y-%m-%d")
    print(f"[Rollup] week {label} -> node {node_id} ({len(day_nodes)} day nodes)")
    return node_id


def rollup_month(year: int, month: int) -> Optional[int]:
    """
    Summarise one calendar month from its week nodes.
    Idempotent. Returns new node id or None.
    """
    mem = Memory()
    start_ts, end_ts = _month_range(year, month)

    if mem.get_summary_node_for_period("month", start_ts, end_ts):
        return None

    week_nodes = mem.get_summaries_in_range("week", start_ts, end_ts)
    if not week_nodes:
        return None

    content = "\n\n".join(
        f"[Week of {datetime.fromtimestamp(w['period_start']).strftime('%b %d')}]\n{w['summary']}"
        for w in week_nodes
    )
    summary = _summarize(_MONTH_PROMPT, content)
    if not summary:
        return None

    entity_refs: list[int] = []
    for w in week_nodes:
        try:
            entity_refs.extend(json.loads(w.get("entity_refs") or "[]"))
        except Exception:
            pass
    entity_refs = list(set(entity_refs))

    node_id = mem.create_summary(
        level="month",
        period_start=start_ts,
        period_end=end_ts,
        summary=summary,
        raw_count=sum(w.get("raw_count", 0) for w in week_nodes),
        entity_refs=entity_refs,
    )
    for w in week_nodes:
        mem.link_to_parent(w["id"], node_id)

    print(f"[Rollup] {year}-{month:02d} -> node {node_id} ({len(week_nodes)} week nodes)")
    return node_id


def rollup_year(year: int) -> Optional[int]:
    """
    Summarise one year from its 12 month nodes.
    Idempotent. Returns new node id or None.
    """
    mem = Memory()
    start_ts, end_ts = _year_range(year)

    if mem.get_summary_node_for_period("year", start_ts, end_ts):
        return None

    month_nodes = mem.get_summaries_in_range("month", start_ts, end_ts)
    if not month_nodes:
        return None

    content = "\n\n".join(
        f"[{datetime.fromtimestamp(m['period_start']).strftime('%B %Y')}]\n{m['summary']}"
        for m in month_nodes
    )
    summary = _summarize(_YEAR_PROMPT, content)
    if not summary:
        return None

    entity_refs: list[int] = []
    for m in month_nodes:
        try:
            entity_refs.extend(json.loads(m.get("entity_refs") or "[]"))
        except Exception:
            pass
    entity_refs = list(set(entity_refs))

    node_id = mem.create_summary(
        level="year",
        period_start=start_ts,
        period_end=end_ts,
        summary=summary,
        raw_count=sum(m.get("raw_count", 0) for m in month_nodes),
        entity_refs=entity_refs,
    )
    for m in month_nodes:
        mem.link_to_parent(m["id"], node_id)

    print(f"[Rollup] year {year} -> node {node_id} ({len(month_nodes)} month nodes)")
    return node_id


# ── Scheduler ─────────────────────────────────────────────────

def run_scheduled_rollups() -> None:
    """
    Scan for any missing rollups and run them in dependency order
    (day → week → month → year). Idempotent — safe to call any time.
    Covers last 30 days, 12 weeks, 12 months, 3 years.
    """
    mem = Memory()
    now_ts = time.time()
    now_dt = datetime.fromtimestamp(now_ts)
    ran    = 0

    # ── Day rollups — last 30 days ────────────────────────────
    for days_ago in range(1, 31):
        target = now_dt - timedelta(days=days_ago)
        s, e   = _day_range(target)
        if now_ts < e:
            continue  # day not finished
        if (mem.has_raw_turns_in_range(s, e) and
                not mem.get_summary_node_for_period("day", s, e)):
            if rollup_day(target):
                ran += 1

    # ── Week rollups — last 12 complete weeks ─────────────────
    for weeks_ago in range(1, 13):
        monday = _to_monday(now_dt - timedelta(weeks=weeks_ago))
        s, e   = _week_range(monday)
        if now_ts < e:
            continue  # week not finished
        if (mem.has_summaries_in_range("day", s, e) and
                not mem.get_summary_node_for_period("week", s, e)):
            if rollup_week(monday):
                ran += 1

    # ── Month rollups — last 12 complete months ───────────────
    for months_ago in range(1, 13):
        mo = now_dt.month - months_ago
        yr = now_dt.year
        while mo <= 0:
            mo += 12
            yr -= 1
        s, e = _month_range(yr, mo)
        if now_ts < e:
            continue
        if (mem.has_summaries_in_range("week", s, e) and
                not mem.get_summary_node_for_period("month", s, e)):
            if rollup_month(yr, mo):
                ran += 1

    # ── Year rollups — last 3 complete years ──────────────────
    for years_ago in range(1, 4):
        yr   = now_dt.year - years_ago
        s, e = _year_range(yr)
        if now_ts < e:
            continue
        if (mem.has_summaries_in_range("month", s, e) and
                not mem.get_summary_node_for_period("year", s, e)):
            if rollup_year(yr):
                ran += 1

    if ran:
        print(f"[Rollup] completed {ran} rollup(s)")
    else:
        print("[Rollup] nothing to do")


def force_rollup_today() -> Optional[int]:
    """
    Force a day rollup for today, bypassing the 'day not finished' guard.
    Deletes any existing today node first so rollup_day runs fresh.
    Useful for testing without waiting 24 hours.
    """
    import sqlite3

    target   = datetime.now()
    start_ts, end_ts = _day_range(target)

    # Drop any existing node for today so rollup_day won't skip it
    try:
        with sqlite3.connect(_DB_PATH) as conn:
            conn.execute(
                "DELETE FROM summary_node WHERE level='day' AND period_start=? AND period_end=?",
                (start_ts, end_ts),
            )
            conn.commit()
    except Exception as exc:
        print(f"[Rollup] force_rollup_today: delete error ({exc})")

    node_id = rollup_day(target)
    if node_id:
        print(f"[Rollup] force_rollup_today -> node {node_id}")
    else:
        print("[Rollup] force_rollup_today: no turns to summarise yet")
    return node_id


def start_rollup_scheduler() -> None:
    """
    Start the background rollup daemon. Call once at app boot.
    Runs a catch-up pass immediately, then every 30 minutes.
    """
    def _worker():
        print("[Rollup] startup catch-up pass...")
        try:
            run_scheduled_rollups()
        except Exception as exc:
            print(f"[Rollup] startup error: {exc}")
        while True:
            time.sleep(1800)   # 30 minutes
            try:
                run_scheduled_rollups()
            except Exception as exc:
                print(f"[Rollup] scheduled error: {exc}")

    t = threading.Thread(target=_worker, daemon=True, name="rollup-scheduler")
    t.start()
    print("[Rollup] scheduler started (30-min interval)")
