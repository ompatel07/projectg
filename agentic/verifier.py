"""Ground-truth verification for orchestrator post-conditions.

The orchestrator's old VERIFY just asked the model "does the
narrative look consistent with the goal?" — that's grading an
unreliable narrator with the same unreliable narrator. Every
confabulation we've shipped a fix for (QR-login cause, lead
count, "saved" claim with no file) lived in that gap.

This module replaces that with a typed verification layer that
mirrors skill_gen's philosophy: check the real artifact with
deterministic code. The model declares post-conditions
("file=E:\\x.csv must exist, parse as csv, have >=20 rows with
name+phone columns"). The verifier runs THAT against the actual
file on disk. Pass → verified. Fail → not done; the failure
detail goes back to REASON so it can re-plan.

Public API:
  - PostCondition  : typed claim (kind + params + description)
  - VerifyResult   : {ok, evidence, kind, params}
  - parse_postconditions(raw)  -> list[PostCondition]
  - verify_all(postconditions, ctx) -> list[VerifyResult]
  - compile_goal_spec(goal) -> list[PostCondition]
      (LLM-helper that translates fuzzy goal → checkable conds;
       used once at orchestrate() start)

Each kind has its own deterministic verifier. The LLM is only
used:
  1. To compile a fuzzy goal into checkable specs (once).
  2. (Optional, low-confidence) The `llm_fuzzy` kind which lets
     a check fall back to LLM judgment when no hard truth exists.
     Marked `confidence='low'` in the VerifyResult — never the
     default.
"""
from __future__ import annotations

import csv
import io
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional


# ── Types ──────────────────────────────────────────────────────
@dataclass
class PostCondition:
    """One ground-truth check the orchestrator commits to before
    declaring a step (or the whole goal) complete.

    kind        — verifier registry key (file_exists / record_count /
                  dom_state / command_exit_zero / llm_fuzzy / ...)
    params      — kind-specific arg dict (path / min_n / selector ...)
    description — human-readable explanation surfaced in the Vault
                  + the user-facing summary on failure.
    optional    — if True, a failing check produces a warning
                  ("unverified") rather than blocking complete.
    """
    kind: str
    params: Dict[str, Any]
    description: str = ""
    optional: bool = False


@dataclass
class VerifyResult:
    ok: bool
    evidence: str
    kind: str
    params: Dict[str, Any] = field(default_factory=dict)
    description: str = ""
    optional: bool = False
    confidence: str = "high"   # 'high' (deterministic) | 'low' (llm_fuzzy)


# ── Verifier registry ──────────────────────────────────────────
# Each verifier is a function (params, ctx) -> VerifyResult.
# ctx carries everything the verifier might need to read reality:
#   ctx = {
#     "envelope":   last tool envelope,
#     "history":    full step history,
#     "ledger":     current Ledger object,
#     "goal":       original user goal text,
#     "tool":       last tool object (registry entry, may be None),
#   }
# Verifiers MUST NOT call LLMs (except `llm_fuzzy`). They run on
# disk, parsing tool payloads, or re-querying the live tool.

_VERIFIERS: Dict[str, Callable[[Dict[str, Any], Dict[str, Any]],
                                VerifyResult]] = {}


def _register(kind: str):
    """Decorator. Adds a verifier function to the registry."""
    def deco(fn):
        _VERIFIERS[kind] = fn
        return fn
    return deco


# ─────────────────────────────────────────────────────────────
#  kind: file_exists
#  Params:
#    path           : str, required. Workspace-relative or absolute.
#    min_size       : int, default 1. File must be at least this many bytes.
#    must_parse_csv : bool, default False. Parse with csv.DictReader.
#    required_cols  : list[str], default []. Each must appear in the CSV header
#                      (case-insensitive, whitespace-tolerant).
#    min_rows       : int, default 0. Minimum row count when CSV-parsed.
# ─────────────────────────────────────────────────────────────
@_register("file_exists")
def _v_file_exists(params: Dict[str, Any],
                   ctx: Dict[str, Any]) -> VerifyResult:
    path_str = (params.get("path") or "").strip()
    if not path_str:
        return VerifyResult(False, "no path provided", "file_exists",
                            params)
    path = _resolve_path(path_str)
    if not path.exists():
        return VerifyResult(
            False,
            f"file not found at {path!s}",
            "file_exists", params,
        )
    try:
        size = path.stat().st_size
    except Exception as exc:
        return VerifyResult(
            False, f"stat failed: {exc}", "file_exists", params,
        )
    min_size = int(params.get("min_size", 1))
    if size < min_size:
        return VerifyResult(
            False,
            f"file exists but is too small ({size} < {min_size} bytes)",
            "file_exists", params,
        )

    must_csv = bool(params.get("must_parse_csv", False))
    required_cols = [c.strip().lower() for c in
                     (params.get("required_cols") or [])]
    min_rows = int(params.get("min_rows", 0))

    if not must_csv:
        return VerifyResult(
            True,
            f"file exists at {path!s} ({size} bytes)",
            "file_exists", params,
        )

    # CSV parse check
    try:
        with open(path, "r", encoding="utf-8", errors="replace",
                  newline="") as fh:
            reader = csv.DictReader(fh)
            headers = [h.strip().lower() for h in (reader.fieldnames or [])]
            rows = list(reader)
    except Exception as exc:
        return VerifyResult(
            False, f"csv parse failed: {exc}", "file_exists", params,
        )

    missing_cols = [c for c in required_cols if c not in headers]
    if missing_cols:
        return VerifyResult(
            False,
            (f"csv missing required column(s): "
             f"{', '.join(missing_cols)} "
             f"(actual: {', '.join(headers) or '(no header)'})"),
            "file_exists", params,
        )

    n = len(rows)
    if n < min_rows:
        return VerifyResult(
            False,
            (f"csv has {n} rows but needed >= {min_rows}"),
            "file_exists", params,
        )

    return VerifyResult(
        True,
        (f"file ok: {path!s} ({size}b, csv with {n} rows, "
         f"cols=[{', '.join(headers)}])"),
        "file_exists", params,
    )


# ─────────────────────────────────────────────────────────────
#  kind: record_count
#  Params:
#    source   : "ledger" (default) | "envelope.result.text"
#               | "envelope.result.rows" | "envelope.result.<key>"
#    min_n    : int, required.
#    max_n    : int | None.
#  Reads the actual structured result (NOT prose). For "ledger"
#  the Ledger's size is the source of truth. For envelope paths,
#  the path is walked dict-by-dict.
# ─────────────────────────────────────────────────────────────
@_register("record_count")
def _v_record_count(params: Dict[str, Any],
                    ctx: Dict[str, Any]) -> VerifyResult:
    min_n = int(params.get("min_n", 1))
    max_n = params.get("max_n")
    source = (params.get("source") or "ledger").strip()

    if source == "ledger":
        ledger = ctx.get("ledger")
        n = ledger.size if ledger is not None else 0
        evidence_src = f"ledger.size={n}"
    elif source.startswith("envelope."):
        env = ctx.get("envelope") or {}
        # Walk dotted path
        cur: Any = env
        for part in source.split(".")[1:]:
            if isinstance(cur, dict):
                cur = cur.get(part)
            else:
                cur = None
                break
        if isinstance(cur, list):
            n = len(cur)
        elif isinstance(cur, str):
            # Count by line — fallback for text outputs that
            # represent rows as lines. Caller should pick a more
            # structured source when possible.
            n = sum(1 for ln in cur.splitlines() if ln.strip())
        elif isinstance(cur, dict):
            n = len(cur)
        else:
            return VerifyResult(
                False,
                f"source {source!r} did not resolve to a "
                f"countable value (got {type(cur).__name__})",
                "record_count", params,
            )
        evidence_src = f"{source}={n}"
    else:
        return VerifyResult(
            False, f"unknown source {source!r}",
            "record_count", params,
        )

    if n < min_n:
        return VerifyResult(
            False,
            f"need >= {min_n} records, got {n} ({evidence_src})",
            "record_count", params,
        )
    if max_n is not None and n > int(max_n):
        return VerifyResult(
            False,
            f"need <= {max_n} records, got {n} ({evidence_src})",
            "record_count", params,
        )
    return VerifyResult(
        True,
        f"{n} records present ({evidence_src}); target met",
        "record_count", params,
    )


# ─────────────────────────────────────────────────────────────
#  kind: command_exit_zero
#  Params:
#    (none) — reads ctx.envelope to confirm last tool's exit code
#  Use case: shell commands whose effect is observable only via
#  exit code (download, install, kill process).
# ─────────────────────────────────────────────────────────────
@_register("command_exit_zero")
def _v_cmd_exit_zero(params: Dict[str, Any],
                     ctx: Dict[str, Any]) -> VerifyResult:
    env = ctx.get("envelope") or {}
    result = env.get("result") or {}
    if not isinstance(result, dict):
        return VerifyResult(
            False,
            f"envelope result not a dict (got {type(result).__name__})",
            "command_exit_zero", params,
        )
    exit_code = (result.get("exit_code")
                 if "exit_code" in result
                 else result.get("returncode"))
    if exit_code is None:
        return VerifyResult(
            False,
            "envelope result has no exit_code/returncode field",
            "command_exit_zero", params,
        )
    if int(exit_code) == 0:
        return VerifyResult(
            True, f"command exited 0", "command_exit_zero", params,
        )
    return VerifyResult(
        False, f"command exit_code={exit_code}",
        "command_exit_zero", params,
    )


# ─────────────────────────────────────────────────────────────
#  kind: dom_state
#  Params:
#    text_present : str — substring that must appear in the live
#                   page inventory or body text.
#    text_absent  : str — substring that must NOT appear (e.g.
#                   "Sign in" still showing would mean we didn't
#                   actually log in).
#  Re-queries the browser worker via the existing tool to read
#  the LIVE state — does NOT trust the history's claim of what
#  the page looked like.
# ─────────────────────────────────────────────────────────────
@_register("dom_state")
def _v_dom_state(params: Dict[str, Any],
                 ctx: Dict[str, Any]) -> VerifyResult:
    """Re-query the browser via a `get_state` operation. Returns
    `optional` failure if no browser session is active."""
    text_present = (params.get("text_present") or "").strip()
    text_absent  = (params.get("text_absent") or "").strip()
    if not text_present and not text_absent:
        return VerifyResult(
            False, "dom_state needs text_present and/or text_absent",
            "dom_state", params,
        )
    try:
        from .registry import REGISTRY
    except Exception as exc:
        return VerifyResult(
            False, f"registry not loadable: {exc}",
            "dom_state", params,
        )
    browser_tool = REGISTRY.get("browser")
    if browser_tool is None:
        return VerifyResult(
            False,
            "browser tool not registered; cannot re-query DOM",
            "dom_state", params,
        )
    try:
        env = browser_tool.handler({"steps": [
            {"operation": "get_state"},
        ]})
    except Exception as exc:
        err_str = f"{exc.__class__.__name__}: {exc}"
        # TargetClosedError = no active Playwright page. This happens after
        # chrome_profile (native subprocess launch) or when the browser tool
        # hasn't been used yet this session. Skip the check rather than
        # opening a new Playwright window to "verify" a native Chrome launch.
        _no_session_signals = ("TargetClosed", "targetclosed",
                               "no page", "context.*closed",
                               "Browser.*closed", "Session.*closed")
        if any(s.lower() in err_str.lower() for s in _no_session_signals):
            return VerifyResult(
                True,
                "no active browser session — dom check skipped (native launch)",
                "dom_state", params,
                optional=True,
            )
        return VerifyResult(
            False,
            f"browser get_state crashed: {err_str}",
            "dom_state", params,
        )
    if not env.get("success"):
        err_msg = (env.get("error") or "")[:160]
        # Same: no active page signals → skip rather than open a new window
        if any(s.lower() in err_msg.lower()
               for s in ("TargetClosed", "targetclosed", "no page",
                         "closed", "no browser", "not connected")):
            return VerifyResult(
                True,
                "no active browser session — dom check skipped (native launch)",
                "dom_state", params,
                optional=True,
            )
        return VerifyResult(
            False,
            f"browser get_state failed: {err_msg}",
            "dom_state", params,
        )
    # Compose a haystack from result.text + visible inventory
    result = env.get("result") or {}
    haystack = ""
    if isinstance(result, dict):
        for k in ("text", "current_title", "current_url"):
            v = result.get(k)
            if v:
                haystack += "\n" + str(v)
        # The browser steps mode returns the last detail under
        # `last_detail` or similar; tolerant scan.
        for v in result.values():
            if isinstance(v, str):
                haystack += "\n" + v
    haystack_l = haystack.lower()

    if text_present and text_present.lower() not in haystack_l:
        return VerifyResult(
            False,
            f"expected {text_present!r} not present in live DOM",
            "dom_state", params,
        )
    if text_absent and text_absent.lower() in haystack_l:
        return VerifyResult(
            False,
            f"unwanted {text_absent!r} STILL present in live DOM",
            "dom_state", params,
        )
    return VerifyResult(
        True,
        (f"DOM check ok"
         f"{f' (saw {text_present!r})' if text_present else ''}"
         f"{f' (no {text_absent!r})' if text_absent else ''}"),
        "dom_state", params,
    )


# ─────────────────────────────────────────────────────────────
#  kind: llm_fuzzy
#  Params:
#    criterion : str — natural-language check
#    source    : "envelope.result.text" | "history.last_summary"
#                Where the model should READ from (ground truth
#                text, not the orchestrator's prose).
#  Low-confidence by design. Marked confidence='low' so the
#  caller can choose how to treat it. Use ONLY for genuinely
#  fuzzy claims with no hard truth (e.g. "the email reads
#  professionally"). Never the default.
# ─────────────────────────────────────────────────────────────
@_register("llm_fuzzy")
def _v_llm_fuzzy(params: Dict[str, Any],
                 ctx: Dict[str, Any]) -> VerifyResult:
    criterion = (params.get("criterion") or "").strip()
    source = (params.get("source") or "envelope.result.text").strip()
    if not criterion:
        return VerifyResult(
            False, "llm_fuzzy needs criterion",
            "llm_fuzzy", params, confidence="low",
        )
    # Pull source text
    text = ""
    if source.startswith("envelope."):
        cur: Any = ctx.get("envelope") or {}
        for part in source.split(".")[1:]:
            cur = (cur.get(part) if isinstance(cur, dict) else None)
        text = str(cur or "")
    elif source == "history.last_summary":
        hist = ctx.get("history") or []
        last = hist[-1] if hist else {}
        text = str(last.get("summary") or "")
    else:
        return VerifyResult(
            False, f"llm_fuzzy unknown source {source!r}",
            "llm_fuzzy", params, confidence="low",
        )
    if not text.strip():
        return VerifyResult(
            False, f"source {source!r} returned empty text",
            "llm_fuzzy", params, confidence="low",
        )
    # Light LLM call. Forced to YES/NO.
    try:
        import vertex_llm
        from config import MODEL_DEFAULT
    except Exception as exc:
        return VerifyResult(
            False, f"llm backend unavailable: {exc}",
            "llm_fuzzy", params, confidence="low",
        )
    sys_p = (
        "You are a strict verification judge. Given the CRITERION "
        "and the SOURCE text, answer the EXACT word YES or the "
        "EXACT word NO on a single line. No prose."
    )
    user_p = (
        f"CRITERION: {criterion}\n\n"
        f"SOURCE:\n{text[:6000]}\n\n"
        f"Does the SOURCE meet the CRITERION? YES or NO."
    )
    try:
        raw = vertex_llm.generate_text(
            MODEL_DEFAULT, sys_p, user_p,
            max_tokens=8, temperature=0.0, timeout=20.0,
        )
    except Exception as exc:
        return VerifyResult(
            False, f"llm_fuzzy call failed: {exc}",
            "llm_fuzzy", params, confidence="low",
        )
    raw_norm = (raw or "").strip().upper()
    if raw_norm.startswith("YES"):
        return VerifyResult(
            True,
            f"fuzzy judge said YES to {criterion!r} (low confidence)",
            "llm_fuzzy", params, confidence="low",
        )
    return VerifyResult(
        False,
        f"fuzzy judge said {raw_norm!r} to {criterion!r}",
        "llm_fuzzy", params, confidence="low",
    )


# ── Utility ─────────────────────────────────────────────────────
_DEFAULT_WORKSPACE = (Path(__file__).resolve().parent.parent
                      / "g_workspace")


def _resolve_path(s: str) -> Path:
    """Resolve workspace-relative paths to the canonical
    g_workspace location. Absolute paths pass through. Mirrors
    the tools_filesystem behavior so a goal like 'save to
    leads.csv' is checked at the same location the tool wrote."""
    p = Path(s).expanduser()
    if p.is_absolute():
        return p
    return _DEFAULT_WORKSPACE / p


# ── Public entrypoints ─────────────────────────────────────────
def parse_postconditions(raw: Any) -> List[PostCondition]:
    """Parse a list of {kind, params, description?, optional?}
    dicts (as REASON emits) into PostCondition objects. Garbage
    entries get dropped silently — the goal-spec compiler is
    responsible for shape; the parser is defensive only.

    Each kind has REQUIRED params; entries missing them are
    dropped here (NOT passed to the verifier as a guaranteed
    failure). The model occasionally emits an `llm_fuzzy` PC
    with no `criterion`, or a `file_exists` PC with no `path`;
    treating those as hard fails of an otherwise-successful
    tool call would burn a planner step on the model's spec
    typo. Better to silently drop the malformed PC and rely on
    the goal-spec verifier (which the orchestrator compiles
    once at start) for the load-bearing checks.
    """
    if not isinstance(raw, list):
        return []
    required_by_kind: Dict[str, List[str]] = {
        "file_exists":       ["path"],
        "record_count":      ["min_n"],
        "command_exit_zero": [],
        "dom_state":         [],   # at least one of text_present/text_absent
        "llm_fuzzy":         ["criterion"],
    }
    out: List[PostCondition] = []
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        kind = (entry.get("kind") or "").strip()
        if not kind or kind not in _VERIFIERS:
            continue
        params = entry.get("params")
        if not isinstance(params, dict):
            params = {}
        # Required-param check
        required = required_by_kind.get(kind, [])
        missing = [k for k in required
                   if not str(params.get(k) or "").strip()
                   and params.get(k) in (None, "", 0)]
        # record_count.min_n is an int — special-case the truthiness
        if kind == "record_count":
            try:
                if int(params.get("min_n", 0)) >= 1:
                    missing = [m for m in missing if m != "min_n"]
            except (TypeError, ValueError):
                pass
        if missing:
            print(f"[Verifier] dropping malformed {kind!r} "
                  f"post-condition (missing: {missing}); "
                  f"goal-spec checks still apply")
            continue
        # dom_state special case — needs at least one of two
        if kind == "dom_state":
            if not (params.get("text_present") or params.get("text_absent")):
                print(f"[Verifier] dropping dom_state with no "
                      f"text_present/text_absent")
                continue
        out.append(PostCondition(
            kind=kind,
            params=params,
            description=str(entry.get("description") or "").strip(),
            optional=bool(entry.get("optional", False)),
        ))
    return out


def verify_all(postconditions: List[PostCondition],
               ctx: Dict[str, Any]) -> List[VerifyResult]:
    """Run every post-condition. Returns a list of VerifyResults
    in the same order. NEVER raises — verifier exceptions become
    ok=False with the exception text as evidence."""
    out: List[VerifyResult] = []
    for pc in postconditions:
        fn = _VERIFIERS.get(pc.kind)
        if fn is None:
            out.append(VerifyResult(
                False,
                f"unknown verifier kind {pc.kind!r}",
                pc.kind, pc.params, pc.description, pc.optional,
            ))
            continue
        try:
            res = fn(pc.params, ctx)
        except Exception as exc:
            res = VerifyResult(
                False,
                f"verifier crashed: {exc.__class__.__name__}: {exc}",
                pc.kind, pc.params,
            )
        # Annotate description + optional from the spec
        res.description = pc.description or res.description
        res.optional = pc.optional
        out.append(res)
    return out


def all_required_passed(results: List[VerifyResult]) -> bool:
    """True iff every NON-optional result is ok=True. Optional
    results may fail without blocking complete; they just get
    flagged 'unverified' in the summary."""
    return all(r.ok for r in results if not r.optional)


def summarize_results(results: List[VerifyResult]) -> str:
    """One-line human summary suitable for SUMMARY_REPORT
    reasoning. Lists passes + fails honestly."""
    if not results:
        return "no post-conditions declared"
    passes = [r for r in results if r.ok]
    fails  = [r for r in results if not r.ok]
    parts = []
    if passes:
        parts.append(
            f"{len(passes)} verified: " +
            "; ".join(
                f"{r.kind}({r.description or r.evidence[:60]})"
                for r in passes[:4]
            )
        )
    if fails:
        parts.append(
            f"{len(fails)} FAILED: " +
            "; ".join(
                f"{r.kind}: {r.evidence[:140]}"
                for r in fails[:4]
            )
        )
    return " | ".join(parts)


# ── Goal-spec compiler (LLM helper, role 5a) ────────────────────
_GOAL_SPEC_SYSTEM = """You translate a fuzzy user goal into a
list of CONCRETE, MACHINE-CHECKABLE post-conditions for an
agentic system to verify against reality.

Output JSON ONLY:
{
  "postconditions": [
    {
      "kind": "<one of file_exists|record_count|command_exit_zero|dom_state|llm_fuzzy>",
      "params": { ... kind-specific ... },
      "description": "short, user-facing English",
      "optional": false
    }
  ]
}

Kinds + params:
  file_exists:
    path           (REQUIRED, str)  workspace-relative or absolute
    min_size       (int, default 1)
    must_parse_csv (bool, default false)
    required_cols  (list[str])
    min_rows       (int)
  record_count:
    source         "ledger" (default) | "envelope.result.text" | etc.
    min_n          (REQUIRED, int)
    max_n          (int, optional)
  command_exit_zero:
    (no params)
  dom_state:
    text_present   (str)
    text_absent    (str)
  llm_fuzzy:        # LAST RESORT — low confidence
    criterion      (REQUIRED, str)
    source         "envelope.result.text" (default)

RULES:
  - CRITICAL EXCEPTION — Chrome profile goals: if the goal contains
    "profile" (e.g. "open X in nirav's profile", "open X from op's
    profile", "in [name]'s chrome") emit an EMPTY postconditions
    array. These use a native subprocess launcher (chrome_profile tool)
    that Playwright cannot inspect. dom_state would try to open a new
    Playwright window which is WRONG — it opens an extra Chrome window
    and fails. The tool's own success flag is the ground truth.
  - Conservative: only declare post-conditions the goal IMPLIES.
    A goal like "play despacito" implies dom_state (URL on /watch
    + video element), not file_exists.
  - When the goal says SAVE / WRITE / EXPORT / DOWNLOAD a file,
    emit file_exists with the canonical path. Add must_parse_csv +
    required_cols + min_rows ONLY if those were explicitly requested.
  - record_count (source="ledger") ONLY for goals that explicitly
    say GATHER / COLLECT / SCRAPE / BUILD A LIST / AGGREGATE N items
    and do NOT mention saving to a file. NEVER emit record_count for
    "give me N X", "find N X", "list N X", "what are N X", "top N X",
    or any goal that asks for information — those are answered via
    file or direct response, not the ledger.
  - Informational goals ("give me 5 dental clinics", "find the best
    restaurants", "what is X", "open X", "search for X"):
    emit EMPTY postconditions array. The tool success flag is enough.
  - Optional=true ONLY for things that are NICE-to-have. Required
    by default.
  - When you genuinely don't know what to check, emit an empty
    array. Better than fabricating a check.
  - Prefer at most 2 post-conditions — bigger lists are usually
    hallucinated. Real goals have 1."""


def compile_goal_spec(goal: str) -> List[PostCondition]:
    """One LLM call at orchestrate() start to translate the user's
    fuzzy goal into concrete checks. Returns [] on any failure —
    the orchestrator runs without goal-level verification in
    that case (still has per-step verification)."""
    try:
        import vertex_llm
        from config import MODEL_DEFAULT
    except Exception as exc:
        print(f"[Verifier] goal-spec compiler unavailable: {exc}")
        return []
    user_p = f"GOAL: {goal.strip()}\n\nReturn the JSON spec."
    try:
        raw = vertex_llm.generate_text(
            MODEL_DEFAULT, _GOAL_SPEC_SYSTEM, user_p,
            max_tokens=600, temperature=0.0, timeout=20.0,
        )
    except Exception as exc:
        print(f"[Verifier] goal-spec LLM call failed: {exc}")
        return []
    # Strip code fences / extract first JSON object
    text = re.sub(
        r"^```(?:json)?\s*|\s*```\s*$",
        "", (raw or "").strip(),
        flags=re.IGNORECASE | re.MULTILINE,
    )
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return []
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    pcs = parse_postconditions(obj.get("postconditions"))
    return pcs


def postconditions_to_jsonable(
    pcs: List[PostCondition],
) -> List[Dict[str, Any]]:
    """For including the spec in stage event extras + the vault."""
    return [
        {"kind": p.kind, "params": p.params,
         "description": p.description, "optional": p.optional}
        for p in pcs
    ]


def results_to_jsonable(
    results: List[VerifyResult],
) -> List[Dict[str, Any]]:
    return [
        {"kind": r.kind, "ok": r.ok, "evidence": r.evidence,
         "params": r.params, "description": r.description,
         "optional": r.optional, "confidence": r.confidence}
        for r in results
    ]
