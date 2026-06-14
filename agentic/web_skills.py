"""agentic/web_skills.py — G builds its OWN per-site web skills.

The WhatsApp sender proved that a DETERMINISTIC DOM recipe beats an
LLM-guessing-every-time loop. This module lets G build such a recipe for
ANY site by itself: it snapshots the live DOM, has the code LLM write a
parameterized step-recipe (navigate / click / type / press ...), saves
it, and registers it as a callable tool. Replay is pure step execution —
no LLM in the loop — so it's fast and reliable, and it improves over
time as G learns more sites.

Recipes live in g_workspace/web_skills/<name>.json and reload each boot.
Registered meta-tool `build_web_skill` lets G create one on demand when
a recurring web task has no dedicated skill yet.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from .registry import Tool, register

_DIR = Path(__file__).resolve().parent.parent / "g_workspace" / "web_skills"
_VALID_OPS = {"navigate", "click", "type", "press", "wait_for", "read"}


# ── DOM snapshot (live) ─────────────────────────────────────────
def _snapshot(url: str) -> Dict[str, Any]:
    """Navigate the dedicated profile to url and return interactive
    elements (selectors + labels) for the LLM to build a recipe from."""
    from .tools_browser import _get_worker, _bring_up_on_worker, _run_op
    w = _get_worker()

    def _fn(worker):
        page = _bring_up_on_worker(worker)
        _run_op(page, {"operation": "navigate", "url": url})
        time.sleep(2.5)
        inv = _run_op(page, {"operation": "discover", "limit": 60})
        return {"url": page.url, "inventory": inv.get("discovered") or inv}
    return w.call(_fn)


# ── Recipe persistence ──────────────────────────────────────────
def _save_recipe(rec: Dict[str, Any]) -> None:
    _DIR.mkdir(parents=True, exist_ok=True)
    (_DIR / f"{rec['name']}.json").write_text(
        json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")


def list_recipes() -> List[Dict[str, Any]]:
    out = []
    if not _DIR.exists():
        return out
    for p in _DIR.glob("*.json"):
        try:
            out.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            continue
    return out


# ── Recipe replay (deterministic, parameterized) ────────────────
def _fill(steps: List[Dict[str, Any]], params: Dict[str, Any]) -> List[Dict[str, Any]]:
    def sub(v):
        if isinstance(v, str):
            for k, val in (params or {}).items():
                v = v.replace("{{" + k + "}}", str(val))
        return v
    return [{k: sub(v) for k, v in step.items()} for step in steps]


def run_recipe(name: str, params: Dict[str, Any]) -> Dict[str, Any]:
    recs = {r["name"]: r for r in list_recipes()}
    rec = recs.get(name)
    if not rec:
        return {"success": False, "result": None,
                "error": f"no web skill named {name!r}", "summary": None}
    # Require any declared params so we don't replay with empty {{query}}.
    missing = [p for p in (rec.get("params") or [])
               if not str((params or {}).get(p, "")).strip()]
    if missing:
        return {"success": False, "result": None,
                "error": f"missing params: {', '.join(missing)}",
                "summary": (f"The {name!r} skill needs: {', '.join(missing)}. "
                            f"Give me {missing[0]} and I'll run it.")}
    steps = _fill(rec.get("steps") or [], params or {})
    try:
        from .tools_browser import _get_worker, _run_steps_on_worker
        w = _get_worker()
        res = w.call(_run_steps_on_worker, steps)
    except Exception as exc:
        return {"success": False, "result": None,
                "error": f"web skill replay error: {exc}", "summary": None}
    ok = bool(res.get("ok", True)) and not res.get("error")
    if not ok:
        return {"success": False, "result": res,
                "error": res.get("error"),
                "summary": None}
    # Surface what the skill actually READ (search results, extracted
    # text) instead of a generic "ran it" — that's the useful output.
    read_text = ""
    for step in (res.get("results") or []):
        d = step.get("detail") or {}
        if isinstance(d, dict) and d.get("text"):
            read_text = d["text"]
    pv = ", ".join(f"{k}={v}" for k, v in (params or {}).items())
    if read_text.strip():
        head = "\n".join(read_text.strip().splitlines()[:8])[:600]
        summary = (f"Ran {name!r}" + (f" ({pv})" if pv else "") +
                   f". Here's what I found:\n{head}")
    else:
        summary = f"Ran {name!r}" + (f" with {pv}" if pv else "") + " — done."
    return {"success": True, "result": res, "error": None, "summary": summary}


# ── Build a recipe via the code LLM ─────────────────────────────
_BUILD_SYSTEM = """You write a DETERMINISTIC web-automation recipe for G.
Given a task, a starting URL, and the page's interactive elements, output
a JSON recipe of ordered steps using ONLY these operations:
  {"operation":"navigate","url":"..."}
  {"operation":"click","selector":"<css>"}  or {"operation":"click","text":"<visible text>"}
  {"operation":"type","selector":"<css>","text":"..."}
  {"operation":"press","key":"Enter"}
  {"operation":"wait_for","selector":"<css>"}
  {"operation":"read","selector":"<css>"}
Use {{param}} placeholders for values the caller supplies (e.g.
{{contact}}, {{message}}). Prefer stable selectors (aria-label, role,
data-* , id) over brittle nth-child. JSON ONLY:
{
  "params": ["contact","message"],
  "steps": [ ...ordered steps... ]
}"""


def build_web_skill(name: str, service: str, url: str, task: str,
                    emit: Optional[Any] = None) -> Dict[str, Any]:
    name = re.sub(r"[^a-z0-9_]+", "_", (name or "").lower()).strip("_")
    if not name:
        return {"ok": False, "error": "name required"}

    def _e(stage, status, **kw):
        if emit:
            try: emit(stage, status, **kw)
            except Exception: pass

    _e("WEBSKILL", "thinking", reasoning=f"Snapshotting {url} to learn the page.")
    try:
        snap = _snapshot(url)
    except Exception as exc:
        return {"ok": False, "error": f"DOM snapshot failed: {exc}"}
    inv = snap.get("inventory") or {}
    elements = inv.get("elements") if isinstance(inv, dict) else inv
    inv_str = json.dumps(elements)[:4000]

    try:
        import vertex_llm
        from config import MODEL_CODE
        raw = vertex_llm.generate_text(
            MODEL_CODE, _BUILD_SYSTEM,
            f"TASK: {task}\nSTARTING URL: {url}\nINTERACTIVE ELEMENTS:\n{inv_str}\n\nWrite the recipe JSON.",
            max_tokens=1500, temperature=0.2, timeout=60.0)
    except Exception as exc:
        return {"ok": False, "error": f"recipe LLM failed: {exc}"}

    m = re.search(r"\{.*\}", raw or "", re.DOTALL)
    if not m:
        return {"ok": False, "error": "recipe didn't parse"}
    try:
        spec = json.loads(m.group(0))
    except Exception as exc:
        return {"ok": False, "error": f"recipe JSON invalid: {exc}"}
    steps = spec.get("steps") or []
    if not steps or any(s.get("operation") not in _VALID_OPS for s in steps):
        return {"ok": False, "error": "recipe has no/invalid steps"}
    # Ensure it starts by navigating to the site.
    if steps[0].get("operation") != "navigate":
        steps.insert(0, {"operation": "navigate", "url": url})

    rec = {"name": name, "service": service, "starting_url": url,
           "task": task, "params": spec.get("params") or [],
           "steps": steps, "created": int(time.time())}
    _save_recipe(rec)
    _register_recipe_tool(rec)

    # ── Self-verify (non-destructive skills only) ──
    # Test-run the recipe once with sample params to PROVE the selectors
    # actually work before G relies on it. Skipped for destructive tasks
    # (send/submit/post/buy/delete) so we don't fire a real side effect.
    verified = None
    _DESTRUCTIVE = ("send", "submit", "post", "buy", "delete", "pay",
                    "message", "tweet", "publish", "order", "transfer")
    if not any(w in (task or "").lower() for w in _DESTRUCTIVE):
        sample = {p: "test" for p in rec["params"]}
        for attempt in range(1, 3):   # build + ONE self-repair
            _e("WEBSKILL", "thinking",
               reasoning=f"Test-running {name!r} (attempt {attempt}).",
               extra={"skill": name})
            try:
                tr = run_recipe(name, sample)
                verified = bool(tr.get("success"))
                fail_reason = "" if verified else (tr.get("error") or "test failed")
            except Exception as exc:
                verified, fail_reason = False, str(exc)
            if verified or attempt >= 2:
                break
            # ── Self-repair: re-snapshot + rewrite with the failure ──
            _e("WEBSKILL", "failure",
               reasoning=f"Self-test failed ({fail_reason[:80]}) — re-snapshotting + rewriting.",
               extra={"skill": name})
            try:
                fresh = _snapshot(url)
                finv = fresh.get("inventory") or {}
                felems = finv.get("elements") if isinstance(finv, dict) else finv
                rprompt = (f"TASK: {task}\nSTARTING URL: {url}\n"
                           f"The previous recipe FAILED: {fail_reason}\n"
                           f"FRESH interactive elements:\n{json.dumps(felems)[:4000]}\n"
                           f"Rewrite the recipe JSON with corrected selectors.")
                rraw = vertex_llm.generate_text(MODEL_CODE, _BUILD_SYSTEM,
                                                rprompt, max_tokens=1500,
                                                temperature=0.2, timeout=60.0)
                rm = re.search(r"\{.*\}", rraw or "", re.DOTALL)
                if rm:
                    rspec = json.loads(rm.group(0))
                    rsteps = rspec.get("steps") or []
                    if rsteps and all(s.get("operation") in _VALID_OPS for s in rsteps):
                        if rsteps[0].get("operation") != "navigate":
                            rsteps.insert(0, {"operation": "navigate", "url": url})
                        rec["steps"] = rsteps
                        rec["params"] = rspec.get("params") or rec["params"]
                        _save_recipe(rec); _register_recipe_tool(rec)
            except Exception:
                break
        _e("WEBSKILL", "success" if verified else "failure",
           reasoning=(f"Self-test {'passed' if verified else 'failed after repair'} "
                      f"for {name!r}."),
           extra={"skill": name, "verified": verified})

    _e("WEBSKILL", "success",
       reasoning=f"Built + registered web skill {name!r} ({len(steps)} steps).",
       extra={"skill": name})
    return {"ok": True, "name": name, "steps": len(steps),
            "params": rec["params"], "verified": verified}


# ── Register recipes as tools ───────────────────────────────────
def _register_recipe_tool(rec: Dict[str, Any]) -> None:
    name = rec["name"]
    params = rec.get("params") or []
    props = {p: {"type": "string"} for p in params}

    def _handler(args: Dict[str, Any], _name=name) -> Dict[str, Any]:
        return run_recipe(_name, args or {})

    register(Tool(
        name=name,
        description=(f"Web skill for {rec.get('service','a site')}: "
                     f"{rec.get('task','')[:120]}. Deterministic DOM recipe "
                     f"G built itself. Params: {', '.join(params) or 'none'}."),
        input_schema={"type": "object", "properties": props,
                      "required": params},
        handler=_handler, post_process=False, is_skill=True))


def load_web_skills() -> int:
    n = 0
    for rec in list_recipes():
        try:
            _register_recipe_tool(rec)
            n += 1
        except Exception:
            continue
    if n:
        print(f"[WebSkills] loaded {n} web skill(s)")
    return n


def _build_handler(args: Dict[str, Any]) -> Dict[str, Any]:
    res = build_web_skill(
        name=args.get("name") or args.get("service") or "",
        service=args.get("service") or args.get("name") or "",
        url=(args.get("url") or "").strip(),
        task=args.get("task") or "")
    if res.get("ok"):
        v = res.get("verified")
        vtxt = ("— tested + working" if v is True
                else "— couldn't auto-verify, but saved" if v is False
                else "")
        return {"success": True, "result": res, "error": None,
                "summary": (f"Built web skill {res['name']!r} "
                            f"({res['steps']} steps) {vtxt}. "
                            f"Params: {', '.join(res.get('params') or []) or 'none'}.")}
    return {"success": False, "result": None, "error": res.get("error"),
            "summary": None}


def register_web_skill_builder() -> None:
    register(Tool(
        name="build_web_skill",
        description=("Build a NEW reusable web skill for a site by snapshotting "
                     "its live DOM and writing a deterministic step-recipe. Use "
                     "when a web task on a site will recur and there's no "
                     "dedicated tool for it yet — G learns the site once, then "
                     "replays reliably. Needs the site logged-in (Connections)."),
        input_schema={"type": "object",
                      "properties": {
                          "name": {"type": "string", "description": "skill name, e.g. 'gmail_send'"},
                          "service": {"type": "string"},
                          "url": {"type": "string", "description": "starting URL"},
                          "task": {"type": "string", "description": "what the skill should do, with {{params}}"}},
                      "required": ["name", "url", "task"]},
        handler=_build_handler, post_process=False))
