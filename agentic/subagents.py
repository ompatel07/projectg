"""agentic/subagents.py — G spawns sub-agents for complex tasks.

This is the SECOND kind of swarm (distinct from agentic/swarm.py's
parallel reasoning panel): for a big multi-part JOB, G decomposes it
into independent sub-tasks, spawns a focused sub-agent for each (each
runs the full REASON→ACT→OBSERVE orchestrator on its piece), then
aggregates the results into one answer.

  swarm.py     = many MINDS analysing ONE question (parallel reasoning).
  subagents.py = many WORKERS executing PARTS of one job (delegation).

Sub-tasks run sequentially (the orchestrator holds a global execution
lock, so true-parallel tool execution isn't safe), but each is an
independent agent with its own plan/verify loop. Every step emits a
stage event so the UI can show the sub-agents working live.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from .registry import Tool, register

_DECOMPOSE_SYSTEM = """You are G's task planner. Break a COMPLEX job into
2-5 INDEPENDENT sub-tasks that can each be handed to a separate worker
agent and done on its own. Each sub-task must be a complete, concrete
imperative (it will be executed verbatim by an agent with full tools).
If the job is actually simple / single-step, return ONE sub-task (the job
itself). Output JSON ONLY:
{"subtasks": ["<self-contained task 1>", "<task 2>", ...]}"""

_AGGREGATE_SYSTEM = """You are G. Several sub-agents each completed part of
a larger job. Combine their results into ONE clear, final answer in G's
voice — blunt, no fluff. Summarise what got done across all parts and
surface anything that failed honestly. Don't list raw logs."""


def _emit(emit, stage, status, **kw):
    if emit:
        try: emit(stage, status, **kw)
        except Exception: pass


def decompose(goal: str) -> List[str]:
    """Split a complex goal into independent sub-tasks (or [goal])."""
    try:
        import vertex_llm, json, re
        from config import MODEL_REASON
        raw = vertex_llm.generate_text(
            MODEL_REASON, _DECOMPOSE_SYSTEM, f"JOB: {goal}\nDecompose it.",
            max_tokens=600, temperature=0.3)
        m = re.search(r"\{.*\}", raw or "", re.DOTALL)
        if m:
            subs = (json.loads(m.group(0)).get("subtasks") or [])
            subs = [str(s).strip() for s in subs if str(s).strip()]
            if subs:
                return subs[:5]
    except Exception as exc:
        print(f"[Subagents] decompose failed: {exc}")
    return [goal]


def run_subagents(goal: str, emit: Optional[Any] = None) -> Dict[str, Any]:
    """Decompose -> spawn a sub-agent per sub-task (each runs orchestrate)
    -> aggregate. Returns {answer, results}."""
    goal = (goal or "").strip()
    if not goal:
        return {"answer": "", "results": []}

    _emit(emit, "SUBAGENTS", "thinking",
          reasoning="Breaking the job into sub-tasks for worker agents.")
    subtasks = decompose(goal)
    _emit(emit, "SUBAGENTS", "success",
          reasoning=f"Plan: {len(subtasks)} sub-agent(s).",
          extra={"subtasks": subtasks})

    if len(subtasks) == 1:
        # Not actually complex — just run it as one agent.
        from .orchestrator import orchestrate
        env = orchestrate(subtasks[0])
        return {"answer": env.get("summary") or "Done.",
                "results": [{"task": subtasks[0],
                             "summary": env.get("summary"),
                             "success": env.get("success")}]}

    from .orchestrator import orchestrate
    results: List[Dict[str, Any]] = []
    for i, task in enumerate(subtasks, 1):
        _emit(emit, "SUBAGENT_SPAWN", "acting",
              reasoning=f"Sub-agent {i}/{len(subtasks)}: {task}",
              extra={"index": i, "total": len(subtasks), "task": task})
        try:
            env = orchestrate(task)
            ok = bool(env.get("success"))
            summ = env.get("summary") or env.get("error") or "(no result)"
        except Exception as exc:
            ok, summ = False, f"crashed: {exc}"
        results.append({"task": task, "summary": summ, "success": ok})
        _emit(emit, "SUBAGENT_DONE", "success" if ok else "failure",
              reasoning=f"Sub-agent {i} {'done' if ok else 'failed'}: {str(summ)[:120]}",
              extra={"index": i, "task": task, "success": ok})
        time.sleep(0.2)

    # Aggregate.
    _emit(emit, "SUBAGENTS_AGGREGATE", "thinking",
          reasoning="Combining sub-agent results.")
    panel = "\n".join(f"- [{ 'OK' if r['success'] else 'FAIL' }] {r['task']}: {r['summary']}"
                      for r in results)
    try:
        import vertex_llm
        from config import MODEL_REASON
        answer = vertex_llm.generate_text(
            MODEL_REASON, _AGGREGATE_SYSTEM,
            f"JOB: {goal}\n\nSUB-AGENT RESULTS:\n{panel}\n\nFinal answer.",
            max_tokens=500, temperature=0.5).strip()
    except Exception:
        done = sum(1 for r in results if r["success"])
        answer = f"Ran {len(results)} sub-agents — {done} succeeded."
    _emit(emit, "SUBAGENTS_AGGREGATE", "success", reasoning="Job complete.",
          result_summary=answer[:160])
    return {"answer": answer, "results": results}


def _handle(args: Dict[str, Any]) -> Dict[str, Any]:
    goal = (args.get("goal") or args.get("job") or args.get("objective") or "").strip()
    if not goal:
        return {"success": False, "result": None,
                "error": "spawn_subagents needs a 'goal'", "summary": None}
    res = run_subagents(goal)
    if not res.get("answer"):
        return {"success": False, "result": None,
                "error": "sub-agents produced no result", "summary": None}
    return {"success": True, "result": {"results": res["results"]},
            "error": None, "summary": res["answer"]}


def register_subagents_tool() -> None:
    register(Tool(
        name="spawn_subagents",
        description=("Handle a COMPLEX, multi-part job by spawning sub-agents: "
                     "G decomposes it into independent sub-tasks and runs a "
                     "focused agent (full plan/act/verify loop) on each, then "
                     "combines the results. Use for jobs with several distinct "
                     "deliverables ('research X, draft Y, AND schedule Z'). "
                     "For a single action, the normal tools are enough."),
        input_schema={"type": "object",
                      "properties": {"goal": {"type": "string"}},
                      "required": ["goal"]},
        handler=_handle, post_process=False))
