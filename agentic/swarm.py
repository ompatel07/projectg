"""agentic/swarm.py — multi-agent perspective swarm for hard reasoning.

For genuinely hard questions (strategy, trade-offs, debugging a thorny
problem, a big decision), one pass of one model is shallow. The swarm
splits the problem across several DISTINCT expert lenses that run in
parallel, then a synthesizer fuses them into one sharp, decisive answer
— surfacing disagreements instead of averaging them away.

Each perspective is emitted as a stage event so the UI can show G
"thinking in parallel" (the visible multi-agent view). Registered as the
`swarm` tool; the brain also routes explicit "think hard / get multiple
angles / debate this" requests here.
"""
from __future__ import annotations

import concurrent.futures as _cf
from typing import Any, Dict, List, Optional

from .registry import Tool, register

# Distinct reasoning lenses. Each is a different cognitive stance so the
# perspectives genuinely diverge rather than echo each other.
_LENSES = [
    ("First-principles analyst",
     "Strip the problem to fundamentals. Ignore convention. Reason up "
     "from what must be true. Give the clearest underlying logic."),
    ("Skeptical risk-checker",
     "Attack the obvious answer. Find the failure modes, hidden costs, "
     "wrong assumptions, and what everyone overlooks. Be the red team."),
    ("Pragmatic operator",
     "What actually works in practice, today, with real constraints? "
     "Give the concrete, executable move and the fastest path to done."),
]

_SYNTH_SYSTEM = """You are G's synthesizer. You're given a hard question
and several expert perspectives that analysed it from different angles.
Fuse them into ONE sharp, decisive answer in G's voice: blunt, real, no
fluff. Where the perspectives DISAGREE, say so and take a side with a
reason. End with the single clearest recommendation / answer. Don't list
the perspectives back — deliver the verdict."""


def _one_perspective(name: str, stance: str, question: str) -> Dict[str, str]:
    try:
        from vertex_llm import generate_text
        from config import MODEL_REASON
        out = generate_text(
            MODEL_REASON,
            f"You are the '{name}'. {stance} Be concise but substantive "
            f"(3-6 sentences). This is one voice in a panel; bring YOUR "
            f"angle, don't hedge.",
            question, max_tokens=500, temperature=0.7,
        )
        return {"name": name, "view": (out or "").strip()}
    except Exception as exc:
        return {"name": name, "view": f"(perspective failed: {exc})"}


def run_swarm(question: str, emit: Optional[Any] = None) -> Dict[str, Any]:
    """Run the perspective panel in parallel + synthesize. Returns
    {answer, perspectives}."""
    question = (question or "").strip()
    if not question:
        return {"answer": "", "perspectives": []}

    def _e(stage, status, **kw):
        if emit:
            try: emit(stage, status, **kw)
            except Exception: pass

    _e("SWARM", "thinking",
       reasoning=f"Splitting into {len(_LENSES)} perspectives to reason in parallel.")

    perspectives: List[Dict[str, str]] = []
    with _cf.ThreadPoolExecutor(max_workers=len(_LENSES)) as ex:
        futs = {ex.submit(_one_perspective, n, s, question): n
                for n, s in _LENSES}
        for fut in _cf.as_completed(futs):
            p = fut.result()
            perspectives.append(p)
            _e("SWARM_PERSPECTIVE", "success",
               reasoning=f"{p['name']}: {p['view'][:200]}",
               extra={"agent": p["name"], "view": p["view"]})

    # Synthesize.
    _e("SWARM_SYNTHESIS", "thinking", reasoning="Fusing the panel into a verdict.")
    panel = "\n\n".join(f"## {p['name']}\n{p['view']}" for p in perspectives)
    try:
        from vertex_llm import generate_text
        from config import MODEL_REASON
        answer = generate_text(
            MODEL_REASON, _SYNTH_SYSTEM,
            f"QUESTION:\n{question}\n\nPANEL:\n{panel}\n\nDeliver the verdict.",
            max_tokens=700, temperature=0.6,
        ).strip()
    except Exception as exc:
        answer = f"(synthesis failed: {exc})"
    _e("SWARM_SYNTHESIS", "success", reasoning="Verdict ready.",
       result_summary=answer[:160])
    return {"answer": answer, "perspectives": perspectives}


def _handle(args: Dict[str, Any]) -> Dict[str, Any]:
    q = (args.get("question") or args.get("query") or args.get("objective") or "").strip()
    if not q:
        return {"success": False, "result": None,
                "error": "swarm needs a 'question'", "summary": None}
    res = run_swarm(q)
    if not res.get("answer"):
        return {"success": False, "result": None,
                "error": "swarm produced no answer", "summary": None}
    return {"success": True,
            "result": {"perspectives": res["perspectives"]},
            "error": None, "summary": res["answer"]}


def register_swarm_tool() -> None:
    register(Tool(
        name="swarm",
        description=("Reason about a HARD question with a multi-agent panel "
                     "(first-principles + skeptic + pragmatist run in "
                     "parallel, then synthesized into one decisive answer). "
                     "Use for big decisions, strategy, trade-offs, thorny "
                     "debugging — anything that benefits from multiple "
                     "expert angles instead of one shallow pass."),
        input_schema={"type": "object",
                      "properties": {"question": {"type": "string"}},
                      "required": ["question"]},
        handler=_handle, post_process=False))
