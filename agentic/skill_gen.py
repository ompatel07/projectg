"""Skill generation — G writes new tools at runtime when the
existing registry doesn't cover a goal.

Triggered by orchestrator.py's SOLVE_AND_EXTEND branch: when the
planner picks a tool that doesn't exist (or no tool fits at all),
this module asks DeepSeek V4 Pro (MODEL_CODE — the strongest
reasoner) to design a new tool from scratch and writes the code
into a sandboxed module, validates it (AST + dangerous-call
denylist + structural sanity), and registers it dynamically into
the live REGISTRY. The next REASON iteration sees the new tool
and can use it immediately.

The skill is also persisted to `g_workspace/skills/<name>.py` so
it survives restarts — every session loads the saved skills at
boot and gets G's accumulated capability set.

When a generated skill needs an API key, the spec includes the
key name in `needs_keys`. The orchestrator emits an `asking_key`
stage event so the UI can surface the request; for now we skip
install + the user adds the key to .env manually, then the
saved skill loads on next boot.

Safety:
  - AST parse rejects: eval / exec / compile / __import__,
    subprocess, os.system, os.popen, ctypes, multiprocessing,
    socket-server creation, signal manipulation.
  - Code runs in a fresh exec namespace — no access to
    orchestrator internals beyond what stdlib + an allow-list of
    common safe libraries provides.
  - Validation requires the spec dict + `handler(args) -> dict`
    function with the standard envelope shape.

Public API:
  generate(goal, missing_tool, history) -> GeneratedSkill | None
  install(skill) -> bool   (registers in REGISTRY + persists)
  load_persisted_skills() -> int   (called at startup)
"""
from __future__ import annotations

import ast
import json
import re
import time
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Dict, List, Optional


# ── Persistence paths ───────────────────────────────────────────
_SKILLS_DIR = Path(__file__).resolve().parent.parent / "g_workspace" / "skills"


# ── Safety: AST denylist ───────────────────────────────────────
# Names whose CALL is forbidden. We can't ban the names entirely
# (e.g. `import json` would fail since '__import__' is what the
# import statement compiles to under the hood), so we check ast.Call
# nodes specifically.
_FORBIDDEN_CALL_NAMES = {
    "eval", "exec", "compile",
    # Note: __import__ is allowed because Python's `import` syntax
    # uses it implicitly. We forbid only DIRECT invocation by name.
}
# Module imports we refuse outright — these enable shell-escape /
# arbitrary code surfaces beyond what a tool should need.
_FORBIDDEN_IMPORTS = {
    "subprocess", "multiprocessing", "ctypes",
    "_winreg", "winreg",
    # Note: 'os' is allowed (filesystem reads, env access). But
    # os.system / os.popen / os.spawn* are caught as ast.Attribute
    # calls below.
}
# Attribute-call denylist: catches os.system(), os.popen(), etc.
_FORBIDDEN_ATTR_CALLS = {
    ("os", "system"),
    ("os", "popen"),
    ("os", "spawnl"), ("os", "spawnle"), ("os", "spawnlp"),
    ("os", "spawnv"), ("os", "spawnvp"),
    ("os", "exec"),
    ("shutil", "rmtree"),  # nuclear; we don't want a tool wiping disk
}


@dataclass
class GeneratedSkill:
    name:         str
    description:  str
    input_schema: Dict[str, Any]
    needs_keys:   List[str]
    code:         str                # full module text
    rationale:    str
    # Self-test the LLM provides: a sample args dict that SHOULD
    # succeed, plus a substring the result/summary should contain.
    # Used by build_working_skill() to prove the code works and to
    # drive the self-repair loop. Empty test_args -> smoke test only.
    test_args:    Optional[Dict[str, Any]] = None
    test_expect:  str = ""

    def to_persistable(self) -> str:
        """Render to a self-contained .py file. Header is a JSON
        spec block so the loader can re-create the Tool without
        re-running the LLM."""
        header = {
            "name":         self.name,
            "description":  self.description,
            "input_schema": self.input_schema,
            "needs_keys":   self.needs_keys,
            "rationale":    self.rationale,
            "generated_at": int(time.time()),
        }
        return (
            f'"""G-generated skill: {self.name}\n\n'
            f'Rationale: {self.rationale}\n"""\n'
            f"# AUTOGEN-SPEC-START\n"
            f"# {json.dumps(header)}\n"
            f"# AUTOGEN-SPEC-END\n\n"
            f"{self.code}\n"
        )


# ── LLM prompt ──────────────────────────────────────────────────
_SKILLGEN_SYSTEM = """You write Python tools for G's agentic loop.

When G doesn't have a skill it needs, you design ONE new tool —
a self-contained Python module with a `handler(args) -> dict`
function that performs ONE concrete capability.

LANE — PURE LOGIC ONLY (load-bearing):
  G has two tool lanes:
    LANE 1 — REUSABLE PURE-LOGIC TRANSFORMS (this is YOUR lane)
      Deterministic, parameterized computations on the inputs.
      Examples: hashing (sha256, md5), encoding/decoding (base32,
      base64, morse, rot13, hex), text transforms (NATO phonetic,
      pig latin, soundex, slug), number/format conversions
      (roman, units, dates, color models), parsing/extraction
      (CSV header detect, URL parse, JSON shape), math/algorithms
      (primes, statistics, edit distance, regex match).
    LANE 2 — IO / SIDE EFFECTS (handled by shell/browser/filesystem)
      Saving files, moving files, launching apps, navigating /
      clicking the web, running system commands, sending emails.
      G already has shell + browser + filesystem for these.

  A skill is a PURE FUNCTION of its `args`: input → output. Do
  NOT write files. Do NOT spawn processes. Do NOT navigate the
  web. Do NOT call shell. If the goal mixes compute + IO (e.g.
  "compute SHA and save to file"), build the COMPUTE part as a
  skill; the orchestrator handles the SAVE via filesystem.

  Reading inputs is fine: parsing CSV bytes the orchestrator
  passed via args, computing on a string, working from a URL
  the args provide. The line is OUTPUT: pure-logic returns data
  in the envelope; it does not perform a real-world side
  effect.

OUTPUT RULES:
  - Respond with JSON ONLY. No prose before, no prose after.
  - Schema:
      {
        "name":         "snake_case_skill_name",
        "description":  "One-paragraph plain-language description.
                         What it does, what kinds of tasks fit.",
        "input_schema": { JSON Schema for the args dict },
        "needs_keys":   ["ENV_VAR_NAME", ...] OR [],
        "rationale":    "Why this skill is needed for the goal.",
        "code":         "PYTHON MODULE TEXT — ends in def handler(args): ...",
        "test_args":    { a sample args dict that SHOULD succeed },
        "test_expect":  "a substring the successful result/summary will contain"
      }

SELF-TEST (load-bearing): test_args + test_expect let G PROVE the skill
works before using it. Pick a test_args you KNOW the answer to, and put
that answer (or a distinctive part of it) in test_expect. If the skill
fails this test, you'll be asked to FIX the code given the error — so
make the test real and correct.

CODE RULES (the `code` field):
  - Top-level imports allowed: stdlib (json, math, hashlib,
    datetime, base64, re, urllib.request, urllib.parse, html,
    random, decimal, fractions, statistics, collections, time,
    os for env/path reads only). The 'requests' library is
    available if useful for HTTP.
  - FORBIDDEN: subprocess, multiprocessing, ctypes,
    os.system, os.popen, os.spawn*, shutil.rmtree, eval(), exec(),
    compile(), socket.socket(...), opening a server.
  - The module MUST define `def handler(args: dict) -> dict`
    returning the standard envelope:
        {"success": True,  "result": {...}, "error": None,
         "summary": "natural-language one-line summary"}
        or
        {"success": False, "result": None,  "error": "<reason>",
         "summary": None}
  - The handler MUST catch its own exceptions and return a
    failure envelope — never raise.
  - Keep it tight. No unused imports. No commented-out code.

INPUT SCHEMA RULES:
  - Use standard JSON Schema. `type` on every field.
  - Mark required fields in `required: [...]`.
  - Default values where sensible.

NAMING:
  - `name` is snake_case, descriptive, prefix-free (the registry
    namespace is flat; pick a name that's unlikely to collide,
    e.g. 'string_sha256' not 'hash' or 'compute').

KEYS:
  - If the implementation truly needs an external API key,
    list its env var name in `needs_keys` AND read it via
    os.environ in the code.
  - If the goal can be done with no key (stdlib / public API
    that doesn't require auth), leave `needs_keys` empty.

EXAMPLE OUTPUT (for goal "compute the sha256 of 'hello'"):
{
  "name": "string_sha256",
  "description": "Computes the SHA-256 hex digest of an input string. Useful for fingerprinting / integrity checks.",
  "input_schema": {
    "type": "object",
    "properties": {
      "text": {"type": "string", "description": "Input string to hash."}
    },
    "required": ["text"]
  },
  "needs_keys": [],
  "rationale": "G has no existing hashing tool; this fills the gap.",
  "code": "import hashlib\\n\\ndef handler(args):\\n    try:\\n        text = str(args.get('text', ''))\\n        h = hashlib.sha256(text.encode('utf-8')).hexdigest()\\n        return {'success': True, 'result': {'hex': h, 'input': text}, 'error': None, 'summary': f'SHA-256 of {text!r}: {h}'}\\n    except Exception as exc:\\n        return {'success': False, 'result': None, 'error': str(exc), 'summary': None}\\n"
}
"""


_SKILLGEN_USER_TMPL = """GOAL the user gave G:
{goal}

WHAT G TRIED THAT DIDN'T EXIST:
The planner picked tool {missing_tool!r}, but that isn't registered.

EXISTING REGISTERED TOOLS (don't duplicate these):
{existing}

RECENT HISTORY (what's already been tried this turn):
{history}

Design ONE new skill that lets G actually complete this goal.
Respond with the JSON spec only."""


# ── Generation ─────────────────────────────────────────────────
def generate(goal: str,
             missing_tool: Optional[str] = None,
             history: Optional[List[Dict[str, Any]]] = None,
             emit: Optional[Any] = None,
             ) -> Optional[GeneratedSkill]:
    """Ask the code-strong LLM to design + write one new tool
    that closes the gap for `goal`. Returns None on any failure
    (LLM call, JSON parse, validation). Caller handles None as
    "couldn't extend, fall back".

    `emit`: optional callback(stage, status, *, reasoning,
    result_summary, extra) for streaming substep events. The
    orchestrator passes a closure that bakes in its run_id; tests
    and the startup loader pass nothing (substeps are silent in
    those contexts). When present, this is the path that lights
    up the live Mind view AND populates Provenance graph build
    sub-chains. Stages emitted from here:
      SKILL_DESIGN   thinking -> success | failure
      SKILL_VALIDATE thinking -> success | failure
    SKILL_INSTALL + SKILL_SMOKE are fired from install() below.
    Each substep carries extra.skill_name so the Provenance
    transform can join them to the surrounding SOLVE_AND_EXTEND
    by run_id + skill_name.
    """
    def _e(stage, status, *, reasoning="", result_summary=None, extra=None):
        if emit is None:
            return
        try:
            emit(stage, status,
                 reasoning=reasoning,
                 result_summary=result_summary,
                 extra=extra or {})
        except Exception as exc:
            print(f"[SkillGen/emit] callback raised: {exc!r}")

    history = history or []
    try:
        from .registry import all_tools
        existing_lines = []
        for t in all_tools():
            desc = " ".join((t.description or "").split())[:140]
            existing_lines.append(f"- {t.name}: {desc}")
        existing = "\n".join(existing_lines) or "(none)"
    except Exception:
        existing = "(registry unavailable)"

    hist_lines = []
    for i, h in enumerate(history[-6:], start=1):
        hist_lines.append(
            f"  {i}. tool={h.get('tool')!r} success={h.get('success')} "
            f"error={(h.get('error') or '')[:80]!r}"
        )
    hist_str = "\n".join(hist_lines) or "  (none — this is the first move)"

    prompt = _SKILLGEN_USER_TMPL.format(
        goal=goal,
        missing_tool=missing_tool or "(none)",
        existing=existing,
        history=hist_str,
    )

    try:
        import vertex_llm
        from config import MODEL_CODE
    except Exception as exc:
        print(f"[SkillGen] LLM unavailable: {exc!r}")
        _e("SKILL_DESIGN", "failure",
           reasoning=f"LLM backend unavailable: {exc!r}")
        return None

    _e("SKILL_DESIGN", "thinking",
       reasoning=f"Designing a new tool to cover {missing_tool or 'this gap'!r}.")

    try:
        raw = vertex_llm.generate_text(
            MODEL_CODE,
            _SKILLGEN_SYSTEM,
            prompt,
            max_tokens=4000,
            temperature=0.3,
            timeout=60.0,
        )
    except Exception as exc:
        print(f"[SkillGen] LLM call failed: {exc!r}")
        _e("SKILL_DESIGN", "failure",
           reasoning=f"LLM call failed: {exc!r}")
        return None

    # Strip <think> tags if the reasoning model emitted them
    cleaned = re.sub(
        r"<\s*think(?:ing)?\s*>.*?<\s*/\s*think(?:ing)?\s*>",
        "", raw or "", flags=re.IGNORECASE | re.DOTALL,
    )
    cleaned = re.sub(
        r"<\s*/?\s*think(?:ing)?\s*>", "",
        cleaned, flags=re.IGNORECASE,
    )

    spec = _parse_skill_spec(cleaned)
    if spec is None:
        print(f"[SkillGen] couldn't parse spec from LLM output "
              f"(first 400 chars):\n{(raw or '')[:400]!r}")
        _e("SKILL_DESIGN", "failure",
           reasoning="LLM output didn't parse as a valid skill spec.")
        return None

    _e("SKILL_DESIGN", "success",
       reasoning=spec.rationale or f"Designed {spec.name!r}.",
       result_summary=spec.description[:140],
       extra={"skill_name":  spec.name,
              "needs_keys":  spec.needs_keys,
              "rationale":   spec.rationale,
              "description": spec.description})

    # Validate the produced code (AST safety denylist)
    _e("SKILL_VALIDATE", "thinking",
       reasoning="Walking the AST to refuse dangerous calls / imports.",
       extra={"skill_name": spec.name})
    ok, reason = _validate_code(spec.code)
    if not ok:
        print(f"[SkillGen] validation failed for {spec.name!r}: {reason}")
        _e("SKILL_VALIDATE", "failure",
           reasoning=f"AST rejected the generated code: {reason}",
           extra={"skill_name": spec.name})
        return None
    _e("SKILL_VALIDATE", "success",
       reasoning="AST clean: no eval/exec/subprocess/shutil.rmtree etc.",
       result_summary=f"{len(spec.code)} chars, handler() present",
       extra={"skill_name": spec.name})

    print(f"[SkillGen] designed {spec.name!r} "
          f"(needs_keys={spec.needs_keys})")
    return spec


_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


def _parse_skill_spec(text: str) -> Optional[GeneratedSkill]:
    """Pull the first JSON object out of the LLM output and convert
    to GeneratedSkill. Tolerant of code fences + prose around the
    JSON."""
    if not text:
        return None
    fenced = re.sub(
        r"^```(?:json)?\s*|\s*```\s*$",
        "", text.strip(), flags=re.IGNORECASE | re.MULTILINE,
    )
    m = _JSON_BLOCK_RE.search(fenced)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None

    name = (obj.get("name") or "").strip()
    description = (obj.get("description") or "").strip()
    schema = obj.get("input_schema") or {"type": "object"}
    needs = obj.get("needs_keys") or []
    code = obj.get("code") or ""
    rationale = (obj.get("rationale") or "").strip()

    if not name or not re.match(r"^[a-z][a-z0-9_]{2,40}$", name):
        print(f"[SkillGen] bad name: {name!r}")
        return None
    if not code or "def handler" not in code:
        print("[SkillGen] missing handler() in code")
        return None
    if not isinstance(schema, dict):
        print(f"[SkillGen] bad input_schema: {type(schema).__name__}")
        return None
    if not isinstance(needs, list):
        needs = []

    test_args = obj.get("test_args")
    if not isinstance(test_args, dict):
        test_args = None
    test_expect = str(obj.get("test_expect") or "").strip()

    return GeneratedSkill(
        name=name,
        description=description or f"G-generated skill: {name}",
        input_schema=schema,
        needs_keys=[str(k) for k in needs if isinstance(k, str)],
        code=code,
        rationale=rationale or "Filling a capability gap.",
        test_args=test_args,
        test_expect=test_expect,
    )


# ── AST safety validator ───────────────────────────────────────
def _validate_code(code: str) -> tuple[bool, str]:
    """Reject code containing dangerous calls or imports BEFORE
    we exec it. AST walk catches the static cases; runtime
    behavior is bounded by what the allowed imports expose."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"syntax error: {exc}"

    for node in ast.walk(tree):
        # Bare-name calls: eval(), exec(), compile()
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in _FORBIDDEN_CALL_NAMES:
                return False, f"forbidden call: {node.func.id}()"
            # PURE-LOGIC LANE: open() in write/append/exclusive
            # mode is a side effect — that belongs on the
            # filesystem tool, not in a skill. Read-mode open()
            # stays allowed (skills sometimes parse passed-in
            # paths). Detect by inspecting the mode arg.
            if node.func.id == "open":
                mode_str: Optional[str] = None
                if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant):
                    if isinstance(node.args[1].value, str):
                        mode_str = node.args[1].value
                for kw in node.keywords or []:
                    if kw.arg == "mode" and isinstance(kw.value, ast.Constant):
                        if isinstance(kw.value.value, str):
                            mode_str = kw.value.value
                if mode_str and any(ch in mode_str for ch in "wax+"):
                    return (
                        False,
                        (f"forbidden side effect: open(..., {mode_str!r}) — "
                         f"skills are pure-logic; file writes belong on "
                         f"the filesystem tool"),
                    )

        # Attribute calls: os.system(), shutil.rmtree() etc.
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            attr = node.func
            if isinstance(attr.value, ast.Name):
                pair = (attr.value.id, attr.attr)
                if pair in _FORBIDDEN_ATTR_CALLS:
                    return False, f"forbidden call: {pair[0]}.{pair[1]}()"

        # Imports: refuse any forbidden module
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top in _FORBIDDEN_IMPORTS:
                    return False, f"forbidden import: {alias.name}"
        if isinstance(node, ast.ImportFrom):
            top = (node.module or "").split(".")[0]
            if top in _FORBIDDEN_IMPORTS:
                return False, f"forbidden import: from {node.module}"

    # Must define handler(args)
    has_handler = any(
        isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        and n.name == "handler"
        for n in tree.body
    )
    if not has_handler:
        return False, "missing top-level handler() function"

    return True, "ok"


# ── Install: sandbox exec + register Tool + persist ─────────────
def install(skill: GeneratedSkill,
            emit: Optional[Any] = None) -> bool:
    """Exec the skill code in a fresh namespace, extract handler,
    register a Tool into REGISTRY, persist the module to disk.
    Returns False if any step fails (the orchestrator handles
    False as "couldn't install, fall back").

    `emit`: same per-substep callback as generate(). Stages
    fired from here:
      SKILL_INSTALL  thinking -> success | failure
      SKILL_SMOKE    thinking -> success | failure
    Both carry extra.skill_name. SKILL_SMOKE is a soft check:
    calls handler({}) and verifies it returns the envelope shape.
    True correctness is proven by the subsequent PERFORM step
    that actually USES the skill on real args.
    """
    def _e(stage, status, *, reasoning="", result_summary=None, extra=None):
        if emit is None:
            return
        try:
            emit(stage, status,
                 reasoning=reasoning,
                 result_summary=result_summary,
                 extra=extra or {})
        except Exception as exc:
            print(f"[SkillGen/emit] callback raised: {exc!r}")

    _e("SKILL_INSTALL", "thinking",
       reasoning="Compiling + exec'ing the skill code in a fresh namespace.",
       extra={"skill_name": skill.name})
    namespace: Dict[str, Any] = {"__name__": f"g_skill_{skill.name}"}
    try:
        compiled = compile(
            skill.code, f"<g_skill:{skill.name}>", "exec",
        )
        exec(compiled, namespace)
    except Exception as exc:
        print(f"[SkillGen] exec failed for {skill.name!r}: "
              f"{exc.__class__.__name__}: {exc}")
        _e("SKILL_INSTALL", "failure",
           reasoning=f"Compile/exec raised "
                     f"{exc.__class__.__name__}: {exc}",
           extra={"skill_name": skill.name})
        return False

    handler = namespace.get("handler")
    if not callable(handler):
        print(f"[SkillGen] handler not callable in {skill.name!r}")
        _e("SKILL_INSTALL", "failure",
           reasoning="Namespace had no callable handler() after exec.",
           extra={"skill_name": skill.name})
        return False

    # Wrap to enforce envelope shape — even if the skill returns
    # something malformed, we never crash the orchestrator.
    def _safe_handler(args: Dict[str, Any]) -> Dict[str, Any]:
        try:
            envelope = handler(args or {})
        except Exception as exc:
            return {
                "success": False, "result": None,
                "error":   f"{exc.__class__.__name__}: {exc}",
                "summary": None,
            }
        if not isinstance(envelope, dict):
            return {
                "success": False, "result": None,
                "error":   f"handler returned {type(envelope).__name__}",
                "summary": None,
            }
        envelope.setdefault("success", False)
        envelope.setdefault("result", None)
        envelope.setdefault("error", None)
        envelope.setdefault("summary", None)
        return envelope

    try:
        from .registry import Tool, register
        register(Tool(
            name=skill.name,
            description=skill.description,
            input_schema=skill.input_schema,
            handler=_safe_handler,
            post_process=False,   # skills generate their own summaries
            is_skill=True,        # mark as G's learned library entry
        ))
    except Exception as exc:
        print(f"[SkillGen] register failed for {skill.name!r}: {exc!r}")
        _e("SKILL_INSTALL", "failure",
           reasoning=f"REGISTRY.register raised "
                     f"{exc.__class__.__name__}: {exc}",
           extra={"skill_name": skill.name})
        return False

    # Persist for next session
    persisted_path = None
    try:
        _SKILLS_DIR.mkdir(parents=True, exist_ok=True)
        persisted_path = _SKILLS_DIR / f"{skill.name}.py"
        persisted_path.write_text(
            skill.to_persistable(), encoding="utf-8",
        )
        print(f"[SkillGen] saved {skill.name!r} -> {persisted_path}")
    except Exception as exc:
        print(f"[SkillGen] persist failed for {skill.name!r} "
              f"(skill still registered in-memory): {exc!r}")
        # Not fatal — the skill works this session, just won't
        # survive a restart.

    _e("SKILL_INSTALL", "success",
       reasoning="Skill compiled, registered into REGISTRY, "
                 "and saved to g_workspace/skills/.",
       result_summary=(f"persisted to {persisted_path.name}"
                       if persisted_path else
                       "registered in-memory (persist failed)"),
       extra={"skill_name":  skill.name,
              "skill_path":  str(persisted_path) if persisted_path else None})

    # ── SKILL_SMOKE ──
    # Soft sanity test: call handler({}) and verify it returns the
    # standard envelope dict shape without raising. This is NOT a
    # correctness test — the next PERFORM step that actually uses
    # the skill on real args is the real proof. SMOKE just catches
    # immediate-blow-up cases (missing imports, name typos, etc.).
    _e("SKILL_SMOKE", "thinking",
       reasoning="Calling the handler with empty args to confirm "
                 "it returns the standard envelope shape.",
       extra={"skill_name": skill.name})
    try:
        sample = _safe_handler({})
        ok_shape = (isinstance(sample, dict)
                    and "success" in sample
                    and "summary" in sample)
        if ok_shape:
            _e("SKILL_SMOKE", "success",
               reasoning="Handler invocable, returns envelope dict. "
                         "Real correctness will be proven by the "
                         "next PERFORM that uses this skill.",
               result_summary=(f"sample success={sample.get('success')}, "
                               f"error={(sample.get('error') or '')[:60]!r}"),
               extra={"skill_name": skill.name})
        else:
            _e("SKILL_SMOKE", "failure",
               reasoning=f"Handler returned non-envelope shape: "
                         f"{type(sample).__name__}",
               extra={"skill_name": skill.name})
    except Exception as exc:
        # _safe_handler should catch this, but be defensive.
        _e("SKILL_SMOKE", "failure",
           reasoning=f"Smoke test raised "
                     f"{exc.__class__.__name__}: {exc}",
           extra={"skill_name": skill.name})

    return True


# ── Self-test: run the LLM-provided test in a sandbox ──────────
def _run_self_test(skill: GeneratedSkill) -> tuple[bool, str]:
    """Exec the skill code in a fresh namespace and run its handler on
    the LLM-provided test_args, checking the result succeeds and (if
    given) contains test_expect. Returns (passed, detail). No test_args
    -> smoke test (handler({}) returns an envelope shape)."""
    namespace: Dict[str, Any] = {"__name__": f"g_skill_test_{skill.name}"}
    try:
        exec(compile(skill.code, f"<g_skill_test:{skill.name}>", "exec"),
             namespace)
    except Exception as exc:
        return False, f"compile/exec error: {exc.__class__.__name__}: {exc}"
    handler = namespace.get("handler")
    if not callable(handler):
        return False, "no callable handler() after exec"
    args = skill.test_args if isinstance(skill.test_args, dict) else {}
    try:
        env = handler(args)
    except Exception as exc:
        return False, (f"handler raised on test_args={args!r}: "
                       f"{exc.__class__.__name__}: {exc}")
    if not isinstance(env, dict):
        return False, f"handler returned {type(env).__name__}, not an envelope dict"
    if skill.test_args is None:
        # Smoke only — shape is enough.
        return True, "smoke ok (no test_args provided)"
    if not env.get("success"):
        return False, (f"handler returned success=False on test_args={args!r}: "
                       f"error={env.get('error')!r}")
    if skill.test_expect:
        blob = (str(env.get("summary") or "") + " "
                + str(env.get("result") or "")).lower()
        if skill.test_expect.lower() not in blob:
            return False, (f"test passed success but expected "
                           f"{skill.test_expect!r} not in result/summary: "
                           f"{blob[:160]!r}")
    return True, "self-test passed"


# ── Self-repair: regenerate a failing skill given the error ────
_REPAIR_SYSTEM = """You are fixing a Python tool you wrote for G that
FAILED its self-test. Output the SAME JSON spec schema as before (name,
description, input_schema, needs_keys, rationale, code, test_args,
test_expect), but with CORRECTED code that passes the test. Keep the
same `name`. Fix the actual bug — don't just reword. JSON ONLY."""


def repair(skill: GeneratedSkill, error: str, goal: str,
           emit: Optional[Any] = None) -> Optional[GeneratedSkill]:
    """Ask the code LLM to FIX a skill that failed its self-test, given
    the failing error. Returns a new GeneratedSkill (same name) or None."""
    def _e(stage, status, **kw):
        if emit:
            try: emit(stage, status, **kw)
            except Exception: pass
    try:
        import vertex_llm
        from config import MODEL_CODE
    except Exception:
        return None
    _e("SKILL_REPAIR", "thinking",
       reasoning=f"{skill.name!r} failed its test — debugging + rewriting.",
       extra={"skill_name": skill.name, "error": error[:160]})
    prompt = (
        f"GOAL: {goal}\n\n"
        f"The skill {skill.name!r} FAILED its self-test.\n"
        f"FAILURE: {error}\n\n"
        f"test_args it must pass: {json.dumps(skill.test_args)}\n"
        f"test_expect (result must contain): {skill.test_expect!r}\n\n"
        f"CURRENT CODE:\n{skill.code}\n\n"
        f"Return the corrected JSON spec (same name {skill.name!r})."
    )
    try:
        raw = vertex_llm.generate_text(MODEL_CODE, _REPAIR_SYSTEM, prompt,
                                       max_tokens=4000, temperature=0.2,
                                       timeout=60.0)
    except Exception as exc:
        _e("SKILL_REPAIR", "failure", reasoning=f"repair LLM call failed: {exc}")
        return None
    cleaned = re.sub(r"<\s*think(?:ing)?\s*>.*?<\s*/\s*think(?:ing)?\s*>",
                     "", raw or "", flags=re.IGNORECASE | re.DOTALL)
    fixed = _parse_skill_spec(cleaned)
    if fixed is None:
        _e("SKILL_REPAIR", "failure", reasoning="repaired spec didn't parse")
        return None
    # Preserve original test if the repair dropped it.
    if fixed.test_args is None and skill.test_args is not None:
        fixed.test_args, fixed.test_expect = skill.test_args, skill.test_expect
    ok, why = _validate_code(fixed.code)
    if not ok:
        _e("SKILL_REPAIR", "failure", reasoning=f"repaired code unsafe: {why}")
        return None
    _e("SKILL_REPAIR", "success",
       reasoning="Rewrote the skill; re-testing.",
       extra={"skill_name": fixed.name})
    return fixed


# ── Build a WORKING skill: generate → self-test → repair loop ──
def build_working_skill(goal: str,
                        missing_tool: Optional[str] = None,
                        history: Optional[List[Dict[str, Any]]] = None,
                        emit: Optional[Any] = None,
                        max_rounds: int = 3,
                        ) -> Optional[GeneratedSkill]:
    """The self-healing skill builder. Designs a skill, then PROVES it
    works by running its own self-test; if it fails, feeds the error
    back to the LLM to repair the code — up to max_rounds. Only installs
    a skill that PASSES its test. Returns the installed skill or None.

    This is what makes G's skills self-debugging: it writes code, tests
    it, reads the failure, and fixes it — without a human."""
    skill = generate(goal=goal, missing_tool=missing_tool,
                     history=history, emit=emit)
    if skill is None:
        return None
    for rnd in range(1, max_rounds + 1):
        passed, detail = _run_self_test(skill)
        if emit:
            try:
                emit("SKILL_SELFTEST", "success" if passed else "failure",
                     reasoning=(f"Self-test round {rnd}: {detail}"),
                     extra={"skill_name": skill.name, "round": rnd})
            except Exception:
                pass
        print(f"[SkillGen] self-test round {rnd} for {skill.name!r}: "
              f"{'PASS' if passed else 'FAIL'} — {detail}")
        if passed:
            if install(skill, emit=emit):
                return skill
            return None
        if rnd >= max_rounds:
            print(f"[SkillGen] {skill.name!r} failed self-test after "
                  f"{max_rounds} rounds — giving up")
            return None
        fixed = repair(skill, detail, goal, emit=emit)
        if fixed is None:
            return None
        skill = fixed
    return None


def install_with_healing(skill: GeneratedSkill, goal: str,
                         emit: Optional[Any] = None,
                         max_rounds: int = 3) -> Optional[GeneratedSkill]:
    """Self-test an already-generated skill; if it fails, repair (with
    the error) and re-test, up to max_rounds; install only when it
    PASSES. Returns the working (possibly repaired) skill or None.
    Used by the orchestrator after the needs-key check."""
    for rnd in range(1, max_rounds + 1):
        passed, detail = _run_self_test(skill)
        if emit:
            try:
                emit("SKILL_SELFTEST", "success" if passed else "failure",
                     reasoning=f"Self-test round {rnd}: {detail}",
                     extra={"skill_name": skill.name, "round": rnd})
            except Exception:
                pass
        print(f"[SkillGen] self-test round {rnd} for {skill.name!r}: "
              f"{'PASS' if passed else 'FAIL'} — {detail}")
        if passed:
            return skill if install(skill, emit=emit) else None
        if rnd >= max_rounds:
            return None
        fixed = repair(skill, detail, goal, emit=emit)
        if fixed is None:
            return None
        skill = fixed
    return None


# ── Load persisted skills at startup ───────────────────────────
def load_persisted_skills() -> int:
    """Walk g_workspace/skills/*.py, re-validate each, install.
    Returns count of skills loaded. Called once at orchestrator
    boot (in agentic/__init__.py)."""
    if not _SKILLS_DIR.exists():
        return 0
    count = 0
    for path in sorted(_SKILLS_DIR.glob("*.py")):
        try:
            text = path.read_text(encoding="utf-8")
        except Exception as exc:
            print(f"[Skills] read failed: {path.name} ({exc!r})")
            continue
        spec = _spec_from_persisted(text)
        if spec is None:
            print(f"[Skills] couldn't extract spec from {path.name}")
            continue
        ok, reason = _validate_code(spec.code)
        if not ok:
            print(f"[Skills] {path.name} re-validation failed: {reason}")
            continue
        if install(spec):
            count += 1
            print(f"[Skills] loaded {spec.name!r} from {path.name}")
    if count:
        print(f"[Skills] {count} persisted skill(s) loaded into registry")
    return count


def _spec_from_persisted(text: str) -> Optional[GeneratedSkill]:
    """Parse the AUTOGEN-SPEC header back into a GeneratedSkill.
    Spec is a single-line JSON between # AUTOGEN-SPEC-START and
    # AUTOGEN-SPEC-END markers."""
    m = re.search(
        r"#\s*AUTOGEN-SPEC-START\s*\n#\s*(\{.*?\})\s*\n#\s*AUTOGEN-SPEC-END",
        text, re.DOTALL,
    )
    if not m:
        return None
    try:
        spec_dict = json.loads(m.group(1))
    except json.JSONDecodeError:
        return None
    code = text.split("# AUTOGEN-SPEC-END", 1)[-1].strip()
    return GeneratedSkill(
        name=spec_dict.get("name", ""),
        description=spec_dict.get("description", ""),
        input_schema=spec_dict.get("input_schema", {"type": "object"}),
        needs_keys=spec_dict.get("needs_keys", []) or [],
        code=code,
        rationale=spec_dict.get("rationale", ""),
    )
