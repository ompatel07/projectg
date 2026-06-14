"""Router classification test — does Kimi pick the right tool?

This script only exercises the routing decision (one classifier call
to Kimi via Together). It does NOT execute the picked tool, so it's
safe to run repeatedly without launching browsers or sending messages.

For each test objective, we stub _run_tool and _run_vision to just
record which path was picked. The classifier still runs against the
real LLM.

Expected:
  - 'send X on whatsapp web'       → browser
  - 'open gmail'                    → browser
  - 'tweet X'                       → browser
  - 'create test.txt with hello'    → filesystem
  - 'git status'                    → shell
  - 'open notepad and type X'       → vision  (no API tool for native apps)
"""

from __future__ import annotations

import sys
import types

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

sys.path.insert(0, r"e:\Project G")
from dotenv import load_dotenv
load_dotenv(r"e:\Project G\.env", override=False)

config_stub = types.ModuleType("config")
config_stub.CONTROL_ENABLED = True
config_stub.MODEL_DEFAULT = "moonshotai/Kimi-K2.6"
sys.modules.setdefault("config", config_stub)

from agentic import REGISTRY, route
from agentic import router as _router_mod

# Stub out execution so we only test the classification decision.
_captured = {}

def _stub_run_tool(tool, args):
    _captured["last"] = ("tool", tool.name, args)
    return {"tier": "tool", "tool": tool.name, "args": args,
            "success": True, "result": None, "error": None,
            "summary": f"(stub) would run {tool.name}"}

def _stub_run_vision(objective):
    _captured["last"] = ("vision", None, objective)
    return {"tier": "vision", "tool": None, "args": None,
            "success": True, "result": None, "error": None,
            "summary": "(stub) would fall back to Cua"}

_router_mod._run_tool   = _stub_run_tool
_router_mod._run_vision = _stub_run_vision


print("=" * 72)
print("Registry:", [t.name for t in REGISTRY.all()])
print("=" * 72)

cases = [
    ("send 'yo' to Om Parekh on whatsapp web",        "browser"),
    ("go to gmail and check my inbox",                 "browser"),
    ("open youtube and play lo-fi beats",              "browser"),
    ("post 'hello world' on twitter",                  "browser"),
    ("create a file called notes.txt with 'hi'",       "filesystem"),
    ("list files in my downloads",                     "filesystem"),
    ("run git status",                                 "shell"),
    ("show me python version",                         "shell"),
    ("open notepad and type 'hello'",                  "vision"),
    ("open the windows calculator",                    "vision"),
]

passed = 0
failed = []
for objective, expected in cases:
    r = route(objective)
    picked = r.get("tool") or "vision"
    ok = (picked == expected)
    if ok: passed += 1
    else:  failed.append((objective, expected, picked))
    print(f"  [{'OK' if ok else 'FAIL'}]  expected={expected:11}  picked={picked:11}  '{objective}'")

print()
print(f"  {passed}/{len(cases)} routing decisions correct")
if failed:
    print("  Misroutes:")
    for o, e, g in failed:
        print(f"    - '{o}'  expected={e}  got={g}")
