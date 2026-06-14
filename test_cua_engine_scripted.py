"""Drive cua_engine.execute_task with a SCRIPTED LLM client.

Removes the model from the test — we hand the orchestrator a pre-baked
sequence of tool calls, identical to what Kimi did in the failing run.
If THIS test passes (text lands in Notepad and engine returns done), the
engine wiring is fine and the prior failure was LLM/budget noise.
If THIS test fails the same way, my handler is mangling something
between the model's args and cua-driver's input.
"""

from __future__ import annotations

import json
import os
import sys
import time
import types

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

sys.path.insert(0, r"e:\Project G")

# Stub config and cursor BEFORE importing engine — same as the live smoke.
cursor_stub = types.ModuleType("cursor")
cursor_stub._abort_flag = False
cursor_stub.g_turn_start = lambda **_: True
cursor_stub.g_turn_end   = lambda: None
cursor_stub.reset_abort  = lambda: None
sys.modules.setdefault("cursor", cursor_stub)

config_stub = types.ModuleType("config")
config_stub.CONTROL_ENABLED = True
sys.modules.setdefault("config", config_stub)


# ── Build a scripted client that returns one canned tool call per iter ──
from os_control.llm_client import LLMClient
from os_control.types import (
    LLMResponse, Message, ProviderPart, TextPart, ToolCall, ToolDescriptor,
    ToolResult, Usage,
)


class ScriptedClient(LLMClient):
    """LLMClient that replays a fixed sequence of (text, name, args) tuples.

    No real model call. Each generate() pops the next tuple and constructs
    a synthetic LLMResponse with that single tool_call. This lets us drive
    the orchestrator's tool-dispatch path deterministically.
    """

    def __init__(self, script):
        self._script = list(script)
        self._i = 0

    def get_model_name(self) -> str: return "scripted-stub"
    def get_provider_name(self) -> str: return "scripted-stub"

    def generate(self, messages, tools, system=None, max_tokens=1024,
                 provider_context=None):
        if self._i >= len(self._script):
            # End of script — return no tool calls so the orchestrator
            # treats it as completion.
            return LLMResponse(messages=[Message(role="assistant",
                                                  content=[TextPart(text="(script exhausted)")])],
                                tool_calls=[],
                                usage=Usage(input_tokens=0, output_tokens=0))
        text, name, args = self._script[self._i]
        self._i += 1
        call_id = f"scripted_{self._i}"
        return LLMResponse(
            messages=[Message(role="assistant", content=[
                TextPart(text=text),
                # Round-trip via ProviderPart so the orchestrator's
                # message-history accumulation doesn't complain.
                ProviderPart(provider="openai_compat",
                             sub_type="assistant_tool_calls",
                             data={"text": text,
                                   "tool_calls": [{
                                       "id": call_id, "type": "function",
                                       "function": {"name": name,
                                                    "arguments": json.dumps(args)},
                                   }]}),
            ])],
            tool_calls=[ToolCall(id=call_id, name=name, args=dict(args))],
            usage=Usage(input_tokens=100, output_tokens=20),
        )

    def format_tool_result(self, result: ToolResult) -> Message:
        text_chunks = [p.text for p in result.content if isinstance(p, TextPart)]
        return Message(role="tool", content=[
            ProviderPart(provider="openai_compat", sub_type="tool_result",
                         data={"tool_call_id": result.tool_call_id,
                               "content": "\n".join(text_chunks)[:4000]}),
        ])


# ── Patch _make_client in cua_engine to return our scripted instance ──
from os_control import cua_engine

# We pre-launch Notepad and capture the pid/wid so we can script the
# exact element_index-based sequence. This proves the path the engine
# was supposed to take when Kimi was steering.
import subprocess

CUA = os.path.expandvars(r"%LOCALAPPDATA%\Programs\Cua\cua-driver\bin\cua-driver.exe")

def driver_call(tool, args):
    proc = subprocess.run([CUA, "call", tool, json.dumps(args)],
                          capture_output=True, text=True, timeout=20)
    try:
        return json.loads(proc.stdout)
    except Exception:
        return {"_raw": proc.stdout, "_err": proc.stderr}


# ── Script that mirrors the canonical workflow ──
SCRIPT = [
    ("I'll open Notepad.",
     "launch_app",
     {"path": r"C:\Windows\System32\notepad.exe"}),
    # Pause inserted by handler isn't possible — but cua-driver paints
    # Notepad's UIA tree fast enough. If get_window_state returns no
    # element_count, this script will fail loudly.
    ("Read the UI tree.",
     "get_window_state",
     # We don't know pid/wid up front — engine should autofill window_id
     # for us. But pid is required and we DON'T have it scriptable.
     # Workaround: we cheat by USING THE SAME hardcoded pid each call —
     # NO, that doesn't work. Instead the test below picks up the pid
     # from the launch_app result by looking at handler state.
     {"capture_mode": "som"}),
    ("Type into the editor.",
     "type_text",
     {"element_index": 0, "text": "scripted hello world"}),
    ("Done.",
     "done",
     {"summary": "Typed 'scripted hello world' into Notepad."}),
]


# To get pid/wid into later script lines we need to interrogate the
# handler after each call. Easier path: pre-launch outside the engine,
# bake the pid/wid into the script, then run the engine. Drops one
# orchestrator iteration but tests the same code path.
print("=== pre-launch outside engine to get pid/wid ===")
launched = driver_call("launch_app", {"path": r"C:\Windows\System32\notepad.exe"})
pid = launched["pid"]
wid = launched["windows"][0]["window_id"]
print(f"pid={pid} wid={wid}")
time.sleep(0.8)  # let Notepad paint

# Now build a script that already includes pid/wid
SCRIPT = [
    ("Read the UI tree.",
     "get_window_state",
     {"pid": pid, "window_id": wid, "capture_mode": "som"}),
    ("Type into the editor.",
     "type_text",
     {"pid": pid, "window_id": wid, "element_index": 0,
      "text": "scripted hello world"}),
    ("Done.",
     "done",
     {"summary": "Typed 'scripted hello world' into Notepad via engine."}),
]

# Patch the engine's client factory
cua_engine._make_client = lambda: ScriptedClient(SCRIPT)

print("\n=== run execute_task with scripted client ===")
t0 = time.monotonic()
reply = cua_engine.execute_task(
    "Type 'scripted hello world' into the already-open Notepad and call done."
)
elapsed = time.monotonic() - t0
print(f"\nelapsed={elapsed:.1f}s reply={reply!r}")

# Verify what's in Notepad NOW
print("\n=== verify Notepad contents ===")
v = driver_call("get_window_state", {"pid": pid, "window_id": wid,
                                       "capture_mode": "ax",
                                       "query": "scripted"})
tree = v.get("tree_markdown") or ""
landed = "scripted hello world" in tree
print(f"text landed? {landed}")
print(f"tree:\n{tree[:300]}")

driver_call("kill_app", {"pid": pid})
