"""Orchestrator — the agent loop.

Extracted + simplified from os-ai-computer-use's LegacyOrchestratorRunner.
Removed: dependency injection, ApprovalPort, event sinks, provider safety
checks, cost estimation, application/use_cases layer. G doesn't need any
of that for a single-tool-call-loop driven by Gemini.

What's left is the part that earns its keep — a loop that:
  1. Calls LLMClient.generate(messages, tools, system)
  2. If the model returns NO tool_calls, the task is done.
  3. Otherwise execute each tool_call via the registry, append the
     provider-formatted tool_result message, repeat.
  4. Honor cancel_token (ESC abort) and a wall-clock budget.

Returns an OrchestrationResult with the final messages, terminal reason
('completed' | 'aborted' | 'budget' | 'iterations' | 'provider_error'),
and a short human-readable summary suitable for G to read out.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from .llm_client import LLMClient
from .registry import ToolRegistry
from .types import (
    ImagePart,
    Message,
    ProviderPart,
    TextPart,
    ToolCall,
    ToolDescriptor,
)

_logger = logging.getLogger("os_control")


class CancelToken:
    def __init__(self) -> None:
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    @property
    def is_cancelled(self) -> bool:
        return self._cancelled


@dataclass
class OrchestrationResult:
    messages: List[Message]
    reason: str               # "completed" | "aborted" | "budget" | "iterations" | "provider_error"
    summary: str              # short human-readable; G speaks this
    iterations: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    tool_calls: int = 0
    error: Optional[str] = None
    history_log: List[Dict[str, Any]] = field(default_factory=list)


class Orchestrator:
    def __init__(self, client: LLMClient, tools: ToolRegistry,
                 *, max_iterations: int, overall_budget_s: float) -> None:
        self._client = client
        self._tools = tools
        self._max_iterations = int(max_iterations)
        self._budget_s = float(overall_budget_s)

    def run(
        self,
        task: str,
        tool_descriptors: List[ToolDescriptor],
        system: str,
        *,
        initial_messages: Optional[List[Message]] = None,
        cancel_token: Optional[CancelToken] = None,
        on_event: Optional[Callable[[str, Dict[str, Any]], None]] = None,
    ) -> OrchestrationResult:
        messages: List[Message] = list(initial_messages or [])
        # Only append the task-text message when the caller hasn't already
        # baked the objective into initial_messages. Two consecutive user
        # messages confuse Gemini's function-calling — it sometimes
        # rejects the request, sometimes ignores the second user turn.
        if task and not initial_messages:
            messages.append(Message(role="user", content=[TextPart(text=task)]))

        deadline = time.monotonic() + self._budget_s
        history_log: List[Dict[str, Any]] = []
        in_tokens = 0
        out_tokens = 0
        tool_calls_count = 0
        provider_context: Optional[Dict[str, Any]] = None
        last_assistant_text: str = ""
        # Stall tracking. A response with NO tool calls does NOT mean the
        # task is done — genuine completion fires the `done` tool (which
        # cancels the loop and exits via the abort path). A no-tool-call
        # response means the model NARRATED its next step instead of
        # executing it ("I'll type the message and press Enter") — the
        # fake-success bug. We nudge it to actually act, and only give up
        # (honestly, never claiming success) after repeated stalls.
        stall_count = 0
        MAX_STALLS = 3
        # No-progress guard: bail FAST when actions keep failing (e.g.
        # the foreground-lock loop where every click aborts). Without
        # this the engine burned 26+ iterations / minutes on a window it
        # couldn't focus, blocking everything else. Counts consecutive
        # iterations where NO tool call succeeded; resets on any success.
        no_progress = 0
        NO_PROGRESS_CAP = 5

        for i in range(self._max_iterations):
            if cancel_token is not None and cancel_token.is_cancelled:
                _emit(on_event, "aborted", {"iteration": i})
                return OrchestrationResult(
                    messages=messages, reason="aborted",
                    summary="Aborted.", iterations=i,
                    input_tokens=in_tokens, output_tokens=out_tokens,
                    tool_calls=tool_calls_count, history_log=history_log,
                )
            if time.monotonic() > deadline:
                print(f"[Engine] HIT time budget ({self._budget_s:.0f}s) "
                      f"after {i} iters, {tool_calls_count} tool calls",
                      flush=True)
                _emit(on_event, "budget_exceeded", {"iteration": i})
                return OrchestrationResult(
                    messages=messages, reason="budget",
                    summary="Ran out of time on that one.", iterations=i,
                    input_tokens=in_tokens, output_tokens=out_tokens,
                    tool_calls=tool_calls_count, history_log=history_log,
                )

            # Prune stale screenshots BEFORE the call. Every
            # get_window_state appends a full-screen image; left
            # unchecked they stack up (5 turns = ~7-8k image tokens)
            # and each Nova call gets exponentially slower — we saw a
            # single iteration take 289s and blow the 300s budget. Only
            # the MOST RECENT screenshot reflects the current screen;
            # older ones are stale. Keep the last one, drop the rest.
            _prune_old_images(messages, keep_last=1)

            _emit(on_event, "iteration_start", {"iteration": i})
            # User-visible progress — the elevated console only shows
            # what we print(). Without these you see total silence
            # between "G turn START" and the first action, often 3-10s
            # on Kimi K2.6; user thinks the engine's hung and hits ESC.
            iter_t0 = time.monotonic()
            print(f"[Engine] iter {i} -> calling model...", flush=True)
            try:
                resp = self._client.generate(
                    messages=messages,
                    tools=tool_descriptors,
                    system=system,
                    provider_context=provider_context,
                )
            except Exception as exc:
                import traceback
                tb = traceback.format_exc()
                # Print to stderr so the elevated console window (which is
                # the only place the user can see runtime output for now)
                # shows the FULL traceback. logger.error alone goes nowhere
                # unless basicConfig has been called.
                print(f"\n[os_control] provider error on iter {i}:\n{tb}",
                      file=__import__('sys').stderr, flush=True)
                _logger.error("provider error: %s", exc)
                _emit(on_event, "provider_error", {"error": str(exc), "traceback": tb})
                return OrchestrationResult(
                    messages=messages, reason="provider_error",
                    summary="The model errored out before I could finish.",
                    iterations=i, input_tokens=in_tokens, output_tokens=out_tokens,
                    tool_calls=tool_calls_count, error=str(exc),
                    history_log=history_log,
                )

            provider_context = resp.provider_context
            try:
                in_tokens  += int(getattr(resp.usage, "input_tokens", 0) or 0)
                out_tokens += int(getattr(resp.usage, "output_tokens", 0) or 0)
            except Exception:
                pass

            iter_elapsed = time.monotonic() - iter_t0
            print(f"[Engine] iter {i} <- model in {iter_elapsed:.1f}s "
                  f"(in={int(getattr(resp.usage, 'input_tokens', 0) or 0)} "
                  f"out={int(getattr(resp.usage, 'output_tokens', 0) or 0)}, "
                  f"{len(resp.tool_calls)} tool_calls)",
                  flush=True)

            # Log assistant text + record for terminal summary.
            for m in resp.messages or []:
                if getattr(m, "role", None) != "assistant":
                    continue
                for p in getattr(m, "content", []) or []:
                    if isinstance(p, TextPart) and p.text.strip():
                        last_assistant_text = p.text.strip()
                        _logger.info("[brain] %s", last_assistant_text)
                        _emit(on_event, "assistant_text", {"text": last_assistant_text})
                        # Show the model's reasoning when it provides any.
                        snippet = last_assistant_text[:200].replace("\n", " ")
                        print(f"[Engine] iter {i}    think: {snippet!r}", flush=True)

            if resp.messages:
                messages.extend(resp.messages)

            if not resp.tool_calls:
                # NOT "done" — genuine completion calls the `done` tool,
                # which fires the cancel_token and exits via the abort
                # path above. A no-tool-call response means the model
                # STALLED: it described its next move ("I'll type the
                # message and press Enter") without emitting the calls.
                # Treating that as success is the fake-"Message sent" bug.
                # Nudge it to actually act; give up honestly after
                # MAX_STALLS — never claiming success it didn't earn.
                stall_count += 1
                if stall_count <= MAX_STALLS:
                    nudge = (
                        "You returned NO tool call. Do NOT just describe "
                        "the next step — EXECUTE it now with a real tool "
                        "call. If EVERY part of the objective is truly "
                        "complete (e.g. the message was typed AND sent / "
                        "Enter pressed), call done(summary=...). Otherwise "
                        "perform the next concrete action this turn "
                        "(click / type_text / press_key)."
                    )
                    messages.append(Message(
                        role="user", content=[TextPart(text=nudge)]))
                    print(f"[Engine] iter {i} STALL — no tool_call and no "
                          f"done(); nudging to act "
                          f"({stall_count}/{MAX_STALLS})", flush=True)
                    _emit(on_event, "stall_nudge",
                          {"iteration": i, "count": stall_count})
                    continue
                # Repeated stalls — give up HONESTLY. summary="" so
                # execute_task maps it to a non-success reply (no fake
                # "done", no narrated-as-fact claim).
                print(f"[Engine] STALLED after {stall_count} nudges — model "
                      f"won't act and won't call done(). Giving up honestly.",
                      flush=True)
                _emit(on_event, "stalled", {"iteration": i})
                return OrchestrationResult(
                    messages=messages, reason="stalled",
                    summary="", iterations=i + 1,
                    input_tokens=in_tokens, output_tokens=out_tokens,
                    tool_calls=tool_calls_count, history_log=history_log,
                )

            # Model emitted tool calls — it's acting, reset the stall run.
            stall_count = 0

            # Execute tool calls; append a formatted tool_result message
            # for each so the next turn sees both the call and its outcome.
            stop = False
            done_called = False   # specifically: model invoked computer(action='done')
            iter_any_success = False  # did ANY tool call succeed this iter?
            for call in resp.tool_calls:
                if cancel_token is not None and cancel_token.is_cancelled:
                    stop = True; break
                _emit(on_event, "tool_call", {"name": call.name, "args": call.args})
                history_log.append({"iter": i, "name": call.name, "args": dict(call.args)})
                # Compact arg preview — drop massive base64 image data, cap length.
                args_preview = {
                    k: (f"<{len(str(v))} chars>" if isinstance(v, str) and len(str(v)) > 60 else v)
                    for k, v in call.args.items()
                }
                print(f"[Engine] iter {i}    call : {call.name}({args_preview})",
                      flush=True)
                result = self._tools.execute(call, cancel_token=cancel_token)
                tool_calls_count += 1

                # Surface tool failures into the log only; the model sees
                # them in the formatted tool_result and self-corrects.
                if result.is_error:
                    err_text = ""
                    for p in result.content:
                        if isinstance(p, TextPart):
                            err_text = p.text; break
                    _logger.warning("tool '%s' error: %s", call.name, err_text)
                    _emit(on_event, "tool_error", {"name": call.name, "text": err_text})
                    print(f"[Engine] iter {i}    ERR  : {err_text[:160]!r}",
                          flush=True)
                else:
                    iter_any_success = True
                # A focus-abort (foreground-lock) text-block also counts
                # as no-progress even though the call "returned": detect it.
                for p in result.content:
                    if isinstance(p, TextPart) and (
                        "FAILED: could not focus" in p.text
                        or "did not honor the swap" in p.text):
                        iter_any_success = False
                        break

                messages.append(self._client.format_tool_result(result))

                # Did the model ask to finish via a tool action?
                if call.name == "computer" and (call.args.get("action") or "").lower() in ("done", "finish", "finished"):
                    print(f"[Engine] iter {i}    DONE called by model — exiting loop",
                          flush=True)
                    stop = True
                    done_called = True
                    break

            if stop:
                # Clean exit when the model called computer(action='done').
                # Without this explicit return the code falls through to
                # the iteration-cap branch below — so a perfectly finished
                # task gets labelled reason='iterations' and G says
                # "Hit the step limit". Real bug, easy to miss because
                # the inner+outer breaks LOOK like they exit the function.
                if done_called:
                    _emit(on_event, "completed", {"iteration": i,
                                                    "text": last_assistant_text})
                    return OrchestrationResult(
                        messages=messages, reason="completed",
                        summary=last_assistant_text or "Done.",
                        iterations=i + 1,
                        input_tokens=in_tokens, output_tokens=out_tokens,
                        tool_calls=tool_calls_count, history_log=history_log,
                    )
                # Otherwise stop was set by cancel_token — surface as aborted.
                _emit(on_event, "aborted", {"iteration": i})
                return OrchestrationResult(
                    messages=messages, reason="aborted",
                    summary="Aborted.", iterations=i + 1,
                    input_tokens=in_tokens, output_tokens=out_tokens,
                    tool_calls=tool_calls_count, history_log=history_log,
                )

            # ── No-progress fail-fast ──
            # If this whole iteration produced no successful action
            # (e.g. every click hit the foreground-lock), count it. After
            # NO_PROGRESS_CAP consecutive dead iterations, BAIL — don't
            # burn the budget looping on a window we can't drive.
            if iter_any_success:
                no_progress = 0
            else:
                no_progress += 1
                if no_progress >= NO_PROGRESS_CAP:
                    print(f"[Engine] NO PROGRESS for {no_progress} iters "
                          f"(actions keep failing) — bailing fast.", flush=True)
                    _emit(on_event, "no_progress", {"iteration": i})
                    return OrchestrationResult(
                        messages=messages, reason="no_progress",
                        summary="", iterations=i + 1,
                        input_tokens=in_tokens, output_tokens=out_tokens,
                        tool_calls=tool_calls_count, history_log=history_log,
                    )

        # Fell out of the iteration cap — model never called 'done' AND
        # the time budget didn't fire either.
        print(f"[Engine] HIT iteration cap ({self._max_iterations}) "
              f"— model didn't call action='done'. {tool_calls_count} tool calls made.",
              flush=True)
        _emit(on_event, "max_iterations", {})
        return OrchestrationResult(
            messages=messages, reason="iterations",
            summary=last_assistant_text or "Hit the step limit before finishing.",
            iterations=self._max_iterations,
            input_tokens=in_tokens, output_tokens=out_tokens,
            tool_calls=tool_calls_count, history_log=history_log,
        )


def _prune_old_images(messages: List[Message], keep_last: int = 1) -> None:
    """Strip ImagePart content from all but the last `keep_last` messages
    that carry images. Screenshots accumulate every get_window_state and
    bloat the context — only the most recent screenshot is current; older
    ones are stale and just slow the model down (token cost grows per
    turn until calls time out). We replace dropped images with a tiny
    text marker so the conversation structure stays intact."""
    # Find indices of messages that contain at least one ImagePart.
    img_msg_indices = [
        idx for idx, m in enumerate(messages)
        if any(isinstance(p, ImagePart) for p in (m.content or []))
    ]
    if len(img_msg_indices) <= keep_last:
        return
    drop = set(img_msg_indices[:-keep_last]) if keep_last > 0 else set(img_msg_indices)
    for idx in drop:
        m = messages[idx]
        new_content = []
        dropped = 0
        for p in (m.content or []):
            if isinstance(p, ImagePart):
                dropped += 1
            else:
                new_content.append(p)
        if dropped:
            new_content.append(TextPart(
                text=f"[older screenshot dropped to save context — "
                     f"call get_window_state for the current screen]"))
        m.content = new_content


def _emit(cb: Optional[Callable[[str, Dict[str, Any]], None]],
          kind: str, payload: Dict[str, Any]) -> None:
    if cb is None:
        return
    try:
        cb(kind, payload)
    except Exception:
        pass
