"""
shell.py — PyQt6 QWebEngineView shell for Project G.

Replaces g_app.py. Exposes a QWebChannel Bridge so the HTML UI can
receive Python signals and call Python slots directly.

Bridge signals  (Python → JS):
  state_changed(str)   — idle / listening / thinking / speaking / error
  transcript(str)      — user STT text
  response_chunk(str)  — one sentence of G's streaming reply
  memory_update(str)   — JSON: {entities, commitments, recent, total}
  boot_message(str)    — startup greeting injected once after load
  error_message(str)   — runtime error surfaced in UI

Bridge slots    (JS → Python):
  send_text_message(str)   — typed user message
  request_memory_snapshot()
  start_drag()             — titlebar mousedown → system move
  minimize_window()
  toggle_maximize()        — maximize ⇄ restore
  close_window()           — hide to tray
"""

import json
import os
import sys
import threading
import time
from datetime import datetime

# ── Qt + Chromium graphics setup (BEFORE Qt is imported) ──────
# Default: hardware compositing ON. WebGL gated per-page via
# QWebEngineSettings.WebGLEnabled. Driven by the avatar flag.
#
# Opt-out if WebGL ever causes problems on a specific machine:
#     PROJECT_G_NO_WEBGL=1
# That forces WebGL off without touching GPU compositing.
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Avatar + WebGL decision matrix.
# 2026-06-09 (round 2): the previous fix killed GPU acceleration
# entirely (--disable-gpu --disable-gpu-compositing) when WebGL
# was off — which dropped Chromium back to software compositing
# for the WHOLE web view. Every animation, transition, blur, and
# scroll then ran on the CPU. That's where the 10fps came from
# AND where the "GPUInfo not initialized" warning came from.
#
# Correct cut: disable WebGL VIA the per-page setting
# QWebEngineSettings.WebGLEnabled = False. Leave Chromium's
# GPU process + accelerated compositing ON regardless of the
# avatar flag. WebGL is a Chromium feature; GPU compositing is
# the rendering pipeline — different layers, separate switches.
#
# QT_OPENGL=software was also too blunt — it forced the Qt HOST
# (window chrome) to software OpenGL too. Removed; let Qt pick.
#
# Final rule (simple):
#   _AVATAR_ENABLED = PROJECT_G_ENABLE_AVATAR == "1"
#   _NO_WEBGL       = PROJECT_G_NO_WEBGL == "1"
#   WebGL on  iff  _AVATAR_ENABLED AND not _NO_WEBGL
#   GPU compositing  ALWAYS ON (handled by default Chromium config)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
_NO_WEBGL = os.environ.get("PROJECT_G_NO_WEBGL") == "1"
_AVATAR_ENABLED = (os.environ.get("PROJECT_G_ENABLE_AVATAR")
                   or "").strip() == "1"
_DEBUG_AVATAR = (os.environ.get("PROJECT_G_DEBUG_AVATAR")
                 or "").strip() == "1"
_WEBGL_ON = _AVATAR_ENABLED and not _NO_WEBGL

# Chromium flags: KEEP GPU + compositing ON for both branches.
# The only avatar-relevant flag pair is --enable-webgl /
# --disable-webgl, and even those are belt-and-suspenders since
# the per-page WebGLEnabled setting (further below) is what
# actually gates the API. --ignore-gpu-blocklist tells Chromium
# to use the GPU even if the driver is on its old blocklist
# (common on Windows where the blocklist hasn't been updated for
# recent NVIDIA drivers).
if _WEBGL_ON:
    os.environ["QTWEBENGINE_CHROMIUM_FLAGS"] = (
        "--enable-webgl "
        "--ignore-gpu-blocklist"
    )
    print("[Shell] Graphics: hardware compositing + WebGL ON "
          "(PROJECT_G_ENABLE_AVATAR=1).")
else:
    # WebGL OFF (via --disable-webgl + per-page setting below).
    # GPU process + accelerated compositing STAY ON so all the
    # CSS animations, scroll, blur, transforms render hardware-
    # accelerated. Without GPU, idle would be ~10fps on this
    # window size — proven.
    os.environ["QTWEBENGINE_CHROMIUM_FLAGS"] = (
        "--disable-webgl "
        "--ignore-gpu-blocklist"
    )
    reason = ("PROJECT_G_NO_WEBGL=1" if _NO_WEBGL
              else "avatar off; nothing uses WebGL")
    print(f"[Shell] Graphics: hardware compositing ON, "
          f"WebGL OFF ({reason}).")

# QtWebEngine ignores --log-level / --disable-logging for the GPU
# subprocess, so the only reliable way to silence its "Failed to create
# GLES3 context" / "ContextResult::kFatalFailure" spam is to filter the
# OS-level stderr file descriptor. This catches child-process output too,
# since they inherit fd 2.
_STDERR_NOISE = (
    b"gpu_channel_manager",
    b"ContextResult::kFatalFailure",
    b"Failed to create GLES",
    b"shared context for virtualization",
)

def _install_stderr_filter() -> None:
    try:
        real_fd = os.dup(2)            # keep the genuine stderr
        r_fd, w_fd = os.pipe()
        os.dup2(w_fd, 2)               # point fd 2 at our pipe
        os.close(w_fd)

        # Also append every stderr line (including subprocess writes —
        # Chromium FATAL lines come through here, not via sys.stderr) to
        # the session log file main.py opened. Without this, crash-time
        # FATAL output is lost when the elevated console window closes.
        log_path = os.environ.get("PROJECT_G_SESSION_LOG")
        log_file = None
        if log_path:
            try:
                log_file = open(log_path, "ab", buffering=0)
            except Exception:
                log_file = None

        def _pump():
            with os.fdopen(r_fd, "rb") as reader, \
                 os.fdopen(real_fd, "wb") as real:
                for line in reader:
                    # Log EVERYTHING (including the GPU noise we filter
                    # from the console) — file is for post-crash diagnosis.
                    if log_file is not None:
                        try:
                            log_file.write(line)
                        except Exception:
                            pass
                    if not any(n in line for n in _STDERR_NOISE):
                        real.write(line)
                        real.flush()

        threading.Thread(target=_pump, daemon=True).start()
    except Exception:
        pass  # if redirection fails, just leave stderr untouched

_install_stderr_filter()

from PyQt6.QtCore import (
    QObject, QThread, QTimer, QUrl,
    Qt, pyqtSignal, pyqtSlot,
)
from PyQt6.QtGui import (
    QBrush, QColor, QFont, QIcon, QPainter, QPen, QPixmap,
)
from PyQt6.QtWebChannel import QWebChannel
from PyQt6.QtWebEngineCore import QWebEnginePage, QWebEngineSettings
from PyQt6.QtWebEngineWidgets import QWebEngineView
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QMenu, QSystemTrayIcon,
)

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
UI_DIR       = os.path.join(PROJECT_ROOT, "ui")

# ── Task-word detector (kept from g_app.py) ──────────────────
TASK_WORDS = [
    "remind me", "don't forget", "i need to", "i have to",
    "deadline", "by tomorrow", "need to finish",
]


# Module-level bridge reference — set when GWindow creates the Bridge.
# Used by agentic tools (tools_gesture) to emit signals without a circular import.
_bridge_instance = None

# ── Bridge ────────────────────────────────────────────────────

class Bridge(QObject):
    """Exposed to JS as window.channel.objects.bridge via QWebChannel."""

    # ── Signals: Python → JS  (also picked up by the overlay orb) ──
    # Every surface of G — the dashboard's JS chat, the floating
    # overlay orb, anything we add later — subscribes to these. The
    # Bridge IS the conversation bus. One emit reaches every surface.
    state_changed  = pyqtSignal(str)   # idle/listening/thinking/speaking/error
    transcript     = pyqtSignal(str)   # user STT result
    response_chunk = pyqtSignal(str)   # one sentence of G's reply (streaming)
    memory_update  = pyqtSignal(str)   # JSON string
    boot_message   = pyqtSignal(str)   # initial greeting
    error_message  = pyqtSignal(str)   # runtime errors
    mute_changed   = pyqtSignal(bool)  # True = muted (mic off)
    # 0..1 amplitude pumped at ~25 Hz from voice.py during TTS
    # playback. Talk page avatar subscribes and drives the mouth
    # blendshape. Fires 0.0 at end / interrupt so mouth closes.
    tts_amplitude  = pyqtSignal(float)

    # Orchestration stage events — JSON string per event. Emitted
    # by agentic/orchestrator.py at every named stage of the
    # REASON->ACT->OBSERVE loop (GET_TASK, DISSECT, SKILL_CHECK,
    # SOLVE_AND_EXTEND, PERFORM, VERIFY_1, VERIFY_2, RETRY,
    # SAVE_SKILL, SUMMARY_REPORT). Live view subscribes and
    # renders G's Mind panel.
    orchestration_event = pyqtSignal(str)

    # Knowledge ingest progress events — JSON string per event.
    # Emitted by agentic.knowledge_ingest during file/text/url
    # ingestion (phase=extracting/chunking/chunked/embedding/
    # embedded/stored/error/duplicate). The Knowledge page
    # subscribes and renders live progress bars / new source
    # cards as they pop in.
    knowledge_progress = pyqtSignal(str)

    # JARVIS-mode vision control events — JSON string per event.
    # Emitted by vision_control.VisionWorker. Two channels:
    #   vision_state   "off"|"starting"|"tracking"|"no_hand"|"error"
    #   vision_event   {gesture, intent?, x?, y?, dy?, clicks?, ...}
    # The orb subscribes to both for the HUD ring + per-gesture
    # flash; the bridge ALSO routes high-level intents (summon /
    # cancel / confirm) into the same paths voice uses.
    vision_state = pyqtSignal(str)
    vision_event = pyqtSignal(str)

    def __init__(self, main_window: "GWindow"):
        super().__init__()
        self._win          = main_window
        self._text_workers: list[QThread] = []

    # ── Slots: JS → Python ────────────────────────────────────

    @pyqtSlot(str)
    def send_text_message(self, text: str) -> None:
        text = text.strip()
        if not text:
            return
        # Broadcast the user's message to every conversation surface
        # (dashboard chat, overlay chat panel, future Talk conv view)
        # BEFORE we hand it to the text-turn worker. Previously only
        # the voice STT path emitted `transcript`, so typed messages
        # were invisible on any surface that didn't locally echo —
        # which is why messages sent from the Talk composer never
        # rendered anywhere. One emit -> all surfaces see it.
        self.transcript.emit(text)
        worker = TextTurnWorker(text, self)
        # Forward the worker's signals to JS — without this, G's reply is
        # spoken but never rendered in the chat.
        worker.sig_state.connect(self.state_changed)
        worker.sig_chunk.connect(self.response_chunk)
        worker.sig_memory.connect(self.memory_update)
        worker.sig_error.connect(self.error_message)
        worker.finished.connect(lambda w=worker: self._text_done(w))
        # Pause the continuous voice loop so its listening/idle emissions
        # don't fight the text turn's thinking/speaking states.
        voice = getattr(self._win, "_voice", None)
        if voice is not None:
            voice.paused = True
        self._text_workers.append(worker)
        worker.start()

    @pyqtSlot()
    def request_memory_snapshot(self) -> None:
        _push_snapshot(self)

    @pyqtSlot(result=str)
    def new_chat(self) -> str:
        """Start a fresh chat: clear the live conversation context so G
        stops referencing the previous task. Durable memory survives."""
        import json as _json
        try:
            import brain
            brain.reset_conversation()
            return _json.dumps({"ok": True})
        except Exception as exc:
            return _json.dumps({"ok": False, "error": str(exc)})

    # ── Chat sessions (ChatGPT/Claude-style recent chats) ──────
    def _sessions_file(self):
        from pathlib import Path as _P
        return _P(__file__).resolve().parent / "g_workspace" / "chat_sessions.json"

    def _load_sessions(self) -> list:
        import json as _json
        try:
            return _json.loads(self._sessions_file().read_text(encoding="utf-8"))
        except Exception:
            return []

    @pyqtSlot(str, str, result=str)
    def save_chat_session(self, session_id: str, messages_json: str) -> str:
        """Persist (or update) a chat session. messages_json = JSON array
        of {role,text}. Title derived from the first user message."""
        import json as _json, time as _t
        try:
            msgs = _json.loads(messages_json or "[]")
        except Exception:
            msgs = []
        if not msgs:
            return _json.dumps({"ok": False, "error": "empty"})
        title = "New chat"
        for m in msgs:
            if m.get("role") == "user" and m.get("text"):
                title = m["text"][:48]; break
        sid = (session_id or "").strip() or str(int(_t.time() * 1000))
        sessions = self._load_sessions()
        sessions = [s for s in sessions if s.get("id") != sid]
        sessions.insert(0, {"id": sid, "title": title,
                            "messages": msgs[-200:], "updated": int(_t.time() * 1000)})
        sessions = sessions[:50]
        try:
            self._sessions_file().parent.mkdir(parents=True, exist_ok=True)
            self._sessions_file().write_text(_json.dumps(sessions, ensure_ascii=False), encoding="utf-8")
        except Exception as exc:
            return _json.dumps({"ok": False, "error": str(exc)})
        return _json.dumps({"ok": True, "id": sid})

    @pyqtSlot(result=str)
    def list_chat_sessions(self) -> str:
        import json as _json
        return _json.dumps([{"id": s["id"], "title": s.get("title", "chat"),
                             "updated": s.get("updated", 0)}
                            for s in self._load_sessions()])

    @pyqtSlot(str, result=str)
    def load_chat_session(self, session_id: str) -> str:
        import json as _json
        for s in self._load_sessions():
            if s.get("id") == session_id:
                return _json.dumps(s)
        return _json.dumps(None)

    @pyqtSlot(str, result=str)
    def delete_chat_session(self, session_id: str) -> str:
        import json as _json
        sessions = [s for s in self._load_sessions() if s.get("id") != session_id]
        try:
            self._sessions_file().write_text(_json.dumps(sessions, ensure_ascii=False), encoding="utf-8")
            return _json.dumps({"ok": True})
        except Exception as exc:
            return _json.dumps({"ok": False, "error": str(exc)})

    @pyqtSlot()
    def start_drag(self) -> None:
        handle = self._win.windowHandle()
        if handle:
            handle.startSystemMove()

    @pyqtSlot(bool)
    def set_mic_enabled(self, enabled: bool) -> None:
        """Mute / unmute the continuous listening loop. Called from
        the dashboard's mic button AND from the overlay orb's click
        — single path, both surfaces converge here. After updating
        the worker + voice module we emit `mute_changed` so any
        surface listening (orb, future overlays) updates its visual
        immediately."""
        voice = getattr(self._win, "_voice", None)
        if voice is not None:
            voice.listening = enabled
        try:
            import voice as _voice_module
            _voice_module.set_mic_muted(not enabled)
        except Exception as exc:
            print(f"[Shell] could not push mute state to voice: {exc}")
        # Broadcast — orb / dashboard / anything else subscribed to
        # the bridge sees the change immediately.
        try:
            self.mute_changed.emit(not enabled)
        except Exception as exc:
            print(f"[Shell] mute_changed.emit failed: {exc}")
        print(f"[Shell] mic {'enabled' if enabled else 'muted'} — "
              f"broadcast mute_changed({not enabled})")

    @pyqtSlot()
    def stop_speaking(self) -> None:
        """Cut G off mid-sentence."""
        try:
            from voice import stop_speaking
            stop_speaking()
        except Exception as exc:
            print(f"[Shell] stop_speaking error: {exc}")

    @pyqtSlot(result=str)
    def stop_task(self) -> str:
        """Stop button: abort the running task — visual engine (ESC flag),
        orchestrator loop (stop flag), and TTS. Returns immediately."""
        import json as _json
        try:
            from agentic.orchestrator import request_stop
            request_stop()
        except Exception as exc:
            print(f"[Shell] orchestrator stop error: {exc}")
        try:
            import cursor
            cursor.request_abort()
        except Exception as exc:
            print(f"[Shell] cursor abort error: {exc}")
        try:
            from voice import stop_speaking
            stop_speaking()
        except Exception:
            pass
        try:
            self.state_changed.emit("idle")
        except Exception:
            pass
        return _json.dumps({"ok": True})

    @pyqtSlot()
    def minimize_window(self) -> None:
        self._win.showMinimized()

    @pyqtSlot()
    def toggle_maximize(self) -> None:
        if self._win.isMaximized():
            self._win.showNormal()
        else:
            self._win.showMaximized()

    @pyqtSlot()
    def close_window(self) -> None:
        self._win.hide()

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # Vault page data API. Each method reads from disk (vault
    # JSONL or skills directory) and returns a JSON-stringified
    # payload — JS parses + renders. All three are safe to call
    # frequently; they're file-read only, no LLM, no network.
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    @pyqtSlot(result=str)
    def list_vault_runs(self) -> str:
        """Return JSON array of run summaries, newest first.
        Shape:
          [{
            run_id, goal, timestamp_ms, status, skills_built,
            stage_count, tool_picks, retries
          }, ...]
        """
        import json as _json
        from pathlib import Path as _P
        vault_dir = _P(__file__).resolve().parent / "g_workspace" / "vault"
        if not vault_dir.exists():
            return "[]"
        runs = []
        for path in vault_dir.glob("run_*.jsonl"):
            try:
                lines = path.read_text(
                    encoding="utf-8", errors="replace"
                ).splitlines()
                events = []
                for ln in lines:
                    if ln.strip():
                        try:
                            events.append(_json.loads(ln))
                        except _json.JSONDecodeError:
                            continue
                if not events:
                    continue
                first = events[0]
                # Goal lives on GET_TASK event (in either reasoning or extra.goal)
                goal = ""
                for e in events:
                    if e.get("stage") == "GET_TASK":
                        goal = (e.get("extra") or {}).get("goal") or e.get("reasoning") or ""
                        break
                if not goal:
                    goal = first.get("reasoning") or "(no goal recorded)"
                # Final status: last SUMMARY_REPORT, else infer
                final_event = next(
                    (e for e in reversed(events)
                     if e.get("stage") == "SUMMARY_REPORT"),
                    None,
                )
                final_status = (final_event["status"]
                                if final_event else "incomplete")
                skills_built = sum(
                    1 for e in events
                    if e.get("stage") == "SAVE_SKILL"
                    and e.get("status") == "success"
                )
                retries = sum(
                    1 for e in events
                    if e.get("stage") == "RETRY"
                )
                tool_picks = sum(
                    1 for e in events
                    if e.get("stage") == "PERFORM"
                )
                runs.append({
                    "run_id":        first.get("run_id") or path.stem.replace("run_", ""),
                    "goal":          goal,
                    "timestamp_ms":  first.get("t_ms", 0),
                    "status":        final_status,
                    "skills_built":  skills_built,
                    "stage_count":   len(events),
                    "tool_picks":    tool_picks,
                    "retries":       retries,
                })
            except Exception as exc:
                print(f"[Vault] couldn't read {path.name}: {exc!r}")
        runs.sort(key=lambda r: r["timestamp_ms"], reverse=True)
        return _json.dumps(runs, ensure_ascii=False)

    @pyqtSlot(str, result=str)
    def read_vault_run(self, run_id: str) -> str:
        """Return JSON array of all events for a specific run_id,
        in chronological order. Caller renders the replay."""
        import json as _json
        from pathlib import Path as _P
        run_id = (run_id or "").strip()
        if not run_id:
            return "[]"
        vault_dir = _P(__file__).resolve().parent / "g_workspace" / "vault"
        path = vault_dir / f"run_{run_id}.jsonl"
        if not path.exists():
            return "[]"
        try:
            events = []
            for ln in path.read_text(
                encoding="utf-8", errors="replace",
            ).splitlines():
                if ln.strip():
                    try:
                        events.append(_json.loads(ln))
                    except _json.JSONDecodeError:
                        continue
            return _json.dumps(events, ensure_ascii=False)
        except Exception as exc:
            print(f"[Vault] read_vault_run({run_id}) failed: {exc!r}")
            return "[]"

    @pyqtSlot(result=str)
    def list_skills(self) -> str:
        """Return JSON array of skill metadata, parsed from the
        AUTOGEN-SPEC headers of every file in g_workspace/skills/.
        Newest first.
        Shape:
          [{ name, description, rationale, generated_at_ms,
             needs_keys, code_size }, ...]
        """
        import json as _json
        import re as _re
        from pathlib import Path as _P
        skills_dir = _P(__file__).resolve().parent / "g_workspace" / "skills"
        if not skills_dir.exists():
            return "[]"
        spec_re = _re.compile(
            r"#\s*AUTOGEN-SPEC-START\s*\n#\s*(\{.*?\})\s*\n#\s*AUTOGEN-SPEC-END",
            _re.DOTALL,
        )
        skills = []
        for path in sorted(skills_dir.glob("*.py")):
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
                m = spec_re.search(text)
                if not m:
                    continue
                spec = _json.loads(m.group(1))
                skills.append({
                    "name":            spec.get("name", path.stem),
                    "description":     spec.get("description", ""),
                    "rationale":       spec.get("rationale", ""),
                    # generated_at is in SECONDS in the skill file,
                    # but the runs use MILLISECONDS. Normalise to
                    # ms so JS Date() math is consistent.
                    "generated_at_ms": int(spec.get("generated_at", 0)) * 1000,
                    "needs_keys":      spec.get("needs_keys", []) or [],
                    "code_size":       len(text),
                    "filename":        path.name,
                })
            except Exception as exc:
                print(f"[Vault] couldn't parse skill {path.name}: {exc!r}")
        # Newest first
        skills.sort(key=lambda s: s["generated_at_ms"], reverse=True)
        return _json.dumps(skills, ensure_ascii=False)

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # CONNECTIONS — login-once web services (OpenClaw-style). The
    # Connections page lists every connectable service + its status;
    # "Connect" opens G's dedicated Chrome to the login page so the
    # user signs in once (persists forever); "Disconnect" forgets it.
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    @pyqtSlot(result=str)
    def list_connections(self) -> str:
        import json as _json
        try:
            from agentic import connections as _c
            return _json.dumps(_c.list_all())
        except Exception as exc:
            print(f"[Connections] list failed: {exc!r}")
            return "[]"

    @pyqtSlot(str, result=str)
    def connect_service(self, service: str) -> str:
        import json as _json
        try:
            from agentic import connections as _c
            res = _c.open_login(service.strip())
            return _json.dumps(res)
        except Exception as exc:
            return _json.dumps({"ok": False, "error": str(exc)})

    @pyqtSlot(str, result=str)
    def disconnect_service(self, service: str) -> str:
        import json as _json
        try:
            from agentic import connections as _c
            _c.remove(service.strip())
            return _json.dumps({"ok": True})
        except Exception as exc:
            return _json.dumps({"ok": False, "error": str(exc)})

    @pyqtSlot(result=str)
    def list_web_skills(self) -> str:
        """Web skills G wrote itself (per-site DOM recipes)."""
        import json as _json
        try:
            from agentic import web_skills as _ws
            return _json.dumps([
                {"name": r.get("name"), "service": r.get("service"),
                 "task": r.get("task"), "steps": len(r.get("steps") or []),
                 "params": r.get("params") or []}
                for r in _ws.list_recipes()
            ])
        except Exception as exc:
            print(f"[Vault] list_web_skills failed: {exc!r}")
            return "[]"

    @pyqtSlot(result=str)
    def list_mcp_servers(self) -> str:
        """Live MCP servers + their tool counts (G's external capabilities)."""
        import json as _json
        try:
            from agentic.registry import all_tools
            from agentic.mcp_servers import get_mcp_servers
            from agentic.mcp_integration import load_runtime_mcp_servers
            names = [t.name for t in all_tools()]
            prefixes = {
                "Exa": ("web_search", "web_fetch"), "Context7": ("ctx7_",),
                "Sequential Thinking": ("seq_",), "Apify": ("ap_",),
                "Firecrawl": ("fc_", "firecrawl"), "Playwright": ("pw_", "browser_"),
            }
            servers = []
            for s in list(get_mcp_servers()) + load_runtime_mcp_servers():
                disp = s.get("display") or s.get("name") or "?"
                cnt = 0
                for label, pfx in prefixes.items():
                    if label.lower() in disp.lower():
                        cnt = sum(1 for n in names if n.startswith(pfx))
                        break
                servers.append({"name": disp, "tools": cnt})
            return _json.dumps(servers)
        except Exception as exc:
            print(f"[Vault] list_mcp_servers failed: {exc!r}")
            return "[]"

    @pyqtSlot(str, str, result=str)
    def add_custom_connection(self, label: str, url: str) -> str:
        """Register + open login for ANY website (custom service), so G
        can control web apps beyond the built-in catalog."""
        import json as _json
        try:
            from agentic import connections as _c
            res = _c.add_custom(label.strip(), url.strip())
            if res.get("ok"):
                _c.open_login(res["service"])
            return _json.dumps(res)
        except Exception as exc:
            return _json.dumps({"ok": False, "error": str(exc)})

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # ADMIN CONTROL — manage skills / web-skills / MCP servers live.
    # Every method mutates the live REGISTRY + persisted files and
    # returns JSON so the UI can refresh in sync with the backend.
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    @pyqtSlot(result=str)
    def memory_snapshot(self) -> str:
        """Full memory view for the Memory page: entities, commitments,
        recent turns, total count."""
        import json as _json
        try:
            from memory import (get_recent_entities, get_due_commitments,
                                 get_recent_memories, memory_count)
            return _json.dumps({
                "entities": get_recent_entities(limit=30),
                "commitments": get_due_commitments(),
                "recent": get_recent_memories(20),
                "total": memory_count(),
            }, default=str)
        except Exception as exc:
            return _json.dumps({"entities": [], "commitments": [],
                                "recent": [], "total": 0, "error": str(exc)})

    @pyqtSlot(result=str)
    def dashboard_snapshot(self) -> str:
        """One aggregated payload for the Home command-center: live
        capability counts, system health, connections, recent tasks."""
        import json as _json
        out = {}
        try:
            from agentic.self_awareness import snapshot
            out = snapshot()
        except Exception as exc:
            out["snapshot_error"] = str(exc)
        # memory count
        try:
            from memory import memory_count
            out["memory_count"] = memory_count()
        except Exception:
            out["memory_count"] = 0
        # web skills
        try:
            from agentic import web_skills as _ws
            out["web_skill_count"] = len(_ws.list_recipes())
        except Exception:
            out["web_skill_count"] = 0
        # MCP server health (name + tool count)
        try:
            out["mcp_health"] = _json.loads(self.list_mcp_servers())
        except Exception:
            out["mcp_health"] = []
        # recent runs (top 5)
        try:
            runs = _json.loads(self.list_vault_runs())
            out["recent_runs"] = runs[:5]
            out["runs_total"] = len(runs)
        except Exception:
            out["recent_runs"] = []
            out["runs_total"] = 0
        # control + vision flags
        try:
            from config import CONTROL_ENABLED
            out["control_enabled"] = bool(CONTROL_ENABLED)
        except Exception:
            out["control_enabled"] = False
        try:
            import gesture_control as _gc
            out["vision_on"] = (_gc.status() == "active")
        except Exception:
            out["vision_on"] = False
        return _json.dumps(out, default=str)

    @pyqtSlot(str, result=str)
    def read_skill_code(self, name: str) -> str:
        """Return a learned skill's full source code."""
        import json as _json
        from pathlib import Path as _P
        p = _P(__file__).resolve().parent / "g_workspace" / "skills" / f"{name.strip()}.py"
        if not p.exists():
            return _json.dumps({"ok": False, "error": "skill file not found"})
        try:
            return _json.dumps({"ok": True, "name": name,
                                "code": p.read_text(encoding="utf-8", errors="replace")})
        except Exception as exc:
            return _json.dumps({"ok": False, "error": str(exc)})

    @pyqtSlot(str, result=str)
    def delete_skill(self, name: str) -> str:
        """Delete a learned skill: unregister from REGISTRY + remove file."""
        import json as _json
        from pathlib import Path as _P
        name = name.strip()
        try:
            from agentic.registry import REGISTRY
            REGISTRY.unregister(name)
            p = _P(__file__).resolve().parent / "g_workspace" / "skills" / f"{name}.py"
            if p.exists():
                p.unlink()
            print(f"[Admin] deleted skill {name!r}")
            return _json.dumps({"ok": True})
        except Exception as exc:
            return _json.dumps({"ok": False, "error": str(exc)})

    @pyqtSlot(str, result=str)
    def delete_web_skill(self, name: str) -> str:
        import json as _json
        from pathlib import Path as _P
        name = name.strip()
        try:
            from agentic.registry import REGISTRY
            REGISTRY.unregister(name)
            p = _P(__file__).resolve().parent / "g_workspace" / "web_skills" / f"{name}.json"
            if p.exists():
                p.unlink()
            return _json.dumps({"ok": True})
        except Exception as exc:
            return _json.dumps({"ok": False, "error": str(exc)})

    @pyqtSlot(str, str, result=str)
    def run_web_skill(self, name: str, params_json: str) -> str:
        """Run a web skill with params (admin 'test run' button)."""
        import json as _json
        try:
            params = _json.loads(params_json or "{}")
        except Exception:
            params = {}
        try:
            from agentic import web_skills as _ws
            return _json.dumps(_ws.run_recipe(name.strip(), params))
        except Exception as exc:
            return _json.dumps({"success": False, "error": str(exc)})

    @pyqtSlot(str, str, str, str, result=str)
    def install_mcp_server(self, name: str, package: str,
                           url: str, transport: str) -> str:
        """Install a new MCP server from the admin panel."""
        import json as _json
        try:
            from agentic.mcp_integration import add_mcp_server
            t = (transport or ("http" if url.strip() else "stdio")).strip()
            res = add_mcp_server(name.strip() or package.strip(), transport=t,
                                 package=package.strip(), url=url.strip())
            return _json.dumps(res)
        except Exception as exc:
            return _json.dumps({"ok": False, "error": str(exc)})

    @pyqtSlot(str, result=str)
    def remove_mcp_server(self, name: str) -> str:
        """Remove a runtime-installed MCP server + unregister its tools."""
        import json as _json
        name = name.strip()
        try:
            from agentic.mcp_integration import load_runtime_mcp_servers, _RUNTIME_MCP_FILE
            from agentic.registry import REGISTRY
            servers = load_runtime_mcp_servers()
            keep, removed = [], None
            for s in servers:
                if (s.get("name") or "").lower() == name.lower() or \
                   (s.get("display") or "").lower() == name.lower():
                    removed = s
                else:
                    keep.append(s)
            if removed is None:
                return _json.dumps({"ok": False, "error": "not a runtime server (built-ins are config-locked)"})
            # Unregister its tools by prefix.
            pfx = removed.get("name_prefix") or ""
            if pfx:
                for t in [t.name for t in REGISTRY.all() if t.name.startswith(pfx)]:
                    REGISTRY.unregister(t)
            _RUNTIME_MCP_FILE.write_text(_json.dumps(keep, indent=2), encoding="utf-8")
            return _json.dumps({"ok": True})
        except Exception as exc:
            return _json.dumps({"ok": False, "error": str(exc)})

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # Human-in-the-loop pause reply.
    # The UI's Mind panel calls this when the user submits an
    # answer to a NEEDS_HUMAN prompt: clicked Give-up, clicked
    # Help-G with typed text, pasted an API key for a skill, or
    # supplied raw Python code for a skill. Delegates to the
    # agentic.human_pause registry which unblocks the orchestrator
    # worker thread waiting on this run_id.
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    @pyqtSlot(str, result=str)
    def submit_human_reply(self, payload_json: str) -> str:
        """Deliver a reply from the UI to a paused orchestrate()
        run. Payload shape (JSON-stringified):
            { "run_id":    str,
              "action":    "give_up"|"help"|"skill_key"|"skill_code",
              "text":      str,     # for 'help'
              "key_value": str,     # for 'skill_key'
              "code":      str,     # for 'skill_code'
              "skill_name":str }
        Returns JSON: {"delivered": bool, "reason": str}.
        """
        import json as _json
        try:
            payload = _json.loads(payload_json or "{}")
        except _json.JSONDecodeError as exc:
            return _json.dumps({"delivered": False,
                                "reason": f"bad JSON: {exc}"})
        run_id = (payload.get("run_id") or "").strip()
        if not run_id:
            return _json.dumps({"delivered": False,
                                "reason": "missing run_id"})
        try:
            from agentic.human_pause import deliver_reply
        except Exception as exc:
            return _json.dumps({"delivered": False,
                                "reason": f"human_pause unavailable: {exc}"})
        ok = deliver_reply(run_id, payload)
        return _json.dumps({
            "delivered": ok,
            "reason":    "" if ok else "no paused run for this run_id",
        })

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # KNOWLEDGE page data + ingest API. Read methods (list /
    # read / stats) hit the sqlite-vec store directly — fast,
    # no LLM, no network. Write methods (ingest_*) run the
    # extract -> chunk -> embed -> store pipeline on a worker
    # thread so the Qt event loop stays responsive; live
    # progress streams via the knowledge_progress signal.
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    @pyqtSlot(result=str)
    def knowledge_stats(self) -> str:
        """Volume headline for the Knowledge page header.
        Returns JSON: {sources, chunks, words, size_bytes,
                       has_embedding_key}."""
        import json as _json
        try:
            from agentic import knowledge_store as _ks
            from agentic import knowledge_embed as _ke
            s = _ks.stats()
            s["has_embedding_key"] = _ke.is_available()
            return _json.dumps(s)
        except Exception as exc:
            return _json.dumps({
                "sources": 0, "chunks": 0, "words": 0,
                "size_bytes": 0, "has_embedding_key": False,
                "error": str(exc),
            })

    @pyqtSlot(result=str)
    def list_knowledge_sources(self) -> str:
        """All ingested sources, newest first."""
        import json as _json
        try:
            from agentic import knowledge_store as _ks
            return _json.dumps(_ks.list_sources())
        except Exception as exc:
            print(f"[Knowledge] list_sources failed: {exc!r}")
            return "[]"

    @pyqtSlot(str, result=str)
    def delete_knowledge_source(self, source_id: str) -> str:
        """Wipe a source + all its chunks + vec rows. Returns
        JSON {"ok": bool, "error": str|None}. Used by the
        Knowledge page's per-card trash button to clear out a
        bad ingest (e.g. when the URL extractor returned binary
        garbage from a PDF before the route-by-type fix)."""
        import json as _json
        try:
            from agentic import knowledge_store as _ks
            _ks.delete_source(source_id.strip())
            return _json.dumps({"ok": True, "error": None})
        except Exception as exc:
            print(f"[Knowledge] delete_source failed: {exc!r}")
            return _json.dumps({"ok": False, "error": str(exc)})

    @pyqtSlot(str, result=str)
    def read_knowledge_source(self, source_id: str) -> str:
        """Source row + its first 200 chunks. Returns null
        when source_id is unknown."""
        import json as _json
        try:
            from agentic import knowledge_store as _ks
            data = _ks.read_source(source_id.strip())
            return _json.dumps(data) if data else "null"
        except Exception as exc:
            print(f"[Knowledge] read_source failed: {exc!r}")
            return "null"

    @pyqtSlot(str)
    def ingest_file(self, path: str) -> None:
        """Kick off a file ingest on a worker thread. Live
        progress arrives via knowledge_progress signal."""
        self._spawn_ingest("file", {"path": path.strip()})

    @pyqtSlot(str, str)
    def ingest_text(self, text: str, title: str) -> None:
        """Pasted-text ingest. Title is optional (empty -> auto)."""
        self._spawn_ingest("text",
                           {"text": text, "title": title.strip()})

    @pyqtSlot(str)
    def ingest_url(self, url: str) -> None:
        """Single-URL ingest (light HTML strip). Heavier scraping
        belongs in the orchestrator via Firecrawl/Playwright."""
        self._spawn_ingest("url", {"url": url.strip()})

    def _spawn_ingest(self, kind: str, args: dict) -> None:
        """Spawn a daemon thread to run the ingest pipeline.
        We use a plain threading.Thread (not QThread) because the
        pipeline is pure-Python — no Qt signals are emitted from
        inside it; we proxy progress events back to the main
        thread via QMetaObject.invokeMethod-equivalent (using
        the bridge's own emit on the worker thread is safe in
        PyQt5 for signals connected via auto/queued connection).
        """
        import threading
        import json as _json

        def _emit(payload: dict) -> None:
            try:
                self.knowledge_progress.emit(_json.dumps(payload))
            except Exception as exc:
                print(f"[Knowledge] progress emit failed: {exc!r}")

        def _runner() -> None:
            try:
                from agentic import knowledge_ingest as _ki
                if kind == "file":
                    result = _ki.ingest_file(args["path"], emit=_emit)
                elif kind == "text":
                    result = _ki.ingest_text(
                        args["text"], args.get("title"), emit=_emit,
                    )
                elif kind == "url":
                    result = _ki.ingest_url(args["url"], emit=_emit)
                else:
                    result = {"ok": False, "error": f"unknown kind {kind!r}"}
            except Exception as exc:
                result = {"ok": False, "error": str(exc),
                          "stage": "spawn"}
            _emit({"phase": "done", **result})

        t = threading.Thread(target=_runner, daemon=True,
                              name=f"knowledge-ingest-{kind}")
        t.start()

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # JARVIS-mode vision control. The toggle slot flips the
    # VisionWorker's `enabled` flag — the worker's loop sees the
    # change on its next tick (within ~150ms) and lazy-inits or
    # tears down the camera + MediaPipe. ZERO cost when off.
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    @pyqtSlot(bool)
    def set_vision_enabled(self, on: bool) -> None:
        """Toggle hand-gesture control via gesture_control.py.
        Called from the Settings page toggle and voice/chat commands."""
        try:
            import gesture_control as _gc
            if on:
                if not _gc.is_active():
                    _gc.start()
                _gc.enable()
                self.vision_state.emit("tracking")
                print("[Bridge] gesture control ENABLED")
            else:
                _gc.disable()
                self.vision_state.emit("off")
                print("[Bridge] gesture control DISABLED")
        except Exception as exc:
            print(f"[Bridge] set_vision_enabled crash: {exc!r}")

    @pyqtSlot(result=str)
    def list_vision_cameras(self) -> str:
        """Return available cameras without opening extra VideoCapture instances
        that would conflict with the running camera stream."""
        import json as _json
        import os as _os
        current_idx = int(_os.environ.get("PROJECT_G_CAMERA_INDEX", "0") or "0")
        cams = [{"index": 0, "name": "Camera 0 (built-in)"}]
        if current_idx > 0:
            cams.append({"index": current_idx, "name": f"Camera {current_idx}"})
        return _json.dumps(cams)

    @pyqtSlot(int)
    def set_vision_camera_index(self, idx: int) -> None:
        """Pick which webcam to use (updates PROJECT_G_CAMERA_INDEX)."""
        try:
            import os as _os
            _os.environ["PROJECT_G_CAMERA_INDEX"] = str(int(idx))
        except Exception as exc:
            print(f"[Bridge] set_vision_camera_index crash: {exc!r}")

    @pyqtSlot(result=str)
    def vision_status(self) -> str:
        """Return JSON status of gesture control for the Settings toggle."""
        import json as _json
        try:
            import gesture_control as _gc
            st = _gc.status()
            enabled = st == "active"
            return _json.dumps({
                "available":    True,
                "enabled":      enabled,
                "state":        "tracking" if enabled else "off",
                "reason":       None,
                "camera_index": int(
                    __import__("os").environ.get("PROJECT_G_CAMERA_INDEX", "0") or "0"
                ),
            })
        except Exception as exc:
            return _json.dumps({
                "available": False, "enabled": False,
                "state": "off", "reason": str(exc), "camera_index": 0,
            })

    @pyqtSlot(result=str)
    def get_camera_frame(self) -> str:
        """Return the latest camera frame as a base64 JPEG string.
        Called by the JS camera preview widget at ~8 fps."""
        try:
            from camera_eye import capture_b64
            return capture_b64(quality=55) or ""
        except Exception:
            return ""

    def _on_vision_event(self, payload_json: str) -> None:
        """Route gesture INTENTS into the same paths voice uses.
        Cursor + click + scroll already moved the OS pointer inside
        VisionWorker; this hook is for the high-level "command G"
        gestures: summon, cancel, confirm.

        Mirrors how the orb's right-click goes through bridge
        methods rather than poking voice/brain directly — keeps the
        bus as the single source of truth."""
        import json as _json
        try:
            ev = _json.loads(payload_json or "{}")
        except Exception:
            return
        intent = (ev.get("intent") or "").strip().lower()
        if not intent:
            return
        if intent == "summon":
            # Wake G: emit a transcript-like "hey G" + open the
            # chat overlay if it's hidden. Mirrors the path the
            # voice wake-word takes.
            try:
                self.transcript.emit("hey G")
                self.send_text_message("hey G")
            except Exception as exc:
                print(f"[Vision/intent] summon failed: {exc!r}")
        elif intent == "cancel":
            # Mute mic + interrupt any speaking. Same as orb right-click.
            try:
                self.set_mic_enabled(False)
                voice = getattr(self._win, "_voice", None)
                if voice is not None:
                    voice.listening = False
            except Exception as exc:
                print(f"[Vision/intent] cancel failed: {exc!r}")
        elif intent == "confirm":
            # v1 stub — emit a transcript "yes" so the brain can
            # pick it up the same way it would a voiced confirmation.
            try:
                self.transcript.emit("yes")
                self.send_text_message("yes")
            except Exception as exc:
                print(f"[Vision/intent] confirm failed: {exc!r}")

    def _text_done(self, worker: QThread) -> None:
        if worker in self._text_workers:
            self._text_workers.remove(worker)
        # Resume the voice loop once no text turns remain.
        if not self._text_workers:
            voice = getattr(self._win, "_voice", None)
            if voice is not None:
                voice.paused = False

    def cleanup(self) -> None:
        for w in list(self._text_workers):
            w.quit()
            w.wait(800)


# ── Snapshot helper ───────────────────────────────────────────

def _push_snapshot(bridge: Bridge) -> None:
    try:
        if PROJECT_ROOT not in sys.path:
            sys.path.insert(0, PROJECT_ROOT)
        from memory import (
            get_due_commitments, get_recent_entities,
            get_recent_memories, memory_count,
        )
        data = {
            "entities":    get_recent_entities(limit=6),
            "commitments": get_due_commitments(),
            "recent":      get_recent_memories(12),
            "total":       memory_count(),
        }
        bridge.memory_update.emit(json.dumps(data, default=str))
    except Exception as exc:
        print(f"[Shell] snapshot error: {exc}")


# ── Voice worker ──────────────────────────────────────────────

class VoiceWorker(QThread):
    """Continuous voice loop: record → STT → think_stream → TTS."""

    sig_state  = pyqtSignal(str)
    sig_user   = pyqtSignal(str)
    sig_chunk  = pyqtSignal(str)   # one sentence of reply (streamed)
    sig_full   = pyqtSignal(str)   # complete reply after all sentences
    sig_memory = pyqtSignal(str)   # JSON snapshot
    sig_error  = pyqtSignal(str)

    def __init__(self, bridge: Bridge):
        super().__init__()
        self._bridge   = bridge
        self.running   = True
        self.listening = True   # mic mute toggle (set via bridge)
        self.paused    = False  # suspended while a typed text turn runs
        self.ok        = False
        self._load()

    def _load(self) -> None:
        try:
            if PROJECT_ROOT not in sys.path:
                sys.path.insert(0, PROJECT_ROOT)
            from brain import think_stream
            from ears  import record_audio, transcribe
            from memory import (
                get_due_commitments, get_recent_entities,
                get_recent_memories, memory_count,
            )
            from rollup import start_rollup_scheduler
            from voice  import is_speaking, speak

            self._record_audio       = record_audio
            self._transcribe         = transcribe
            self._think_stream       = think_stream
            self._speak              = speak
            self._is_speaking        = is_speaking
            self._get_recent_mems    = get_recent_memories
            self._get_recent_ents    = get_recent_entities
            self._get_due_commits    = get_due_commitments
            self._memory_count       = memory_count
            start_rollup_scheduler()
            self.ok = True
        except Exception as exc:
            self.ok = False
            self.sig_error.emit(f"Load error: {exc}")

    def _snapshot(self) -> None:
        try:
            data = {
                "entities":    self._get_recent_ents(limit=6),
                "commitments": self._get_due_commits(),
                "recent":      self._get_recent_mems(12),
                "total":       self._memory_count(),
            }
            self.sig_memory.emit(json.dumps(data, default=str))
        except Exception as exc:
            print(f"[VoiceWorker] snapshot error: {exc}")

    def run(self) -> None:
        if not self.ok:
            return

        self._snapshot()

        was_listening = True
        while self.running:
            try:
                # A typed text turn is in progress — stay quiet and don't
                # record, so the text turn owns the UI state cleanly.
                if self.paused:
                    was_listening = False
                    time.sleep(0.1)
                    continue

                if not self.listening:
                    if was_listening:          # emit idle once on mute
                        self.sig_state.emit("idle")
                        was_listening = False
                    time.sleep(0.12)
                    continue
                was_listening = True

                if self._is_speaking():
                    time.sleep(0.08)
                    continue

                self.sig_state.emit("listening")
                audio = self._record_audio(
                    should_continue=lambda: self.listening and self.running and not self.paused
                )
                # Discard anything captured if muted/paused mid-utterance
                if audio is None or len(audio) == 0 or not self.listening or self.paused:
                    self.sig_state.emit("idle")
                    continue

                self.sig_state.emit("thinking")
                text = self._transcribe(audio)
                if not text or len(text.strip()) < 2:
                    self.sig_state.emit("idle")
                    continue

                self.sig_user.emit(text)

                # Stream sentences to the chat UI as they arrive (so the
                # response visibly builds), but DON'T speak per-sentence —
                # batch the whole reply into one TTS call so playback is
                # continuous instead of stop-and-start.
                sentences: list[str] = []
                for sentence in self._think_stream(text):
                    sentences.append(sentence)
                    self.sig_chunk.emit(sentence)

                full = " ".join(sentences).strip()
                finished = True
                if full:
                    self.sig_state.emit("speaking")
                    finished = self._speak(full)
                    self.sig_full.emit(full)

                self._snapshot()
                if finished:
                    self.sig_state.emit("idle")

            except Exception as exc:
                self.sig_error.emit(str(exc))
                self.sig_state.emit("idle")
                time.sleep(0.5)

    def stop(self) -> None:
        self.running = False


# ── Text-turn worker ──────────────────────────────────────────

class TextTurnWorker(QThread):
    """Single text exchange: think → speak."""

    sig_state  = pyqtSignal(str)
    sig_chunk  = pyqtSignal(str)
    sig_memory = pyqtSignal(str)
    sig_error  = pyqtSignal(str)

    def __init__(self, text: str, bridge: Bridge):
        super().__init__()
        self._text   = text
        self._bridge = bridge

    def run(self) -> None:
        try:
            if PROJECT_ROOT not in sys.path:
                sys.path.insert(0, PROJECT_ROOT)
            from brain import think_stream
            from memory import (
                get_due_commitments, get_recent_entities,
                get_recent_memories, memory_count,
            )
            from voice import speak

            self.sig_state.emit("thinking")
            # Stream sentences to the chat UI as they arrive, but speak the
            # full reply as a single TTS call so playback is continuous.
            sentences: list[str] = []
            for sentence in think_stream(self._text):
                sentences.append(sentence)
                self.sig_chunk.emit(sentence)

            full = " ".join(sentences).strip()
            finished = True
            if full:
                self.sig_state.emit("speaking")
                finished = speak(full)

            data = {
                "entities":    get_recent_entities(limit=6),
                "commitments": get_due_commitments(),
                "recent":      get_recent_memories(12),
                "total":       memory_count(),
            }
            self.sig_memory.emit(json.dumps(data, default=str))
            if finished:
                self.sig_state.emit("idle")

        except Exception as exc:
            self.sig_error.emit(str(exc))
            self.sig_state.emit("idle")


# ── Filtered web page ────────────────────────────────────────
# Suppress known-noisy JS console messages that Qt pipes to stdout.
_JS_SUPPRESS = (
    "cdn.tailwindcss.com",   # Tailwind CDN dev warning
    "cdn.jsdelivr.net",      # motion.js init noise
)
# 2026-06-09: high-frequency [TalkAvatar] state-flip + gaze-retarget
# logs were flowing through GPage.javaScriptConsoleMessage to
# Python stdout on every state change — hammering the bridge. When
# the user explicitly opts in (PROJECT_G_DEBUG_AVATAR=1) we let
# them through; otherwise these prefixes are dropped at the
# receiver. Cheaper than touching every console.log call site.
_JS_DEBUG_PREFIXES = (
    "[TalkAvatar",
    "[TalkAvatar/lifecycle]",
    "[TalkAvatar/gaze]",
    "[TalkAvatar/expr]",
    "[Orch/stage]",
)

class GPage(QWebEnginePage):
    def javaScriptConsoleMessage(
        self, level, message: str, line: int, source: str
    ) -> None:
        if any(s in message for s in _JS_SUPPRESS):
            return
        # When avatar debug is OFF, drop the high-frequency avatar
        # + orchestration trace messages. INFO/WARN/ERROR levels
        # ALL get filtered — these prefixes are debug-only by
        # convention. Real errors don't carry these prefixes.
        if not _DEBUG_AVATAR and any(message.startswith(p)
                                     for p in _JS_DEBUG_PREFIXES):
            return
        # Forward everything else as [JS] so it's distinguishable
        lvl = {
            QWebEnginePage.JavaScriptConsoleMessageLevel.InfoMessageLevel:    "INFO",
            QWebEnginePage.JavaScriptConsoleMessageLevel.WarningMessageLevel: "WARN",
            QWebEnginePage.JavaScriptConsoleMessageLevel.ErrorMessageLevel:   "ERROR",
        }.get(level, "LOG")
        print(f"[JS:{lvl}] {message}  ({source}:{line})")


# ── Main window ───────────────────────────────────────────────

class GWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("G")
        self.setMinimumSize(920, 640)
        self.resize(1160, 760)
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint)

        # ── Cursor main-thread init ─────────────────────────
        # MUST happen on the Qt main thread before any worker calls into
        # cursor.*. This creates the QObject dispatcher (so cross-thread
        # signal delivery works) AND pre-builds the GCursorOverlay
        # QWidget here — never from a background QThread. Without this
        # the visual loop crashes with Chromium's Chrome_UIThread
        # assertion when it tries to lazy-create the overlay from a
        # worker thread.
        try:
            import cursor
            cursor.init_main_thread()
        except Exception as exc:
            print(f"[Shell] cursor.init_main_thread() failed: {exc}")

        # ── Web view ─────────────────────────────────────────
        self._view = QWebEngineView(self)
        self._view.setPage(GPage(self._view))   # filtered console output
        self.setCentralWidget(self._view)

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # Inject runtime flags at DocumentCreation — runs BEFORE
        # any <script> tag in index.html parses. This is the
        # single source of truth for the avatar feature flag on
        # the JS side. The inline boot script in index.html reads
        # `window.G_AVATAR_ENABLED` and decides whether to load
        # talk-avatar.js + the Three.js importmap. With the flag
        # OFF, those scripts are NEVER fetched — zero Three.js
        # parse cost, zero WebGL context, zero module load.
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        try:
            from PyQt6.QtWebEngineCore import QWebEngineScript
            _flag_src = (
                "/* G runtime flags — injected by shell.py at "
                "DocumentCreation. */ "
                f"window.G_AVATAR_ENABLED = "
                f"{'true' if _AVATAR_ENABLED else 'false'};"
                f"window.G_DEBUG_AVATAR = "
                f"{'true' if _DEBUG_AVATAR else 'false'};"
            )
            _flag_script = QWebEngineScript()
            _flag_script.setName("g_runtime_flags")
            _flag_script.setSourceCode(_flag_src)
            _flag_script.setInjectionPoint(
                QWebEngineScript.InjectionPoint.DocumentCreation
            )
            _flag_script.setRunsOnSubFrames(False)
            _flag_script.setWorldId(
                QWebEngineScript.ScriptWorldId.MainWorld
            )
            self._view.page().scripts().insert(_flag_script)
            print(f"[Shell] runtime flags injected: "
                  f"G_AVATAR_ENABLED={_AVATAR_ENABLED} "
                  f"G_DEBUG_AVATAR={_DEBUG_AVATAR}")
        except Exception as exc:
            print(f"[Shell] runtime flag inject failed (non-fatal): "
                  f"{exc.__class__.__name__}: {exc}")

        # Settings: allow CDN loads from local file:// origin
        s = self._view.page().settings()
        s.setAttribute(QWebEngineSettings.WebAttribute.LocalContentCanAccessRemoteUrls, True)
        s.setAttribute(QWebEngineSettings.WebAttribute.JavascriptEnabled, True)
        s.setAttribute(QWebEngineSettings.WebAttribute.ScrollAnimatorEnabled, True)
        # WebGL + accelerated canvas — mirror the avatar+webgl
        # decision matrix above. Off when avatar is off OR
        # PROJECT_G_NO_WEBGL=1. Talk avatar shows a "safe mode"
        # message and nothing else attempts WebGL.
        webgl_on = _WEBGL_ON
        try:
            s.setAttribute(
                QWebEngineSettings.WebAttribute.WebGLEnabled, webgl_on,
            )
            s.setAttribute(
                QWebEngineSettings.WebAttribute.Accelerated2dCanvasEnabled,
                webgl_on,
            )
        except Exception as exc:
            print(f"[Shell] couldn't toggle WebGL attr (older Qt?): {exc}")

        # ── QWebChannel ──────────────────────────────────────
        self._channel = QWebChannel(self._view.page())
        self.bridge   = Bridge(self)
        self._channel.registerObject("bridge", self.bridge)
        import shell as _shell_mod; _shell_mod._bridge_instance = self.bridge
        self._view.page().setWebChannel(self._channel)

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # AVATAR FEATURE FLAG — Python side (lip-sync wire)
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # When the avatar is disabled (default), we skip wiring
        # voice._amplitude_listener entirely — the background
        # envelope pump in voice.py only fires if a listener is
        # set, so this keeps the TTS bg thread idle while the
        # avatar is off. Voice STT/TTS itself stays fully working.
        #
        # TO RE-ENABLE: set  PROJECT_G_ENABLE_AVATAR=1  in .env
        # AND flip the inline flag in ui/index.html. Both flips
        # are needed for full reintegration.
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        _avatar_enabled = (os.environ.get("PROJECT_G_ENABLE_AVATAR")
                           or "").strip() == "1"

        # ── Lip-sync wire (only when avatar enabled) ─────────
        # voice.py runs its TTS envelope pump on a background thread
        # and calls _amplitude_listener(value). We hand it a closure
        # that re-emits through the bridge so JS can pick it up via
        # QWebChannel. Failures here are non-fatal — lip-sync just
        # silently no-ops if anything goes wrong.
        if not _avatar_enabled:
            print("[Shell] avatar disabled (PROJECT_G_ENABLE_AVATAR != 1) "
                  "— skipping lip-sync wire. Voice STT/TTS unaffected.")
        else:
            try:
                import voice as _voice_module

                def _emit_amp(v):
                    # QObject signals are NOT thread-safe; emit needs to
                    # marshal onto the main thread. PyQt6 handles that
                    # automatically when the receiver lives on a
                    # different thread, but to be safe we use a
                    # QMetaObject.invokeMethod queued call. Simpler:
                    # just emit — Qt's auto-connect on signals with
                    # primitive types queues across threads correctly.
                    try:
                        self.bridge.tts_amplitude.emit(float(v))
                    except Exception as exc:
                        print(f"[Shell/lipsync] emit failed: {exc}")

                _voice_module._amplitude_listener = _emit_amp
                print("[Shell] lip-sync wired: voice -> bridge.tts_amplitude")
            except Exception as exc:
                print(f"[Shell] lip-sync wire failed (non-fatal): {exc}")

        # ── Orchestration live-view wire ─────────────────────
        # orchestrator._stage_listener fires on every named stage
        # of the REASON->ACT->OBSERVE loop. We marshal the event
        # dict into JSON and push it through bridge so JS can
        # render G's Mind panel in real time. Same shape pattern
        # as the lip-sync wire.
        try:
            from agentic import orchestrator as _orch_module
            import json as _json_mod

            def _emit_orch_event(event):
                try:
                    payload = _json_mod.dumps(event, ensure_ascii=False,
                                              default=str)
                    self.bridge.orchestration_event.emit(payload)
                except Exception as exc:
                    print(f"[Shell/orch] emit failed: {exc}")

            _orch_module._stage_listener = _emit_orch_event
            print("[Shell] orchestration wired: orchestrator -> "
                  "bridge.orchestration_event")
        except Exception as exc:
            print(f"[Shell] orch wire failed (non-fatal): {exc}")

        # ── Load index.html ──────────────────────────────────
        index_path = os.path.join(UI_DIR, "index.html")
        self._view.load(QUrl.fromLocalFile(index_path))
        self._view.loadFinished.connect(self._on_loaded)

        # ── Tray ─────────────────────────────────────────────
        self._build_tray()

    def _on_loaded(self, ok: bool) -> None:
        if not ok:
            print("[Shell] page load failed")
            return

        hour = datetime.now().hour
        if hour < 12:
            greeting = "Morning. Systems up. What are we doing today?"
        elif hour < 17:
            greeting = "Online. Ready. What do you need?"
        else:
            greeting = "Evening. Still at it? What's up?"

        QTimer.singleShot(400, lambda: self.bridge.boot_message.emit(greeting))

        if os.environ.get("PROJECT_G_NO_WORKER") != "1":
            self._start_voice_worker()

    def _start_voice_worker(self) -> None:
        self._voice = VoiceWorker(self.bridge)

        # Wire worker → bridge → JS. These connections funnel the
        # worker's events into the central Bridge signals; the orb
        # subscribes to those (not to the worker directly) so it
        # also sees text-turn state, not just voice-turn state.
        self._voice.sig_state.connect(self.bridge.state_changed)
        self._voice.sig_user.connect(self.bridge.transcript)
        self._voice.sig_chunk.connect(self.bridge.response_chunk)
        self._voice.sig_memory.connect(self.bridge.memory_update)
        self._voice.sig_error.connect(self.bridge.error_message)

        self._voice.start()
        print(f"[Shell] VoiceWorker started — ok={self._voice.ok} "
              f"listening={getattr(self._voice, 'listening', '?')}")

        # ── VisionWorker (JARVIS-mode gesture/gaze control) ──
        # Sibling of VoiceWorker. Off by default; the worker thread
        # spins up regardless so the toggle slot has somewhere to
        # land, but the camera + MediaPipe stay closed until the
        # `enabled` flag flips (set_vision_enabled bridge slot or
        # PROJECT_G_ENABLE_VISION_CONTROL=1 auto-enable).
        # The deferred-import discipline inside VisionWorker means
        # CPU / camera cost is ZERO until enabled — same rule we
        # locked in after the Cua daemon disaster.
        self._vision = None
        if os.environ.get("PROJECT_G_NO_VISION") != "1":
            try:
                from vision_control import VisionWorker, env_enabled
                self._vision = VisionWorker(self.bridge)
                # Bridge wiring (mirror of VoiceWorker pattern).
                self._vision.sig_state.connect(self.bridge.vision_state)
                self._vision.sig_event.connect(self.bridge.vision_event)
                self._vision.sig_error.connect(self.bridge.error_message)
                # Route summon/cancel/confirm intents into the same
                # paths voice uses. Same bus, no parallel mechanism.
                self._vision.sig_event.connect(self.bridge._on_vision_event)
                self._vision.start()
                if env_enabled():
                    print("[Shell] PROJECT_G_ENABLE_VISION_CONTROL=1 -> "
                          "auto-enabling vision on boot")
                    self._vision.set_enabled(True)
                else:
                    print("[Shell] VisionWorker idle (toggle to enable). "
                          "Set PROJECT_G_ENABLE_VISION_CONTROL=1 for boot auto-enable.")
            except Exception as exc:
                print(f"[Shell] VisionWorker failed to start: "
                      f"{exc.__class__.__name__}: {exc}")
                self._vision = None

        # ── Overlay surfaces (orb + chat panel, SAME process) ──
        # Both overlays hook into the SAME Bridge the dashboard uses,
        # which means state + conversation + mute are shared across
        # every surface. Click the orb → chat panel opens (anchored
        # to the orb). Mute on any surface syncs to all.
        self.orb = None
        self.chat = None
        if os.environ.get("PROJECT_G_NO_ORB") != "1":
            try:
                from overlay_orb import OrbOverlay
                from overlay_chat import ChatPanelOverlay
                # 1. Orb first.
                self.orb = OrbOverlay(parent_app=self)
                self.orb.attach_voice(self._voice)
                self.orb.attach_bridge(self.bridge)
                # 2. Chat panel — same bridge, default hidden.
                self.chat = ChatPanelOverlay(parent_app=self)
                self.chat.attach_bridge(self.bridge)
                # 3. Wire orb tap → chat toggle.
                self.orb.set_chat_overlay(self.chat)
                # 4. Initial mute state push so visuals are right
                #    from frame 1 on both surfaces.
                try:
                    self.bridge.mute_changed.emit(
                        not bool(self._voice.listening)
                    )
                except Exception:
                    pass
                self.orb.show()
                print("[Shell] overlay orb + chat panel spawned "
                      "(SAME process, SAME bridge, SAME voice worker). "
                      "Tap orb to open chat. Right-click orb for mute.")
            except Exception as exc:
                import traceback
                print(f"[Shell] overlay spawn failed: {exc}")
                traceback.print_exc()
                self.orb = None
                self.chat = None

    def _build_tray(self) -> None:
        px = QPixmap(32, 32)
        px.fill(QColor(0, 0, 0, 0))
        p = QPainter(px)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setBrush(QBrush(QColor("#06b6d4")))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawRoundedRect(3, 3, 26, 26, 7, 7)
        f = QFont()
        f.setPointSize(15)
        f.setBold(True)
        p.setFont(f)
        p.setPen(QPen(QColor("#020d10")))
        p.drawText(px.rect(), Qt.AlignmentFlag.AlignCenter, "G")
        p.end()

        self._tray = QSystemTrayIcon(QIcon(px), self)
        menu = QMenu()
        menu.addAction("Show G").triggered.connect(self.show)
        menu.addSeparator()
        menu.addAction("Quit").triggered.connect(self._quit)
        self._tray.setContextMenu(menu)
        self._tray.activated.connect(
            lambda r: self.show()
            if r == QSystemTrayIcon.ActivationReason.DoubleClick else None
        )
        self._tray.show()

    def closeEvent(self, event) -> None:
        event.ignore()
        self.hide()
        self._tray.showMessage(
            "G", "Still running in the background.",
            QSystemTrayIcon.MessageIcon.Information, 1800,
        )

    def _quit(self) -> None:
        # Tear overlay surfaces down BEFORE the worker so their
        # repaint timers / event handlers stop while the worker is
        # still alive. Explicit ordering keeps shutdown clean even
        # though QApplication.quit() would reap them too.
        try:
            if getattr(self, "chat", None) is not None:
                self.chat.close()
                self.chat.deleteLater()
                self.chat = None
        except Exception as exc:
            print(f"[Shell] chat close error: {exc}")
        try:
            if getattr(self, "orb", None) is not None:
                self.orb.close()
                self.orb.deleteLater()
                self.orb = None
        except Exception as exc:
            print(f"[Shell] orb close error: {exc}")
        self.bridge.cleanup()
        if hasattr(self, "_voice"):
            self._voice.stop()
            self._voice.wait(2000)
        # VisionWorker — set enabled=False first so the loop
        # releases the camera + MediaPipe on its next tick, then
        # stop() the thread. wait() with a 2s ceiling matches
        # voice; the worker's loop polls every ~150ms so it
        # always exits well within that window.
        if getattr(self, "_vision", None) is not None:
            try:
                self._vision.set_enabled(False)
                self._vision.stop()
                self._vision.wait(2000)
            except Exception as exc:
                print(f"[Shell] vision shutdown error: {exc}")
        QApplication.quit()


# ── Entry point ───────────────────────────────────────────────

def main() -> None:
    app = QApplication(sys.argv)
    app.setApplicationName("G")
    app.setQuitOnLastWindowClosed(False)

    win = GWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
