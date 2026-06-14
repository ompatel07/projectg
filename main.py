import os
import sys

# ── .env loader (Bedrock + any other secrets) ─────────────────
# Loaded BEFORE the elevation relaunch so the new elevated process
# inherits the same vars (env is copied across ShellExecuteW). We
# silently no-op if python-dotenv isn't installed — credentials can
# still come from real env vars or ~/.aws/credentials.
def _load_dotenv_if_present():
    try:
        from dotenv import load_dotenv
    except ImportError:
        print("[Startup] python-dotenv not installed — skipping .env load")
        return
    here = os.path.dirname(os.path.abspath(__file__))
    env_path = os.path.join(here, ".env")
    if os.path.exists(env_path):
        load_dotenv(env_path, override=False)
        print(f"[Startup] .env loaded from {env_path}")
    else:
        print(f"[Startup] no .env at {env_path} (expecting real env vars or ~/.aws/credentials)")

_load_dotenv_if_present()


# ── Credential health banner ──────────────────────────────────
# Reads the ACTIVE backend from llm_backends so this banner can never
# lie about which provider G is talking to. After the 2026-06-02
# switch the brain runs on OpenRouter, with different models per role.
def _credential_banner():
    try:
        import llm_backends as _lb
        cfg = _lb.active_config()
        display = cfg.get("display_name", "?")
        env_name = cfg.get("api_key_env", "?")
        key = _lb.active_api_key()
        if key:
            prefix = key[:14] if len(key) > 14 else key
            print(f"[Startup] {display} key OK — {prefix}… "
                  f"(env: {env_name})")
        else:
            print(f"[Startup] {env_name} MISSING — brain will fail. "
                  f"Put it in .env.")
    except Exception as exc:
        print(f"[Startup] (couldn't read active backend: {exc})")

    # Groq — Whisper STT only.
    try:
        from config import GROQ_API_KEY
        if GROQ_API_KEY:
            print(f"[Startup] Groq key OK (STT only)")
    except Exception:
        pass

    # Brain lineup, sourced from config.MODEL_* which are sourced from
    # llm_backends.role_model().
    try:
        import config as _cfg
        print(f"[Startup] Brain models: "
              f"reason={_cfg.MODEL_REASON}  "
              f"summarize={_cfg.MODEL_SUMMARIZE}  "
              f"agentic={_cfg.MODEL_AGENTIC}  "
              f"code={_cfg.MODEL_CODE}  "
              f"default={_cfg.MODEL_DEFAULT}")
    except Exception as exc:
        print(f"[Startup] (couldn't read config models: {exc})")

    # Engine model — read from the active role map (same provider as
    # the brain). Vision is currently disabled at the router layer,
    # but the slot is kept so re-enabling doesn't need another edit.
    try:
        import llm_backends as _lb
        engine_model = _lb.role_model("engine")
        backend_name = _lb.active_backend_name()
        print(f"[Startup] Engine model = {engine_model} "
              f"(provider: {backend_name})")
    except Exception as exc:
        print(f"[Startup] (couldn't read engine model: {exc})")

_credential_banner()

# ── Elevation gate ────────────────────────────────────────────
# BlockInput (cursor.py) silently no-ops without admin. Relaunch this
# script elevated via ShellExecuteW("runas") so G's input lock works
# during a turn. Kept inline + minimal (only ctypes + sys + os) so we
# don't load PyQt6/pyautogui/pynput in the non-elevated copy just to
# throw it away — the new process re-runs main.py from scratch.
def _ensure_elevated_at_startup():
    if sys.platform != "win32":
        return
    try:
        import ctypes
        if ctypes.windll.shell32.IsUserAnAdmin():
            return
        script = os.path.abspath(sys.argv[0])
        rest   = " ".join(f'"{a}"' for a in sys.argv[1:])
        params = f'"{script}" {rest}'.strip()
        cwd    = os.path.dirname(script)
        result = ctypes.windll.shell32.ShellExecuteW(
            None, "runas", sys.executable, params, cwd, 1
        )
        if int(result) > 32:
            # New elevated copy launched — this non-elevated one exits.
            sys.exit(0)
        # UAC declined / failed → continue without admin. The [Cursor]
        # log will show BlockInput refusing when G first tries to lock.
    except Exception:
        pass

_ensure_elevated_at_startup()


# ── Foreground-lock disable (screen control fix) ──────────────
# Windows refuses SetForegroundWindow from a process that isn't the
# current foreground app unless ForegroundLockTimeout has elapsed since
# the last user input. That refusal is exactly what blocked the visual
# engine (cua-driver) from bringing a target window (e.g. WhatsApp Web)
# to the front to click/type — every action aborted with "the OS did not
# honor the swap: foreground-lock denied SetForegroundWindow from a
# non-UIAccess process". Setting the timeout to 0 disables the lock for
# this user session, so cua-driver's bring_to_front is honored and the
# engine can drive any window. Session-global (HKCU\Control Panel\Desktop
# \ForegroundLockTimeout); applies to cua-driver too since it shares the
# session. No-op on non-Windows. Best-effort — never blocks startup.
def _disable_foreground_lock() -> None:
    if sys.platform != "win32":
        return
    try:
        import ctypes
        SPI_SETFOREGROUNDLOCKTIMEOUT = 0x2001
        SPIF_UPDATEINIFILE = 0x1
        SPIF_SENDCHANGE = 0x2
        # pvParam carries the new timeout (0 ms) as a PVOID-cast integer.
        ok = ctypes.windll.user32.SystemParametersInfoW(
            SPI_SETFOREGROUNDLOCKTIMEOUT, 0, ctypes.c_void_p(0),
            SPIF_UPDATEINIFILE | SPIF_SENDCHANGE,
        )
        if ok:
            print("[Startup] ForegroundLockTimeout set to 0 — screen "
                  "control can now bring windows to the front.")
        else:
            print("[Startup] couldn't set ForegroundLockTimeout "
                  "(SystemParametersInfoW returned 0).")
    except Exception as exc:
        print(f"[Startup] foreground-lock disable failed (non-fatal): {exc}")


_disable_foreground_lock()


# ── Cua Driver daemon health ──────────────────────────────────
# trycua's cua-driver requires its long-running daemon (`cua-driver serve`)
# to keep the UIA element_index cache alive across tool calls. The stable
# path is a Scheduled Task at LogonType=Interactive — registering it
# needs admin, which we now have (post-elevation). We do this BEFORE
# importing os_control so the first execute_task call finds the daemon
# already up instead of paying the ~3-8s start-up tax on the first turn.
#
# Skipped silently when running the legacy os_ai engine (no daemon needed).
def _ensure_cua_daemon_if_active() -> None:
    """Bring up the cua-driver daemon at startup. The heavy lifting
    (autostart-register → kick → fallback-to-serve) lives inside
    `cua_driver.ensure_daemon`, which prints its own per-step status.
    This wrapper handles just the import / binary-resolution edge
    cases that happen BEFORE ensure_daemon gets a chance to run."""

    # Vision is re-enabled (2026-06-12). Daemon starts at boot so the
    # first visual task doesn't pay the 3-8s bring-up tax. To suppress
    # (e.g. on a low-spec machine where the daemon idles at >10% CPU),
    # set PROJECT_G_USE_CUA=0.
    if os.environ.get("PROJECT_G_USE_CUA", "1") == "0":
        print("[Startup] cua-driver bring-up SKIPPED "
              "(PROJECT_G_USE_CUA=0). Unset or set to 1 to enable.")
        return

    engine = (os.environ.get("OS_CONTROL_ENGINE") or "cua").strip().lower()
    if engine in ("os_ai", "osai", "legacy", "som"):
        print("[Startup] Visual engine = os_ai (legacy) — "
              "skipping cua-driver bring-up.")
        return
    try:
        from os_control.cua_driver import (
            ensure_daemon, daemon_running, resolve_binary,
        )
    except Exception as exc:
        print(f"[Startup] cua-driver module not loadable: {exc}")
        return
    try:
        binary = resolve_binary()
        print(f"[Startup] cua-driver binary = {binary}")
    except Exception as exc:
        print(f"[Startup] cua-driver binary NOT FOUND: {exc}")
        print("[Startup]   Install with: irm "
              "https://raw.githubusercontent.com/trycua/cua/main/"
              "libs/cua-driver/scripts/install.ps1 | iex")
        return
    if daemon_running():
        print("[Startup] cua-driver daemon already running — good.")
        return
    # ensure_daemon prints its own [cua-driver] step lines, so we
    # don't pre-narrate here — let the actual chain surface the real
    # state (registered? enable failed? kick worked? fell back to
    # direct serve?).
    if not ensure_daemon():
        print("[Startup] cua-driver bring-up FAILED — visual control will "
              "not work. See the [cua-driver] lines above for what failed.")
        print("[Startup]   Common manual fixes:")
        print("[Startup]     - run `cua-driver autostart enable` in an "
              "elevated terminal")
        print("[Startup]     - run `cua-driver serve` in a separate "
              "elevated terminal and leave it open")


_ensure_cua_daemon_if_active()


# Gesture control is OFF by default — user enables it from admin settings.


# ── Session log (Tee stdout/stderr to a file) ─────────────────
# The elevated relaunch spawns a NEW console window; if anything crashes
# the window closes immediately and the user can't read the trace. So we
# duplicate every print + every stderr line to a timestamped file under
# D:\\omDevelopment\\Project G\logs\session_*.log — the file survives even if the window
# vanishes. Set this up BEFORE any heavy imports so import-time crashes
# also land in the file.
import traceback
from datetime import datetime

# Drive-agnostic: log next to this file so it follows the project to
# whatever drive/machine it lives on (was a hardcoded D:\ path).
_LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
os.makedirs(_LOG_DIR, exist_ok=True)
_SESSION_LOG_PATH = os.path.join(
    _LOG_DIR, f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
)
_session_log_file = open(_SESSION_LOG_PATH, "w",
                         encoding="utf-8", errors="replace", buffering=1)


class _Tee:
    """Write to multiple streams. Used to mirror stdout/stderr to a file
    while still printing to the (possibly transient) console window."""
    def __init__(self, *streams):
        self._streams = streams
    def write(self, data):
        for s in self._streams:
            try:
                s.write(data)
            except Exception:
                pass
    def flush(self):
        for s in self._streams:
            try:
                s.flush()
            except Exception:
                pass
    def isatty(self) -> bool:
        return False
    # The MCP stdio transport (via anyio + asyncio.subprocess) calls
    # sys.stdout/stderr.fileno() during subprocess setup on Windows.
    # Without this method the subprocess spawn raises AttributeError
    # BEFORE it can establish pipes — killing every stdio MCP server.
    # Delegate to the FIRST underlying stream (the real stdout/stderr,
    # since we wrap _Tee(sys.__stdout__, log_file)). The log file is
    # secondary; the OS fd we want for subprocess inheritance is the
    # real terminal's.
    def fileno(self):
        for s in self._streams:
            try:
                return s.fileno()
            except Exception:
                continue
        raise OSError("no underlying stream exposes fileno()")


sys.stdout = _Tee(sys.__stdout__, _session_log_file)
sys.stderr = _Tee(sys.__stderr__, _session_log_file)


def _crash_excepthook(exc_type, exc_val, exc_tb):
    """Make sure ANY uncaught exception lands in the session log before
    the process exits — otherwise the elevated console closes and the
    traceback is lost forever."""
    print("\n=== UNHANDLED EXCEPTION — process about to exit ===")
    traceback.print_exception(exc_type, exc_val, exc_tb)
    _session_log_file.flush()


sys.excepthook = _crash_excepthook

# Publish the log path so other modules (notably shell.py's stderr filter)
# can write subprocess output here too — Chromium FATAL lines go to fd 2
# directly, bypassing Python's sys.stderr, so the Tee above wouldn't catch
# them without this hook.
os.environ["PROJECT_G_SESSION_LOG"] = _SESSION_LOG_PATH

print(f"[Main] session log: {_SESSION_LOG_PATH}")

import warnings
import time
import logging

# Suppress noise
os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore")

# Setup logging
os.makedirs(_LOG_DIR, exist_ok=True)
logging.basicConfig(
    filename=os.path.join(_LOG_DIR, f"g_{datetime.now().strftime('%Y%m%d')}.log"),
    level=logging.INFO,
    format="%(asctime)s — %(message)s"
)


# ── GUI mode (default) ────────────────────────────────────────
def run_gui():
    """Launch the web-shell UI (default)."""
    from shell import main as shell_main
    shell_main()


# ── CLI mode (legacy, --cli flag) ─────────────────────────────
from ears import record_audio, transcribe
from brain import think
from voice import speak
from memory import memory_count
from config import G_NAME, USER_NAME

# save_task may not exist in new memory API; guard it
try:
    from memory import save_task
except ImportError:
    def save_task(*_): pass

def log(msg: str):
    logging.info(msg)
    
def boot():
    print("\n" + "=" * 50)
    print(f"   PROJECT {G_NAME} — INITIALIZING")
    print("=" * 50)
    print(f"   Memories loaded: {memory_count()}")
    print(f"   User: {USER_NAME}")
    print(f"   Time: {datetime.now().strftime('%I:%M %p')}")
    print("=" * 50 + "\n")
    
    # Boot greeting based on time
    hour = datetime.now().hour
    if hour < 12:
        greeting = f"Morning. Systems up, memory loaded. What are we doing today?"
    elif hour < 17:
        greeting = f"Back online. What do you need?"
    else:
        greeting = f"Evening. Still grinding? What's up?"
    
    speak(greeting)
    log("G booted successfully")

def run():
    boot()

    while True:
        try:
            audio = record_audio()
            if audio is None or len(audio) == 0:
                continue

            t0 = time.time()
            user_input = transcribe(audio)
            stt_time = time.time() - t0

            if not user_input or len(user_input.strip()) < 2:
                continue

            print(f"You: {user_input}")
            print(f"[STT: {stt_time:.2f}s]")
            log(f"User: {user_input}")

            # Exit commands
            if any(w in user_input.lower() for w in 
                   ["bye g", "shutdown g", "goodbye g", "sleep g"]):
                speak("Shutting down. Don't do anything stupid while I'm gone.")
                log("G shutdown by user")
                break

            # Task detection
            if any(w in user_input.lower() for w in 
                   ["remind me", "don't forget", "i need to", "i have to", "deadline"]):
                save_task(user_input)
                print("[Task saved to memory]")

            # Think
            t1 = time.time()
            response = think(user_input)
            llm_time = time.time() - t1
            print(f"[LLM: {llm_time:.2f}s]")
            log(f"G: {response}")

            # Speak
            t2 = time.time()
            speak(response)
            tts_time = time.time() - t2
            print(f"[TTS: {tts_time:.2f}s]")
            print(f"[Total: {stt_time + llm_time + tts_time:.2f}s]\n")

        except KeyboardInterrupt:
            speak("Shutting down. Later.")
            log("G shutdown via keyboard")
            break
        except Exception as e:
            print(f"Error: {e}")
            log(f"Error: {e}")
            continue

if __name__ == "__main__":
    if "--cli" in sys.argv:
        run()          # legacy headless voice loop
    else:
        run_gui()      # default: Qt web-shell