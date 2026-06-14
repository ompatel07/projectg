"""
cursor.py — Visible G-cursor + input control (PART 4 of vision spec).

A frameless, transparent, click-through PyQt6 overlay shows a cyan glowing
dot at the system cursor's position. Movement functions animate BOTH the
overlay and the real OS cursor in lockstep, so the user can see G drive
the mouse.

All input actions (move, click, type, scroll) are gated behind two flags:
  - config.CONTROL_ENABLED — global opt-in, default False
  - module _control_active — set True between show_cursor()/hide_cursor()
And an ESC key listener (pynput) sets an abort flag that any in-flight
animation checks each frame, hiding the overlay and stopping immediately.

When run as `python cursor.py`, a self-contained demo: shows the cursor,
glides it to screen center, clicks, glides to the top-right corner, types
"test", hides. The demo temporarily flips CONTROL_ENABLED in-process —
the on-disk config.py is not modified.
"""

import ctypes
import os
import platform
import sys
import threading
import time
from typing import Optional

import pyautogui
from PyQt6.QtCore import QObject, QPoint, Qt, QTimer, pyqtSignal, pyqtSlot
from PyQt6.QtGui import QBrush, QColor, QPainter, QPixmap, QRadialGradient
from PyQt6.QtWidgets import QApplication, QWidget

# ── Cursor image assets ──────────────────────────────────────
# Two states: 'normal' (default, while moving) and 'click' (briefly during
# a click, or whenever the caller flips state to indicate a hover over a
# clickable element). Each image's hotspot is the pixel within the image
# that represents the actual click point — typically the tip of an arrow.
# Adjust the HOTSPOT tuples below to match your art. Files missing on
# disk → overlay falls back to the procedural cyan glow.
_CURSOR_ASSET_DIR     = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "ui", "assets"
)
CURSOR_NORMAL_PATH    = os.path.join(_CURSOR_ASSET_DIR, "g_cursor_normal.png")
CURSOR_CLICK_PATH     = os.path.join(_CURSOR_ASSET_DIR, "g_cursor_click.png")
CURSOR_NORMAL_HOTSPOT = (8, 8)    # (x, y) inside g_cursor_normal.png (raw, pre-scale)
CURSOR_CLICK_HOTSPOT  = (8, 8)    # (x, y) inside g_cursor_click.png  (raw, pre-scale)
CURSOR_SCALE          = 0.12       # downscale both PNGs + hotspots by this factor
CLICK_FLASH_MS        = 200       # how long the click image is shown

# pynput is only needed for the ESC abort listener. Import defensively
# so import-time failures don't break the module when no display exists.
try:
    from pynput import keyboard as _kb
except Exception:
    _kb = None

# pyautogui safety:
# - FAILSAFE: cursor in any corner aborts (panic exit) — keep on.
# - PAUSE: avoid pyautogui's default 0.1s pause between calls so our
#   own per-frame animation is smooth.
pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0


# ── Module state ─────────────────────────────────────────────
_overlay: Optional["GCursorOverlay"] = None
_control_active = False
_abort_flag = False
_esc_listener = None

# ── Turn state (G's "I have the wheel" mode) ─────────────────
_IS_WINDOWS = platform.system() == "Windows"
_TURN_TIMEOUT_S = 300.0  # runaway protection — auto-end the turn after
                          # this. 60s was too tight for real tasks where
                          # individual LLM iterations can take 30-50s
                          # (Anthropic latency on slower windows). ESC
                          # still aborts INSTANTLY regardless of this
                          # timer, so the safety net stays — this is
                          # only the watchdog for a fully-hung engine.

_turn_active = False
_turn_lock = threading.Lock()
_turn_timer: Optional[threading.Timer] = None


# ── Qt main-thread dispatcher ────────────────────────────────
# Every QWidget operation (create / show / hide / move / repaint) MUST
# run on the Qt main thread. The visual loop runs from a background
# QThread (VoiceWorker / TextTurnWorker), so any direct overlay.method()
# call from there violates Qt's threading rules. With QtWebEngine in the
# same process this isn't just undefined-behaviour theory — Chromium's
# Chrome_UIThread invariant fires a FATAL Check and abort()s the WHOLE
# process. That's the crash we saw mid-visual-objective.
#
# Fix: a singleton QObject that lives on the main thread. Workers emit
# the `run` signal with a callable; Qt's queued-connection delivery
# guarantees the slot (and thus the callable) executes on the main
# thread. show_cursor / hide_cursor / set_position / etc. funnel through
# this so the worker thread never touches a QWidget directly.
class _MainThreadDispatcher(QObject):
    run = pyqtSignal(object)

    def __init__(self):
        super().__init__()
        # QueuedConnection forces delivery via the event loop of the
        # thread the receiver lives on (which is the main thread when
        # the dispatcher is constructed there).
        self.run.connect(self._execute, type=Qt.ConnectionType.QueuedConnection)

    @pyqtSlot(object)
    def _execute(self, fn):
        try:
            fn()
        except Exception as exc:
            print(f"[Cursor] dispatched call raised: {exc}")


_dispatcher: Optional[_MainThreadDispatcher] = None


def init_main_thread() -> None:
    """MUST be called from the Qt main thread once at app startup
    (shell.GWindow.__init__) before any worker calls into cursor.*.
    Creates the dispatcher and pre-builds the overlay so subsequent
    worker calls never have to construct a QWidget themselves."""
    global _dispatcher, _overlay
    if QApplication.instance() is None:
        return   # standalone / non-Qt context — nothing to do
    if _dispatcher is None:
        _dispatcher = _MainThreadDispatcher()
    if _overlay is None:
        _overlay = GCursorOverlay()


def _on_main(fn) -> None:
    """Schedule fn() to run on the Qt main thread. Fire-and-forget.
    Safe from any thread: same-thread calls run inline; cross-thread
    calls go through the dispatcher's queued signal."""
    if QApplication.instance() is None or threading.current_thread() is threading.main_thread():
        try:
            fn()
        except Exception as exc:
            print(f"[Cursor] direct call raised: {exc}")
        return
    if _dispatcher is None:
        # init_main_thread() wasn't called — fall back to direct call
        # (will probably violate Qt threading but at least doesn't hang).
        print("[Cursor] WARN: dispatcher not initialized; running on worker thread")
        try:
            fn()
        except Exception as exc:
            print(f"[Cursor] direct call raised: {exc}")
        return
    _dispatcher.run.emit(fn)


def _on_main_blocking(fn, timeout: float = 2.0):
    """Like _on_main but waits for the call to complete and returns its
    result. Use when the caller needs to know the overlay actually
    appeared / changed state before continuing."""
    if QApplication.instance() is None or threading.current_thread() is threading.main_thread():
        try:
            return fn()
        except Exception as exc:
            print(f"[Cursor] direct call raised: {exc}")
            return None
    if _dispatcher is None:
        print("[Cursor] WARN: dispatcher not initialized; blocking call falls back")
        try:
            return fn()
        except Exception:
            return None
    box: list = [None]
    done = threading.Event()
    def wrapper():
        try:
            box[0] = fn()
        except Exception as exc:
            print(f"[Cursor] blocking call raised: {exc}")
        finally:
            done.set()
    _dispatcher.run.emit(wrapper)
    done.wait(timeout)
    return box[0]


def _block_input(block: bool) -> bool:
    """Lock or unlock physical user input on Windows.
    Returns True if the OS call reported success. No-op on non-Windows.

    NOTE: Non-elevated processes on Win 7+ may have BlockInput silently
    refused (returns 0). The function still does the right thing and the
    rest of the safety chain still runs; the lock just won't actually
    take effect until G is run elevated (or via a service)."""
    if not _IS_WINDOWS:
        return False
    try:
        result = ctypes.windll.user32.BlockInput(ctypes.c_int(1 if block else 0))
        if block and result == 0:
            print("[Cursor] BlockInput refused — process likely not elevated; "
                  "G's actions still work but physical input is NOT locked")
        return bool(result)
    except Exception as exc:
        print(f"[Cursor] BlockInput({block}) error: {exc}")
        return False


def is_in_turn() -> bool:
    """True when G currently owns the cursor turn (input locked)."""
    with _turn_lock:
        return _turn_active


# ── Elevation (Windows UAC) ──────────────────────────────────
# BlockInput silently no-ops without admin privileges. Relaunch this
# process elevated via ShellExecuteW("runas", ...) so the input lock
# actually takes effect when G grabs a turn. Call this BEFORE any heavy
# init — the non-elevated copy exits immediately on a successful relaunch.
def ensure_elevated() -> bool:
    """If on Windows and not already admin, relaunch elevated via UAC.

    Returns:
      True  — already elevated (caller continues normally), OR a non-Windows
              host where elevation isn't a concept here.
      False — UAC was declined / relaunch failed. Caller should continue,
              but the BlockInput lock won't actually block physical input.

    NOTE: On a successful relaunch this calls sys.exit(0). The original
    non-elevated process terminates; the new elevated process re-runs
    main from scratch. So this MUST be called before any state that the
    fresh process can't reconstruct (open files, child processes, etc.)."""
    if not _IS_WINDOWS:
        return True
    try:
        if ctypes.windll.shell32.IsUserAnAdmin():
            return True
    except Exception as exc:
        print(f"[Elevation] IsUserAnAdmin error: {exc} — continuing as-is")
        return False

    try:
        script = os.path.abspath(sys.argv[0])
        rest   = " ".join(f'"{a}"' for a in sys.argv[1:])
        params = f'"{script}" {rest}'.strip()
        # lpDirectory = the script's folder, otherwise elevated processes
        # default to C:\Windows\System32 and relative paths break.
        cwd = os.path.dirname(script)
        # ShellExecuteW returns an HINSTANCE; values > 32 indicate success.
        result = ctypes.windll.shell32.ShellExecuteW(
            None, "runas", sys.executable, params, cwd, 1
        )
        if int(result) > 32:
            print("[Elevation] elevated copy launched — exiting non-elevated process")
            sys.exit(0)
        print(f"[Elevation] UAC declined or failed (ShellExecute={int(result)}) — "
              "continuing without admin; physical input lock unavailable")
        return False
    except SystemExit:
        raise
    except Exception as exc:
        print(f"[Elevation] relaunch error: {exc} — continuing as-is")
        return False


# ── Qt application helper ────────────────────────────────────
def _qt_app() -> QApplication:
    """Return the live QApplication, creating one if standalone."""
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    return app


# ── Permission check ─────────────────────────────────────────
def _allowed() -> bool:
    """No-op input actions when control isn't allowed."""
    if _abort_flag:
        return False
    try:
        from config import CONTROL_ENABLED
        if not CONTROL_ENABLED:
            return False
    except Exception:
        pass
    return _control_active


# ── Overlay widget ───────────────────────────────────────────
class GCursorOverlay(QWidget):
    """Frameless, transparent, click-through cursor overlay.

    Renders one of two PNG states ('normal' / 'click') at the cursor's
    screen position, using each state's own hotspot so the click point
    stays pinned across state changes. Falls back to a procedural cyan
    glow if either PNG is missing on disk."""

    FALLBACK_SIZE = 36   # bounding diameter for the procedural fallback

    def __init__(self):
        super().__init__()
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowTransparentForInput   # click-through
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)

        # QPixmap preserves PNG alpha. Missing files give a null pixmap;
        # paintEvent falls back to the procedural glow in that case.
        raw_normal = QPixmap(CURSOR_NORMAL_PATH)
        raw_click  = QPixmap(CURSOR_CLICK_PATH)
        if raw_normal.isNull():
            print(f"[Cursor] WARN normal cursor PNG not found at {CURSOR_NORMAL_PATH} — using fallback glow")
        if raw_click.isNull():
            print(f"[Cursor] WARN click cursor PNG not found at {CURSOR_CLICK_PATH}  — using fallback glow")

        # Scale both images + their hotspots together by CURSOR_SCALE so
        # the click point on the visible image still matches reality.
        self._pix_normal = self._scale_pixmap(raw_normal)
        self._pix_click  = self._scale_pixmap(raw_click)
        self._hotspot_normal = self._scale_hotspot(CURSOR_NORMAL_HOTSPOT)
        self._hotspot_click  = self._scale_hotspot(CURSOR_CLICK_HOTSPOT)

        self._state = "normal"
        self._last_x = 0.0    # remembered screen position of the hotspot
        self._last_y = 0.0    # so state changes can re-anchor it
        self._click_flash_timer: Optional[QTimer] = None

        self._resize_to_state()

    @staticmethod
    def _scale_pixmap(pix: QPixmap) -> QPixmap:
        if pix.isNull() or CURSOR_SCALE == 1.0:
            return pix
        new_w = max(1, int(pix.width() * CURSOR_SCALE))
        return pix.scaledToWidth(new_w, Qt.TransformationMode.SmoothTransformation)

    @staticmethod
    def _scale_hotspot(hs: tuple) -> tuple:
        return (int(hs[0] * CURSOR_SCALE), int(hs[1] * CURSOR_SCALE))

    # ── State helpers ───────────────────────────────────────
    def _current_pixmap(self) -> Optional[QPixmap]:
        pix = self._pix_click if self._state == "click" else self._pix_normal
        return pix if not pix.isNull() else None

    def _current_hotspot(self) -> tuple[int, int]:
        return self._hotspot_click if self._state == "click" else self._hotspot_normal

    def _resize_to_state(self) -> None:
        """Window box fits the current pixmap exactly (or the fallback diameter)."""
        pix = self._current_pixmap()
        if pix is not None:
            self.resize(pix.size())
        else:
            self.resize(self.FALLBACK_SIZE * 2, self.FALLBACK_SIZE * 2)

    # ── Painting ────────────────────────────────────────────
    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

        pix = self._current_pixmap()
        if pix is not None:
            # Pixmap drawn at the widget's top-left; window position is
            # offset by the state's hotspot in set_position().
            p.drawPixmap(0, 0, pix)
            return

        # Fallback: procedural cyan glow (used when PNG is missing).
        cx, cy = self.width() // 2, self.height() // 2
        radius = self.FALLBACK_SIZE // 2
        glow = QRadialGradient(cx, cy, radius * 2)
        glow.setColorAt(0.0, QColor(6, 182, 212, 200))
        glow.setColorAt(0.5, QColor(6, 182, 212, 70))
        glow.setColorAt(1.0, QColor(6, 182, 212, 0))
        p.setBrush(QBrush(glow))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(QPoint(cx, cy), radius * 2, radius * 2)
        p.setBrush(QBrush(QColor(6, 182, 212, 235)))
        p.drawEllipse(QPoint(cx, cy), int(radius * 0.55), int(radius * 0.55))

    # ── Position & state ────────────────────────────────────
    def set_position(self, x: float, y: float) -> None:
        """Place overlay so the active state's hotspot pixel lands at (x, y)
        in screen coordinates. Caches (x, y) so state changes can re-anchor."""
        hx, hy = self._current_hotspot()
        # If using the procedural fallback (no pixmap), center the window
        # on (x, y) instead of using a hotspot the user can't see.
        if self._current_pixmap() is None:
            self.move(int(x - self.width() / 2), int(y - self.height() / 2))
        else:
            self.move(int(x - hx), int(y - hy))
        self._last_x, self._last_y = x, y

    def set_cursor_state(self, state: str) -> None:
        """Switch visible cursor between 'normal' and 'click'. Window resizes
        to the new pixmap, then we re-anchor so the hotspot stays at the
        same on-screen coordinate as before — no visual jump."""
        if state not in ("normal", "click"):
            print(f"[Cursor] set_cursor_state: bad state {state!r}")
            return
        if state == self._state:
            return
        self._state = state
        self._resize_to_state()
        self.update()
        self.set_position(self._last_x, self._last_y)

    def flash_click(self, duration_ms: int = CLICK_FLASH_MS) -> None:
        """Briefly switch to the click cursor, then revert to normal.
        Triggered automatically by click_at / double_click_at."""
        if self._click_flash_timer is not None:
            try:
                self._click_flash_timer.stop()
            except Exception:
                pass
            self._click_flash_timer = None
        self.set_cursor_state("click")
        self._click_flash_timer = QTimer(self)
        self._click_flash_timer.setSingleShot(True)
        self._click_flash_timer.timeout.connect(
            lambda: self.set_cursor_state("normal")
        )
        self._click_flash_timer.start(int(duration_ms))


def _ensure_overlay() -> Optional[GCursorOverlay]:
    """Return the overlay singleton, creating it on the Qt main thread
    if it doesn't exist yet. init_main_thread() at app startup is the
    happy path — this function's main-thread-marshal fallback is just
    in case some code calls into cursor.* before init_main_thread()."""
    global _overlay
    if _overlay is not None:
        return _overlay
    if threading.current_thread() is threading.main_thread():
        _qt_app()
        _overlay = GCursorOverlay()
        return _overlay

    def _create():
        global _overlay
        _qt_app()
        if _overlay is None:
            _overlay = GCursorOverlay()
    _on_main_blocking(_create)
    return _overlay


# ── Easing ───────────────────────────────────────────────────
def _ease_out_cubic(t: float) -> float:
    return 1.0 - (1.0 - t) ** 3


# ── Public API ───────────────────────────────────────────────
def show_cursor() -> None:
    """Reveal the visible G-cursor and arm the input controller + ESC abort.
    The overlay touches QWidget — those calls are marshaled to the Qt
    main thread via the dispatcher; the flag updates can stay here."""
    global _control_active, _abort_flag

    def _impl():
        overlay = _ensure_overlay()
        if overlay is None:
            return
        sx, sy = pyautogui.position()
        overlay.set_position(sx, sy)
        overlay.show()
    _on_main_blocking(_impl)

    _control_active = True
    _abort_flag = False
    _start_esc_listener()


def hide_cursor() -> None:
    """Disarm and hide the overlay."""
    global _control_active

    def _impl():
        if _overlay is not None:
            _overlay.hide()
    _on_main(_impl)

    _control_active = False
    _stop_esc_listener()


# ── Turn model: G takes / releases the wheel ─────────────────
def g_turn_start(show_overlay: bool = True, block_input: bool = True) -> bool:
    """G takes control. Optionally locks physical user input, arms ESC
    abort + a runaway timeout (see _TURN_TIMEOUT_S). Returns True on
    success, False if denied (CONTROL_ENABLED off) or already in a turn.

    `show_overlay=False` skips the cyan Qt cursor overlay — used by the
    cua_engine path, which delegates the on-screen indicator to
    cua-driver's native agent-cursor overlay.

    `block_input=False` skips the BlockInput lock. CRITICAL for the
    cua-driver path: cua-driver injects input + swaps the foreground
    window from its OWN (daemon) process. When G is elevated, BlockInput
    actually engages and NULLS the foreground window (GetForegroundWindow
    -> 0), so cua-driver's SetForegroundWindow is denied and EVERY click/
    type aborts ("current foreground 0x0"). The legacy pyautogui path
    (same-process input) still passes block_input=True. ESC abort +
    timeout stay armed either way, so safety is preserved.
    """
    global _turn_active, _turn_timer

    with _turn_lock:
        if _turn_active:
            print("[Cursor] g_turn_start ignored — already in a turn")
            return False
        try:
            from config import CONTROL_ENABLED
            if not CONTROL_ENABLED:
                print("[Cursor] g_turn_start refused — CONTROL_ENABLED is off")
                return False
        except Exception:
            pass
        _turn_active = True

    # Order matters:
    #   1. Show + arm ESC FIRST so an immediate ESC can still abort even
    #      if BlockInput somehow hangs (it shouldn't, but defense in depth).
    #   2. Then lock physical input.
    #   3. Then arm the runaway timeout.
    if show_overlay:
        show_cursor()
    else:
        # ESC abort is normally armed inside show_cursor(); when the
        # overlay is skipped we still need the listener, so arm it
        # directly. Also reset abort flag like show_cursor() does.
        global _control_active, _abort_flag
        _control_active = True
        _abort_flag = False
        _start_esc_listener()
    if block_input:
        _block_input(True)
    else:
        print("[Cursor] BlockInput SKIPPED (cua-driver path — blocking "
              "input nulls the foreground + breaks its window swap)")
    _turn_timer = threading.Timer(_TURN_TIMEOUT_S, _on_turn_timeout)
    _turn_timer.daemon = True
    _turn_timer.start()
    print(f"[Cursor] G turn START (overlay={'on' if show_overlay else 'off'}) — "
          f"input locked, {_TURN_TIMEOUT_S:.0f}s timeout armed")
    return True


def _on_turn_timeout() -> None:
    """Auto-fired by threading.Timer if a turn runs >TIMEOUT seconds."""
    print(f"[Cursor] G turn auto-ended ({_TURN_TIMEOUT_S:.0f}s runaway timeout)")
    g_turn_end()


def g_turn_end() -> None:
    """G releases control. ALWAYS restores user input via try/finally —
    this is the #1 safety invariant: no matter what blows up above, the
    physical input lock MUST come off and the turn flag MUST clear."""
    global _turn_active, _turn_timer

    try:
        # Cancel the runaway timer first so it can't double-fire.
        if _turn_timer is not None:
            try:
                _turn_timer.cancel()
            except Exception:
                pass
            _turn_timer = None

        # Hide the cursor overlay on the Qt thread (safe cross-thread).
        if _overlay is not None:
            try:
                QTimer.singleShot(0, _overlay.hide)
            except Exception as exc:
                print(f"[Cursor] overlay hide error: {exc}")

        # Stop ESC listener — re-armed on the next g_turn_start.
        _stop_esc_listener()
    finally:
        # SAFETY INVARIANT: physical input restored no matter what.
        _block_input(False)
        with _turn_lock:
            _turn_active = False
        global _control_active
        _control_active = False
        print("[Cursor] G turn END — input restored")


def reset_abort() -> None:
    """Clear ESC abort flag — call before starting a new objective."""
    global _abort_flag
    _abort_flag = False


def request_abort() -> None:
    """Raise the abort flag — the visual engine's ESC watcher sees it on
    its next tick (~100ms) and cancels the running task. Used by the UI
    Stop button so the user can cut a long task short, same as pressing
    ESC."""
    global _abort_flag
    _abort_flag = True
    print("[Cursor] abort REQUESTED (Stop button / ESC)")


def force_clear() -> bool:
    """Force-release turn-lock + physical input even if g_turn_end()
    didn't run (orchestrator hang, exception inside the finally, etc.).

    Background: g_turn_start refuses with "already in a turn" when
    _turn_active is still True from a previous run that didn't clean
    up. The 300s runaway-timer is the only automatic recovery; force_
    clear() is the manual one. Brain calls this defensively at the
    top of every turn so a stuck flag from a vision-mode hang in a
    PRIOR turn can't poison the NEW turn (which usually isn't even
    using vision anymore — vision is disabled in the active path).

    Safe to call when no turn is in flight: idempotent, just clears
    state that's already clear. Returns True iff something was
    actually released. NEVER raises.
    """
    global _turn_active, _turn_timer, _control_active, _abort_flag
    was_active = False
    try:
        with _turn_lock:
            if _turn_active:
                was_active = True
                _turn_active = False
        if _turn_timer is not None:
            try:
                _turn_timer.cancel()
            except Exception:
                pass
            _turn_timer = None
        try:
            _block_input(False)
        except Exception as exc:
            print(f"[Cursor] force_clear: _block_input error: {exc}")
        try:
            _stop_esc_listener()
        except Exception:
            pass
        if _overlay is not None:
            try:
                QTimer.singleShot(0, _overlay.hide)
            except Exception:
                pass
        _control_active = False
        _abort_flag = False
        if was_active:
            print("[Cursor] force_clear — turn-lock was stuck, now released")
    except Exception as exc:
        print(f"[Cursor] force_clear errored: {exc}")
    return was_active


def move_cursor_to(x: int, y: int, duration: float = 0.6) -> bool:
    """Smoothly glide overlay AND real system cursor to (x, y) using
    ease-out cubic. Returns True if finished, False if aborted.

    The animation loop runs on whatever thread called us (typically a
    VoiceWorker/TextTurnWorker QThread). pyautogui.moveTo is plain Win32
    and is safe from any thread. The overlay.set_position call IS a
    QWidget op, so each frame's update is marshaled to the main thread
    via _on_main. No more QApplication.processEvents() from a worker —
    the main thread's existing event loop picks up the queued signal."""
    if not _allowed():
        return False
    overlay = _ensure_overlay()
    if overlay is None:
        return False
    sx, sy = pyautogui.position()
    fps = 60
    n_frames = max(1, int(duration * fps))
    frame_dt = 1.0 / fps

    for i in range(1, n_frames + 1):
        if _abort_flag:
            return False
        t = i / n_frames
        e = _ease_out_cubic(t)
        ix = sx + (x - sx) * e
        iy = sy + (y - sy) * e
        # Marshal the QWidget move to the main thread (fire-and-forget).
        _on_main(lambda ix=ix, iy=iy: overlay.set_position(ix, iy))
        try:
            pyautogui.moveTo(int(ix), int(iy), duration=0)
        except Exception as exc:
            print(f"[Cursor] moveTo error: {exc}")
            return False
        time.sleep(frame_dt)
    return True


def click_at(x: int, y: int) -> bool:
    if not _allowed():
        return False
    if not move_cursor_to(x, y):
        return False
    # Click-image flash is a QWidget op → marshal. The actual pyautogui
    # click is not Qt and runs inline.
    if _overlay is not None:
        _on_main(lambda: _overlay.flash_click())
    pyautogui.click()
    return True


def double_click_at(x: int, y: int) -> bool:
    if not _allowed():
        return False
    if not move_cursor_to(x, y):
        return False
    if _overlay is not None:
        _on_main(lambda: _overlay.flash_click())
    pyautogui.doubleClick()
    return True


def right_click_at(x: int, y: int) -> bool:
    """Glide to (x, y) then right-click. Used by UI-TARS context menus."""
    if not _allowed():
        return False
    if not move_cursor_to(x, y):
        return False
    if _overlay is not None:
        _on_main(lambda: _overlay.flash_click())
    pyautogui.rightClick()
    return True


def set_cursor_state(state: str) -> None:
    """Manual cursor-state switch ('normal' | 'click'). Safe from any
    thread — the QWidget mutation is marshaled to the main thread."""
    overlay = _ensure_overlay()
    if overlay is None:
        return
    _on_main(lambda: overlay.set_cursor_state(state))


def type_text(text: str) -> bool:
    if not _allowed():
        return False
    pyautogui.typewrite(text, interval=0.02)
    return True


def press_key(key: str) -> bool:
    if not _allowed():
        return False
    pyautogui.press(key)
    return True


def hotkey(*keys: str) -> bool:
    if not _allowed():
        return False
    pyautogui.hotkey(*keys)
    return True


def scroll(amount: int) -> bool:
    if not _allowed():
        return False
    pyautogui.scroll(int(amount))
    return True


# ── ESC abort listener ───────────────────────────────────────
def _on_abort():
    """ESC abort path. Sets the in-flight animation flag AND routes
    through g_turn_end so the physical input lock comes off immediately —
    NEVER leave the user with locked input."""
    global _abort_flag
    if _abort_flag:
        return
    _abort_flag = True
    print("[Cursor] ESC pressed — aborting all cursor activity")
    # g_turn_end() handles its own state — safe to call even if no turn
    # is active (it'll just no-op the BlockInput release on a clean lock).
    try:
        g_turn_end()
    except Exception as exc:
        print(f"[Cursor] g_turn_end during ESC abort errored: {exc}")
        # Last-resort: force input restore directly.
        _block_input(False)
    # Belt and suspenders: hide the overlay too if g_turn_end didn't.
    if _overlay is not None:
        QTimer.singleShot(0, _overlay.hide)


def _on_esc(key):
    if _kb is None:
        return
    if key == _kb.Key.esc:
        _on_abort()


def _start_esc_listener():
    global _esc_listener
    if _kb is None or _esc_listener is not None:
        return
    _esc_listener = _kb.Listener(on_press=_on_esc)
    _esc_listener.daemon = True
    _esc_listener.start()


def _stop_esc_listener():
    global _esc_listener
    if _esc_listener is None:
        return
    try:
        _esc_listener.stop()
    except Exception:
        pass
    _esc_listener = None


# ── Standalone demo ──────────────────────────────────────────
if __name__ == "__main__":
    # FIRST thing: try to relaunch elevated so BlockInput actually works.
    # If the user accepts UAC, this process exits and the new one re-runs.
    # If they decline, we continue and the lock silently no-ops.
    ensure_elevated()

    # Local override for the demo only — config.py is untouched on disk.
    import config
    config.CONTROL_ENABLED = True

    app = _qt_app()
    screen_geo = app.primaryScreen().geometry()
    cx, cy = screen_geo.center().x(), screen_geo.center().y()
    corner_x = screen_geo.right() - 120
    corner_y = screen_geo.top() + 120

    # Hard outer timeout: if the demo hasn't quit in 8 seconds for ANY
    # reason, force-end the turn (releasing input) and quit the app.
    # Belt-and-suspenders on top of the 60s runaway in g_turn_end.
    def _force_quit():
        print("[Demo] outer timeout — force quit")
        try:
            g_turn_end()
        except Exception:
            pass
        app.quit()
    QTimer.singleShot(8000, _force_quit)

    def demo():
        t0 = time.time()
        print("[Demo] start — input will lock for ~2s. ESC aborts.")
        if not g_turn_start():
            print("[Demo] turn refused")
            app.quit()
            return
        try:
            move_cursor_to(cx, cy, duration=0.5)
            click_at(cx, cy)
            move_cursor_to(corner_x, corner_y, duration=0.5)
        finally:
            # Guarantee input is restored no matter what blew up above.
            g_turn_end()
        elapsed = time.time() - t0
        print(f"[Demo] DONE in {elapsed:.1f}s — input restored, exiting")
        QTimer.singleShot(200, app.quit)

    QTimer.singleShot(400, demo)
    sys.exit(app.exec())
