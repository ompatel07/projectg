"""VisionControl — webcam gesture + gaze control layer for G.

JARVIS-mode flourish ON TOP of the existing voice + brain stack. Off
by default behind PROJECT_G_ENABLE_VISION_CONTROL (and a UI toggle);
mirrors voice.py's worker pattern so the system has ONE shape for
"continuous background thread that emits bridge events". When the
toggle is off the camera is never opened and MediaPipe is never
imported — zero idle cost, the rule the Cua daemon violated.

Architecture:
  - VisionWorker(QThread) — own thread. Opens the webcam via cv2,
    runs MediaPipe Hands (+ FaceMesh for ambient gaze) at ~18fps,
    converts landmark deltas into a small gesture vocabulary, and
    emits events on its sig_* signals.
  - shell.py wires sig_* -> bridge -> JS/orb/voice the same way it
    wires the VoiceWorker's sig_*.
  - Gestures issue COARSE commands. Cursor move is smoothed with
    exponential damping so the feel is magic, not raw-twitch.

Gesture vocabulary:
  - index point (others curled) -> cursor MOVE
  - thumb+index pinch (distance < threshold)  -> click / select
  - thumb+index pinch HELD ~550ms -> 'confirm' intent
  - two-finger index+middle, vertical drift -> SCROLL
  - open palm (>=4 fingers extended) -> SUMMON G ('summon' intent)
  - fist (<=1 finger extended) -> CANCEL ('cancel' intent)

Bridge intent routing (shell.py wires these):
  - 'summon' -> bridge.send_text_message("hey G") path (wakes orb,
                opens chat overlay). Mirrors voice wake.
  - 'cancel' -> bridge.set_mic_enabled(False) + emit interrupt;
                mirrors the orb's right-click mute.
  - 'confirm' (pinch-and-hold) -> vision_event {intent:'confirm'};
                brain wires later for "yes, do it" responses.

Performance:
  - Capture at the camera's native rate but PROCESS at ~18fps via
    a sleep-cap; mediapipe.Hands(model_complexity=0) is the lightest
    model.
  - Cursor smoothing: exponential moving average with alpha=0.35.
  - Gesture debounce: an event must persist N frames in a row
    (PERSIST_FRAMES) before it fires; kills flicker.
"""
from __future__ import annotations

import math
import os
import time
from typing import Any, Dict, Optional

from PyQt6.QtCore import QThread, pyqtSignal


# ── Tunables ───────────────────────────────────────────────────
TARGET_FPS         = 18
PERSIST_FRAMES     = 4       # ~220ms at 18fps — debounce gate
PINCH_THRESHOLD    = 0.08    # 2D normalised distance pinch detect

# ── Velocity-aware smoothing (1€-filter style) ──
# Instead of one fixed α, pick the smoothing constant from hand
# velocity each frame. Slow hand -> heavy smoothing (precision
# for fine targeting on a button); fast hand -> light smoothing
# (snappy for sweeping across monitors). This is the make-or-
# break feel knob — without it the cursor is either too laggy
# or too jittery, never both.
SMOOTH_ALPHA_SLOW = 0.15     # used when hand is barely moving
SMOOTH_ALPHA_FAST = 0.55     # used when hand is sweeping
# Velocity thresholds (per-frame Δ in normalised workspace).
# At 18fps, 0.002 ~ "barely moving"; 0.012 ~ "sweeping".
VEL_SLOW = 0.002
VEL_FAST = 0.012

OPEN_PALM_MIN_EXT  = 4
# Fist must be truly closed (zero fingers extended). Allowing
# n_ext=1 here collided with "index point with curled thumb" —
# the FIRE_FIST branch ran before the index-point branch could
# even check, so the cursor never moved.
FIST_MAX_EXT       = 0
CONFIRM_HOLD_FRAMES = 10     # ~550ms continuous pinch = 'confirm'
MAX_READ_FAILS     = 30
# Workspace -> screen mapping. Centre 60% of the camera frame is
# the control plane. Outside this band the cursor doesn't move —
# avoids edge twitch and matches what feels natural in hand demos.
WORK_REGION = (0.20, 0.20, 0.80, 0.80)   # left, top, right, bottom


class VisionWorker(QThread):
    """Sibling of VoiceWorker. Reads webcam, runs MediaPipe, emits
    gesture events on the bridge. Off by default — flip `enabled`
    to True (or set PROJECT_G_ENABLE_VISION_CONTROL=1) to activate.
    """

    # Signal shape mirrors voice.py — JSON strings for everything
    # the UI consumes, single primitives for state.
    sig_state = pyqtSignal(str)   # "off"|"starting"|"tracking"|"no_hand"|"error"
    sig_event = pyqtSignal(str)   # JSON gesture event
    sig_error = pyqtSignal(str)

    def __init__(self, bridge: Any = None) -> None:
        super().__init__()
        self._bridge = bridge
        self.running = True
        # External toggle — flipped from shell.py via the bridge
        # slot. When False, camera is NOT opened. When flipped
        # True->False we release the camera + MediaPipe on the
        # next loop tick (no work between ticks).
        self.enabled = False
        # Camera index. Persisted across restarts via
        # overlay_settings.json so the user picks their camera
        # once and never has to re-pick. Default 0 = system
        # default when no prior selection. Flipping the index
        # while tracking releases + reopens on the next tick.
        self._camera_index = self._load_persisted_camera_index()
        self._camera_index_changed = False
        # Deferred imports + opened resources (None until first
        # enable so import-time cost is zero on disabled launches)
        self._cv2: Any = None
        self._mp_hands: Any = None
        self._mp_face: Any = None
        self._hands_solution: Any = None
        self._face_solution: Any = None
        self._cap: Any = None
        # Smoothed cursor position (normalised 0..1 over screen)
        self._smooth_x: Optional[float] = None
        self._smooth_y: Optional[float] = None
        # Per-gesture frame counters for debounce
        self._pinch_frames = 0       # thumb+index pinch -> LEFT click
        self._pinch_mid_frames = 0   # thumb+middle pinch -> RIGHT click
        self._open_palm_frames = 0
        self._fist_frames = 0
        # Click debounce — fire ONE click on down-edge cross of the
        # PERSIST_FRAMES threshold, not a click every frame after.
        # Separate "armed" flags for left vs right so a held pinch
        # doesn't ratchet into a click every frame.
        self._click_armed = False
        self._right_click_armed = False
        # Most-recently fired gesture (so we don't double-fire
        # the same one across two frames in a row).
        self._last_fired_gesture: Optional[str] = None
        self._last_fired_at = 0.0
        # Throttle for cursor-move events (don't spam the bridge
        # every frame — emit every Nth)
        self._cursor_emit_count = 0
        # Last scroll-axis y for two-finger gesture
        self._last_scroll_y = 0.0
        # Virtual desktop bounds — spans ALL monitors so the user
        # can swirl across a 3-monitor setup. Origin (vx, vy) can
        # be NEGATIVE when a secondary monitor sits left/above the
        # primary; pyautogui.moveTo accepts negatives fine. Cached
        # after first lazy import; updated on demand if monitors
        # change (rare; rerun the toggle to refresh).
        self._vx: int = 0
        self._vy: int = 0
        self._vw: int = 0
        self._vh: int = 0
        # Auto-input backends (pyautogui for cursor + click +
        # scroll). Imported on first enable, not at module load.
        self._mouse_move: Optional[Any] = None
        self._mouse_click: Optional[Any] = None
        self._mouse_right_click: Optional[Any] = None
        self._mouse_scroll: Optional[Any] = None
        # Last raw input position (for velocity-aware smoothing)
        self._prev_raw_x: Optional[float] = None
        self._prev_raw_y: Optional[float] = None

    # ── Public toggle surface ────────────────────────────────
    def set_enabled(self, on: bool) -> None:
        """Called from the bridge (Settings toggle / env flag).
        Flipping ON triggers lazy MediaPipe + camera init on the
        worker thread (NOT in the caller). Flipping OFF releases
        the camera on the next loop tick."""
        on = bool(on)
        if on == self.enabled:
            return
        self.enabled = on
        if on:
            self.sig_state.emit("starting")
            print("[Vision] enable requested -> worker will lazy-init "
                  "MediaPipe + camera on next tick")
        else:
            print("[Vision] disable requested -> worker will release "
                  "camera + MediaPipe on next tick")

    def set_camera_index(self, idx: int) -> None:
        """Pick which webcam to use. 0 = system default. When the
        worker is currently tracking, the loop releases the open
        camera + reopens with the new index on the next tick — so
        the user can swap cameras live without toggling OFF first.
        Persists the choice to overlay_settings.json so next boot
        defaults to the same camera (avoids the user re-picking)."""
        try:
            idx = int(idx)
        except (TypeError, ValueError):
            return
        if idx == self._camera_index:
            return
        self._camera_index = idx
        self._camera_index_changed = True
        self._persist_camera_index(idx)
        print(f"[Vision] camera index set to {idx} -> "
              f"{'will reopen on next tick' if self._cap is not None else 'will use on next enable'}")

    def _load_persisted_camera_index(self) -> int:
        """Read the saved camera index from overlay_settings.json.
        Same file the orb uses for its persisted geometry. Default
        to 0 if missing / unreadable."""
        try:
            from pathlib import Path
            import json as _json
            p = Path(__file__).resolve().parent / "overlay_settings.json"
            if p.exists():
                d = _json.loads(p.read_text(encoding="utf-8"))
                return int((d.get("vision") or {}).get("camera_index", 0))
        except Exception as exc:
            print(f"[Vision] settings load failed: {exc!r}")
        return 0

    def _persist_camera_index(self, idx: int) -> None:
        """Write the camera index into overlay_settings.json under
        the 'vision' key (sibling of 'orb'). Failure is non-fatal —
        worst case the user re-picks the camera next boot."""
        try:
            from pathlib import Path
            import json as _json
            p = Path(__file__).resolve().parent / "overlay_settings.json"
            d: dict = {}
            if p.exists():
                try:
                    d = _json.loads(p.read_text(encoding="utf-8"))
                except Exception:
                    d = {}
            d.setdefault("vision", {})["camera_index"] = int(idx)
            p.write_text(_json.dumps(d, indent=2), encoding="utf-8")
        except Exception as exc:
            print(f"[Vision] settings save failed: {exc!r}")

    def stop(self) -> None:
        """Called by shell.py on app cleanup. Exits the loop +
        releases everything."""
        self.running = False

    # ── Lazy init / teardown ──────────────────────────────────
    def _ensure_imports(self) -> bool:
        if self._cv2 is not None and self._mp_hands is not None:
            return True
        try:
            import cv2
        except Exception as exc:
            self._emit_error(f"opencv-python missing: "
                             f"{exc.__class__.__name__}: {exc}. "
                             f"`pip install opencv-python`.")
            return False
        try:
            import mediapipe as mp
        except Exception as exc:
            self._emit_error(f"mediapipe missing: "
                             f"{exc.__class__.__name__}: {exc}. "
                             f"`pip install \"mediapipe==0.10.14\"`.")
            return False
        # mediapipe 0.10.15+ dropped the legacy `solutions` namespace
        # on the Windows wheel for Python 3.11 — `mp.solutions.hands`
        # raises AttributeError. The replacement is the Tasks API but
        # it's a bigger API surface change. Pin to 0.10.14 (last
        # version that ships solutions on this platform) for now.
        if not hasattr(mp, "solutions"):
            self._emit_error(
                f"mediapipe {getattr(mp, '__version__', '?')!s} on this "
                f"platform doesn't ship the legacy `solutions` API "
                f"(common on Windows wheels for 0.10.15+). Downgrade with "
                f"`pip install \"mediapipe==0.10.14\" --force-reinstall`."
            )
            return False
        self._cv2 = cv2
        self._mp_hands = mp.solutions.hands
        self._mp_face = mp.solutions.face_mesh
        try:
            import pyautogui
            # CRITICAL: turn off pyautogui's FAILSAFE. On a multi-
            # monitor virtual desktop with a negative-x origin
            # (secondary monitor to the LEFT of primary), the
            # boundary x=0 is a valid intermediate cursor position
            # — but it matches pyautogui's FAILSAFE_POINTS=[(0,0)],
            # so the cursor freezes the FIRST time it briefly lands
            # at (0, 0). Subsequent moveTo() calls raise
            # FailSafeException and silently fail. Our toggle is
            # the user's kill switch; we don't need pyautogui's.
            pyautogui.FAILSAFE = False
            self._mouse_click = pyautogui.click
            self._mouse_right_click = lambda: pyautogui.click(button="right")
            self._mouse_scroll = pyautogui.scroll
        except Exception as exc:
            self._emit_error(f"pyautogui unavailable: "
                             f"{exc.__class__.__name__}: {exc}")
            return False
        # Direct SetCursorPos via ctypes — bypasses pyautogui's
        # internal DPI awareness checks AND its failsafe entirely.
        # Works correctly across virtual desktops with negative
        # origins. pyautogui's moveTo() also routes here on Windows,
        # but with extra wrappers we don't need.
        try:
            import ctypes
            user32 = ctypes.windll.user32
            def _direct_move(x: int, y: int, duration: float = 0) -> None:
                user32.SetCursorPos(int(x), int(y))
            self._mouse_move = _direct_move
        except Exception as exc:
            print(f"[Vision] ctypes SetCursorPos unavailable, "
                  f"falling back to pyautogui.moveTo: {exc!r}")
            self._mouse_move = pyautogui.moveTo
        # ── Virtual desktop bounds (spans all monitors on Windows) ──
        # ctypes -> user32.GetSystemMetrics is the cleanest cross-
        # version path. Fallback to pyautogui's primary-only if
        # ctypes isn't available (non-Windows / hardened systems).
        try:
            import ctypes
            user32 = ctypes.windll.user32
            SM_XVIRTUALSCREEN  = 76
            SM_YVIRTUALSCREEN  = 77
            SM_CXVIRTUALSCREEN = 78
            SM_CYVIRTUALSCREEN = 79
            self._vx = user32.GetSystemMetrics(SM_XVIRTUALSCREEN)
            self._vy = user32.GetSystemMetrics(SM_YVIRTUALSCREEN)
            self._vw = user32.GetSystemMetrics(SM_CXVIRTUALSCREEN)
            self._vh = user32.GetSystemMetrics(SM_CYVIRTUALSCREEN)
            print(f"[Vision] virtual desktop: origin=({self._vx},{self._vy}) "
                  f"size={self._vw}x{self._vh} (spans all monitors)")
        except Exception as exc:
            print(f"[Vision] virtual desktop probe failed ({exc!r}); "
                  f"falling back to primary monitor only")
            pw, ph = pyautogui.size()
            self._vx, self._vy = 0, 0
            self._vw, self._vh = pw, ph
        return True

    def _open_camera(self) -> bool:
        if self._cap is not None:
            return True
        if not self._ensure_imports():
            return False
        try:
            cv2 = self._cv2
            idx = self._camera_index
            # Open strategy:
            #   1. Try CAP_DSHOW with 6s watchdog
            #   2a. If it HUNG (returned None) — STOP. The cv2
            #       thread still holds DirectShow; piling on a
            #       second open doubles the lockup. User must
            #       restart G.
            #   2b. If it returned fast but isOpened() = False
            #       (e.g. DroidCam Video reports "DSHOW backend
            #       generally available but can't be used to
            #       capture by index") — SAFE to try CAP_ANY; no
            #       hung thread to pile on. Some virtual cameras
            #       only work through Media Foundation, not DSHOW.
            cap = self._open_with_watchdog(idx, prefer_dshow=True,
                                            timeout_s=6.0)
            if cap is None:
                self._emit_error(
                    f"camera at index {idx} hung past 6s — "
                    f"likely the prior cv2 thread is still holding "
                    f"the DirectShow handle. Restart G to fully "
                    f"release it. If the camera is virtual "
                    f"(DroidCam/Snap/OBS/FineCam) make sure its "
                    f"source app is actively streaming."
                )
                return False
            if not cap.isOpened():
                # DSHOW returned fast but failed. Safe to try a
                # different backend (CAP_ANY lets cv2 pick MSMF /
                # MJPEG / etc.).
                print(f"[Vision] CAP_DSHOW failed cleanly for index "
                      f"{idx}, retrying with CAP_ANY")
                try:
                    cap.release()
                except Exception:
                    pass
                cap = self._open_with_watchdog(idx, prefer_dshow=False,
                                                timeout_s=6.0)
            if cap is None:
                self._emit_error(
                    f"camera at index {idx} CAP_ANY fallback also hung — "
                    f"restart G to release."
                )
                return False
            if not cap.isOpened():
                self._emit_error(
                    f"camera at index {idx} can't be opened by either "
                    f"DSHOW or CAP_ANY. Try a different camera from the "
                    f"dropdown. If virtual (DroidCam/Snap/OBS/FineCam), "
                    f"make sure its source is streaming."
                )
                try:
                    cap.release()
                except Exception:
                    pass
                return False
            # 640x480 is plenty for MediaPipe Hands; smaller frame
            # = lower CPU.
            cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self._cap = cap
        except Exception as exc:
            self._emit_error(f"camera open failed: "
                             f"{exc.__class__.__name__}: {exc}")
            return False
        try:
            self._hands_solution = self._mp_hands.Hands(
                model_complexity=0,              # lightest
                max_num_hands=1,
                min_detection_confidence=0.7,
                min_tracking_confidence=0.5,
            )
            self._face_solution = self._mp_face.FaceMesh(
                max_num_faces=1,
                refine_landmarks=False,
                min_detection_confidence=0.5,
            )
        except Exception as exc:
            self._emit_error(f"mediapipe init failed: "
                             f"{exc.__class__.__name__}: {exc}")
            self._release_camera()
            return False
        print(f"[Vision] camera + MediaPipe online "
              f"(screen={self._screen_w}x{self._screen_h})")
        return True

    def _open_with_watchdog(self, idx: int, prefer_dshow: bool,
                              timeout_s: float):
        """Wrap cv2.VideoCapture(idx, backend) in a sub-thread with a
        time-bounded join. Returns the opened VideoCapture, OR None
        if the open hung past the timeout. Virtual cameras (DroidCam
        Video without phone, OBS without OBS running, etc.) all
        block synchronously; this is the only way to bound their
        wait short of process kill."""
        import threading
        cv2 = self._cv2
        backend = cv2.CAP_DSHOW if prefer_dshow else cv2.CAP_ANY
        result: dict = {"cap": None, "done": False}
        def _open() -> None:
            try:
                result["cap"] = cv2.VideoCapture(idx, backend)
            except Exception as exc:
                print(f"[Vision] cv2.VideoCapture({idx}, "
                      f"{'DSHOW' if prefer_dshow else 'ANY'}) "
                      f"raised: {exc!r}")
            finally:
                result["done"] = True
        t = threading.Thread(target=_open, daemon=True,
                              name=f"vision-cap-open-{idx}")
        t.start()
        t.join(timeout=timeout_s)
        if not result["done"]:
            # Hung. The thread will keep running but we move on —
            # cv2 will eventually return and the cap will leak,
            # but a leaked-but-unused cv2 VideoCapture costs us
            # nothing (the OS reclaims it when the process exits).
            print(f"[Vision] camera open hung past {timeout_s}s "
                  f"for index {idx} backend={'DSHOW' if prefer_dshow else 'ANY'}")
            return None
        return result["cap"]

    def _release_camera(self) -> None:
        """Free camera + MediaPipe. Called on disable and on stop.
        Idempotent."""
        try:
            if self._hands_solution is not None:
                self._hands_solution.close()
        except Exception:
            pass
        try:
            if self._face_solution is not None:
                self._face_solution.close()
        except Exception:
            pass
        try:
            if self._cap is not None:
                self._cap.release()
        except Exception:
            pass
        self._hands_solution = None
        self._face_solution = None
        self._cap = None
        # Reset smoothing + debounce + velocity state so
        # re-enabling is fresh.
        self._smooth_x = None
        self._smooth_y = None
        self._prev_raw_x = None
        self._prev_raw_y = None
        self._pinch_frames = 0
        self._pinch_mid_frames = 0
        self._open_palm_frames = 0
        self._fist_frames = 0
        self._click_armed = False
        self._right_click_armed = False
        self._last_fired_gesture = None
        self._last_scroll_y = 0.0
        print("[Vision] camera + MediaPipe released")

    # ── Loop ──────────────────────────────────────────────────
    def run(self) -> None:
        frame_interval = 1.0 / TARGET_FPS
        consecutive_read_fails = 0
        last_tick = 0.0
        no_hand_emitted = False

        while self.running:
            # Disabled -> idle sleep + ensure camera released.
            if not self.enabled:
                if self._cap is not None:
                    self._release_camera()
                    try:
                        self.sig_state.emit("off")
                    except Exception:
                        pass
                time.sleep(0.15)
                continue

            # Camera index changed since the open -> reopen on
            # the new index so a live "swap webcam" works without
            # toggling OFF first.
            if self._camera_index_changed and self._cap is not None:
                print("[Vision] camera index changed -> reopening")
                self._release_camera()
                self._camera_index_changed = False

            # Enabled but camera not open -> lazy open.
            if self._cap is None:
                self._camera_index_changed = False
                if not self._open_camera():
                    try:
                        self.sig_state.emit("error")
                    except Exception:
                        pass
                    time.sleep(1.0)
                    continue
                no_hand_emitted = False

            # ── FPS cap ──
            now = time.time()
            since = now - last_tick
            if since < frame_interval:
                time.sleep(frame_interval - since)
            last_tick = time.time()

            try:
                ok, frame = self._cap.read()
            except Exception as exc:
                print(f"[Vision] cap.read() crash: {exc!r}")
                ok, frame = False, None
            if not ok or frame is None:
                consecutive_read_fails += 1
                if consecutive_read_fails > MAX_READ_FAILS:
                    print(f"[Vision] {MAX_READ_FAILS} read fails — "
                          f"reopening camera")
                    self._release_camera()
                    consecutive_read_fails = 0
                continue
            consecutive_read_fails = 0

            cv2 = self._cv2
            frame = cv2.flip(frame, 1)   # mirror — user's right = right
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False

            try:
                hand_results = self._hands_solution.process(rgb)
            except Exception as exc:
                print(f"[Vision] hands.process crash: {exc!r}")
                continue
            # FaceMesh runs but we only use it for a coarse gaze
            # signal in event payloads — no cursor control from gaze
            # in v1 (it's jittery; hands are the real control).
            try:
                face_results = self._face_solution.process(rgb)
            except Exception:
                face_results = None

            hand_lm = None
            if hand_results.multi_hand_landmarks:
                hand_lm = hand_results.multi_hand_landmarks[0]

            if hand_lm is None:
                if not no_hand_emitted:
                    try:
                        self.sig_state.emit("no_hand")
                    except Exception:
                        pass
                    no_hand_emitted = True
                # Hand vanished -> debounce counters reset so a
                # re-entering hand starts fresh.
                self._pinch_frames = 0
                self._open_palm_frames = 0
                self._fist_frames = 0
                self._click_armed = False
                continue

            no_hand_emitted = False
            try:
                self.sig_state.emit("tracking")
            except Exception:
                pass
            self._process_hand(hand_lm, face_results)

        # Loop exited (running set False) — final cleanup.
        self._release_camera()
        try:
            self.sig_state.emit("off")
        except Exception:
            pass
        print("[Vision] worker thread exiting")

    # ── Per-frame hand processing ────────────────────────────
    def _process_hand(self, hand_lm: Any, face_results: Any) -> None:
        # MediaPipe Hands landmark indices:
        #   0 wrist  4 thumb tip  8 index tip  12 middle tip
        #   16 ring tip  20 pinky tip
        # Per-finger PIP joint (for "is finger extended"):
        #   3 thumb_ip  6 index_pip  10 middle_pip  14 ring_pip  18 pinky_pip
        lm = hand_lm.landmark
        # Tips: 4=thumb, 8=index, 12=middle
        ix, iy = lm[8].x,  lm[8].y    # index tip
        tx, ty = lm[4].x,  lm[4].y    # thumb tip
        mx, my = lm[12].x, lm[12].y   # middle tip
        # Two distinct pinches:
        #   thumb+index  -> LEFT click
        #   thumb+middle -> RIGHT click
        # The non-firing distance must stay ABOVE threshold so a
        # close-finger ambiguous frame doesn't fire both.
        pinch_d_index  = math.hypot(ix - tx, iy - ty)
        pinch_d_middle = math.hypot(mx - tx, my - ty)

        # Finger-extended booleans.
        ext_thumb  = abs(lm[4].x - lm[3].x) > 0.05
        ext_index  = lm[8].y  < lm[6].y
        ext_middle = lm[12].y < lm[10].y
        ext_ring   = lm[16].y < lm[14].y
        ext_pinky  = lm[20].y < lm[18].y
        n_ext = sum([ext_thumb, ext_index, ext_middle,
                     ext_ring, ext_pinky])

        # ── Priority order ──
        # Open palm = unambiguous; check first so a 5-finger frame
        # isn't misread as "index point with stuff up".
        if n_ext >= OPEN_PALM_MIN_EXT:
            self._open_palm_frames += 1
            self._fist_frames = 0
            self._pinch_frames = 0
            self._click_armed = False
            if (self._open_palm_frames == PERSIST_FRAMES
                    and self._last_fired_gesture != "open_palm"):
                self._fire_gesture("open_palm", intent="summon",
                                    payload={"n_ext": n_ext})
            return

        if n_ext <= FIST_MAX_EXT:
            self._fist_frames += 1
            self._open_palm_frames = 0
            self._pinch_frames = 0
            self._click_armed = False
            if (self._fist_frames == PERSIST_FRAMES
                    and self._last_fired_gesture != "fist"):
                self._fire_gesture("fist", intent="cancel",
                                    payload={"n_ext": n_ext})
            return

        # Reset open-palm / fist counters since neither is active.
        self._open_palm_frames = 0
        self._fist_frames = 0

        # ── Right-click: middle EXTENDED + thumb touches it ──
        # Critical extra requirement: middle finger MUST be
        # extended. Without this, a curled middle finger sitting
        # naturally near a folded thumb (common in a typical
        # pointing pose) triggered right-click every frame and
        # short-circuited the cursor-move branch — the "nothing
        # happening" symptom. Now the user has to deliberately
        # stick the middle finger out and pinch the thumb to it,
        # which is a clear intentional signal.
        right_pinch = (
            ext_middle                                  # middle must be UP
            and pinch_d_middle < PINCH_THRESHOLD        # thumb touches it
            and pinch_d_index  >= PINCH_THRESHOLD * 1.5 # not a left pinch
        )
        if right_pinch:
            self._pinch_mid_frames += 1
            self._pinch_frames = 0
            self._click_armed = False
            if (self._pinch_mid_frames == PERSIST_FRAMES
                    and not self._right_click_armed):
                self._right_click_armed = True
                self._fire_right_click(mx, my, pinch_d_middle)
            return
        else:
            if self._pinch_mid_frames > 0:
                self._pinch_mid_frames = 0
                self._right_click_armed = False

        # ── Left-click: thumb+index pinch ──
        if pinch_d_index < PINCH_THRESHOLD:
            self._pinch_frames += 1
            if (self._pinch_frames == PERSIST_FRAMES
                    and not self._click_armed):
                self._click_armed = True
                self._fire_click(ix, iy, pinch_d_index)
            elif (self._pinch_frames == CONFIRM_HOLD_FRAMES
                    and self._last_fired_gesture != "confirm"):
                self._fire_gesture("confirm", intent="confirm",
                                    payload={"pinch_d": round(pinch_d_index, 3)})
            return
        else:
            if self._pinch_frames > 0:
                self._pinch_frames = 0
                self._click_armed = False

        # Two-finger swipe (index + middle extended) -> scroll.
        two_finger = (ext_index and ext_middle
                      and not ext_ring and not ext_pinky)
        if two_finger:
            self._maybe_scroll(lm)
            return

        # Index point (only index extended) -> move cursor.
        index_point = (ext_index and not ext_middle
                       and not ext_ring and not ext_pinky)
        if index_point:
            self._move_cursor(ix, iy)
            self._unrecognised_frames = 0
        else:
            # Hand visible but no recognised gesture — clear last_fired
            # so a subsequent re-entry of the same gesture refires.
            self._last_fired_gesture = None
            # Diagnostic log throttled to ~once per second so a stuck
            # state shows up clearly in the console without spam.
            self._unrecognised_frames = getattr(
                self, "_unrecognised_frames", 0) + 1
            if self._unrecognised_frames % TARGET_FPS == 1:
                print(f"[Vision/dbg] hand visible, no gesture matched. "
                      f"n_ext={n_ext} ext=[t{int(ext_thumb)} i{int(ext_index)} "
                      f"m{int(ext_middle)} r{int(ext_ring)} p{int(ext_pinky)}] "
                      f"pinch_d_im={pinch_d_index:.3f} "
                      f"pinch_d_mm={pinch_d_middle:.3f}")

    # ── Cursor smoothing + movement ──────────────────────────
    def _move_cursor(self, ix: float, iy: float) -> None:
        wl, wt, wr, wb = WORK_REGION
        if ix < wl or ix > wr or iy < wt or iy > wb:
            return
        nx = (ix - wl) / (wr - wl)
        ny = (iy - wt) / (wb - wt)
        # ── Velocity-aware α ──
        # Slow hand -> heavy smoothing (precision for tiny
        # corrections on a button); fast hand -> light smoothing
        # (snappy sweep across the 3-monitor virtual desktop).
        # The lerp between the two thresholds gives a smooth
        # blend rather than a hard transition the user can feel.
        if self._prev_raw_x is None:
            vel = 0.0
        else:
            vel = math.hypot(nx - self._prev_raw_x, ny - self._prev_raw_y)
        self._prev_raw_x, self._prev_raw_y = nx, ny
        if vel <= VEL_SLOW:
            alpha = SMOOTH_ALPHA_SLOW
        elif vel >= VEL_FAST:
            alpha = SMOOTH_ALPHA_FAST
        else:
            # Linear blend through the transition band.
            t = (vel - VEL_SLOW) / (VEL_FAST - VEL_SLOW)
            alpha = (SMOOTH_ALPHA_SLOW
                     + (SMOOTH_ALPHA_FAST - SMOOTH_ALPHA_SLOW) * t)

        if self._smooth_x is None:
            self._smooth_x, self._smooth_y = nx, ny
        else:
            self._smooth_x = alpha * nx + (1 - alpha) * self._smooth_x
            self._smooth_y = alpha * ny + (1 - alpha) * self._smooth_y
        if not self._vw or not self._vh:
            return
        # ── Map to virtual desktop ──
        # _vx, _vy may be negative when secondary monitors sit to
        # the left/above the primary. pyautogui.moveTo handles
        # negatives fine — fail-safe only fires when STOPPED at
        # (0, 0), not when sweeping through it.
        px = self._vx + int(self._smooth_x * self._vw)
        py = self._vy + int(self._smooth_y * self._vh)
        try:
            # duration=0 = single set_pos. We've already smoothed
            # in EMA; pyautogui's own interpolation would just add
            # latency on top.
            self._mouse_move(px, py, duration=0)
        except Exception as exc:
            print(f"[Vision] mouse move failed: {exc!r}")
        # Throttled HUD event — every 5th processed frame so the
        # orb can flash a "tracking active" pulse without flooding.
        # Also serves as a diagnostic log: when this stops printing,
        # the cursor-move branch is no longer being reached.
        self._cursor_emit_count += 1
        if self._cursor_emit_count % 18 == 0:   # ~1Hz
            print(f"[Vision/cursor] -> ({px}, {py})  "
                  f"vw={self._vw} vh={self._vh} "
                  f"smooth=({self._smooth_x:.2f}, {self._smooth_y:.2f})")
        if self._cursor_emit_count % 5 == 0:
            self._emit_event(gesture="cursor_move",
                              x=round(self._smooth_x, 3),
                              y=round(self._smooth_y, 3))

    def _maybe_scroll(self, lm: Any) -> None:
        y = lm[8].y
        if self._last_scroll_y == 0.0:
            self._last_scroll_y = y
            return
        dy = y - self._last_scroll_y
        if abs(dy) < 0.02:
            return
        # Up gesture (hand moves up -> y decreases) = scroll UP.
        # pyautogui.scroll: positive = up, negative = down.
        clicks = int(-dy * 18)
        if clicks == 0:
            return
        try:
            self._mouse_scroll(clicks)
        except Exception as exc:
            print(f"[Vision] scroll failed: {exc!r}")
        self._last_scroll_y = y
        self._emit_event(gesture="scroll", dy=round(dy, 3), clicks=clicks)

    def _fire_click(self, ix: float, iy: float, pinch_d: float) -> None:
        try:
            self._mouse_click()
        except Exception as exc:
            print(f"[Vision] click failed: {exc!r}")
            return
        self._fire_gesture("pinch_click", intent="click",
                            payload={"pinch_d": round(pinch_d, 3)})

    def _fire_right_click(self, mx: float, my: float, pinch_d: float) -> None:
        try:
            self._mouse_right_click()
        except Exception as exc:
            print(f"[Vision] right-click failed: {exc!r}")
            return
        self._fire_gesture("pinch_right_click", intent="right_click",
                            payload={"pinch_d": round(pinch_d, 3)})

    # ── Event emission ───────────────────────────────────────
    def _fire_gesture(self, gesture: str, intent: Optional[str] = None,
                       payload: Optional[Dict[str, Any]] = None) -> None:
        self._last_fired_gesture = gesture
        self._last_fired_at = time.time()
        ev: Dict[str, Any] = {"gesture": gesture}
        if intent:
            ev["intent"] = intent
        if payload:
            ev.update(payload)
        self._emit_event(**ev)
        print(f"[Vision] gesture fired: {gesture}"
              f"{f' intent={intent}' if intent else ''}")

    def _emit_event(self, **kwargs: Any) -> None:
        import json as _json
        try:
            self.sig_event.emit(_json.dumps(kwargs))
        except Exception as exc:
            print(f"[Vision] emit failed: {exc!r}")

    def _emit_error(self, msg: str) -> None:
        print(f"[Vision/ERR] {msg}")
        try:
            self.sig_error.emit(msg)
            self.sig_state.emit("error")
        except Exception:
            pass


# ── Module-level helpers ───────────────────────────────────────
def env_enabled() -> bool:
    """True iff PROJECT_G_ENABLE_VISION_CONTROL is set to '1'.
    Used by shell.py at startup to decide whether to auto-enable
    on launch. The UI toggle can flip it at runtime regardless."""
    return (os.environ.get("PROJECT_G_ENABLE_VISION_CONTROL")
            or "").strip() == "1"


def list_cameras(max_probe: int = 8) -> list:
    """Enumerate webcams by REAL frame-delivery probe.

    The earlier version trusted pygrabber's enumeration order to
    match cv2's internal index order — they DON'T match on
    machines with several virtual cameras (DroidCam, OBS, Snap,
    FineCam) stacked together. Result: dropdown labels mapped to
    the wrong cv2 indices and the user picked names that opened
    different cameras entirely.

    New approach — TRUTHFUL labels:
      For each cv2 index 0..max_probe-1:
        a. Open with CAP_DSHOW (1.5s watchdog)
        b. Try ONE frame read (proves the device is actually live,
           not just enumerated)
        c. If both pass -> add to the list as "Camera N" with the
           ACTUAL cv2 index
      pygrabber names are looked up AFTER the probe and used as
      a HINT when the counts match, but cv2 index is always the
      source of truth for the dropdown value.

    Result: the dropdown only lists cameras that REALLY work on
    cv2, and picking one opens THAT camera. Slower (~1.5s per
    index probe), but correct.
    """
    import threading
    try:
        import cv2
    except Exception:
        return []

    def _probe_one(idx: int) -> bool:
        """Open + read a frame in a sub-thread with a 1.5s
        watchdog. Returns True only if the camera ACTUALLY
        delivered a frame. Hung opens return False."""
        result = {"ok": False, "done": False}
        def _go():
            cap = None
            try:
                cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
                if cap.isOpened():
                    ok, frame = cap.read()
                    if ok and frame is not None and frame.size > 0:
                        result["ok"] = True
            except Exception:
                pass
            finally:
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:
                        pass
                result["done"] = True
        t = threading.Thread(target=_go, daemon=True,
                              name=f"vision-probe-{idx}")
        t.start()
        t.join(timeout=1.5)
        return result["ok"]

    # Optional friendly names from pygrabber. Used only when
    # the count matches the probe count; otherwise we'd be
    # guessing.
    pygrabber_names = []
    try:
        from pygrabber.dshow_graph import FilterGraph
        pygrabber_names = FilterGraph().get_input_devices()
    except Exception:
        pass

    found = []
    for i in range(max_probe):
        if _probe_one(i):
            found.append(i)
    if not found:
        return []

    # Naming: when pygrabber gave us EXACTLY the same number of
    # devices we found by probe, pair them by order (assumes the
    # OS-level DirectShow enumeration is consistent — usually
    # true). Otherwise fall back to numeric labels.
    if pygrabber_names and len(pygrabber_names) == len(found):
        return [{"index": cv2_idx, "name": pygrabber_names[k]}
                for k, cv2_idx in enumerate(found)]
    # Best-effort hybrid: use pygrabber name if available at the
    # same position, fall back to "Camera N" otherwise.
    return [
        {"index": cv2_idx,
         "name": (pygrabber_names[k]
                  if pygrabber_names and k < len(pygrabber_names)
                  else f"Camera {cv2_idx}")}
        for k, cv2_idx in enumerate(found)
    ]
