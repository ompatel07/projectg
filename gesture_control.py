"""
gesture_control.py — Hand gesture → PC mouse/keyboard control.

Uses the laptop's built-in camera + MediaPipe Hands to detect hand
gestures and translate them into real OS input events (cursor move,
click, scroll). No physical keyboard or mouse needed.

Requires:
    pip install mediapipe opencv-python

Gesture vocabulary:
    POINT    — index finger only extended → move cursor
               (fingertip position maps to screen coordinates)
    PINCH    — thumb tip close to index tip → left click
    SCROLL   — index + middle fingers extended → scroll
               (move hand up/down to scroll up/down)
    PALM     — all 4 fingers extended → pause gesture control
    FIST     — no fingers extended → idle (no action)

Cursor mapping:
    Relative (delta) movement — like a mouse. Each frame, the delta
    of the index fingertip's normalized position is scaled by _SENSITIVITY
    and applied to the screen cursor. An EMA smooths jitter before delta
    is computed. The cursor can reach any screen position regardless of
    where in the camera frame the hand is.

Turn lock:
    gesture_control checks cursor.is_in_turn() every frame and pauses
    all mouse actions during G's visual turns (when BlockInput is live).
    Gesture processing continues (no stutter) but mouse events are
    suppressed so gesture and G's UIA driver don't fight.

Public API:
    start()        — launch background thread, open camera
    stop()         — stop thread, close camera
    is_active()    — True when running
    enable()       — arm mouse control (default: armed on start)
    disable()      — disarm mouse control (processing continues, no events fired)
"""

from __future__ import annotations

import ctypes
import logging
import platform
import sys
import threading
import time
from typing import Optional

import camera  # shared camera stream

_logger = logging.getLogger("gesture_control")

_IS_WINDOWS = platform.system() == "win32" or sys.platform == "win32"

# ── Screen dimensions ─────────────────────────────────────────
def _screen_size() -> tuple[int, int]:
    if _IS_WINDOWS:
        try:
            u = ctypes.windll.user32
            return int(u.GetSystemMetrics(0)), int(u.GetSystemMetrics(1))
        except Exception:
            pass
    return 1920, 1080  # sensible fallback


_SCREEN_W, _SCREEN_H = _screen_size()

# ── Tunable constants ──────────────────────────────────────────
# Cursor smoothing: higher alpha = more responsive but jitterier.
# 0.25 feels smooth; 0.4 feels snappy. Tweak to taste.
# EMA weight for cursor OUTPUT smoothing. 0.70 = fast + smooth glide.
_ALPHA           = 0.70

# Cursor sensitivity: screen-pixel delta per unit of raw landmark delta.
# 5.0 means sweeping hand across ~20% of frame covers the full screen width.
_SENSITIVITY     = 5.0

# Dead zone on raw per-frame landmark delta. Filters MediaPipe jitter (~0.003–0.006).
_DEAD_ZONE       = 0.006

# Pinch threshold: NORMALIZED ratio of thumb-index distance to hand scale.
# Scale-invariant — works the same regardless of how far the hand is from camera.
# Ratio ~1.5 when fingers spread, ~0.15 when pinching. 0.40 = generous trigger.
_PINCH_THRESHOLD = 0.40

# How long after a click before another click fires (seconds).
_CLICK_COOLDOWN  = 0.25

# How long to hold the PALM gesture to toggle the pause state (seconds).
# Short holds don't accidentally pause.
_PALM_HOLD_S     = 0.80

# Minimum hand-y delta per frame to generate a scroll event.
# Smaller = more sensitive scrolling.
_SCROLL_THRESHOLD = 0.005

# Scroll speed multiplier. Higher = more notches per hand-unit.
_SCROLL_SPEED    = 8.0

# MediaPipe detection/tracking confidence levels. Higher = fewer false
# positives but slightly higher CPU. 0.6/0.5 is a good balance.
_DETECT_CONF     = 0.4
_TRACK_CONF      = 0.4

# How often to check if a G turn is active (seconds).
# We check every frame already; this is just a doc constant.
_TURN_POLL_S     = 0.016   # ~60fps


# ── Gesture names ──────────────────────────────────────────────
_G_IDLE   = "idle"
_G_POINT  = "point"    # cursor move
_G_PINCH  = "pinch"    # click
_G_SCROLL = "scroll"   # scroll
_G_PALM   = "palm"     # pause toggle


# ── Windows mouse input via ctypes ─────────────────────────────
# We use ctypes.windll.user32 directly instead of pyautogui so we
# control the exact flags and don't pull in pyautogui's 0.1s global
# pause. MOUSEEVENTF_* from WinUser.h:
_MOUSEEVENTF_MOVE       = 0x0001
_MOUSEEVENTF_LEFTDOWN   = 0x0002
_MOUSEEVENTF_LEFTUP     = 0x0004
_MOUSEEVENTF_RIGHTDOWN  = 0x0008
_MOUSEEVENTF_RIGHTUP    = 0x0010
_MOUSEEVENTF_WHEEL      = 0x0800
_MOUSEEVENTF_ABSOLUTE   = 0x8000


def _win_move(x: int, y: int) -> None:
    """Move OS cursor to absolute screen coordinates."""
    if _IS_WINDOWS:
        ctypes.windll.user32.SetCursorPos(x, y)


def _win_click() -> None:
    """Synthesize a left click at the current cursor position."""
    if not _IS_WINDOWS:
        return
    ctypes.windll.user32.mouse_event(_MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
    time.sleep(0.04)
    ctypes.windll.user32.mouse_event(_MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)


def _win_scroll(notches: int) -> None:
    """Scroll. Positive notches = up, negative = down. One notch = 120 units."""
    if not _IS_WINDOWS:
        return
    ctypes.windll.user32.mouse_event(_MOUSEEVENTF_WHEEL, 0, 0,
                                      ctypes.c_int(notches * 120).value, 0)


# ── Landmark helpers ───────────────────────────────────────────
def _finger_up(lm, tip_idx: int, pip_idx: int) -> bool:
    """True if the finger is extended (tip above PIP joint in y-axis).
    MediaPipe y=0 is top of frame, so tip.y < pip.y means extended."""
    return lm[tip_idx].y < lm[pip_idx].y


def _hand_scale(lm) -> float:
    """Wrist (0) → middle-finger MCP (9) distance — used to normalize pinch
    distance so the threshold is the same regardless of hand size or how far
    the hand is from the camera."""
    dx = lm[0].x - lm[9].x
    dy = lm[0].y - lm[9].y
    return max((dx * dx + dy * dy) ** 0.5, 0.01)


def _pinch_dist(lm) -> float:
    """Scale-invariant pinch ratio: thumb-tip to index-tip distance divided by
    wrist-to-middle-MCP distance. ~1.5 when fingers spread, ~0.15 when touching.
    Works the same whether the hand is close to or far from the camera."""
    dx = lm[4].x - lm[8].x
    dy = lm[4].y - lm[8].y
    raw = (dx * dx + dy * dy) ** 0.5
    return raw / _hand_scale(lm)


def _classify_gesture(lm) -> str:
    """Map MediaPipe hand landmarks to a gesture name.

    Simplified vocabulary — any visible hand moves the cursor,
    specific shapes trigger click/scroll. PALM pause removed to
    prevent accidental pausing.

    Landmark indices used:
        4  = THUMB_TIP,    8  = INDEX_TIP,  6  = INDEX_PIP
        12 = MIDDLE_TIP,   10 = MIDDLE_PIP
        16 = RING_TIP,     14 = RING_PIP
        20 = PINKY_TIP,    18 = PINKY_PIP
    """
    index_up  = _finger_up(lm, 8,  6)
    middle_up = _finger_up(lm, 12, 10)
    ring_up   = _finger_up(lm, 16, 14)
    pinky_up  = _finger_up(lm, 20, 18)
    pinch     = _pinch_dist(lm) < _PINCH_THRESHOLD

    # PINCH: thumb + index close → click (regardless of other fingers)
    if pinch:
        return _G_PINCH

    # SCROLL: exactly index + middle up, ring + pinky down → scroll
    if index_up and middle_up and not ring_up and not pinky_up:
        return _G_SCROLL

    # POINT: any hand with at least index up (open hand, pointing, palm — all move cursor)
    if index_up:
        return _G_POINT

    # FIST or no clear hand shape → idle
    return _G_IDLE


# ── Core engine ────────────────────────────────────────────────
class GestureEngine:
    """Background thread that reads camera frames, detects hand gestures
    via MediaPipe Hands, and translates them into OS mouse events.

    State machine per-frame:
        POINT  → smooth cursor to index fingertip's screen position
        PINCH  → left click (with cooldown to prevent rapid repeats)
        SCROLL → track vertical hand movement → scroll notches
        PALM   → if held for _PALM_HOLD_S, toggle paused state
        IDLE   → no action
    """

    def __init__(self) -> None:
        self._running   = False
        self._enabled   = True   # armed: True = fire mouse events
        self._paused    = False  # PALM-toggled pause
        self._thread: Optional[threading.Thread] = None

        # Screen cursor position (updated every frame via relative movement)
        self._sx: float = _SCREEN_W / 2
        self._sy: float = _SCREEN_H / 2

        # Click cooldown
        self._last_click: float = 0.0

        # Scroll state
        self._prev_scroll_y: Optional[float] = None

        # Palm hold timer (dead code — PALM gesture removed, kept for compat)
        self._palm_start: Optional[float] = None
        self._palm_toggled_this_hold: bool = False

        # Previous gesture for transition detection
        self._prev_gesture: str = _G_IDLE

        # Relative movement tracking: RAW landmark position from last frame.
        # None when no hand is visible — resets on hand-lost so re-appearance
        # doesn't cause a cursor jump.
        self._track_x: Optional[float] = None
        self._track_y: Optional[float] = None

        # Frame counter for throttled diagnostics (pinch distance log)
        self._dbg_frames: int = 0

        # LIVE_STREAM mode state (used by _on_live_result callback)
        self._ls_prev_found: bool = False
        self._ls_frame_count: int = 0
        self._ls_detect_count: int = 0
        self._last_ts_ms: int = 0  # ensures strictly-increasing timestamps

    # ── Turn-lock check ──────────────────────────────────────
    @staticmethod
    def _g_turn_active() -> bool:
        """True when G's visual engine has the wheel (BlockInput active).
        We suppress all mouse events during G turns so gesture control
        doesn't fight the cua_engine's UIA actions."""
        try:
            import cursor as _cur
            return _cur.is_in_turn()
        except Exception:
            return False

    # ── Mouse helpers (no-op when paused or during G turn) ───
    def _move(self, x: float, y: float) -> None:
        if not self._enabled or self._paused or self._g_turn_active():
            return
        _win_move(int(x), int(y))

    def _click(self) -> None:
        if not self._enabled:
            print("[Gesture] click blocked: gesture disabled", flush=True)
            return
        if self._paused:
            print("[Gesture] click blocked: paused", flush=True)
            return
        if self._g_turn_active():
            print("[Gesture] click blocked: G turn active", flush=True)
            return
        now = time.monotonic()
        remaining = _CLICK_COOLDOWN - (now - self._last_click)
        if remaining > 0:
            print(f"[Gesture] click blocked: cooldown {remaining:.2f}s", flush=True)
            return
        self._last_click = now
        _win_click()
        print(f"[Gesture] CLICK at ({int(self._sx)}, {int(self._sy)})", flush=True)

    def _scroll(self, notches: int) -> None:
        if not self._enabled or self._paused or self._g_turn_active():
            return
        _win_scroll(notches)

    # ── Per-frame processing ─────────────────────────────────
    def _process_frame(self, frame, hands_model) -> None:
        """Run MediaPipe on one frame and fire the appropriate action."""
        import cv2
        # Mirror: flip so gesture feels like a mirror (natural for most people)
        frame = cv2.flip(frame, 1)
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands_model.process(rgb)

        if not result.multi_hand_landmarks:
            # No hand visible — reset scroll state
            self._prev_scroll_y   = None
            self._palm_start      = None
            self._palm_toggled_this_hold = False
            self._prev_gesture    = _G_IDLE
            return

        # Use the first detected hand only
        lm      = result.multi_hand_landmarks[0].landmark
        gesture = _classify_gesture(lm)

        # ── PALM: hold to toggle pause ──────────────────
        if gesture == _G_PALM:
            now = time.monotonic()
            if self._palm_start is None:
                self._palm_start = now
                self._palm_toggled_this_hold = False
            elif (not self._palm_toggled_this_hold
                    and now - self._palm_start >= _PALM_HOLD_S):
                self._paused = not self._paused
                self._palm_toggled_this_hold = True
                state = "PAUSED" if self._paused else "RESUMED"
                print(f"[Gesture] gesture control {state} (palm hold)", flush=True)
        else:
            self._palm_start = None
            self._palm_toggled_this_hold = False

        if self._paused:
            self._prev_gesture = gesture
            return

        # Index fingertip normalized coords → screen coords
        tip_x = lm[8].x   # normalized 0-1
        tip_y = lm[8].y

        # EMA smoothing
        self._sx = _ALPHA * (tip_x * _SCREEN_W) + (1 - _ALPHA) * self._sx
        self._sy = _ALPHA * (tip_y * _SCREEN_H) + (1 - _ALPHA) * self._sy

        # ── POINT: move cursor ──────────────────────────
        if gesture == _G_POINT:
            self._move(self._sx, self._sy)
            self._prev_scroll_y = None

        # ── PINCH: click ────────────────────────────────
        elif gesture == _G_PINCH:
            self._move(self._sx, self._sy)
            # Fire click only on the FIRST frame of a new pinch
            if self._prev_gesture != _G_PINCH:
                self._click()
            self._prev_scroll_y = None

        # ── SCROLL: scroll up/down ───────────────────────
        elif gesture == _G_SCROLL:
            self._move(self._sx, self._sy)
            wrist_y = lm[0].y  # wrist y for stable vertical reference
            if self._prev_scroll_y is not None:
                delta = self._prev_scroll_y - wrist_y  # positive = hand moved up
                if abs(delta) > _SCROLL_THRESHOLD:
                    notches = int(delta * _SCROLL_SPEED)
                    if notches != 0:
                        self._scroll(notches)
            self._prev_scroll_y = wrist_y

        else:
            # IDLE or PALM — no mouse action
            self._prev_scroll_y = None

        self._prev_gesture = gesture

    # ── Main loop — LIVE_STREAM mode (non-blocking detect_async) ──
    def _run(self) -> None:
        try:
            import mediapipe as mp
            import cv2 as _cv2
            import numpy as _np
            from mediapipe.tasks import python as _mp_tasks
            from mediapipe.tasks.python import vision as _mp_vision
        except ImportError:
            _logger.error(
                "mediapipe not installed — run: pip install mediapipe\n"
                "[Gesture] gesture control disabled"
            )
            self._running = False
            return

        import os as _os
        _model_path = _os.path.join(
            _os.path.dirname(_os.path.abspath(__file__)),
            "hand_landmarker.task",
        )
        if not _os.path.exists(_model_path):
            _logger.error(
                "hand_landmarker.task not found at %s — gesture control disabled",
                _model_path,
            )
            self._running = False
            return

        if not camera.start():
            _logger.error("Camera not available — gesture control disabled")
            self._running = False
            return

        print("[Gesture] Starting — waiting for first camera frame...", flush=True)
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if camera.get_frame() is not None:
                break
            time.sleep(0.05)
        else:
            _logger.error("No camera frames after 2s — gesture control disabled")
            self._running = False
            return

        print("[Gesture] Camera ready. Gesture control ACTIVE (LIVE_STREAM mode).", flush=True)
        print("[Gesture] Gestures: POINT=cursor | PINCH=click | SCROLL(2-finger)=scroll", flush=True)

        _BaseOptions        = _mp_tasks.BaseOptions
        _HandLandmarker     = _mp_vision.HandLandmarker
        _HandLandmarkerOpts = _mp_vision.HandLandmarkerOptions
        _RunningMode        = _mp_vision.RunningMode

        # Callback is called from MediaPipe's internal thread when inference
        # is done. All gesture/cursor logic lives there so the feed loop
        # never blocks on inference.
        def _result_cb(result, _output_image, _ts_ms):
            try:
                self._on_live_result(result)
            except Exception as exc:
                import traceback as _tb
                print(f"[Gesture] callback error: {exc}", flush=True)
                _tb.print_exc()

        options = _HandLandmarkerOpts(
            base_options=_BaseOptions(model_asset_path=_model_path),
            running_mode=_RunningMode.LIVE_STREAM,
            num_hands=1,
            min_hand_detection_confidence=_DETECT_CONF,
            min_hand_presence_confidence=_TRACK_CONF,
            min_tracking_confidence=_TRACK_CONF,
            result_callback=_result_cb,
        )

        last_frame_id = 0
        with _HandLandmarker.create_from_options(options) as landmarker:
            while self._running:
                frame, fid = camera.get_frame_and_id()
                if frame is None:
                    time.sleep(0.005)
                    continue
                if fid == last_frame_id:
                    time.sleep(0.002)
                    continue
                last_frame_id = fid
                self._ls_frame_count += 1

                # Preprocess: flip, downscale, convert colour
                frame = _cv2.flip(frame, 1)
                frame = _cv2.resize(frame, (320, 240), interpolation=_cv2.INTER_LINEAR)
                rgb   = _cv2.cvtColor(frame, _cv2.COLOR_BGR2RGB)
                rgb   = _np.ascontiguousarray(rgb)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

                # Strictly-increasing timestamp (ms) required by LIVE_STREAM
                ts_ms = max(int(time.monotonic() * 1000), self._last_ts_ms + 1)
                self._last_ts_ms = ts_ms

                try:
                    landmarker.detect_async(mp_img, ts_ms)
                except Exception as exc:
                    print(f"[Gesture] detect_async error: {exc}", flush=True)

                if self._ls_frame_count % 90 == 0:
                    print(f"[Gesture] frames={self._ls_frame_count} "
                          f"detections={self._ls_detect_count} "
                          f"enabled={self._enabled}", flush=True)

        print("[Gesture] Gesture control stopped.", flush=True)

    def _on_live_result(self, result) -> None:
        """Gesture logic — runs on MediaPipe's callback thread (not the feed loop).
        Writing cursor state here is safe: only this thread touches _sx/_sy/_track_x/y."""
        if not result.hand_landmarks:
            if self._ls_prev_found:
                print("[Gesture] hand lost", flush=True)
            self._ls_prev_found      = False
            self._prev_scroll_y      = None
            self._palm_start         = None
            self._palm_toggled_this_hold = False
            self._prev_gesture       = _G_IDLE
            self._track_x            = None
            self._track_y            = None
            return

        if not self._ls_prev_found:
            print("[Gesture] *** HAND DETECTED — tracking active ***", flush=True)
        self._ls_prev_found = True
        self._ls_detect_count += 1

        lm      = result.hand_landmarks[0]
        gesture = _classify_gesture(lm)

        if gesture != self._prev_gesture:
            print(f"[Gesture] >> {gesture.upper()} "
                  f"(index={_finger_up(lm,8,6)} mid={_finger_up(lm,12,10)} "
                  f"ring={_finger_up(lm,16,14)} pinky={_finger_up(lm,20,18)} "
                  f"pinch={_pinch_dist(lm):.3f})", flush=True)

        # ── Relative cursor movement ────────────────────────
        raw_x = lm[8].x
        raw_y = lm[8].y

        if self._track_x is None:
            if _IS_WINDOWS:
                class _POINT(ctypes.Structure):
                    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]
                _pt = _POINT()
                ctypes.windll.user32.GetCursorPos(ctypes.byref(_pt))
                self._sx = float(_pt.x)
                self._sy = float(_pt.y)
            self._track_x = raw_x
            self._track_y = raw_y
            self._prev_gesture = gesture
            return

        dx = raw_x - self._track_x
        dy = raw_y - self._track_y
        self._track_x = raw_x
        self._track_y = raw_y

        if abs(dx) < _DEAD_ZONE: dx = 0.0
        if abs(dy) < _DEAD_ZONE: dy = 0.0

        target_x = max(0.0, min(float(_SCREEN_W), self._sx + dx * _SCREEN_W * _SENSITIVITY))
        target_y = max(0.0, min(float(_SCREEN_H), self._sy + dy * _SCREEN_H * _SENSITIVITY))
        self._sx = _ALPHA * target_x + (1.0 - _ALPHA) * self._sx
        self._sy = _ALPHA * target_y + (1.0 - _ALPHA) * self._sy

        self._dbg_frames += 1
        if self._dbg_frames % 60 == 0:
            print(f"[Gesture] pinch_dist={_pinch_dist(lm):.3f}  "
                  f"threshold={_PINCH_THRESHOLD}  gesture={gesture}", flush=True)

        # ── Actions ─────────────────────────────────────────
        if gesture == _G_POINT:
            self._move(self._sx, self._sy)
            if self._prev_gesture != _G_POINT:
                print(f"[Gesture] CURSOR MOVING ({int(self._sx)},{int(self._sy)})", flush=True)
            self._prev_scroll_y = None

        elif gesture == _G_PINCH:
            self._move(self._sx, self._sy)
            if self._prev_gesture != _G_PINCH:
                self._click()
            self._prev_scroll_y = None

        elif gesture == _G_SCROLL:
            self._move(self._sx, self._sy)
            wrist_y = lm[0].y
            if self._prev_scroll_y is not None:
                delta = self._prev_scroll_y - wrist_y
                if abs(delta) > _SCROLL_THRESHOLD:
                    notches = int(delta * _SCROLL_SPEED)
                    if notches != 0:
                        self._scroll(notches)
            self._prev_scroll_y = wrist_y

        else:
            self._prev_scroll_y = None

        self._prev_gesture = gesture

    def _process_frame_tasks(self, frame, landmarker, mp) -> bool:
        """Process one frame using the mediapipe 0.10+ Tasks API.
        Returns True if a hand was detected."""
        import cv2
        import numpy as _np
        frame = cv2.flip(frame, 1)
        # Downscale before MediaPipe — landmarks are normalized (0-1) so
        # smaller input doesn't affect accuracy, but cuts inference time 2-4×.
        frame = cv2.resize(frame, (320, 240), interpolation=cv2.INTER_LINEAR)
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb   = _np.ascontiguousarray(rgb)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = landmarker.detect(mp_img)

        if not result.hand_landmarks:
            self._prev_scroll_y              = None
            self._palm_start                 = None
            self._palm_toggled_this_hold     = False
            self._prev_gesture               = _G_IDLE
            self._track_x                    = None
            self._track_y                    = None
            return False

        # Wrap the Tasks landmark list so _classify_gesture (which
        # accesses lm[i].x / lm[i].y) works unchanged.
        lm      = result.hand_landmarks[0]  # list of NormalizedLandmark
        gesture = _classify_gesture(lm)

        # Log gesture transitions so user can see what pose is being read
        if gesture != self._prev_gesture:
            print(f"[Gesture] >> {gesture.upper()} detected "
                  f"(index={_finger_up(lm,8,6)} mid={_finger_up(lm,12,10)} "
                  f"ring={_finger_up(lm,16,14)} pinky={_finger_up(lm,20,18)} "
                  f"pinch={_pinch_dist(lm):.3f})", flush=True)

        # ── Relative (delta) cursor movement ───────────────────
        # Tracks RAW landmark position. Dead zone applied to raw delta.
        # EMA is applied to the OUTPUT cursor position — this gives a smooth
        # glide effect while keeping the tracker in sync with the actual hand.
        # When the hand is still (dx==0), the EMA target == current cursor,
        # so there is zero drift.
        raw_x = lm[8].x
        raw_y = lm[8].y

        if self._track_x is None:
            # First frame after hand appears: anchor to current OS cursor so
            # the cursor doesn't jump to screen center on first detection.
            if _IS_WINDOWS:
                class _POINT(ctypes.Structure):
                    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]
                _pt = _POINT()
                ctypes.windll.user32.GetCursorPos(ctypes.byref(_pt))
                self._sx = float(_pt.x)
                self._sy = float(_pt.y)
            self._track_x = raw_x
            self._track_y = raw_y
            self._prev_gesture = gesture
            return True

        # Raw delta — no EMA on input so the tracker stays accurate
        dx = raw_x - self._track_x
        dy = raw_y - self._track_y
        self._track_x = raw_x
        self._track_y = raw_y

        # Dead zone: suppress per-frame jitter (raw MediaPipe noise ~0.003–0.006)
        if abs(dx) < _DEAD_ZONE:
            dx = 0.0
        if abs(dy) < _DEAD_ZONE:
            dy = 0.0

        # Target cursor position from scaled delta
        target_x = max(0.0, min(float(_SCREEN_W), self._sx + dx * _SCREEN_W * _SENSITIVITY))
        target_y = max(0.0, min(float(_SCREEN_H), self._sy + dy * _SCREEN_H * _SENSITIVITY))

        # EMA on cursor OUTPUT: cursor glides smoothly toward target.
        # When dx/dy == 0: target == sx/sy → no change, no drift.
        self._sx = _ALPHA * target_x + (1 - _ALPHA) * self._sx
        self._sy = _ALPHA * target_y + (1 - _ALPHA) * self._sy

        # Throttled pinch-distance diagnostic (helps tune _PINCH_THRESHOLD)
        self._dbg_frames += 1
        if self._dbg_frames % 60 == 0:
            print(f"[Gesture] pinch_dist={_pinch_dist(lm):.3f}  "
                  f"threshold={_PINCH_THRESHOLD}  gesture={gesture}", flush=True)

        if gesture == _G_POINT:
            self._move(self._sx, self._sy)
            if self._prev_gesture != _G_POINT:
                print(f"[Gesture] CURSOR MOVING -> ({int(self._sx)}, {int(self._sy)})", flush=True)
            self._prev_scroll_y = None
        elif gesture == _G_PINCH:
            self._move(self._sx, self._sy)
            if self._prev_gesture != _G_PINCH:
                self._click()
            self._prev_scroll_y = None
        elif gesture == _G_SCROLL:
            self._move(self._sx, self._sy)
            wrist_y = lm[0].y
            if self._prev_scroll_y is not None:
                delta = self._prev_scroll_y - wrist_y
                if abs(delta) > _SCROLL_THRESHOLD:
                    notches = int(delta * _SCROLL_SPEED)
                    if notches != 0:
                        self._scroll(notches)
            self._prev_scroll_y = wrist_y
        else:
            self._prev_scroll_y = None

        self._prev_gesture = gesture
        return True

    # ── Public control ───────────────────────────────────────
    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run,
                                         daemon=True, name="GestureControl")
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def enable(self) -> None:
        """Arm mouse events (default state)."""
        self._enabled = True
        self._paused  = False
        print("[Gesture] enabled", flush=True)

    def disable(self) -> None:
        """Disarm mouse events (processing still runs, no events fired)."""
        self._enabled = False
        print("[Gesture] disabled", flush=True)

    def is_active(self) -> bool:
        return self._running

    def is_paused(self) -> bool:
        return self._paused

    def status(self) -> str:
        if not self._running:
            return "stopped"
        if self._paused:
            return "paused (open palm to resume)"
        if not self._enabled:
            return "disabled"
        return "active"


# ── Module-level singleton ─────────────────────────────────────
_engine: Optional[GestureEngine] = None
_lock = threading.Lock()


def start() -> None:
    """Start gesture control. No-op if already running.
    Starts the camera stream (via camera.py) and MediaPipe loop.
    Fails gracefully if mediapipe / opencv not installed."""
    global _engine
    with _lock:
        if _engine is not None and _engine.is_active():
            return
        _engine = GestureEngine()
        _engine.start()


def stop() -> None:
    """Stop gesture control and release camera."""
    global _engine
    with _lock:
        if _engine is not None:
            _engine.stop()
            _engine = None
    camera.stop()


def enable() -> None:
    """Arm mouse events (re-enable after disable())."""
    with _lock:
        if _engine is not None:
            _engine.enable()


def disable() -> None:
    """Disarm mouse events without stopping the engine."""
    with _lock:
        if _engine is not None:
            _engine.disable()


def is_active() -> bool:
    """True when the gesture engine thread is running."""
    with _lock:
        return _engine is not None and _engine.is_active()


def status() -> str:
    """Human-readable status string."""
    with _lock:
        if _engine is None:
            return "stopped"
        return _engine.status()
