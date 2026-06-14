"""
camera.py — Shared laptop camera stream.

One background thread keeps the camera open and continuously captures
frames to a latest-frame buffer. Both gesture_control.py and
camera_eye.py read from this shared buffer — no camera conflicts, no
duplicate captures, no open/close race conditions.

Usage:
    from camera import get_frame, start, stop, is_available

    start()           # start capture thread (idempotent)
    frame = get_frame()  # latest BGR frame (numpy array) or None
    stop()            # release camera
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Optional

_logger = logging.getLogger("camera")

# Default camera index. 0 = first/built-in laptop webcam.
# Override via environment: set PROJECT_G_CAMERA_INDEX=1 for external USB.
import os as _os
_DEFAULT_INDEX = int(_os.environ.get("PROJECT_G_CAMERA_INDEX", "0") or "0")


class _CameraStream:
    """Background thread that continuously reads frames from the webcam
    and stores the most recent one. Callers call get_frame() — they
    always see the freshest available frame with no blocking."""

    def __init__(self, index: int = 0) -> None:
        self._index = index
        self._cap = None
        self._frame = None
        self._frame_id: int = 0  # incremented each time a new frame is stored
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._available = False

    def start(self) -> bool:
        """Open the camera and launch the capture thread. Returns True
        if the camera was successfully opened. Idempotent."""
        if self._running:
            return self._available
        try:
            import cv2
        except ImportError:
            _logger.error("opencv-python not installed — run: pip install opencv-python")
            return False

        cap = cv2.VideoCapture(self._index)
        if not cap.isOpened():
            _logger.warning("Camera %d not available", self._index)
            return False

        # Set reasonable defaults — laptop cameras are usually 640x480 @ 30fps.
        # Higher resolution costs CPU; 640x480 is plenty for gesture detection.
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # minimize latency

        self._cap = cap
        self._running = True
        self._available = True
        self._thread = threading.Thread(target=self._loop, daemon=True,
                                         name="CameraStream")
        self._thread.start()
        _logger.info("Camera %d opened — capture thread started", self._index)
        return True

    def _loop(self) -> None:
        import cv2
        while self._running:
            if self._cap is None or not self._cap.isOpened():
                time.sleep(0.05)
                continue
            ret, frame = self._cap.read()
            if ret and frame is not None:
                with self._lock:
                    self._frame = frame
                    self._frame_id += 1
            else:
                # Transient read failure (USB glitch etc.) — wait briefly.
                time.sleep(0.033)

    def get_frame(self):
        """Return the most recent BGR frame, or None if not available."""
        with self._lock:
            return self._frame.copy() if self._frame is not None else None

    def get_frame_and_id(self):
        """Return (frame_copy, frame_id). frame_id increments on every new camera frame.
        Returns (None, 0) if no frame available yet."""
        with self._lock:
            if self._frame is None:
                return None, 0
            return self._frame.copy(), self._frame_id

    def is_available(self) -> bool:
        return self._available and self._running

    def stop(self) -> None:
        self._running = False
        self._available = False
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
        with self._lock:
            self._frame = None
        _logger.info("Camera %d released", self._index)


# ── Module-level singleton ───────────────────────────────────
_stream: Optional[_CameraStream] = None
_stream_lock = threading.Lock()


def start(camera_index: int = _DEFAULT_INDEX) -> bool:
    """Start the shared camera stream. Returns True if camera is available.
    Idempotent — calling multiple times is safe."""
    global _stream
    with _stream_lock:
        if _stream is not None and _stream.is_available():
            return True
        _stream = _CameraStream(camera_index)
        return _stream.start()


def stop() -> None:
    """Release the camera and stop the background thread."""
    global _stream
    with _stream_lock:
        if _stream is not None:
            _stream.stop()
            _stream = None


def get_frame():
    """Return the latest BGR frame (numpy array) or None.
    Automatically starts the stream on first call if not already running."""
    global _stream
    with _stream_lock:
        if _stream is None:
            _stream = _CameraStream(_DEFAULT_INDEX)
            _stream.start()
        s = _stream
    return s.get_frame() if s is not None else None


def is_available() -> bool:
    """True if the camera stream is running and producing frames."""
    with _stream_lock:
        return _stream is not None and _stream.is_available()


def get_frame_and_id():
    """Return (frame_copy, frame_id). frame_id is a counter that increments
    each time the camera captures a new frame — use it to skip duplicate frames."""
    global _stream
    with _stream_lock:
        if _stream is None:
            _stream = _CameraStream(_DEFAULT_INDEX)
            _stream.start()
        s = _stream
    return s.get_frame_and_id() if s is not None else (None, 0)
