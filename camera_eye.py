"""
camera_eye.py — G's visual eye via the laptop camera.

Captures a frame from the shared camera stream (camera.py) and returns
it encoded as base64 JPEG, ready to be passed to a multimodal LLM call.

Two use cases (both separate from gesture_control.py):
  1. G sees what's in front of the laptop — the user, an object, a
     physical screen, a document, whatever the camera points at.
  2. G takes a "snapshot" mid-task to understand physical context
     ("what am I holding?", "look at this form", "can you see my screen?")

This module is CAPTURE-ON-DEMAND only. No background loop. It reads
from the shared camera.py stream (which gesture_control also uses) —
no camera conflicts.

Public API:
    capture_b64(quality=85)  → base64 JPEG string | None
    capture_and_describe(prompt)  → spoken reply string
"""

from __future__ import annotations

import base64
import logging
from typing import Optional

import camera

_logger = logging.getLogger("camera_eye")


def capture_b64(quality: int = 85) -> Optional[str]:
    """Capture the latest frame from the laptop camera.

    Returns a base64-encoded JPEG string ready for LLM vision APIs,
    or None if the camera is unavailable.

    Args:
        quality: JPEG compression quality (1-100). 85 is a good balance
                 between file size and visual fidelity for LLM vision.
    """
    try:
        import cv2
    except ImportError:
        _logger.error("opencv-python not installed — pip install opencv-python")
        return None

    # Ensure camera stream is running (shared with gesture_control)
    if not camera.is_available():
        if not camera.start():
            _logger.warning("Camera not available for eye capture")
            return None

    frame = camera.get_frame()
    if frame is None:
        _logger.warning("No camera frame available yet")
        return None

    # Encode to JPEG
    ok, buf = cv2.imencode(
        ".jpg", frame,
        [cv2.IMWRITE_JPEG_QUALITY, int(quality)],
    )
    if not ok or buf is None:
        _logger.error("Failed to encode camera frame as JPEG")
        return None

    return base64.b64encode(buf.tobytes()).decode("utf-8")


def capture_and_describe(
    prompt: str = "Describe what you see in this image concisely.",
    quality: int = 85,
) -> str:
    """Capture a frame and ask the active LLM to describe it.
    Returns G's spoken reply, or an honest failure message.

    The LLM call uses the 'reason' role model (best vision capability).
    The image is passed as a base64 data-URL in the user message content.

    Note: this requires the active LLM backend to support vision
    (image inputs). OpenRouter with moonshotai/kimi-k2 supports this.
    """
    b64 = capture_b64(quality=quality)
    if b64 is None:
        return "Camera's not available right now."

    try:
        import llm_backends as _lb
        from openai_compat_llm import _get_client  # module-level cached client

        model    = _lb.role_model("reason") or _lb.role_model("default")
        base_url = _lb.active_base_url()
        api_key  = _lb.active_api_key()
        headers  = _lb.active_headers()

        if not api_key:
            return "No API key — can't do a vision call right now."

        from openai import OpenAI
        client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            default_headers=headers or None,
        )

        resp = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{b64}",
                            },
                        },
                        {
                            "type": "text",
                            "text": prompt,
                        },
                    ],
                }
            ],
            max_tokens=300,
            temperature=0.3,
        )
        text = (resp.choices[0].message.content or "").strip()
        return text if text else "I can see the frame but the model returned nothing."

    except Exception as exc:
        _logger.error("camera_eye LLM call failed: %s", exc)
        return ""
