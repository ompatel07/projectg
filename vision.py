"""
vision.py — Screen capture for Project G (PART 1 of vision spec).

Grabs a chosen monitor (or a region) via mss, returns PIL Images,
downscales to <=1280px wide so we don't blow a token budget when we
later send screenshots to gemini-2.5-pro.

Multi-monitor: mss exposes sct.monitors as a list — index 0 is the
combined virtual desktop, indices 1..N are individual physical screens.
We store the SOURCE monitor's origin (left, top, native width/height)
in module state so callers (control.py) can convert downscaled
element coords back into ABSOLUTE virtual-desktop coords for
pyautogui.moveTo. Without this offset clicks on screen 2/3 land on
screen 1 (or worse — somewhere off-screen).
"""

import sys
import time
from typing import Optional

import mss
from PIL import Image

_MAX_WIDTH = 1280

# Module cache.
_last_capture: Optional[Image.Image] = None
_last_capture_ts: float = 0.0
# Origin of the most recent capture's SOURCE monitor in virtual-desktop
# pixel coords. Used by callers to convert downscaled image coords back
# to absolute global coords for pyautogui.
_last_capture_origin: dict = {
    "index": 1, "left": 0, "top": 0, "width": 0, "height": 0,
}


# ── Helpers ──────────────────────────────────────────────────
def _downscale(img: Image.Image, max_w: int = _MAX_WIDTH) -> Image.Image:
    """Resize so width <= max_w, preserving aspect ratio. No-op if already small."""
    if img.width <= max_w:
        return img
    ratio = max_w / img.width
    new_size = (max_w, int(img.height * ratio))
    return img.resize(new_size, Image.LANCZOS)


def _mss_to_pil(grab) -> Image.Image:
    """Convert an mss ScreenShot (BGRA buffer) into a PIL RGB Image
    without going through the slower .rgb conversion."""
    return Image.frombytes("RGB", grab.size, grab.bgra, "raw", "BGRX")


# ── Public API ───────────────────────────────────────────────
def enumerate_monitors() -> list[dict]:
    """List physical monitors. Returns dicts with index/left/top/width/height.
    Index 0 is the virtual-desktop combined; 1..N are individual screens."""
    with mss.MSS() as sct:
        return [
            {"index": i, "left": m["left"], "top": m["top"],
             "width": m["width"], "height": m["height"]}
            for i, m in enumerate(sct.monitors)
        ]


def capture_screen(monitor: int = 1) -> Image.Image:
    """Grab a specific monitor and return a downscaled PIL Image.

    monitor=0 = combined virtual desktop (all screens stitched).
    monitor=1 = primary physical screen.
    monitor=2,3,... = additional screens.

    Caches the image + the source monitor's virtual-desktop origin so
    callers can later convert downscaled coords back to absolute coords
    via get_capture_origin()."""
    global _last_capture, _last_capture_ts, _last_capture_origin
    with mss.MSS() as sct:
        n = len(sct.monitors)
        # Default to primary if out of range. Index 0 (virtual desktop)
        # is also valid — coord origin will be (0,0) of the combined area.
        if monitor < 0 or monitor >= n:
            monitor = 1 if n > 1 else 0
        mon = sct.monitors[monitor]
        grab = sct.grab(mon)
        origin = {
            "index":  monitor,
            "left":   mon["left"],
            "top":    mon["top"],
            "width":  mon["width"],
            "height": mon["height"],
        }
    img = _downscale(_mss_to_pil(grab))
    _last_capture = img
    _last_capture_ts = time.time()
    _last_capture_origin = origin
    return img


def capture_region(x: int, y: int, w: int, h: int) -> Image.Image:
    """Grab an absolute-virtual-desktop pixel rectangle. Not cached."""
    with mss.MSS() as sct:
        grab = sct.grab({"left": int(x), "top": int(y),
                         "width": int(w), "height": int(h)})
    return _downscale(_mss_to_pil(grab))


def get_capture_origin() -> dict:
    """Return the source-monitor origin of the most recent capture.
    Fields: index, left, top, width, height (all virtual-desktop pixels)."""
    return dict(_last_capture_origin)


def get_focused_monitor_index() -> int:
    """Return the 1-based monitor index containing the focused window's
    centre. Falls back to 1 (primary) on any failure, non-Windows host,
    or when the focused window's centre doesn't lie inside any physical
    monitor."""
    if sys.platform != "win32":
        return 1
    try:
        import ctypes
        from ctypes import wintypes
        user32 = ctypes.windll.user32
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return 1
        rect = wintypes.RECT()
        if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
            return 1
        cx = (rect.left + rect.right) // 2
        cy = (rect.top + rect.bottom) // 2
        with mss.MSS() as sct:
            for i, m in enumerate(sct.monitors):
                if i == 0:
                    continue  # skip the combined virtual desktop
                if (m["left"] <= cx < m["left"] + m["width"] and
                        m["top"] <= cy < m["top"] + m["height"]):
                    return i
        return 1
    except Exception as exc:
        print(f"[Vision] focused-monitor lookup failed: {exc}")
        return 1


def save_capture(img: Image.Image, path: str) -> None:
    """Write a PIL image to disk. Format inferred from path extension."""
    img.save(path)


def last_capture():
    """Return (img, ts) — or (None, 0.0) if nothing has been captured yet."""
    return _last_capture, _last_capture_ts


# ── Standalone smoke test ────────────────────────────────────
if __name__ == "__main__":
    import os
    print("[Vision test] monitors:")
    for m in enumerate_monitors():
        kind = "virtual" if m["index"] == 0 else "physical"
        print(f"  {m['index']:>2}: {kind:8} left={m['left']:>5} top={m['top']:>5} "
              f"size={m['width']}x{m['height']}")
    print(f"[Vision test] focused monitor index: {get_focused_monitor_index()}")

    for mi in range(1, len(enumerate_monitors())):
        img = capture_screen(monitor=mi)
        out = os.path.join(os.path.dirname(__file__), f"_vision_test_m{mi}.png")
        save_capture(img, out)
        origin = get_capture_origin()
        print(f"[Vision test] monitor {mi}: image={img.size} "
              f"origin=(left={origin['left']}, top={origin['top']}, "
              f"native={origin['width']}x{origin['height']}) -> {out}")
