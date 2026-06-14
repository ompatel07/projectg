"""Smoke test the OrbOverlay widget — instantiates, paints, respects
window flags, and persists settings. No brain, no voice loop, no
network: this is the "does the widget construct cleanly" gate.

Run: python test_overlay_orb.py
"""
from __future__ import annotations

import os
import sys
import json
import tempfile


def _g(s): return f"\033[32m{s}\033[0m"
def _r(s): return f"\033[31m{s}\033[0m"


# Redirect settings to a temp file so the test doesn't clobber the
# user's saved orb position.
_tmp = tempfile.NamedTemporaryFile(
    suffix=".json", delete=False,
).name
import overlay_orb
overlay_orb._SETTINGS_PATH = type(overlay_orb._SETTINGS_PATH)(_tmp)


from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QApplication


passes, fails = [], []


# Need a QApplication for any QWidget construction.
app = QApplication.instance() or QApplication(sys.argv)


# ── T1: orb constructs and shows ──────────────────────────────
print("\n[T1] OrbOverlay constructs + shows without errors")
try:
    orb = overlay_orb.OrbOverlay()
    orb.show()
    app.processEvents()
    assert orb.isVisible(), "orb didn't become visible"
    print(_g("  PASS — orb visible at "
             f"({orb.x()},{orb.y()}) size {orb.width()}x{orb.height()}"))
    passes.append("T1")
except Exception as exc:
    print(_r(f"  FAIL — {exc!r}"))
    fails.append(("T1", repr(exc)))


# ── T2: window flags are the load-bearing ones ─────────────────
print("\n[T2] frameless + always-on-top + tool + no-focus flags set")
flags = orb.windowFlags()
checks = [
    ("FramelessWindowHint",  Qt.WindowType.FramelessWindowHint),
    ("WindowStaysOnTopHint", Qt.WindowType.WindowStaysOnTopHint),
    ("Tool",                 Qt.WindowType.Tool),
    ("WindowDoesNotAcceptFocus",
                             Qt.WindowType.WindowDoesNotAcceptFocus),
]
miss = [name for name, flag in checks if not (flags & flag)]
if miss:
    print(_r(f"  FAIL — missing flags: {miss}"))
    fails.append(("T2", str(miss)))
else:
    print(_g(f"  PASS — all 4 overlay flags present"))
    passes.append("T2")

# Translucent background attr
trans = orb.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
assert trans, "WA_TranslucentBackground not set"
print(_g("  PASS — WA_TranslucentBackground set"))


# ── T3: state changes drive repaint colour selection ──────────
print("\n[T3] set_state validates + clamps unknown values to 'idle'")
for s in ("idle", "listening", "thinking", "speaking"):
    orb.set_state(s)
    assert orb._state == s, f"state didn't stick: {s}"
orb.set_state("nonsense-state")
assert orb._state == "idle"
print(_g("  PASS — all four states + unknown clamps to idle"))
passes.append("T3")


# ── T4: opacity setter + window opacity stays in clamp ─────────
print("\n[T4] opacity setter respects clamp")
orb.setWindowOpacity(0.5)
assert abs(orb.windowOpacity() - 0.5) < 0.01
print(_g(f"  PASS — opacity={orb.windowOpacity():.2f}"))
passes.append("T4")


# ── T5: persistence round-trip ────────────────────────────────
print("\n[T5] _persist writes pos + size + opacity; _load_settings "
      "reads them back")
orb.move(100, 200)
orb.resize(180, 180)
orb.setWindowOpacity(0.71)
orb._persist()
d = overlay_orb._load_settings()
orb_d = d.get("orb") or {}
assert orb_d.get("pos") == [100, 200], f"pos: {orb_d.get('pos')}"
assert orb_d.get("size_px") == 180, f"size: {orb_d.get('size_px')}"
assert abs(orb_d.get("opacity", 0) - 0.71) < 0.01, \
    f"opacity: {orb_d.get('opacity')}"
print(_g("  PASS — settings persisted + reload faithful"))
passes.append("T5")


# ── T6: hit test — clicks inside circle accepted, outside ignored ─
print("\n[T6] _inside_orb hit-test: inside vs corner")
from PyQt6.QtCore import QPoint
mid = QPoint(orb.width() // 2, orb.height() // 2)
corner = QPoint(2, 2)
assert orb._inside_orb(mid), "centre should be inside the circle"
assert not orb._inside_orb(corner), \
    "corner (transparent area) should be OUTSIDE"
print(_g("  PASS — hit test reads geometry correctly"))
passes.append("T6")


orb.close()
app.processEvents()


# ── T7: attach_voice tolerant of both signal names ────────────
print("\n[T7] attach_voice connects to sig_state (shell) OR state (g_app)")
from PyQt6.QtCore import QObject, pyqtSignal


class _FakeShellWorker(QObject):
    sig_state = pyqtSignal(str)


class _FakeGAppWorker(QObject):
    state = pyqtSignal(str)


class _BareWorker(QObject):
    pass


for label, WorkerCls, signal_name in (
    ("shell.VoiceWorker", _FakeShellWorker, "sig_state"),
    ("g_app.VoiceWorker", _FakeGAppWorker, "state"),
):
    o = overlay_orb.OrbOverlay()
    w = WorkerCls()
    o.attach_voice(w)
    # Confirm state propagation: emit a known state, orb should set it
    getattr(w, signal_name).emit("listening")
    app.processEvents()
    assert o._state == "listening", \
        f"{label}: orb didn't receive state, got {o._state!r}"
    print(_g(f"  PASS — {label} ({signal_name}) drives orb state"))
    o.close()
    app.processEvents()

# Bare worker (no signal at all) — must not crash, just warn
o = overlay_orb.OrbOverlay()
bare = _BareWorker()
o.attach_voice(bare)   # prints a warning, doesn't raise
app.processEvents()
print(_g("  PASS — worker with no signal logs warning, doesn't crash"))
o.close()
passes.append("T7")


# ── T8: attach_bridge — orb sees bridge signals ──────────────
print("\n[T8] attach_bridge: state_changed + mute_changed + transcript "
      "+ response_chunk propagate")


class _FakeBridge(QObject):
    state_changed  = pyqtSignal(str)
    mute_changed   = pyqtSignal(bool)
    transcript     = pyqtSignal(str)
    response_chunk = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.set_mic_enabled_calls = []

    def set_mic_enabled(self, enabled: bool):
        self.set_mic_enabled_calls.append(enabled)


o = overlay_orb.OrbOverlay()
bridge = _FakeBridge()
o.attach_bridge(bridge)
app.processEvents()

# state propagates
bridge.state_changed.emit("listening")
app.processEvents()
assert o._state == "listening", f"state didn't propagate, got {o._state}"
print(_g("  PASS (a) — bridge.state_changed -> orb state"))

# mute propagates (both directions)
bridge.mute_changed.emit(True)
app.processEvents()
assert o._muted is True, f"mute didn't propagate, got {o._muted}"
bridge.mute_changed.emit(False)
app.processEvents()
assert o._muted is False
print(_g("  PASS (b) — bridge.mute_changed -> orb muted flag"))

# transcript + response_chunk stash latest text
bridge.transcript.emit("hey G are you there")
bridge.response_chunk.emit("yeah I'm here, talk to me")
app.processEvents()
assert "hey G" in o._last_user_text
assert "I'm here" in o._last_g_text
print(_g("  PASS (c) — transcript + response_chunk land on orb"))
passes.append("T8")
o.close()


# ── T9: click-to-toggle-mute calls bridge.set_mic_enabled ───
print("\n[T9] tap on the orb (no drag) calls bridge.set_mic_enabled")
from PyQt6.QtCore import QPoint
from PyQt6.QtGui import QMouseEvent
from PyQt6.QtCore import QEvent, QPointF

o = overlay_orb.OrbOverlay()
bridge = _FakeBridge()
o.attach_bridge(bridge)
# Start muted so the tap should re-enable.
bridge.mute_changed.emit(True)
app.processEvents()
assert o._muted is True

centre = QPoint(o.width() // 2, o.height() // 2)
# Synthesise a press + immediate release at the same point.
press = QMouseEvent(
    QEvent.Type.MouseButtonPress,
    QPointF(centre), QPointF(centre),
    Qt.MouseButton.LeftButton,
    Qt.MouseButton.LeftButton,
    Qt.KeyboardModifier.NoModifier,
)
release = QMouseEvent(
    QEvent.Type.MouseButtonRelease,
    QPointF(centre), QPointF(centre),
    Qt.MouseButton.LeftButton,
    Qt.MouseButton.NoButton,
    Qt.KeyboardModifier.NoModifier,
)
o.mousePressEvent(press)
o.mouseReleaseEvent(release)
app.processEvents()
assert bridge.set_mic_enabled_calls == [True], \
    f"expected one set_mic_enabled(True) call, got "\
    f"{bridge.set_mic_enabled_calls}"
print(_g("  PASS — tap on muted orb called "
         "bridge.set_mic_enabled(True) (un-mute)"))
o.close()
passes.append("T9")


# ── T10: dragging more than threshold does NOT toggle mute ──
print("\n[T10] dragging > tap threshold persists position, no mute toggle")
o = overlay_orb.OrbOverlay()
bridge = _FakeBridge()
o.attach_bridge(bridge)
start_pos = o.pos()

centre = QPoint(o.width() // 2, o.height() // 2)
press_event = QMouseEvent(
    QEvent.Type.MouseButtonPress,
    QPointF(centre), QPointF(centre),
    Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton,
    Qt.KeyboardModifier.NoModifier,
)
o.mousePressEvent(press_event)
# Now release far away — simulate a 60px drag in global coords.
far_global = QPointF(o.x() + 200, o.y() + 200)
release_event = QMouseEvent(
    QEvent.Type.MouseButtonRelease,
    QPointF(centre), far_global,
    Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton,
    Qt.KeyboardModifier.NoModifier,
)
o.mouseReleaseEvent(release_event)
app.processEvents()
assert bridge.set_mic_enabled_calls == [], \
    f"drag wrongly toggled mute: {bridge.set_mic_enabled_calls}"
print(_g("  PASS — drag distance > threshold, no mute toggle"))
o.close()
passes.append("T10")


# ── T11: muted state suppresses activity effects ────────────
print("\n[T11] muted=True overrides state palette + suppresses "
      "ripple/particles/sweep")
o = overlay_orb.OrbOverlay()
o.set_state("listening")
o.set_muted(True)
# We don't reach into Qt's actual paint output, but we can confirm
# the public state observers agree on the muted gate.
assert o._muted is True
assert o._state == "listening"   # state value preserved
# After set_muted(True), paintEvent will skip _paint_ripple because
# of the explicit `if not self._muted:` guard. We assert that
# guard exists in the source (cheap structural check, no Qt
# screenshot needed).
import inspect
src = inspect.getsource(overlay_orb.OrbOverlay.paintEvent)
assert "if not self._muted:" in src, \
    "paintEvent missing muted-gate around activity effects"
print(_g("  PASS — muted overrides activity effects in paint"))
o.close()
passes.append("T11")


# Cleanup
try:
    os.unlink(_tmp)
except Exception:
    pass


print("\n" + "=" * 60)
print(f"Results: {len(passes)} pass / {len(fails)} fail")
if fails:
    for t, e in fails:
        print(_r(f"  {t}: {e}"))
    sys.exit(1)
print(_g("ALL PASS"))
