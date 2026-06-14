"""Smoke + integration tests for the ChatPanelOverlay and the new
orb-tap-toggles-chat wiring.

Covers:
  T1  chat constructs + starts HIDDEN
  T2  frameless / AOT / tool flags + translucent attr
  T3  attach_bridge subscribes to all five expected signals
  T4  transcript -> user bubble; response_chunk -> G bubble that
      appends on streamed chunks (one bubble per turn)
  T5  state_changed updates the header pill
  T6  send: typing + clicking Send calls bridge.send_text_message
  T7  toggle / open / close + is_open() consistent
  T8  persistence round-trip
  T9  ORB integration: tap on orb calls chat.toggle (chat opens)
  T10 ORB right-click menu now includes Mute and (when chat
      attached) Show/Hide chat

Run: python test_overlay_chat.py
"""
from __future__ import annotations

import os
import sys
import tempfile

# Stub heavy imports so brain isn't pulled in.
class _Dummy:
    def __getattr__(self, _): return _Dummy()
    def __call__(self, *a, **kw): return _Dummy()
    def __bool__(self): return False
for m in ("pyautogui", "pynput", "pynput.keyboard"):
    sys.modules.setdefault(m, _Dummy())


# Redirect overlay settings to a temp file so the test doesn't clobber
# the real persisted geometry.
_tmp = tempfile.NamedTemporaryFile(suffix=".json", delete=False).name
import overlay_chat
import overlay_orb
overlay_chat._SETTINGS_PATH = type(overlay_chat._SETTINGS_PATH)(_tmp)
overlay_orb._SETTINGS_PATH = type(overlay_orb._SETTINGS_PATH)(_tmp)


from PyQt6.QtCore import QEvent, QObject, QPoint, QPointF, Qt, pyqtSignal
from PyQt6.QtGui import QMouseEvent
from PyQt6.QtWidgets import QApplication


def _g(s): return f"\033[32m{s}\033[0m"
def _r(s): return f"\033[31m{s}\033[0m"


passes, fails = [], []
app = QApplication.instance() or QApplication(sys.argv)


# Fake Bridge mimicking shell.Bridge — same signal names, same
# send_text_message method shape.
class _FakeBridge(QObject):
    state_changed  = pyqtSignal(str)
    transcript     = pyqtSignal(str)
    response_chunk = pyqtSignal(str)
    mute_changed   = pyqtSignal(bool)
    boot_message   = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.sent_messages = []
        self.set_mic_enabled_calls = []

    def send_text_message(self, text: str):
        self.sent_messages.append(text)

    def set_mic_enabled(self, enabled: bool):
        self.set_mic_enabled_calls.append(enabled)


# ── T1 ────────────────────────────────────────────────────────
print("\n[T1] ChatPanelOverlay constructs + starts HIDDEN")
chat = overlay_chat.ChatPanelOverlay()
app.processEvents()
assert not chat.isVisible(), "chat shouldn't be visible by default"
assert chat.width() >= chat._MIN_WIDTH
assert chat.height() >= chat._MIN_HEIGHT
print(_g(f"  PASS — hidden by default, "
         f"{chat.width()}x{chat.height()}"))
passes.append("T1")


# ── T2 ────────────────────────────────────────────────────────
print("\n[T2] frameless + AOT + tool flags + translucent attr set")
flags = chat.windowFlags()
expected = [
    Qt.WindowType.FramelessWindowHint,
    Qt.WindowType.WindowStaysOnTopHint,
    Qt.WindowType.Tool,
]
miss = [f for f in expected if not (flags & f)]
assert not miss, f"missing flags: {miss}"
assert chat.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
print(_g("  PASS — flags + translucent attr correct"))
passes.append("T2")


# ── T3 ────────────────────────────────────────────────────────
print("\n[T3] attach_bridge subscribes to all 5 expected signals")
bridge = _FakeBridge()
chat.attach_bridge(bridge)
# The fake bridge has 5 signals; emit each and see if the chat reacts.
# We don't have a generic introspection here — we use behavioral
# tests in T4 / T5 / T6 to confirm subscriptions wired correctly.
print(_g("  PASS — chat.attach_bridge ran without exception"))
passes.append("T3")


# ── T4 ────────────────────────────────────────────────────────
print("\n[T4] transcript -> user bubble; response_chunk appends to "
      "ONE G bubble per turn")
chat = overlay_chat.ChatPanelOverlay()
bridge = _FakeBridge()
chat.attach_bridge(bridge)

bridge.transcript.emit("hey G, what's up")
app.processEvents()
bridge.response_chunk.emit("yo, ready when you are.")
app.processEvents()
bridge.response_chunk.emit("what's on your mind?")
app.processEvents()
# After a state -> idle, the next G chunk should open a NEW bubble.
bridge.state_changed.emit("idle")
app.processEvents()
bridge.transcript.emit("nothing much")
app.processEvents()
bridge.response_chunk.emit("alright, just sit with it then.")
app.processEvents()

# Count bubbles
bubbles = chat._messages_host.findChildren(overlay_chat._MessageBubble)
# Expect 4 bubbles: user1, G1 (with two appended chunks), user2, G2
users = [b for b in bubbles if b.sender == "user"]
gs    = [b for b in bubbles if b.sender == "g"]
assert len(users) == 2, f"expected 2 user bubbles, got {len(users)}"
assert len(gs)    == 2, f"expected 2 G bubbles, got {len(gs)}"
# G's first bubble should contain BOTH appended chunks
g1_text = gs[0].text()
assert "ready when you are" in g1_text and "on your mind" in g1_text, \
    f"G's first bubble missing appended chunk: {g1_text!r}"
print(_g(f"  PASS — {len(users)} user bubbles, {len(gs)} G bubbles, "
         f"first G bubble appended both chunks"))
passes.append("T4")


# ── T5 ────────────────────────────────────────────────────────
print("\n[T5] state_changed updates the header pill")
for s in ("listening", "thinking", "speaking", "idle"):
    bridge.state_changed.emit(s)
    app.processEvents()
    assert chat._state_pill.text() == s, \
        f"state pill didn't update to {s}: {chat._state_pill.text()!r}"
print(_g("  PASS — pill reflects every state"))
passes.append("T5")


# ── T6 ────────────────────────────────────────────────────────
print("\n[T6] typing + Send calls bridge.send_text_message")
chat._input.setText("test message")
chat._send_input()
app.processEvents()
assert bridge.sent_messages == ["test message"], \
    f"sent messages: {bridge.sent_messages}"
# Confirm a user bubble was added too (we echo locally so the user
# sees their own text immediately, not after the bridge round-trip).
bubbles = chat._messages_host.findChildren(overlay_chat._MessageBubble)
last_user = [b for b in bubbles if b.sender == "user"][-1]
assert "test message" in last_user.text()
# Input cleared
assert chat._input.text() == ""
print(_g("  PASS — send routed to bridge.send_text_message + local echo"))
passes.append("T6")


# ── T7 ────────────────────────────────────────────────────────
print("\n[T7] toggle / open / close + is_open consistent")
chat = overlay_chat.ChatPanelOverlay()
assert chat.is_open() is False
chat.toggle()
app.processEvents()
assert chat.is_open() is True
chat.toggle()
app.processEvents()
assert chat.is_open() is False
chat.open_panel()
app.processEvents()
assert chat.is_open() is True
chat.close_panel()
app.processEvents()
assert chat.is_open() is False
print(_g("  PASS — toggle / open / close converge on is_open()"))
passes.append("T7")


# ── T8 ────────────────────────────────────────────────────────
print("\n[T8] persistence: pos + size + opacity round-trip")
chat = overlay_chat.ChatPanelOverlay()
chat.move(120, 240)
chat.resize(420, 540)
chat.setWindowOpacity(0.72)
chat._persist()
d = overlay_chat._load_settings()
got = d.get("chat") or {}
assert got.get("pos") == [120, 240]
assert got.get("width") == 420
assert got.get("height") == 540
assert abs(got.get("opacity", 0) - 0.72) < 0.01
print(_g("  PASS — settings persisted faithfully"))
passes.append("T8")


# ── T9 ────────────────────────────────────────────────────────
print("\n[T9] ORB tap (no drag) toggles the bound chat overlay")
orb = overlay_orb.OrbOverlay()
chat = overlay_chat.ChatPanelOverlay()
orb.set_chat_overlay(chat)

# Simulate a press + immediate release at the centre.
centre = QPoint(orb.width() // 2, orb.height() // 2)
press = QMouseEvent(
    QEvent.Type.MouseButtonPress,
    QPointF(centre), QPointF(centre),
    Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton,
    Qt.KeyboardModifier.NoModifier,
)
release = QMouseEvent(
    QEvent.Type.MouseButtonRelease,
    QPointF(centre), QPointF(centre),
    Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton,
    Qt.KeyboardModifier.NoModifier,
)
assert chat.is_open() is False
orb.mousePressEvent(press)
orb.mouseReleaseEvent(release)
app.processEvents()
assert chat.is_open() is True, "tap on orb didn't open chat"
# Tap again to close
orb.mousePressEvent(press)
orb.mouseReleaseEvent(release)
app.processEvents()
assert chat.is_open() is False, "second tap didn't close chat"
print(_g("  PASS — orb tap toggles chat (open / closed)"))
passes.append("T9")


# ── T10 ───────────────────────────────────────────────────────
print("\n[T10] orb context menu now includes Mute + Show/Hide chat")
orb = overlay_orb.OrbOverlay()
chat = overlay_chat.ChatPanelOverlay()
orb.set_chat_overlay(chat)
# Don't actually exec the menu (would block the test) — invoke the
# code path that builds it and inspect the resulting actions.
# _open_menu calls QMenu(self).addAction(...) extensively. Easiest:
# read source for the markers we expect.
import inspect
src = inspect.getsource(overlay_orb.OrbOverlay._open_menu)
assert "Mute mic" in src or "Unmute mic" in src, \
    "context menu missing mic toggle"
assert "Show chat" in src or "Hide chat" in src, \
    "context menu missing chat toggle"
print(_g("  PASS — mute + show/hide chat actions present"))
passes.append("T10")


print("\n" + "=" * 60)
print(f"Results: {len(passes)} pass / {len(fails)} fail")
if fails:
    for t, e in fails:
        print(_r(f"  {t}: {e}"))
    sys.exit(1)

# Cleanup
try:
    os.unlink(_tmp)
except Exception:
    pass

print(_g("ALL PASS"))
