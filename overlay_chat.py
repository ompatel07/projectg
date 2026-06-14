"""
overlay_chat.py — G's chat panel overlay.

Frameless, always-on-top, translucent floating panel that lives on
top of every other app and shows the live conversation. SAME PROCESS
as the dashboard and the orb — subscribes to the SAME Bridge, so a
message anywhere (dashboard, voice, chat input on this panel) shows
on every surface. One G, one conversation, three windows into it.

Default: HIDDEN. The user summons it by clicking the orb (the orb
holds a reference to this panel and calls `toggle()` on tap), or via
right-click → Show chat on the orb. Closing the dashboard closes
this panel automatically (it's a child of the same QApplication).

Visuals: rounded translucent panel using G's teal accent palette,
matching the dashboard / orb identity. Tiny header strip is the
drag handle. Bottom-right corner has a QSizeGrip for resize. Text
input at the bottom calls `bridge.send_text_message` — identical
path to the dashboard's chat input.

This file follows the EXACT same pattern as overlay_orb.py:
no standalone entry, no parallel brain, no separate process. Spawned
by shell.GWindow alongside the orb.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from PyQt6.QtCore import (
    QPoint,
    QPropertyAnimation,
    QSize,
    Qt,
    QTimer,
    pyqtSlot,
)
from PyQt6.QtGui import (
    QColor,
    QFont,
    QKeySequence,
    QShortcut,
)
from PyQt6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSizeGrip,
    QVBoxLayout,
    QWidget,
)


PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Single settings file shared with the orb (one JSON for all overlays).
_SETTINGS_PATH = Path(PROJECT_ROOT) / "overlay_settings.json"


# G's identity palette — same teal accent used by the orb + dashboard.
_BG_PANEL_RGBA   = "rgba(13, 16, 23, 230)"
_BG_INPUT_RGBA   = "rgba(21, 27, 38, 235)"
_BG_USER_RGBA    = "rgba(35, 47, 64, 240)"   # darker blue-grey for user bubbles
_BG_G_RGBA       = "rgba(109, 225, 255, 28)" # subtle teal tint for G bubbles
_FG_TEXT         = "#F4F7FB"
_FG_MUTED        = "#8D98AA"
_FG_ACCENT       = "#6DE1FF"
_BORDER_RGBA     = "rgba(36, 43, 54, 220)"


def _load_settings() -> dict:
    try:
        if _SETTINGS_PATH.exists():
            return json.loads(_SETTINGS_PATH.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"[Chat] settings load failed: {exc}")
    return {}


def _save_settings(d: dict) -> None:
    try:
        _SETTINGS_PATH.write_text(
            json.dumps(d, indent=2), encoding="utf-8",
        )
    except Exception as exc:
        print(f"[Chat] settings save failed: {exc}")


class _MessageBubble(QFrame):
    """One styled chat bubble. User vs G picks the colour. G's
    bubbles are mutable — streaming sentences append to the last
    one so a single response renders as one bubble, not five."""

    def __init__(self, sender: str, text: str):
        super().__init__()
        self.sender = sender   # 'user' or 'g'
        self._label = QLabel()
        self._label.setWordWrap(True)
        self._label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self._label.setText(text or "")
        self._label.setStyleSheet(
            f"color: {_FG_TEXT}; padding: 8px 12px;"
            f"font-size: 13px; line-height: 1.4;"
        )

        wrap = QHBoxLayout(self)
        wrap.setContentsMargins(0, 0, 0, 0)
        if sender == "user":
            wrap.addStretch(1)
            wrap.addWidget(self._label, 0, Qt.AlignmentFlag.AlignRight)
            self._label.setStyleSheet(
                self._label.styleSheet()
                + f"background: {_BG_USER_RGBA};"
                  "border-radius: 10px;"
            )
            self._label.setMaximumWidth(280)
        else:
            wrap.addWidget(self._label, 0, Qt.AlignmentFlag.AlignLeft)
            wrap.addStretch(1)
            self._label.setStyleSheet(
                self._label.styleSheet()
                + f"background: {_BG_G_RGBA};"
                  f"border: 1px solid rgba(109, 225, 255, 35);"
                  "border-radius: 10px;"
            )
            self._label.setMaximumWidth(320)

    def text(self) -> str:
        return self._label.text()

    def append(self, more: str) -> None:
        """Streaming-friendly append. Adds a space between sentences."""
        cur = self._label.text()
        if cur and not cur.endswith(" "):
            cur += " "
        self._label.setText(cur + (more or ""))


class ChatPanelOverlay(QWidget):
    """Floating chat panel. Shows the live conversation, accepts typed
    input, slides in / out on demand. Same overlay properties as the
    orb (frameless, AOT, Tool), but DOES accept focus — the text
    input needs it. We use Qt.WindowType.Tool to keep it off the
    taskbar / Alt-Tab list."""

    _MIN_WIDTH = 280
    _MIN_HEIGHT = 320
    _DEFAULT_WIDTH = 380
    _DEFAULT_HEIGHT = 500

    def __init__(self, parent_app=None):
        super().__init__(
            None,
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool,
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setMinimumSize(QSize(self._MIN_WIDTH, self._MIN_HEIGHT))

        # Parent dashboard reference — used for double-click-to-raise
        # and "Open dashboard" shortcuts.
        self._parent_app = parent_app

        # Bridge wired at attach time — drives the message stream.
        self._bridge = None

        # Streaming G bubble — when G's reply arrives sentence by
        # sentence (response_chunk), we append to this so the user
        # sees ONE bubble per reply, not N.
        self._current_g_bubble: _MessageBubble | None = None

        # Drag-to-move state.
        self._drag_origin: QPoint | None = None

        # --- geometry + persisted settings ---------------------
        s = _load_settings().get("chat", {})
        w = int(s.get("width") or self._DEFAULT_WIDTH)
        h = int(s.get("height") or self._DEFAULT_HEIGHT)
        self.resize(QSize(max(self._MIN_WIDTH, w),
                           max(self._MIN_HEIGHT, h)))
        pos = s.get("pos")
        if isinstance(pos, list) and len(pos) == 2:
            self.move(int(pos[0]), int(pos[1]))
        else:
            # Default placement — bottom-right but offset further
            # left than the orb so they don't overlap.
            screen = QApplication.primaryScreen().availableGeometry()
            margin = 36
            self.move(
                screen.right() - w - margin,
                screen.bottom() - h - margin - 220,
            )
        opacity = float(s.get("opacity") or 0.96)
        self.setWindowOpacity(max(0.30, min(1.0, opacity)))

        # --- UI ------------------------------------------------
        self._build_ui()

        # Default: hidden. The user summons it via orb tap or hotkey.
        self.hide()

        # Hotkey: Ctrl+Shift+G toggles the panel from anywhere in
        # the app. (Hotkey only fires when SOME G window has focus —
        # global hotkey wiring is a future enhancement.)
        QShortcut(QKeySequence("Ctrl+Shift+G"), self, self.toggle)

    # ── UI construction ────────────────────────────────────────
    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Container with rounded translucent background — this is
        # what the user actually SEES (the outer QWidget is fully
        # transparent because of WA_TranslucentBackground).
        self._container = QFrame()
        self._container.setObjectName("ChatContainer")
        self._container.setStyleSheet(
            f"#ChatContainer {{"
            f"  background: {_BG_PANEL_RGBA};"
            f"  border-radius: 14px;"
            f"  border: 1px solid {_BORDER_RGBA};"
            f"}}"
        )
        root.addWidget(self._container)

        inner = QVBoxLayout(self._container)
        inner.setContentsMargins(0, 0, 0, 0)
        inner.setSpacing(0)

        # ── Header strip (drag handle + title + close) ──
        header = QFrame()
        header.setFixedHeight(34)
        header.setStyleSheet(
            "background: transparent;"
            f"border-bottom: 1px solid {_BORDER_RGBA};"
        )
        hl = QHBoxLayout(header)
        hl.setContentsMargins(14, 0, 8, 0)
        hl.setSpacing(8)
        title = QLabel("G  •  Conversation")
        title.setStyleSheet(
            f"color: {_FG_ACCENT}; font-weight: 600;"
            f"letter-spacing: 1.5px; font-size: 11px;"
        )
        hl.addWidget(title)
        hl.addStretch(1)
        self._state_pill = QLabel("idle")
        self._state_pill.setStyleSheet(
            f"color: {_FG_MUTED}; font-size: 10px;"
            f"padding: 2px 8px; border: 1px solid {_BORDER_RGBA};"
            f"border-radius: 8px;"
        )
        hl.addWidget(self._state_pill)
        close_btn = QPushButton("×")
        close_btn.setFixedSize(22, 22)
        close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        close_btn.setStyleSheet(
            f"color: {_FG_MUTED};"
            f"background: transparent;"
            f"border: none;"
            f"font-size: 16px;"
            f"font-weight: 600;"
        )
        close_btn.clicked.connect(self.close_panel)
        hl.addWidget(close_btn)
        # The header is also the drag area for moving the panel.
        header.mousePressEvent = self._header_press
        header.mouseMoveEvent = self._header_move
        header.mouseReleaseEvent = self._header_release
        inner.addWidget(header)

        # ── Scrollable message area ─────────────────────────
        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setStyleSheet(
            "QScrollArea { background: transparent; border: none; }"
            "QScrollBar:vertical {"
            "  background: transparent; width: 8px; margin: 4px;"
            "}"
            "QScrollBar::handle:vertical {"
            f"  background: rgba(109, 225, 255, 60);"
            "  border-radius: 4px; min-height: 24px;"
            "}"
            "QScrollBar::add-line:vertical,"
            "QScrollBar::sub-line:vertical { height: 0; }"
        )
        self._messages_host = QWidget()
        self._messages_host.setStyleSheet("background: transparent;")
        self._messages_layout = QVBoxLayout(self._messages_host)
        self._messages_layout.setContentsMargins(12, 12, 12, 12)
        self._messages_layout.setSpacing(8)
        self._messages_layout.addStretch(1)
        self._scroll.setWidget(self._messages_host)
        inner.addWidget(self._scroll, 1)

        # Empty-state hint
        self._empty_label = QLabel(
            "Same conversation as the orb and dashboard.\n"
            "Type below or speak — both feed the same G.")
        self._empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._empty_label.setStyleSheet(
            f"color: {_FG_MUTED}; font-size: 11px;"
            f"padding: 24px;"
        )
        self._messages_layout.insertWidget(0, self._empty_label)

        # ── Input strip (text input + send) ─────────────────
        input_row = QFrame()
        input_row.setStyleSheet(
            f"background: transparent;"
            f"border-top: 1px solid {_BORDER_RGBA};"
        )
        il = QHBoxLayout(input_row)
        il.setContentsMargins(10, 8, 10, 10)
        il.setSpacing(8)

        self._input = QLineEdit()
        self._input.setPlaceholderText("Talk to G…")
        self._input.setStyleSheet(
            f"QLineEdit {{"
            f"  background: {_BG_INPUT_RGBA};"
            f"  color: {_FG_TEXT};"
            f"  border: 1px solid {_BORDER_RGBA};"
            f"  border-radius: 8px;"
            f"  padding: 8px 10px;"
            f"  font-size: 13px;"
            f"}}"
            f"QLineEdit:focus {{ border-color: {_FG_ACCENT}; }}"
        )
        self._input.returnPressed.connect(self._send_input)
        il.addWidget(self._input, 1)

        send_btn = QPushButton("Send")
        send_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        send_btn.setStyleSheet(
            f"QPushButton {{"
            f"  background: rgba(109, 225, 255, 30);"
            f"  color: {_FG_ACCENT};"
            f"  border: 1px solid rgba(109, 225, 255, 70);"
            f"  border-radius: 8px;"
            f"  padding: 8px 14px;"
            f"  font-weight: 600;"
            f"}}"
            f"QPushButton:hover {{"
            f"  background: rgba(109, 225, 255, 55);"
            f"}}"
        )
        send_btn.clicked.connect(self._send_input)
        il.addWidget(send_btn)

        inner.addWidget(input_row)

        # ── Resize grip (bottom-right) ──────────────────────
        # Frameless windows don't get OS resize handles; QSizeGrip
        # gives us a draggable corner. We layer it on top of the
        # container as a child so it doesn't take a row.
        self._grip = QSizeGrip(self._container)
        self._grip.setFixedSize(16, 16)
        self._reposition_grip()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._reposition_grip()
        self._persist()

    def _reposition_grip(self):
        if hasattr(self, "_grip") and self._container is not None:
            g = self._grip
            c = self._container
            g.move(c.width() - g.width() - 4,
                   c.height() - g.height() - 4)

    # ── Bridge attachment ──────────────────────────────────────
    def attach_bridge(self, bridge) -> None:
        """Subscribe to the same conversation bus the dashboard and
        orb use. After this:

          - bridge.transcript      → new user message bubble
          - bridge.response_chunk  → append-or-create G bubble
          - bridge.state_changed   → header state pill updates
          - bridge.mute_changed    → header pill shows muted state
          - bridge.boot_message    → initial G greeting bubble

        Typing into the panel calls `bridge.send_text_message` —
        the same path the dashboard's input uses. ONE G, ONE
        CONVERSATION, three windows."""
        self._bridge = bridge
        subs = (
            ("transcript",     self._on_user_text),
            ("response_chunk", self._on_g_chunk),
            ("state_changed",  self._on_state),
            ("mute_changed",   self._on_mute),
            ("boot_message",   self._on_boot_message),
        )
        attached = []
        for attr, slot in subs:
            sig = getattr(bridge, attr, None)
            if sig is None or not hasattr(sig, "connect"):
                continue
            try:
                sig.connect(slot)
                attached.append(attr)
            except Exception as exc:
                print(f"[Chat] bridge.{attr}.connect failed: {exc}")
        print(f"[Chat] subscribed to bridge: {attached}")

    # ── Slots: bridge → UI ─────────────────────────────────────
    @pyqtSlot(str)
    def _on_user_text(self, text: str):
        text = (text or "").strip()
        if not text:
            return
        self._add_bubble("user", text)
        # New user turn = the next G chunk starts a fresh G bubble.
        self._current_g_bubble = None

    @pyqtSlot(str)
    def _on_g_chunk(self, chunk: str):
        chunk = (chunk or "").strip()
        if not chunk:
            return
        if self._current_g_bubble is None:
            self._current_g_bubble = self._add_bubble("g", chunk)
        else:
            self._current_g_bubble.append(chunk)
            self._scroll_to_bottom()

    @pyqtSlot(str)
    def _on_state(self, state: str):
        state = (state or "idle").lower()
        self._state_pill.setText(state)
        # Reset the streaming bubble when we go back to idle — next
        # G reply starts a new bubble.
        if state == "idle":
            self._current_g_bubble = None
        colour_map = {
            "idle":      _FG_MUTED,
            "listening": "#35D399",   # green
            "thinking":  "#F5C542",   # amber
            "speaking":  "#BBA7FF",   # violet
            "error":     "#FF6B6B",
        }
        col = colour_map.get(state, _FG_MUTED)
        self._state_pill.setStyleSheet(
            f"color: {col}; font-size: 10px;"
            f"padding: 2px 8px;"
            f"border: 1px solid rgba(109, 225, 255, 35);"
            f"border-radius: 8px;"
        )

    @pyqtSlot(bool)
    def _on_mute(self, muted: bool):
        # Show muted as a header annotation; doesn't change pill text
        # but tints it muted-gray when mic is off.
        if muted:
            self._state_pill.setText("muted")
            self._state_pill.setStyleSheet(
                f"color: {_FG_MUTED}; font-size: 10px;"
                f"padding: 2px 8px;"
                f"border: 1px dashed rgba(141, 152, 170, 80);"
                f"border-radius: 8px;"
            )

    @pyqtSlot(str)
    def _on_boot_message(self, text: str):
        text = (text or "").strip()
        if not text:
            return
        self._add_bubble("g", text)

    # ── Sending ────────────────────────────────────────────────
    def _send_input(self):
        text = self._input.text().strip()
        if not text:
            return
        self._input.clear()
        if self._bridge is None:
            print("[Chat] _send_input: no bridge attached — message "
                  f"discarded: {text!r}")
            return
        if not hasattr(self._bridge, "send_text_message"):
            print("[Chat] _send_input: bridge has no send_text_message")
            return
        # No local echo: Bridge.send_text_message now emits
        # `transcript` before kicking off the text-turn worker, so
        # the user's message reaches us via _on_user_text just like
        # a spoken transcript does. One source of truth = every
        # surface sees the same event in the same order.
        self._current_g_bubble = None
        try:
            self._bridge.send_text_message(text)
        except Exception as exc:
            print(f"[Chat] send_text_message failed: {exc}")

    # ── Message rendering ──────────────────────────────────────
    def _add_bubble(self, sender: str, text: str) -> _MessageBubble:
        if self._empty_label is not None:
            try:
                self._empty_label.deleteLater()
            except Exception:
                pass
            self._empty_label = None
        bubble = _MessageBubble(sender, text)
        # Insert before the trailing stretch — keeps bubbles
        # top-aligned with empty space below until they fill.
        count = self._messages_layout.count()
        insert_at = max(0, count - 1)
        self._messages_layout.insertWidget(insert_at, bubble)
        self._scroll_to_bottom()
        return bubble

    def _scroll_to_bottom(self):
        # Defer so QScrollArea has updated geometry.
        QTimer.singleShot(10, lambda: (
            self._scroll.verticalScrollBar().setValue(
                self._scroll.verticalScrollBar().maximum()
            )
        ))

    # ── Header drag ────────────────────────────────────────────
    def _header_press(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_origin = (
                event.globalPosition().toPoint()
                - self.frameGeometry().topLeft()
            )
            event.accept()

    def _header_move(self, event):
        if self._drag_origin is None:
            return
        if not (event.buttons() & Qt.MouseButton.LeftButton):
            return
        self.move(event.globalPosition().toPoint() - self._drag_origin)
        event.accept()

    def _header_release(self, event):
        if (event.button() == Qt.MouseButton.LeftButton
                and self._drag_origin is not None):
            self._drag_origin = None
            self._persist()

    # ── Show / hide ────────────────────────────────────────────
    def toggle(self):
        if self.isVisible():
            self.close_panel()
        else:
            self.open_panel()

    def open_panel(self):
        self.show()
        # Bring forward but don't steal focus from the orb / desktop
        # unless the user clicks the input field.
        self.raise_()
        self._input.setFocus(Qt.FocusReason.OtherFocusReason)

    def close_panel(self):
        self.hide()

    def is_open(self) -> bool:
        return self.isVisible()

    # ── Persistence ────────────────────────────────────────────
    def _persist(self):
        d = _load_settings()
        d.setdefault("chat", {})
        d["chat"]["pos"] = [self.x(), self.y()]
        d["chat"]["width"] = self.width()
        d["chat"]["height"] = self.height()
        d["chat"]["opacity"] = round(self.windowOpacity(), 3)
        _save_settings(d)


# ── No standalone entry ────────────────────────────────────────
if __name__ == "__main__":
    print("\n  overlay_chat.py is a MODULE, not a launcher.\n"
          "  The chat panel is spawned by `python main.py` inside\n"
          "  the same process as the dashboard + orb so they share\n"
          "  state. Run main.py instead.\n")
    sys.exit(1)
