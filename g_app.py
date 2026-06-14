import math
import os
import sys
import time
from datetime import datetime

from PyQt6.QtCore import QPoint, QRect, QSize, Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import (
    QAction,
    QBrush,
    QColor,
    QFont,
    QIcon,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QRadialGradient,
)
from PyQt6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QSystemTrayIcon,
    QVBoxLayout,
    QWidget,
)


PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))


C = {
    "bg": "#06070B",
    "panel": "#0D1017",
    "panel2": "#111722",
    "surface": "#151B26",
    "surface2": "#1B2230",
    "line": "#242B36",
    "line2": "#323A49",
    "text": "#F4F7FB",
    "soft": "#C9D2E1",
    "muted": "#8D98AA",
    "dim": "#596476",
    "accent": "#6DE1FF",
    "accent2": "#9AF7C1",
    "blue": "#5EA0FF",
    "green": "#35D399",
    "amber": "#F5C542",
    "red": "#FF6B6B",
    "violet": "#BBA7FF",
}


def rgb(hex_color):
    hex_color = hex_color.lstrip("#")
    return tuple(int(hex_color[i:i + 2], 16) for i in (0, 2, 4))


def rgba(hex_color, alpha):
    r, g, b = rgb(hex_color)
    return f"rgba({r}, {g}, {b}, {alpha})"


def font(size, weight=QFont.Weight.Normal):
    f = QFont()
    f.setFamilies(["Segoe UI Variable Display", "SF Pro Display", "Segoe UI", "Helvetica Neue", "Arial"])
    f.setPointSize(size)
    f.setWeight(weight)
    f.setStyleHint(QFont.StyleHint.SansSerif)
    return f


def tracking(size, weight=QFont.Weight.Normal, amount=1.6):
    f = font(size, weight)
    f.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, amount)
    return f


APP_STYLE = f"""
* {{
    color: {C["text"]};
    background: transparent;
    border: none;
    outline: none;
}}

QMainWindow {{
    background-color: {C["bg"]};
}}

QToolTip {{
    color: {C["text"]};
    background-color: {C["surface"]};
    border: 1px solid {C["line2"]};
    padding: 6px 9px;
    border-radius: 6px;
}}

QScrollArea {{
    background: transparent;
    border: none;
}}

QScrollBar:vertical {{
    background: transparent;
    width: 8px;
    margin: 8px 2px 8px 2px;
}}

QScrollBar::handle:vertical {{
    background: {rgba(C["line2"], 180)};
    border-radius: 4px;
    min-height: 40px;
}}

QScrollBar::add-line:vertical,
QScrollBar::sub-line:vertical {{
    height: 0;
}}

QWidget#Sidebar {{
    background-color: {C["bg"]};
    border-right: 1px solid {C["line"]};
}}

QWidget#Page {{
    background-color: {C["panel"]};
}}

QWidget#TopBar {{
    background-color: {C["panel"]};
    border-bottom: 1px solid {C["line"]};
}}

QFrame#MetricCard,
QFrame#Deck,
QFrame#ListRow,
QFrame#SettingsRow {{
    background-color: {C["surface"]};
    border: 1px solid {C["line"]};
    border-radius: 8px;
}}

QFrame#Deck {{
    background-color: {C["panel2"]};
}}

QFrame#Composer {{
    background-color: {C["bg"]};
    border-top: 1px solid {C["line"]};
}}

QLineEdit#ComposerInput {{
    background-color: {C["panel2"]};
    color: {C["text"]};
    border: 1px solid {C["line2"]};
    border-radius: 8px;
    padding: 0 16px;
    selection-background-color: {rgba(C["accent"], 110)};
}}

QLineEdit#ComposerInput:focus {{
    border: 1px solid {rgba(C["accent"], 210)};
    background-color: {C["surface"]};
}}

QPushButton#PrimaryButton {{
    background-color: {C["accent"]};
    color: #031016;
    border-radius: 8px;
    padding: 0 18px;
    font-weight: 700;
}}

QPushButton#PrimaryButton:hover {{
    background-color: #91EAFF;
}}

QPushButton#PrimaryButton:pressed {{
    background-color: #4CCCEB;
}}

QMenu {{
    background-color: {C["surface"]};
    color: {C["text"]};
    border: 1px solid {C["line2"]};
    padding: 5px;
}}

QMenu::item {{
    padding: 7px 18px;
    border-radius: 6px;
}}

QMenu::item:selected {{
    background-color: {rgba(C["accent"], 36)};
}}
"""


class AmbientPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.phase = 0.0
        timer = QTimer(self)
        timer.timeout.connect(self._tick)
        timer.start(33)

    def _tick(self):
        self.phase = (self.phase + 0.006) % (math.pi * 2)
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = self.rect()

        base = QLinearGradient(0, 0, rect.width(), rect.height())
        base.setColorAt(0.0, QColor(C["panel"]))
        base.setColorAt(0.55, QColor("#090C12"))
        base.setColorAt(1.0, QColor(C["bg"]))
        painter.fillRect(rect, QBrush(base))

        glow = QRadialGradient(rect.width() * 0.64, rect.height() * 0.16, max(rect.width(), rect.height()) * 0.72)
        a1 = 18 + int(math.sin(self.phase) * 4)
        a2 = 9 + int(math.cos(self.phase * 0.8) * 3)
        c1 = QColor(C["accent"])
        c1.setAlpha(a1)
        c2 = QColor(C["violet"])
        c2.setAlpha(a2)
        clear = QColor(0, 0, 0, 0)
        glow.setColorAt(0.0, c1)
        glow.setColorAt(0.34, c2)
        glow.setColorAt(1.0, clear)
        painter.fillRect(rect, QBrush(glow))

        grid = QColor(C["line"])
        grid.setAlpha(22)
        painter.setPen(QPen(grid, 1))
        step = 42
        offset = int((self.phase * 50) % step)
        for x in range(-offset, rect.width(), step):
            painter.drawLine(x, 0, x, rect.height())
        for y in range(offset - step, rect.height(), step):
            painter.drawLine(0, y, rect.width(), y)

        painter.end()


class SignalCore(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(232, 232)
        self.state = "idle"
        self.amp = 0.04
        self.target_amp = 0.04
        self.phase = 0.0
        self.spin = 0.0
        self.values = [0.0] * 72
        timer = QTimer(self)
        timer.timeout.connect(self._tick)
        timer.start(16)

    def set_state(self, state):
        self.state = state
        self.target_amp = {
            "idle": 0.05,
            "listening": 0.72,
            "thinking": 0.36,
            "speaking": 0.94,
            "error": 0.58,
        }.get(state, 0.05)

    def _tick(self):
        self.amp += (self.target_amp - self.amp) * 0.07
        self.phase += 0.13 if self.state == "speaking" else 0.075
        self.spin = (self.spin + 0.012) % (math.pi * 2)
        for i in range(len(self.values)):
            t = i / len(self.values)
            wave = (
                math.sin(self.phase + t * math.pi * 6) * 0.34
                + math.sin(self.phase * 1.8 + t * math.pi * 11) * 0.28
                + math.sin(self.phase * 0.7 + t * math.pi * 4) * 0.20
                + 0.55
            )
            self.values[i] += (max(0, wave) * self.amp - self.values[i]) * 0.18
        self.update()

    def _state_color(self):
        return {
            "idle": C["dim"],
            "listening": C["accent"],
            "thinking": C["amber"],
            "speaking": C["green"],
            "error": C["red"],
        }.get(self.state, C["accent"])

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        cx, cy = w / 2, h / 2
        accent = QColor(self._state_color())

        halo = QRadialGradient(cx, cy, 112)
        c0 = QColor(accent)
        c0.setAlpha(34 + int(self.amp * 28))
        c1 = QColor(accent)
        c1.setAlpha(3)
        c2 = QColor(0, 0, 0, 0)
        halo.setColorAt(0.0, c0)
        halo.setColorAt(0.58, c1)
        halo.setColorAt(1.0, c2)
        painter.setBrush(QBrush(halo))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(QPoint(int(cx), int(cy)), 108, 108)

        ring = QColor(C["line2"])
        ring.setAlpha(130)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for radius, alpha in [(92, 50), (74, 76), (50, 95)]:
            rc = QColor(ring)
            rc.setAlpha(alpha)
            painter.setPen(QPen(rc, 1))
            painter.drawEllipse(QPoint(int(cx), int(cy)), radius, radius)

        arc = QColor(accent)
        arc.setAlpha(170)
        for i, radius in enumerate((92, 74)):
            painter.setPen(QPen(arc, 2 if i == 0 else 1.3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            start = int((self.spin * 180 / math.pi + i * 78) * 16)
            painter.drawArc(QRect(int(cx - radius), int(cy - radius), radius * 2, radius * 2), start, 92 * 16)

        for i, val in enumerate(self.values):
            angle = (i / len(self.values)) * math.pi * 2 - math.pi / 2
            inner = 68
            outer = inner + 4 + val * 22
            x1 = cx + math.cos(angle) * inner
            y1 = cy + math.sin(angle) * inner
            x2 = cx + math.cos(angle) * outer
            y2 = cy + math.sin(angle) * outer
            bar = QColor(accent)
            bar.setAlpha(70 + min(165, int(val * 210)))
            painter.setPen(QPen(bar, 1.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawLine(int(x1), int(y1), int(x2), int(y2))

        center = QRadialGradient(cx, cy - 8, 46)
        inner_top = QColor(accent)
        inner_top.setAlpha(42 + int(self.amp * 22))
        inner_edge = QColor(C["surface"])
        inner_edge.setAlpha(235)
        center.setColorAt(0, inner_top)
        center.setColorAt(1, inner_edge)
        painter.setBrush(QBrush(center))
        border = QColor(accent)
        border.setAlpha(150)
        painter.setPen(QPen(border, 1.2))
        painter.drawEllipse(QPoint(int(cx), int(cy)), 42, 42)

        mic = QColor(accent)
        mic.setAlpha(220)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(mic))
        path = QPainterPath()
        path.addRoundedRect(cx - 5, cy - 14, 10, 19, 5, 5)
        painter.drawPath(path)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(mic, 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawArc(QRect(int(cx - 13), int(cy - 2), 26, 19), 0, -180 * 16)
        painter.drawLine(int(cx), int(cy + 17), int(cx), int(cy + 24))
        painter.drawLine(int(cx - 8), int(cy + 24), int(cx + 8), int(cy + 24))

        dot = QColor(accent)
        dot.setAlpha(190 if self.state != "idle" else 90)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(dot))
        painter.drawEllipse(QPoint(int(cx), int(cy + 60)), 3, 3)
        painter.end()


class StatusPill(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(154, 30)
        self.state = "idle"
        self.phase = 0.0
        timer = QTimer(self)
        timer.timeout.connect(self._tick)
        timer.start(30)

    def set_state(self, state):
        self.state = state
        self.update()

    def _tick(self):
        self.phase = (self.phase + 0.075) % (math.pi * 2)
        self.update()

    def _color(self):
        return {
            "idle": C["dim"],
            "listening": C["accent"],
            "thinking": C["amber"],
            "speaking": C["green"],
            "error": C["red"],
        }.get(self.state, C["dim"])

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        color = QColor(self._color())
        bg = QColor(color)
        bg.setAlpha(24 if self.state != "idle" else 13)
        border = QColor(color)
        border.setAlpha(92 if self.state != "idle" else 40)
        painter.setBrush(QBrush(bg))
        painter.setPen(QPen(border, 1))
        painter.drawRoundedRect(0, 0, self.width() - 1, self.height() - 1, 8, 8)

        pulse = 195 + int(math.sin(self.phase) * 50) if self.state != "idle" else 90
        dot = QColor(color)
        dot.setAlpha(pulse)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(dot))
        painter.drawEllipse(12, 11, 8, 8)

        painter.setPen(QPen(QColor(C["soft"] if self.state != "idle" else C["muted"])))
        painter.setFont(tracking(8, QFont.Weight.DemiBold, 1.8))
        text = {
            "idle": "STANDBY",
            "listening": "LISTENING",
            "thinking": "PROCESSING",
            "speaking": "SPEAKING",
            "error": "ERROR",
        }.get(self.state, "STANDBY")
        painter.drawText(QRect(30, 0, self.width() - 34, self.height()), Qt.AlignmentFlag.AlignVCenter, text)
        painter.end()


class NavButton(QPushButton):
    def __init__(self, index, label, parent=None):
        super().__init__(f"{index:02d}   {label}", parent)
        self.label = label
        self.setCheckable(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedHeight(44)
        self.setFont(font(11, QFont.Weight.Medium))
        self._refresh()

    def setChecked(self, checked):
        super().setChecked(checked)
        self._refresh()

    def _refresh(self):
        if self.isChecked():
            self.setStyleSheet(f"""
                QPushButton {{
                    background-color: {rgba(C["accent"], 24)};
                    color: {C["text"]};
                    border-left: 2px solid {C["accent"]};
                    border-radius: 0;
                    text-align: left;
                    padding-left: 22px;
                }}
            """)
        else:
            self.setStyleSheet(f"""
                QPushButton {{
                    background-color: transparent;
                    color: {C["muted"]};
                    border-left: 2px solid transparent;
                    border-radius: 0;
                    text-align: left;
                    padding-left: 22px;
                }}
                QPushButton:hover {{
                    background-color: {rgba(C["text"], 10)};
                    color: {C["soft"]};
                }}
            """)


class MetricCard(QFrame):
    def __init__(self, label, value, color, parent=None):
        super().__init__(parent)
        self.setObjectName("MetricCard")
        self.setMinimumHeight(74)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(4)

        self.value_label = QLabel(value)
        self.value_label.setFont(font(22, QFont.Weight.Bold))
        self.value_label.setStyleSheet(f"color: {color};")

        label_widget = QLabel(label.upper())
        label_widget.setFont(tracking(8, QFont.Weight.DemiBold, 1.7))
        label_widget.setStyleSheet(f"color: {C['muted']};")

        layout.addWidget(self.value_label)
        layout.addWidget(label_widget)

    def set_value(self, value):
        self.value_label.setText(value)


class MessageBubble(QWidget):
    def __init__(self, role, text, timestamp, parent=None):
        super().__init__(parent)
        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 6, 0, 6)
        outer.setSpacing(0)

        is_user = role == "YOU"
        color = C["green"] if is_user else C["accent"]

        bubble = QFrame()
        bubble.setMaximumWidth(980)
        bubble.setStyleSheet(f"""
            QFrame {{
                background-color: {rgba(color, 18 if is_user else 16)};
                border: 1px solid {rgba(color, 55 if is_user else 48)};
                border-radius: 8px;
            }}
        """)
        box = QVBoxLayout(bubble)
        box.setContentsMargins(14, 10, 14, 11)
        box.setSpacing(7)

        meta = QHBoxLayout()
        meta.setSpacing(8)
        who = QLabel(role)
        who.setFont(tracking(8, QFont.Weight.Bold, 1.4))
        who.setStyleSheet(f"color: {color};")
        when = QLabel(timestamp)
        when.setFont(font(9))
        when.setStyleSheet(f"color: {C['dim']};")
        meta.addWidget(who)
        meta.addWidget(when)
        meta.addStretch()

        body = QLabel(text)
        body.setWordWrap(True)
        body.setFont(font(12))
        body.setStyleSheet(f"color: {C['soft']}; line-height: 150%;")
        body.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

        box.addLayout(meta)
        box.addWidget(body)

        if is_user:
            outer.addStretch(1)
            outer.addWidget(bubble)
        else:
            outer.addWidget(bubble)
            outer.addStretch(1)


class ListRow(QFrame):
    def __init__(self, text, color, parent=None):
        super().__init__(parent)
        self.setObjectName("ListRow")
        self.setStyleSheet(f"""
            QFrame#ListRow {{
                background-color: {C["surface"]};
                border: 1px solid {C["line"]};
                border-left: 2px solid {rgba(color, 190)};
                border-radius: 8px;
            }}
        """)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(4)
        label = QLabel(text)
        label.setWordWrap(True)
        label.setFont(font(12))
        label.setStyleSheet(f"color: {C['soft']};")
        layout.addWidget(label)


class SettingsRow(QFrame):
    def __init__(self, label, value, color, parent=None):
        super().__init__(parent)
        self.setObjectName("SettingsRow")
        self.setFixedHeight(58)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(18, 0, 18, 0)
        layout.setSpacing(18)

        key = QLabel(label)
        key.setFont(font(11, QFont.Weight.Medium))
        key.setStyleSheet(f"color: {C['muted']};")
        key.setFixedWidth(160)

        val = QLabel(value)
        val.setFont(font(11, QFont.Weight.DemiBold))
        val.setStyleSheet(f"color: {color};")
        val.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

        layout.addWidget(key)
        layout.addWidget(val)
        layout.addStretch()


TASK_WORDS = [
    "remind me",
    "don't forget",
    "i need to",
    "i have to",
    "deadline",
    "by tomorrow",
    "need to finish",
]


class VoiceWorker(QThread):
    state = pyqtSignal(str)
    user = pyqtSignal(str)
    g = pyqtSignal(str)
    mems = pyqtSignal(list)
    task = pyqtSignal(str)
    counts = pyqtSignal(int, int)
    err = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.running = True
        self.ok = False
        self._load()

    def _load(self):
        try:
            if PROJECT_ROOT not in sys.path:
                sys.path.insert(0, PROJECT_ROOT)
            from brain import think, think_stream
            from ears import record_audio, transcribe
            from memory import get_pending_tasks, get_recent_memories, memory_count, save_task
            from rollup import start_rollup_scheduler
            from voice import is_speaking, speak

            self.record_audio = record_audio
            self.transcribe = transcribe
            self.think = think
            self.think_stream = think_stream
            self.speak = speak
            self.is_speaking = is_speaking
            self.get_recent_memories = get_recent_memories
            self.save_task = save_task
            self.memory_count = memory_count
            self.get_pending_tasks = get_pending_tasks
            start_rollup_scheduler()
            self.ok = True
        except Exception as exc:
            self.ok = False
            self.err.emit(f"Load error: {exc}")

    def _emit_counts(self):
        self.counts.emit(self.memory_count(), len(self.get_pending_tasks()))

    def run(self):
        if not self.ok:
            return

        self._emit_counts()
        while self.running:
            try:
                if self.is_speaking():
                    time.sleep(0.08)
                    continue

                self.state.emit("listening")
                audio = self.record_audio()
                if audio is None or len(audio) == 0:
                    self.state.emit("idle")
                    continue

                self.state.emit("thinking")
                text = self.transcribe(audio)
                if not text or len(text.strip()) < 2:
                    self.state.emit("idle")
                    continue

                self.user.emit(text)
                if any(word in text.lower() for word in TASK_WORDS):
                    self.save_task(text)
                    self.task.emit(text)

                # Sentence streaming — TTS starts after first sentence
                sentences = []
                finished = True
                for sentence in self.think_stream(text):
                    sentences.append(sentence)
                    if len(sentences) == 1:
                        self.state.emit("speaking")
                    finished = self.speak(sentence)
                    if not finished:   # interrupted
                        break

                full_reply = " ".join(sentences)
                if full_reply:
                    self.g.emit(full_reply)
                memories = self.get_recent_memories(12)
                self.mems.emit(memories)
                self.counts.emit(self.memory_count(), len(self.get_pending_tasks()))
                if finished:
                    self.state.emit("idle")
            except Exception as exc:
                self.err.emit(str(exc))
                self.state.emit("idle")
                time.sleep(0.5)

    def stop(self):
        self.running = False


class TextTurnWorker(QThread):
    state = pyqtSignal(str)
    g = pyqtSignal(str)
    mems = pyqtSignal(list)
    task = pyqtSignal(str)
    counts = pyqtSignal(int, int)
    err = pyqtSignal(str)

    def __init__(self, text):
        super().__init__()
        self.text = text

    def run(self):
        try:
            if PROJECT_ROOT not in sys.path:
                sys.path.insert(0, PROJECT_ROOT)
            from brain import think
            from memory import get_pending_tasks, get_recent_memories, memory_count, save_task
            from voice import speak

            self.state.emit("thinking")
            if any(word in self.text.lower() for word in TASK_WORDS):
                save_task(self.text)
                self.task.emit(self.text)

            reply = think(self.text)
            self.g.emit(reply)
            self.state.emit("speaking")
            finished = speak(reply)
            memories = get_recent_memories(12)
            self.mems.emit(memories)
            self.counts.emit(memory_count(), len(get_pending_tasks()))
            if finished:
                self.state.emit("idle")
        except Exception as exc:
            self.err.emit(str(exc))
            self.state.emit("idle")


class GApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Project G")
        self.setMinimumSize(1100, 720)
        self.resize(1380, 840)
        self.setStyleSheet(APP_STYLE)

        self.boot_time = datetime.now()
        self.message_count = 0
        self.task_count = 0
        self.memory_total = 0
        self.text_workers = []

        self._build_ui()
        self._go("chat")
        self._build_tray()
        self._start_worker()

        QTimer.singleShot(450, self._boot_message)
        uptime_timer = QTimer(self)
        uptime_timer.timeout.connect(self._update_uptime)
        uptime_timer.start(15000)

    def _build_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        layout = QHBoxLayout(root)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        layout.addWidget(self._sidebar())
        self.stack = QStackedWidget()
        layout.addWidget(self.stack, 1)

        self.stack.addWidget(self._chat_page())
        self.stack.addWidget(self._memory_page())
        self.stack.addWidget(self._tasks_page())
        self.stack.addWidget(self._settings_page())

    def _sidebar(self):
        sidebar = QWidget()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(232)
        layout = QVBoxLayout(sidebar)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        brand = QWidget()
        brand.setFixedHeight(88)
        brand_layout = QHBoxLayout(brand)
        brand_layout.setContentsMargins(24, 0, 20, 0)
        brand_layout.setSpacing(12)

        mark = QLabel("G")
        mark.setFixedSize(42, 42)
        mark.setAlignment(Qt.AlignmentFlag.AlignCenter)
        mark.setFont(font(23, QFont.Weight.Bold))
        mark.setStyleSheet(f"""
            QLabel {{
                color: {C["bg"]};
                background-color: {C["accent"]};
                border-radius: 8px;
            }}
        """)

        name_box = QVBoxLayout()
        name_box.setSpacing(2)
        title = QLabel("PROJECT G")
        title.setFont(tracking(10, QFont.Weight.Bold, 1.9))
        title.setStyleSheet(f"color: {C['text']};")
        sub = QLabel("COMMAND SYSTEM")
        sub.setFont(tracking(8, QFont.Weight.Medium, 1.7))
        sub.setStyleSheet(f"color: {C['dim']};")
        name_box.addWidget(title)
        name_box.addWidget(sub)

        brand_layout.addWidget(mark)
        brand_layout.addLayout(name_box)
        brand_layout.addStretch()
        layout.addWidget(brand)

        status_wrap = QWidget()
        status_wrap.setFixedHeight(56)
        status_layout = QHBoxLayout(status_wrap)
        status_layout.setContentsMargins(24, 8, 24, 12)
        self.status_pill = StatusPill()
        status_layout.addWidget(self.status_pill)
        status_layout.addStretch()
        layout.addWidget(status_wrap)

        nav_title = QLabel("WORKSPACE")
        nav_title.setFont(tracking(8, QFont.Weight.DemiBold, 1.8))
        nav_title.setStyleSheet(f"color: {C['dim']}; padding-left: 24px; padding-top: 16px; padding-bottom: 8px;")
        layout.addWidget(nav_title)

        self.nav = {}
        items = [("chat", "Conversation"), ("memory", "Memory"), ("tasks", "Tasks"), ("settings", "Settings")]
        for i, (key, label) in enumerate(items, 1):
            button = NavButton(i, label)
            button.clicked.connect(lambda checked=False, page=key: self._go(page))
            self.nav[key] = button
            layout.addWidget(button)

        layout.addStretch()

        footer = QWidget()
        footer.setFixedHeight(92)
        footer.setStyleSheet(f"border-top: 1px solid {C['line']};")
        footer_layout = QVBoxLayout(footer)
        footer_layout.setContentsMargins(24, 14, 24, 14)
        footer_layout.setSpacing(4)
        self.session_label = QLabel("SESSION  0M")
        self.session_label.setFont(tracking(8, QFont.Weight.DemiBold, 1.5))
        self.session_label.setStyleSheet(f"color: {C['muted']};")
        self.footer_messages = QLabel("0 messages")
        self.footer_messages.setFont(font(10))
        self.footer_messages.setStyleSheet(f"color: {C['dim']};")
        footer_layout.addWidget(self.session_label)
        footer_layout.addWidget(self.footer_messages)
        footer_layout.addStretch()
        layout.addWidget(footer)

        return sidebar

    def _topbar(self, title, subtitle):
        bar = QWidget()
        bar.setObjectName("TopBar")
        bar.setFixedHeight(76)
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(28, 0, 28, 0)
        layout.setSpacing(16)

        texts = QVBoxLayout()
        texts.setSpacing(2)
        heading = QLabel(title)
        heading.setFont(font(18, QFont.Weight.Bold))
        heading.setStyleSheet(f"color: {C['text']};")
        caption = QLabel(subtitle)
        caption.setFont(font(10))
        caption.setStyleSheet(f"color: {C['muted']};")
        texts.addWidget(heading)
        texts.addWidget(caption)

        layout.addLayout(texts)
        layout.addStretch()
        return bar

    def _chat_page(self):
        page = AmbientPanel()
        page.setObjectName("Page")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        layout.addWidget(self._topbar("Conversation", "Voice, typed chat, memory, and tasks in one live console."))

        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(28, 24, 28, 0)
        content_layout.setSpacing(18)

        stats = QHBoxLayout()
        stats.setSpacing(12)
        self.messages_metric = MetricCard("Messages", "0", C["accent"])
        self.tasks_metric = MetricCard("Tasks", "0", C["amber"])
        self.memories_metric = MetricCard("Memories", "0", C["violet"])
        self.uptime_metric = MetricCard("Uptime", "0m", C["green"])
        for card in (self.messages_metric, self.tasks_metric, self.memories_metric, self.uptime_metric):
            stats.addWidget(card)
        content_layout.addLayout(stats)

        deck = QFrame()
        deck.setObjectName("Deck")
        deck.setMinimumHeight(238)
        deck_layout = QHBoxLayout(deck)
        deck_layout.setContentsMargins(26, 22, 26, 22)
        deck_layout.setSpacing(24)

        left = QVBoxLayout()
        left.setSpacing(8)
        eyebrow = QLabel("LIVE SIGNAL")
        eyebrow.setFont(tracking(8, QFont.Weight.Bold, 1.8))
        eyebrow.setStyleSheet(f"color: {C['accent']};")
        self.command_title = QLabel("G is online")
        self.command_title.setFont(font(25, QFont.Weight.Bold))
        self.command_title.setStyleSheet(f"color: {C['text']};")
        self.command_subtitle = QLabel("Standby mode. Speak naturally or type below.")
        self.command_subtitle.setFont(font(12))
        self.command_subtitle.setStyleSheet(f"color: {C['muted']};")
        self.command_subtitle.setWordWrap(True)
        left.addWidget(eyebrow)
        left.addWidget(self.command_title)
        left.addWidget(self.command_subtitle)
        left.addStretch()

        self.state_readout = QLabel("SYSTEM READY")
        self.state_readout.setFont(tracking(8, QFont.Weight.DemiBold, 1.7))
        self.state_readout.setStyleSheet(f"color: {C['dim']};")
        left.addWidget(self.state_readout)

        center = QVBoxLayout()
        center.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.signal_core = SignalCore()
        center.addWidget(self.signal_core, 0, Qt.AlignmentFlag.AlignCenter)

        right = QVBoxLayout()
        right.setSpacing(10)
        right.addWidget(self._telemetry_row("VOICE", "continuous", C["green"]))
        right.addWidget(self._telemetry_row("BRAIN", "fast / smart", C["accent"]))
        right.addWidget(self._telemetry_row("MEMORY", "synced", C["violet"]))
        right.addStretch()

        deck_layout.addLayout(left, 2)
        deck_layout.addLayout(center, 1)
        deck_layout.addLayout(right, 2)
        content_layout.addWidget(deck)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.feed = QWidget()
        self.feed_layout = QVBoxLayout(self.feed)
        self.feed_layout.setContentsMargins(0, 0, 0, 16)
        self.feed_layout.setSpacing(2)
        self.feed_layout.addStretch()
        self.scroll.setWidget(self.feed)
        content_layout.addWidget(self.scroll, 1)

        layout.addWidget(content, 1)
        layout.addWidget(self._composer())
        return page

    def _telemetry_row(self, label, value, color):
        row = QFrame()
        row.setFixedHeight(52)
        row.setStyleSheet(f"""
            QFrame {{
                background-color: {rgba(C["text"], 7)};
                border: 1px solid {C["line"]};
                border-radius: 8px;
            }}
        """)
        layout = QVBoxLayout(row)
        layout.setContentsMargins(14, 7, 14, 7)
        layout.setSpacing(1)
        l = QLabel(label)
        l.setFont(tracking(8, QFont.Weight.Bold, 1.5))
        l.setStyleSheet(f"color: {C['dim']};")
        v = QLabel(value)
        v.setFont(font(12, QFont.Weight.DemiBold))
        v.setStyleSheet(f"color: {color};")
        layout.addWidget(l)
        layout.addWidget(v)
        return row

    def _composer(self):
        composer = QFrame()
        composer.setObjectName("Composer")
        composer.setFixedHeight(78)
        layout = QHBoxLayout(composer)
        layout.setContentsMargins(28, 14, 28, 14)
        layout.setSpacing(12)

        self.input = QLineEdit()
        self.input.setObjectName("ComposerInput")
        self.input.setPlaceholderText("Type a message or speak...")
        self.input.setFont(font(12))
        self.input.setFixedHeight(48)
        self.input.returnPressed.connect(self._send)

        send = QPushButton("Send")
        send.setObjectName("PrimaryButton")
        send.setCursor(Qt.CursorShape.PointingHandCursor)
        send.setFont(font(11, QFont.Weight.Bold))
        send.setFixedSize(92, 48)
        send.clicked.connect(self._send)

        layout.addWidget(self.input, 1)
        layout.addWidget(send)
        return composer

    def _list_page(self, title, subtitle, empty_text):
        page = AmbientPanel()
        page.setObjectName("Page")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._topbar(title, subtitle))

        scroller = QScrollArea()
        scroller.setWidgetResizable(True)
        container = QWidget()
        list_layout = QVBoxLayout(container)
        list_layout.setContentsMargins(28, 24, 28, 24)
        list_layout.setSpacing(10)

        empty = QLabel(empty_text)
        empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty.setFont(font(13))
        empty.setStyleSheet(f"color: {C['muted']};")
        list_layout.addWidget(empty)
        list_layout.addStretch()
        scroller.setWidget(container)
        layout.addWidget(scroller, 1)
        return page, list_layout, empty

    def _memory_page(self):
        page, self.memory_layout, self.memory_empty = self._list_page(
            "Memory",
            "Recent context G can pull into future replies.",
            "No memories loaded yet.",
        )
        return page

    def _tasks_page(self):
        page, self.tasks_layout, self.tasks_empty = self._list_page(
            "Tasks",
            "Captured reminders and commitments.",
            "No tasks captured yet.",
        )
        return page

    def _settings_page(self):
        page = AmbientPanel()
        page.setObjectName("Page")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._topbar("Settings", "Runtime identity, models, and local paths."))

        body = QWidget()
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(28, 24, 28, 24)
        body_layout.setSpacing(10)

        settings = self._load_settings()
        for label, value, color in settings:
            body_layout.addWidget(SettingsRow(label, value, color))
        body_layout.addStretch()
        layout.addWidget(body, 1)
        return page

    def _load_settings(self):
        try:
            if PROJECT_ROOT not in sys.path:
                sys.path.insert(0, PROJECT_ROOT)
            from config import FAST_MODEL, G_NAME, MEMORY_PATH, SMART_MODEL, STT_MODEL, TTS_VOICE, USER_NAME

            return [
                ("System Name", G_NAME, C["accent"]),
                ("User Name", USER_NAME, C["green"]),
                ("Voice", TTS_VOICE, C["amber"]),
                ("Fast Model", FAST_MODEL, C["soft"]),
                ("Smart Model", SMART_MODEL, C["violet"]),
                ("Speech Model", STT_MODEL, C["soft"]),
                ("Memory Path", MEMORY_PATH, C["muted"]),
            ]
        except Exception:
            return [
                ("System Name", "G", C["accent"]),
                ("User Name", "Ghost", C["green"]),
                ("Project Path", PROJECT_ROOT, C["muted"]),
            ]

    def _build_tray(self):
        pixmap = QPixmap(32, 32)
        pixmap.fill(QColor(0, 0, 0, 0))
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setBrush(QBrush(QColor(C["accent"])))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRoundedRect(3, 3, 26, 26, 6, 6)
        painter.setFont(font(15, QFont.Weight.Bold))
        painter.setPen(QPen(QColor(C["bg"])))
        painter.drawText(pixmap.rect(), Qt.AlignmentFlag.AlignCenter, "G")
        painter.end()

        self.tray = QSystemTrayIcon(QIcon(pixmap), self)
        menu = QMenu()
        show_action = QAction("Show Project G", self)
        show_action.triggered.connect(self.show)
        quit_action = QAction("Quit", self)
        quit_action.triggered.connect(self._quit)
        menu.addAction(show_action)
        menu.addSeparator()
        menu.addAction(quit_action)
        self.tray.setContextMenu(menu)
        self.tray.activated.connect(
            lambda reason: self.show() if reason == QSystemTrayIcon.ActivationReason.DoubleClick else None
        )
        self.tray.show()

    def _start_worker(self):
        if os.environ.get("PROJECT_G_NO_WORKER") == "1":
            self._set_state("idle")
            return

        self.worker = VoiceWorker()
        self.worker.state.connect(self._set_state)
        self.worker.user.connect(self._add_user)
        self.worker.g.connect(self._add_g)
        self.worker.mems.connect(self._set_memories)
        self.worker.task.connect(self._add_task)
        self.worker.counts.connect(self._set_counts)
        self.worker.err.connect(self._show_error)
        self.worker.start()

        # ── Overlay orb ───────────────────────────────────────────
        # The orb is a SECOND SURFACE of this same G instance, not a
        # separate program. Same process → same VoiceWorker → same
        # voice loop, same mute, same brain, same memory. Closing
        # the dashboard closes the orb (it's parented to this app).
        # The user can disable it via PROJECT_G_NO_ORB=1 in env.
        if os.environ.get("PROJECT_G_NO_ORB") != "1":
            try:
                from overlay_orb import OrbOverlay
                self.orb = OrbOverlay(parent_app=self)
                self.orb.attach_voice(self.worker)
                self.orb.show()
            except Exception as exc:
                print(f"[GApp] orb failed to spawn: {exc}")
                self.orb = None
        else:
            self.orb = None

    def _boot_message(self):
        hour = datetime.now().hour
        if hour < 12:
            message = "Morning. Systems up. What are we doing today?"
        elif hour < 17:
            message = "Online. Ready. What do you need?"
        else:
            message = "Evening. Still at it? What's up?"
        self._add_message("G", message)

    def _set_state(self, state):
        self.status_pill.set_state(state)
        self.signal_core.set_state(state)
        state_map = {
            "idle": ("G is online", "Standby mode. Speak naturally or type below.", "SYSTEM READY", C["dim"]),
            "listening": ("Listening", "Audio channel is open.", "VOICE INPUT ACTIVE", C["accent"]),
            "thinking": ("Processing", "Routing the request through memory and model selection.", "COGNITION ACTIVE", C["amber"]),
            "speaking": ("Speaking", "Response is being voiced.", "VOICE OUTPUT ACTIVE", C["green"]),
            "error": ("Attention needed", "Something failed in the runtime loop.", "ERROR", C["red"]),
        }
        title, subtitle, readout, color = state_map.get(state, state_map["idle"])
        self.command_title.setText(title)
        self.command_subtitle.setText(subtitle)
        self.state_readout.setText(readout)
        self.state_readout.setStyleSheet(f"color: {color};")

    def _add_user(self, text):
        self._add_message("YOU", text)

    def _add_g(self, text):
        self._add_message("G", text)

    def _add_message(self, role, text):
        timestamp = datetime.now().strftime("%H:%M")
        if self.feed_layout.count():
            last = self.feed_layout.itemAt(self.feed_layout.count() - 1)
            if last and last.spacerItem():
                self.feed_layout.removeItem(last)

        self.feed_layout.addWidget(MessageBubble(role, text, timestamp))
        self.feed_layout.addStretch()
        self.message_count += 1
        self.messages_metric.set_value(str(self.message_count))
        self.footer_messages.setText(f"{self.message_count} messages")
        QTimer.singleShot(40, self._scroll_to_bottom)

    def _scroll_to_bottom(self):
        bar = self.scroll.verticalScrollBar()
        bar.setValue(bar.maximum())

    def _send(self):
        text = self.input.text().strip()
        if not text:
            return
        self.input.clear()
        self._add_message("YOU", text)

        worker = TextTurnWorker(text)
        worker.state.connect(self._set_state)
        worker.g.connect(self._add_g)
        worker.mems.connect(self._set_memories)
        worker.task.connect(self._add_task)
        worker.counts.connect(self._set_counts)
        worker.err.connect(self._show_error)
        worker.finished.connect(lambda w=worker: self._text_worker_finished(w))
        self.text_workers.append(worker)
        worker.start()

    def _text_worker_finished(self, worker):
        if worker in self.text_workers:
            self.text_workers.remove(worker)

    def _set_memories(self, memories):
        self._clear_list(self.memory_layout)
        if memories:
            for memory in memories:
                self.memory_layout.addWidget(ListRow(memory, C["violet"]))
            self.memory_empty = None
        else:
            self.memory_empty = QLabel("No memories loaded yet.")
            self.memory_empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.memory_empty.setFont(font(13))
            self.memory_empty.setStyleSheet(f"color: {C['muted']};")
            self.memory_layout.addWidget(self.memory_empty)
        self.memory_layout.addStretch()
        self.memories_metric.set_value(str(len(memories)))

    def _add_task(self, text):
        if self.tasks_empty:
            self.tasks_empty.deleteLater()
            self.tasks_empty = None

        if self.tasks_layout.count():
            last = self.tasks_layout.itemAt(self.tasks_layout.count() - 1)
            if last and last.spacerItem():
                self.tasks_layout.removeItem(last)

        self.tasks_layout.addWidget(ListRow(text, C["amber"]))
        self.tasks_layout.addStretch()
        self.task_count += 1
        self.tasks_metric.set_value(str(self.task_count))

    def _set_counts(self, memories, tasks):
        self.memory_total = memories
        self.task_count = tasks
        self.memories_metric.set_value(str(memories))
        self.tasks_metric.set_value(str(tasks))

    def _clear_list(self, layout):
        while layout.count():
            item = layout.takeAt(0)
            widget = item.widget()
            if widget:
                widget.deleteLater()

    def _show_error(self, message):
        print(f"Worker error: {message}")
        self._set_state("error")
        self._add_message("G", f"Runtime issue: {message}")

    def _go(self, key):
        index = {"chat": 0, "memory": 1, "tasks": 2, "settings": 3}.get(key, 0)
        self.stack.setCurrentIndex(index)
        for nav_key, button in self.nav.items():
            button.setChecked(nav_key == key)

    def _update_uptime(self):
        minutes = int((datetime.now() - self.boot_time).total_seconds() / 60)
        self.session_label.setText(f"SESSION  {minutes}M")
        self.uptime_metric.set_value(f"{minutes}m")

    def closeEvent(self, event):
        event.ignore()
        self.hide()
        self.tray.showMessage("Project G", "Still running in the background.", QSystemTrayIcon.MessageIcon.Information, 1800)

    def _quit(self):
        # Close the orb first so its repaint timer + window stop
        # cleanly before the brain shutdown noise. It's parented to
        # this app, so the QApplication.quit() at the bottom would
        # also reap it, but doing it explicit makes shutdown ordered.
        try:
            if getattr(self, "orb", None) is not None:
                self.orb.close()
                self.orb.deleteLater()
                self.orb = None
        except Exception as exc:
            print(f"[GApp] orb close error: {exc}")
        for worker in list(self.text_workers):
            worker.quit()
            worker.wait(1000)
        if hasattr(self, "worker"):
            self.worker.stop()
            self.worker.wait(2000)
        QApplication.quit()


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Project G")
    app.setQuitOnLastWindowClosed(False)
    window = GApp()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
