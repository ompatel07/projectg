"""
overlay_orb.py — G's floating presence.

Frameless, always-on-top, translucent overlay window that lives on
top of every other app and visualises G's live state. SPAWNED BY
g_app.py inside the same process — same VoiceWorker, same voice
loop, same mute, same brain. The orb is a SECOND SURFACE of the
running G instance, not a separate program. Close the dashboard
and the orb goes with it.

Visuals: multi-layer halo (outer atmosphere, mid ring, core, inner
specular) painted with G's teal/cyan identity from g_app.C. Each
state has its own colour family + animation phase:
  - idle       : soft cyan, slow breathe — alive but quiet
  - listening  : green, faster pulse + outward ripple ring
  - thinking   : amber, mid pulse + orbiting particle sparks
  - speaking   : violet, smooth flowing brightness sweep

Standalone entry (`python overlay_orb.py`) still works for dev /
debugging the visuals without booting the dashboard. Canonical
runtime path is `python main.py` which boots the full app and
shows the orb as part of G.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

from PyQt6.QtCore import (
    QPoint,
    QPointF,
    QSize,
    Qt,
    QTimer,
    pyqtSlot,
)
from PyQt6.QtGui import (
    QAction,
    QColor,
    QPainter,
    QPen,
    QRadialGradient,
)
from PyQt6.QtWidgets import (
    QApplication,
    QLabel,
    QMenu,
    QSlider,
    QVBoxLayout,
    QWidget,
    QWidgetAction,
)


PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

_SETTINGS_PATH = Path(PROJECT_ROOT) / "overlay_settings.json"


# G's identity palette — pulled from g_app.C (teal cyan is the
# accent that defines G's look in the dashboard). Each state has a
# centre colour, outer-halo colour, and an accent colour used for
# the breathing ring + particle effects.
_PALETTE = {
    # state         centre RGB           edge RGB           accent RGB
    "idle":      ((0x6D, 0xE1, 0xFF), (0x12, 0x29, 0x44), (0x6D, 0xE1, 0xFF)),
    "listening": ((0x9A, 0xF7, 0xC1), (0x0F, 0x3A, 0x2E), (0x35, 0xD3, 0x99)),
    "thinking":  ((0xF5, 0xC5, 0x42), (0x3E, 0x2C, 0x10), (0xFF, 0xD7, 0x6E)),
    "speaking":  ((0xBB, 0xA7, 0xFF), (0x29, 0x1E, 0x4A), (0xC8, 0xB9, 0xFF)),
}

# Per-state pulse rate (radians/sec). The faster rates correspond to
# G being "on": green pulses like a heartbeat under load, amber
# pulses like thinking, violet flows like speech, cyan barely moves
# while idle.
_PULSE_RATE = {
    "idle":      1.2,
    "listening": 4.8,
    "thinking":  3.2,
    "speaking":  3.8,
}


def _load_settings() -> dict:
    try:
        if _SETTINGS_PATH.exists():
            return json.loads(_SETTINGS_PATH.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"[Orb] settings load failed: {exc}")
    return {}


def _save_settings(d: dict) -> None:
    try:
        _SETTINGS_PATH.write_text(
            json.dumps(d, indent=2), encoding="utf-8",
        )
    except Exception as exc:
        print(f"[Orb] settings save failed: {exc}")


class OrbOverlay(QWidget):
    """Floating circular orb. Painted in paintEvent with four layered
    radial gradients + animated effects per state. Drag with left
    mouse to move; mouse wheel resizes; right-click for the menu."""

    # --- size + animation tunables -------------------------------
    # Bigger default. 180px reads as a real presence on a 1080p+
    # screen — the earlier 140px looked like a dot. Range still
    # wide so the user can scale to taste.
    _MIN_SIZE_PX = 100
    _MAX_SIZE_PX = 360
    _DEFAULT_SIZE_PX = 180
    # Layer radii as fractions of the box. The atmosphere layer
    # bleeds to the edge for soft falloff; the core is tight.
    _ATMOSPHERE_FRAC = 0.98
    _HALO_FRAC = 0.72
    _CORE_FRAC = 0.46
    _HIGHLIGHT_FRAC = 0.18
    _FRAME_MS = 28                   # ~36 fps animation tick

    def __init__(self, parent_app=None):
        # The window flags doing the load-bearing overlay work:
        #   FramelessWindowHint     — no title bar / borders
        #   WindowStaysOnTopHint    — float above ALL windows
        #   Tool                    — keep off the taskbar / Alt-Tab
        #   WindowDoesNotAcceptFocus— clicking the orb does NOT pull
        #     keyboard focus away from whatever the user was typing
        super().__init__(
            None,
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowDoesNotAcceptFocus,
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        # Don't activate on show — first appearance won't steal
        # focus from the foreground app.
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setMouseTracking(True)

        # The parent_app is the GApp window. We hold a soft reference
        # so context-menu actions (Open dashboard, Quit) can talk to
        # it without depending on import order.
        self._parent_app = parent_app

        # --- state ------------------------------------------------
        self._state = "idle"
        self._muted = False           # set from bridge.mute_changed
        self._tick = 0.0
        self._state_changed_at = 0.0  # for ripple / particle phases
        self._drag_origin: QPoint | None = None
        self._press_global_pos: QPoint | None = None  # tap-vs-drag
        self._voice = None
        self._bridge = None
        self._last_user_text = ""
        self._last_g_text = ""
        # Chat overlay reference — set via set_chat_overlay() by the
        # shell after both overlays exist. Tap on the orb calls
        # chat.toggle() so the user can summon / dismiss the chat
        # without finding the mic button.
        self._chat_overlay = None
        # ── JARVIS-mode vision HUD state ──
        # When VisionWorker is tracking, the orb grows an outer
        # ring that pulses softly. Per-gesture events trigger a
        # brief flash on top of that. All purely visual; the
        # state machine never blocks the main paint loop.
        self._vision_state = "off"          # off|starting|tracking|no_hand|error
        self._vision_flash_at = 0.0          # tick when last gesture fired
        self._vision_flash_intent = None     # 'summon'|'cancel'|'confirm'|'click'

        # --- geometry + persisted settings -----------------------
        s = _load_settings().get("orb", {})
        size_px = int(s.get("size_px") or self._DEFAULT_SIZE_PX)
        size_px = max(self._MIN_SIZE_PX, min(self._MAX_SIZE_PX, size_px))
        self.resize(QSize(size_px, size_px))
        pos = s.get("pos")
        if isinstance(pos, list) and len(pos) == 2:
            self.move(int(pos[0]), int(pos[1]))
        else:
            screen = QApplication.primaryScreen().availableGeometry()
            margin = 36
            self.move(
                screen.right() - size_px - margin,
                screen.bottom() - size_px - margin,
            )
        opacity = float(s.get("opacity") or 0.96)
        self.setWindowOpacity(max(0.15, min(1.0, opacity)))

        # --- animation timer -------------------------------------
        self._timer = QTimer(self)
        self._timer.setInterval(self._FRAME_MS)
        self._timer.timeout.connect(self._on_tick)
        self._timer.start()

        # --- context menu ----------------------------------------
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._open_menu)

    # ── public API ──────────────────────────────────────────────
    @pyqtSlot(str)
    def set_state(self, state: str) -> None:
        """Update the visual state. Called from the SHARED VoiceWorker
        the dashboard also listens to — same source of truth."""
        state = (state or "").strip().lower()
        if state not in _PALETTE:
            state = "idle"
        if state != self._state:
            self._state = state
            self._state_changed_at = self._tick

    def attach_voice(self, worker) -> None:
        """Backup hook into a single VoiceWorker — gives the orb its
        state if a Bridge isn't around. PRIMARY connection is now
        attach_bridge() because the Bridge is the central state bus
        that ALL surfaces (dashboard, orb, future overlays) share."""
        self._voice = worker
        for attr in ("sig_state", "state"):
            sig = getattr(worker, attr, None)
            if sig is None:
                continue
            connect = getattr(sig, "connect", None)
            if connect is None:
                continue
            try:
                connect(self.set_state)
                print(f"[Orb] subscribed to worker.{attr}")
                return
            except Exception as exc:
                print(f"[Orb] worker.{attr}.connect failed: {exc}")
                continue
        print("[Orb] WARNING: worker exposes neither sig_state nor "
              "state — falling back to bridge for state (if attached)")

    def attach_bridge(self, bridge) -> None:
        """Wire the orb into the shared conversation bus the dashboard
        already uses. After this:

          - bridge.state_changed (emitted by BOTH the voice worker
            AND the text-turn worker) drives the orb's color → the
            orb tracks state regardless of whether the user spoke
            or typed.
          - bridge.mute_changed switches the orb into / out of the
            muted visual.
          - bridge.transcript + bridge.response_chunk give the orb a
            memory of the latest exchange so it visibly reacts to
            content (subtle paint pulse on the tick after a message
            arrives — see _on_user_text / _on_g_text).

        Clicking the orb (without dragging) calls
        `bridge.set_mic_enabled(not currently_muted)` — exactly the
        same path the dashboard's mic button uses. One mute, two
        surfaces, no drift."""
        self._bridge = bridge
        # Map signal name → handler. None entries silently skip; we
        # don't want a missing optional signal to nuke the connect
        # chain.
        subs = (
            ("state_changed",  self.set_state),
            ("mute_changed",   self.set_muted),
            ("transcript",     self._on_user_text),
            ("response_chunk", self._on_g_text),
            ("vision_state",   self._on_vision_state),
            ("vision_event",   self._on_vision_event),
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
                print(f"[Orb] bridge.{attr}.connect failed: {exc}")
        print(f"[Orb] subscribed to bridge: {attached}")
        # Pull initial mute state if the worker exposes it.
        try:
            voice = getattr(bridge, "_win", None)
            voice = getattr(voice, "_voice", None)
            if voice is not None and hasattr(voice, "listening"):
                self.set_muted(not bool(voice.listening))
        except Exception:
            pass

    @pyqtSlot(bool)
    def set_muted(self, muted: bool) -> None:
        """Update the muted visual. Called from bridge.mute_changed
        so dashboard mic-toggle and orb tap both converge here."""
        muted = bool(muted)
        if muted != self._muted:
            self._muted = muted
            print(f"[Orb] muted={muted}")

    def _on_user_text(self, _text):
        # Future: surface a brief tooltip / pulse to acknowledge the
        # orb 'heard' the user. For now we just stash for inspection.
        self._last_user_text = (_text or "").strip()

    def _on_g_text(self, _chunk):
        self._last_g_text = (_chunk or "").strip()

    def _on_vision_state(self, state: str) -> None:
        """Update the JARVIS-mode HUD state. Drives whether the
        outer ring is drawn at all + its base color (tracking ok
        vs error vs no_hand). Called from bridge.vision_state."""
        state = (state or "").strip().lower()
        if state not in ("off", "starting", "tracking", "no_hand", "error"):
            state = "off"
        self._vision_state = state

    def _on_vision_event(self, payload_json: str) -> None:
        """Trigger a brief flash when a high-intent gesture fires
        (summon / cancel / confirm / click). Called from
        bridge.vision_event. We only flash on intent gestures —
        the high-rate cursor_move stream is ignored to avoid
        flicker."""
        try:
            import json as _json
            ev = _json.loads(payload_json or "{}")
        except Exception:
            return
        intent = (ev.get("intent") or "").strip().lower()
        if intent in ("summon", "cancel", "confirm", "click", "right_click"):
            self._vision_flash_at = self._tick
            self._vision_flash_intent = intent

    # ── paint ───────────────────────────────────────────────────
    def paintEvent(self, _event):
        """Layered render. Four passes + per-state effects.

        Layer A — Atmosphere (largest, softest, bleeds to transparent edge).
        Layer B — Halo ring (mid, pulses with breath rate).
        Layer C — Core (compact, denser gradient, the orb's body).
        Layer D — Specular highlight (off-centre disc, gives dimension).

        State-specific overlays on top of those:
          listening → expanding ripple ring (concentric outward pulse)
          thinking  → three orbiting particle sparks
          speaking  → angular brightness sweep around the rim
        """
        w = self.width()
        h = self.height()
        side = min(w, h)
        cx = w / 2.0
        cy = h / 2.0

        rate = _PULSE_RATE.get(self._state, 1.2)
        breathe = 0.5 + 0.5 * math.sin(self._tick * rate)
        if self._state == "idle":
            # Subtle idle motion — alive but not demanding.
            breathe = 0.30 + 0.18 * breathe
        elif self._state == "listening":
            # Stronger pulse "under load" — heartbeat feel.
            breathe = 0.55 + 0.45 * breathe
        elif self._state == "thinking":
            breathe = 0.45 + 0.35 * breathe
        elif self._state == "speaking":
            breathe = 0.50 + 0.40 * breathe

        # Muted overrides the activity palette — the orb still shows
        # it's alive (subtle breathe) but in a desaturated gray so
        # the user can SEE at a glance that the mic is off.
        if self._muted:
            centre_rgb, edge_rgb, accent_rgb = (
                (0x68, 0x73, 0x82),   # cool gray centre
                (0x16, 0x1B, 0x24),   # near-black edge
                (0x8D, 0x98, 0xAA),   # accent for the mic-off bar
            )
            # Muted always pulses slow regardless of upstream state —
            # don't visually pretend G is listening when he isn't.
            breathe = 0.20 + 0.10 * (0.5 + 0.5 * math.sin(self._tick * 1.0))
        else:
            centre_rgb, edge_rgb, accent_rgb = _PALETTE.get(
                self._state, _PALETTE["idle"]
            )

        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        # ── A) Atmosphere ─────────────────────────────────────
        atm_r = side * self._ATMOSPHERE_FRAC / 2.0
        atm = QRadialGradient(QPointF(cx, cy), atm_r)
        atm.setColorAt(0.0, QColor(*centre_rgb, int(60 + 70 * breathe)))
        atm.setColorAt(0.45, QColor(*edge_rgb, int(40 + 60 * breathe)))
        atm.setColorAt(0.80, QColor(*edge_rgb, int(20 + 25 * breathe)))
        atm.setColorAt(1.0, QColor(*edge_rgb, 0))
        p.setBrush(atm)
        p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(QPointF(cx, cy), atm_r, atm_r)

        # ── B) Halo ring ──────────────────────────────────────
        # Mid-radius soft band. The pulse modulates its brightness
        # rather than its size — feels like the orb is glowing
        # in waves, not bouncing.
        halo_r = side * self._HALO_FRAC / 2.0
        halo = QRadialGradient(QPointF(cx, cy), halo_r)
        halo.setColorAt(0.0, QColor(*centre_rgb,
                                     int(160 + 70 * breathe)))
        halo.setColorAt(0.55, QColor(*accent_rgb,
                                      int(100 + 90 * breathe)))
        halo.setColorAt(1.0, QColor(*edge_rgb, int(20 + 20 * breathe)))
        p.setBrush(halo)
        p.drawEllipse(QPointF(cx, cy), halo_r, halo_r)

        # ── C) Core ───────────────────────────────────────────
        # Compact dense centre — the orb's "body". Higher alpha so
        # it reads even at low window opacity.
        core_r = side * self._CORE_FRAC / 2.0
        core = QRadialGradient(QPointF(cx, cy - core_r * 0.10),
                                core_r)
        core.setColorAt(0.0, QColor(*centre_rgb, 250))
        core.setColorAt(0.45, QColor(*accent_rgb, 220))
        core.setColorAt(1.0, QColor(*edge_rgb, 180))
        p.setBrush(core)
        p.drawEllipse(QPointF(cx, cy), core_r, core_r)

        # ── D) Specular highlight ─────────────────────────────
        # Small bright spot offset up-left. Gives the orb a sense
        # of being a 3D sphere rather than a flat disc.
        hl_r = side * self._HIGHLIGHT_FRAC / 2.0
        hl_x = cx - core_r * 0.40
        hl_y = cy - core_r * 0.42
        hl = QRadialGradient(QPointF(hl_x, hl_y), hl_r)
        hl.setColorAt(0.0, QColor(255, 255, 255,
                                   int(140 + 80 * breathe)))
        hl.setColorAt(0.6, QColor(255, 255, 255,
                                   int(40 + 30 * breathe)))
        hl.setColorAt(1.0, QColor(255, 255, 255, 0))
        p.setBrush(hl)
        p.drawEllipse(QPointF(hl_x, hl_y), hl_r, hl_r)

        # ── State-specific overlay effects ────────────────────
        # Muted suppresses activity effects — no ripples, no
        # particles, no sweep. The orb sits quiet.
        if not self._muted:
            if self._state == "listening":
                self._paint_ripple(p, cx, cy, side, accent_rgb)
            elif self._state == "thinking":
                self._paint_particles(p, cx, cy, side, accent_rgb)
            elif self._state == "speaking":
                self._paint_sweep(p, cx, cy, side, accent_rgb)
        else:
            self._paint_mute_glyph(p, cx, cy, side)

        # ── JARVIS-mode vision HUD overlay ──
        # Only paints when vision is in an ACTIVE state. Off + error
        # = no overlay so the orb looks identical to a non-vision
        # build. Tracking = soft outer ring; intent flash = ring
        # pop. Light enough that it never competes with the orb's
        # primary state palette.
        if self._vision_state in ("starting", "tracking", "no_hand"):
            self._paint_vision_hud(p, cx, cy, side)

        p.end()

    def _paint_vision_hud(self, p, cx, cy, side):
        """Thin outer ring + per-gesture flash. Pure overlay — no
        cost when vision is off (the gating happens before this
        method is called)."""
        from PyQt6.QtCore import QPointF, Qt
        from PyQt6.QtGui import QColor, QPen
        # Outer ring radius — slightly OUTSIDE the orb's halo so
        # it reads as an additive HUD, not part of the orb.
        radius = side * 0.56
        # Base ring color by state.
        if self._vision_state == "tracking":
            base = QColor(109, 225, 255, 110)   # cyan, alive
        elif self._vision_state == "no_hand":
            base = QColor(180, 200, 220, 60)    # muted gray-blue
        elif self._vision_state == "starting":
            base = QColor(240, 183, 74, 120)    # amber
        else:
            base = QColor(109, 225, 255, 60)
        # Soft pulse keyed to the orb's tick (1.8 Hz feels alive
        # but not anxious).
        import math as _m
        pulse = 0.6 + 0.4 * _m.sin(self._tick * 1.8)
        ring_color = QColor(base)
        ring_color.setAlpha(int(base.alpha() * pulse))
        pen = QPen(ring_color, 1.5)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(QPointF(cx, cy), radius, radius)

        # Intent flash — a brighter ring pop, fades over ~0.45s.
        flash_age = self._tick - (self._vision_flash_at or 0.0)
        if 0 <= flash_age <= 0.45 and self._vision_flash_intent:
            t = 1.0 - (flash_age / 0.45)
            # Intent-specific accent
            if self._vision_flash_intent == "summon":
                flash = QColor(109, 225, 255, int(220 * t))
            elif self._vision_flash_intent == "cancel":
                flash = QColor(251, 113, 133, int(220 * t))
            elif self._vision_flash_intent == "confirm":
                flash = QColor(74, 222, 128, int(220 * t))
            elif self._vision_flash_intent == "right_click":
                flash = QColor(192, 132, 252, int(200 * t))   # purple
            else:   # 'click' (left)
                flash = QColor(240, 240, 240, int(160 * t))
            flash_pen = QPen(flash, 2.4)
            p.setPen(flash_pen)
            p.drawEllipse(QPointF(cx, cy),
                          radius + 4 * t, radius + 4 * t)

    def _paint_mute_glyph(self, p: QPainter,
                           cx: float, cy: float, side: float):
        """Small mic-off bar across the orb when muted. Subtle, just
        enough that a glance tells you 'mic is off' — not a giant
        red overlay. The diagonal stroke is the universal 'no'
        symbol shape; we keep it understated."""
        glyph_r = side * 0.30
        pen = QPen(QColor(255, 255, 255, 200))
        pen.setWidthF(max(2.0, side * 0.022))
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        # Diagonal line from upper-left to lower-right of the core.
        x1 = cx - glyph_r * 0.70
        y1 = cy - glyph_r * 0.70
        x2 = cx + glyph_r * 0.70
        y2 = cy + glyph_r * 0.70
        p.drawLine(QPointF(x1, y1), QPointF(x2, y2))

    # ── State-specific effect painters ──────────────────────────
    def _paint_ripple(self, p: QPainter,
                       cx: float, cy: float,
                       side: float, accent_rgb):
        """Concentric rings expanding outward and fading — the
        listening 'I'm hearing you' signal. Three rings phased so
        the surface always has motion."""
        t = self._tick - self._state_changed_at
        max_r = side * 0.46
        min_r = side * self._CORE_FRAC / 2.0
        # Three rings at evenly spaced phases.
        for i in range(3):
            phase = (t * 1.4 + i / 3.0) % 1.0
            r = min_r + (max_r - min_r) * phase
            alpha = int(200 * (1.0 - phase) ** 2)
            if alpha <= 4:
                continue
            pen = QPen(QColor(*accent_rgb, alpha))
            # Ring gets thinner as it expands — fades + thins.
            pen.setWidthF(max(0.8, 2.4 * (1.0 - phase)))
            p.setPen(pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(QPointF(cx, cy), r, r)

    def _paint_particles(self, p: QPainter,
                          cx: float, cy: float,
                          side: float, accent_rgb):
        """Three small bright dots orbiting the core at slightly
        different radii + speeds. Reads as 'something is being
        computed' without being twee."""
        orbit_r_base = side * 0.34
        t = self._tick
        p.setPen(Qt.PenStyle.NoPen)
        for i in range(3):
            speed = 1.6 + i * 0.4
            radius_jitter = math.sin(t * 0.7 + i) * (side * 0.04)
            r = orbit_r_base + radius_jitter
            theta = t * speed + i * (2 * math.pi / 3)
            x = cx + r * math.cos(theta)
            y = cy + r * math.sin(theta)
            spark = side * 0.025
            # Two-pass: faint halo + bright core.
            halo_grad = QRadialGradient(QPointF(x, y), spark * 2.5)
            halo_grad.setColorAt(0.0, QColor(*accent_rgb, 160))
            halo_grad.setColorAt(1.0, QColor(*accent_rgb, 0))
            p.setBrush(halo_grad)
            p.drawEllipse(QPointF(x, y), spark * 2.5, spark * 2.5)
            p.setBrush(QColor(255, 255, 255, 230))
            p.drawEllipse(QPointF(x, y), spark, spark)

    def _paint_sweep(self, p: QPainter,
                      cx: float, cy: float,
                      side: float, accent_rgb):
        """A brightness sweep travelling around the rim — looks
        like sound moving through the orb. We draw a thin arc
        whose position rotates with t and whose alpha tapers
        along its length."""
        rim_r = side * 0.42
        t = self._tick
        sweep_steps = 14
        arc_span = math.pi * 0.55  # ~100° arc
        head_theta = (t * 2.2) % (2 * math.pi)
        for i in range(sweep_steps):
            frac = i / float(sweep_steps - 1)   # 0..1 (1 = tail)
            theta = head_theta - arc_span * frac
            x = cx + rim_r * math.cos(theta)
            y = cy + rim_r * math.sin(theta)
            alpha = int(230 * (1.0 - frac) ** 1.4)
            if alpha <= 4:
                continue
            dot_r = side * 0.022 * (1.0 - 0.5 * frac)
            sweep_grad = QRadialGradient(QPointF(x, y), dot_r * 2.2)
            sweep_grad.setColorAt(0.0, QColor(*accent_rgb, alpha))
            sweep_grad.setColorAt(1.0, QColor(*accent_rgb, 0))
            p.setBrush(sweep_grad)
            p.setPen(Qt.PenStyle.NoPen)
            p.drawEllipse(QPointF(x, y), dot_r * 2.2, dot_r * 2.2)

    # ── animation tick ──────────────────────────────────────────
    def _on_tick(self):
        self._tick += self._FRAME_MS / 1000.0
        self.update()

    # ── mouse: drag + hit test ──────────────────────────────────
    def _inside_orb(self, pos: QPoint) -> bool:
        side = min(self.width(), self.height())
        # Use the atmosphere radius — outer feathered layer counts
        # as part of the orb for click purposes; the very corners
        # of the bounding box are still pass-through.
        r = side * self._ATMOSPHERE_FRAC / 2.0
        cx = self.width() / 2.0
        cy = self.height() / 2.0
        dx = pos.x() - cx
        dy = pos.y() - cy
        return (dx * dx + dy * dy) <= (r * r)

    # Pixel threshold separating a tap from a drag. Anything shorter
    # than this in either axis = click (toggle mute). Anything longer
    # = drag (move the orb). 6 px is conservative on a 1080p display.
    _TAP_THRESHOLD_PX = 6

    def mousePressEvent(self, event):
        if not self._inside_orb(event.pos()):
            event.ignore()
            return
        if event.button() == Qt.MouseButton.LeftButton:
            gpos = event.globalPosition().toPoint()
            self._press_global_pos = gpos
            self._drag_origin = gpos - self.frameGeometry().topLeft()
            event.accept()

    def mouseMoveEvent(self, event):
        if self._drag_origin is None:
            return
        if not (event.buttons() & Qt.MouseButton.LeftButton):
            return
        new_pos = event.globalPosition().toPoint() - self._drag_origin
        self.move(new_pos)
        event.accept()

    def mouseReleaseEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton:
            return
        if self._drag_origin is None:
            return
        # Tap vs drag — measure how far the press travelled. Short =
        # toggle mute; long = we moved the orb, just persist position.
        moved = 0
        if self._press_global_pos is not None:
            delta = (event.globalPosition().toPoint()
                     - self._press_global_pos)
            moved = max(abs(delta.x()), abs(delta.y()))
        self._drag_origin = None
        self._press_global_pos = None
        if moved < self._TAP_THRESHOLD_PX:
            self._on_tap()
        else:
            self._persist()

    def set_chat_overlay(self, chat) -> None:
        """Bind the chat panel to the orb so that tapping the orb
        toggles the chat open / closed. The orb is the ANCHOR; the
        chat is the expandable surface. Set by shell.GWindow after
        both overlays exist (chronology: orb + chat both spawned →
        orb.set_chat_overlay(chat) → tap is now wired)."""
        self._chat_overlay = chat

    def _on_tap(self):
        """Tap (no drag) on the orb. Primary action: toggle the chat
        panel. If no chat overlay is bound (smoke test / degraded
        mode), fall through to toggling the mic so the gesture is
        never wasted."""
        if self._chat_overlay is not None and hasattr(
            self._chat_overlay, "toggle"
        ):
            try:
                self._chat_overlay.toggle()
                print(f"[Orb] tap -> chat "
                      f"{'open' if self._chat_overlay.is_open() else 'closed'}")
                return
            except Exception as exc:
                print(f"[Orb] chat.toggle() failed: {exc}")
        # Fallback when no chat bound — toggle mute. Better to do
        # SOMETHING than swallow the gesture silently.
        self._toggle_mute()

    def _toggle_mute(self):
        """Toggle the mic. Routed from the right-click menu (primary
        path now that tap is bound to chat) and from _on_tap's
        fallback. Same bridge.set_mic_enabled call the dashboard
        mic button uses."""
        new_enabled = self._muted   # currently muted → enable mic
        if self._bridge is not None and hasattr(
            self._bridge, "set_mic_enabled"
        ):
            try:
                self._bridge.set_mic_enabled(new_enabled)
                return
            except Exception as exc:
                print(f"[Orb] bridge.set_mic_enabled failed: {exc}")
        # Fallback — direct worker toggle, then optimistic visual.
        voice = self._voice
        if voice is not None and hasattr(voice, "listening"):
            voice.listening = new_enabled
            try:
                import voice as _vm
                _vm.set_mic_muted(not new_enabled)
            except Exception:
                pass
            self.set_muted(not new_enabled)
            print(f"[Orb] fallback toggle: mic "
                  f"{'enabled' if new_enabled else 'muted'}")
            return
        print("[Orb] toggle-mute had no bridge AND no worker — "
              "nothing to toggle")

    def mouseDoubleClickEvent(self, event):
        """Double-click the orb → bring the dashboard window
        forward (if parented). Keep it simple: no toggle, just
        'show and raise', so this never accidentally hides G."""
        if not self._inside_orb(event.pos()):
            return
        if self._parent_app is None:
            return
        try:
            self._parent_app.show()
            self._parent_app.raise_()
            self._parent_app.activateWindow()
        except Exception as exc:
            print(f"[Orb] couldn't surface dashboard: {exc}")

    def wheelEvent(self, event):
        if not self._inside_orb(event.position().toPoint()):
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return
        step = 10 if delta > 0 else -10
        new = max(
            self._MIN_SIZE_PX,
            min(self._MAX_SIZE_PX, self.width() + step),
        )
        self.resize(new, new)
        self._persist()

    # ── context menu ────────────────────────────────────────────
    def _open_menu(self, pos: QPoint):
        menu = QMenu(self)

        # Live opacity slider
        opacity_action = QWidgetAction(menu)
        box = QWidget()
        lay = QVBoxLayout(box)
        lay.setContentsMargins(10, 4, 10, 4)
        lbl = QLabel(f"Opacity: {int(self.windowOpacity() * 100)}%")
        lay.addWidget(lbl)
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setMinimum(15)
        slider.setMaximum(100)
        slider.setValue(int(self.windowOpacity() * 100))
        def _on_change(v):
            self.setWindowOpacity(v / 100.0)
            lbl.setText(f"Opacity: {v}%")
        slider.valueChanged.connect(_on_change)
        slider.sliderReleased.connect(self._persist)
        lay.addWidget(slider)
        opacity_action.setDefaultWidget(box)
        menu.addAction(opacity_action)
        menu.addSeparator()

        # Mic toggle — tap on the orb is now wired to open chat,
        # so mute lives here in the right-click menu instead.
        mute_label = ("Unmute mic" if self._muted else "Mute mic")
        mute_action = QAction(mute_label, self)
        mute_action.triggered.connect(self._toggle_mute)
        menu.addAction(mute_action)

        if self._chat_overlay is not None:
            chat_label = (
                "Hide chat" if self._chat_overlay.is_open()
                else "Show chat"
            )
            chat_action = QAction(chat_label, self)
            chat_action.triggered.connect(self._chat_overlay.toggle)
            menu.addAction(chat_action)

        menu.addSeparator()

        if self._parent_app is not None:
            open_dash = QAction("Open dashboard", self)
            open_dash.triggered.connect(self._open_dashboard)
            menu.addAction(open_dash)

        reset = QAction("Reset position", self)
        reset.triggered.connect(self._reset_position)
        menu.addAction(reset)

        menu.addSeparator()
        quit_action = QAction("Quit G", self)
        quit_action.triggered.connect(QApplication.quit)
        menu.addAction(quit_action)

        menu.exec(self.mapToGlobal(pos))

    def _open_dashboard(self):
        if self._parent_app is None:
            return
        try:
            self._parent_app.show()
            self._parent_app.raise_()
            self._parent_app.activateWindow()
        except Exception as exc:
            print(f"[Orb] open_dashboard error: {exc}")

    def _reset_position(self):
        screen = QApplication.primaryScreen().availableGeometry()
        margin = 36
        self.move(
            screen.right() - self.width() - margin,
            screen.bottom() - self.height() - margin,
        )
        self._persist()

    # ── persistence ─────────────────────────────────────────────
    def _persist(self):
        d = _load_settings()
        d.setdefault("orb", {})
        d["orb"]["pos"] = [self.x(), self.y()]
        d["orb"]["size_px"] = self.width()
        d["orb"]["opacity"] = round(self.windowOpacity(), 3)
        _save_settings(d)


# ── No standalone entry ─────────────────────────────────────────
# The orb is NOT a separate program. It's a surface of the running
# G process, spawned by shell.GWindow alongside the dashboard so
# they share the same QApplication, the same VoiceWorker, the same
# mute, the same brain, the same memory. Running `python
# overlay_orb.py` was the source of "mute doesn't sync" / "closing
# one leaves the other" — two processes, two copies of the brain,
# two .env load points. That mode is gone.
#
# Run G with: python main.py
if __name__ == "__main__":
    print("\n  overlay_orb.py is a MODULE, not a launcher.\n"
          "  The orb is spawned automatically by `python main.py`\n"
          "  inside the same process as the dashboard so they share\n"
          "  state. Run that instead.\n")
    sys.exit(1)
