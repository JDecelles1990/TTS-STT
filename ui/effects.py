"""Dynamic iridescent aurora backdrop, mouse-hover spotlight, and click-ripple widgets."""

from __future__ import annotations

from dataclasses import dataclass, field
import math

from PySide6.QtCore import (
    QEasingCurve,
    QPointF,
    QRect,
    QRectF,
    QVariantAnimation,
    Qt,
)
from PySide6.QtGui import (
    QColor,
    QConicalGradient,
    QEnterEvent,
    QFont,
    QGuiApplication,
    QLinearGradient,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QRadialGradient,
)
from PySide6.QtWidgets import QPushButton, QWidget

from core.models import OverlayState


def _is_offscreen() -> bool:
    return QGuiApplication.platformName().lower() == "offscreen"


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * max(0.0, min(1.0, t))


def lerp_color(c1: QColor, c2: QColor, t: float) -> QColor:
    clamped = max(0.0, min(1.0, t))
    return QColor(
        int(round(c1.red() + (c2.red() - c1.red()) * clamped)),
        int(round(c1.green() + (c2.green() - c1.green()) * clamped)),
        int(round(c1.blue() + (c2.blue() - c1.blue()) * clamped)),
        int(round(c1.alpha() + (c2.alpha() - c1.alpha()) * clamped)),
    )


@dataclass(frozen=True, slots=True)
class AuraPalette:
    """Color recipe for the iridescent aurora orbs, border prism, and cursor spotlight."""

    orb_a: QColor
    orb_b: QColor
    orb_c: QColor
    spotlight: QColor
    ripple: QColor
    rim_colors: tuple[QColor, QColor, QColor, QColor]
    intensity: float = 1.0


NEON_HALO_MARGIN = 10

STATE_PALETTES: dict[str, AuraPalette] = {
    OverlayState.IDLE_WAIT_PASTE.value: AuraPalette(
        orb_a=QColor(0, 240, 255, 58),     # Electric neon cyan
        orb_b=QColor(139, 92, 246, 54),    # Neon violet
        orb_c=QColor(255, 46, 147, 46),    # Hot neon magenta
        spotlight=QColor(96, 225, 255, 62),
        ripple=QColor(0, 240, 255, 165),
        rim_colors=(
            QColor(0, 240, 255, 255),      # Electric cyan
            QColor(157, 78, 221, 255),     # Neon purple
            QColor(255, 46, 147, 255),     # Neon pink/magenta
            QColor(0, 245, 212, 255),      # Laser mint
        ),
        intensity=0.98,
    ),
    OverlayState.STT_LISTENING.value: AuraPalette(
        orb_a=QColor(0, 245, 160, 74),     # Neon emerald
        orb_b=QColor(0, 229, 255, 68),     # Laser cyan
        orb_c=QColor(167, 139, 250, 58),   # Neon violet
        spotlight=QColor(0, 245, 160, 76),
        ripple=QColor(0, 245, 160, 185),
        rim_colors=(
            QColor(0, 245, 160, 255),
            QColor(0, 229, 255, 255),
            QColor(168, 85, 247, 255),
            QColor(52, 211, 153, 255),
        ),
        intensity=1.14,
    ),
    OverlayState.STT_CLEARED_WAIT_PASTE.value: AuraPalette(
        orb_a=QColor(255, 196, 0, 68),     # Neon amber gold
        orb_b=QColor(255, 77, 121, 64),    # Neon coral rose
        orb_c=QColor(240, 66, 255, 56),    # Neon fuchsia
        spotlight=QColor(255, 196, 0, 72),
        ripple=QColor(255, 122, 69, 185),
        rim_colors=(
            QColor(255, 200, 0, 255),
            QColor(255, 77, 121, 255),
            QColor(236, 72, 153, 255),
            QColor(0, 240, 255, 255),
        ),
        intensity=1.12,
    ),
    OverlayState.TTS_SPEAKING.value: AuraPalette(
        orb_a=QColor(0, 240, 255, 76),     # Electric cyan
        orb_b=QColor(147, 51, 234, 72),    # Neon violet
        orb_c=QColor(255, 46, 147, 64),    # Hot magenta
        spotlight=QColor(147, 210, 255, 78),
        ripple=QColor(192, 132, 252, 185),
        rim_colors=(
            QColor(0, 240, 255, 255),
            QColor(147, 51, 234, 255),
            QColor(255, 46, 147, 255),
            QColor(0, 245, 212, 255),
        ),
        intensity=1.20,
    ),
    "TRANSLATING": AuraPalette(
        orb_a=QColor(0, 245, 255, 80),     # Prismatic laser cyan
        orb_b=QColor(255, 56, 224, 78),    # Neon fuchsia
        orb_c=QColor(255, 214, 10, 62),    # Electric gold
        spotlight=QColor(255, 92, 240, 82),
        ripple=QColor(0, 240, 255, 195),
        rim_colors=(
            QColor(0, 245, 255, 255),
            QColor(255, 56, 224, 255),
            QColor(255, 214, 10, 255),
            QColor(129, 140, 248, 255),
        ),
        intensity=1.26,
    ),
}


@dataclass(slots=True)
class ClickRipple:
    """Expanding radial shockwave triggered by mouse clicks."""

    center: QPointF
    age_s: float = 0.0
    duration_s: float = 0.52
    max_radius: float = 175.0
    color: QColor = field(default_factory=lambda: QColor(125, 211, 252, 150))

    @property
    def progress(self) -> float:
        return max(0.0, min(1.0, self.age_s / max(0.01, self.duration_s)))

    @property
    def alive(self) -> bool:
        return self.age_s < self.duration_s


class IridescentBackdropController:
    """Computes animated iridescent backdrop, smooth palette morphs, hover spotlight, and ripples."""

    def __init__(self) -> None:
        self._phase: float = 0.0
        self._rim_angle: float = 0.0
        self._shimmer_angle: float = 0.0

        initial = STATE_PALETTES[OverlayState.IDLE_WAIT_PASTE.value]
        self._current_palette: AuraPalette = initial
        self._target_palette: AuraPalette = initial
        self._target_key: str = OverlayState.IDLE_WAIT_PASTE.value

        self._hover_active: bool = False
        self._hover_alpha: float = 0.0
        self._target_cursor: QPointF = QPointF(0.0, 0.0)
        self._smooth_cursor: QPointF = QPointF(0.0, 0.0)
        self._has_cursor_pos: bool = False

        self._ripples: list[ClickRipple] = []

    @property
    def target_key(self) -> str:
        return self._target_key

    @property
    def hover_alpha(self) -> float:
        return self._hover_alpha

    @property
    def active_ripples(self) -> list[ClickRipple]:
        return list(self._ripples)

    def set_visual_state(self, state: OverlayState, *, translating: bool = False) -> None:
        """Select target state palette for smooth RGB morphing."""
        key = "TRANSLATING" if translating else state.value
        self._target_key = key
        self._target_palette = STATE_PALETTES.get(
            key, STATE_PALETTES[OverlayState.IDLE_WAIT_PASTE.value]
        )

    def set_hover(self, pos: QPointF) -> None:
        """Track mouse cursor smoothly inside the overlay window."""
        self._hover_active = True
        self._target_cursor = QPointF(pos)
        if not self._has_cursor_pos:
            self._smooth_cursor = QPointF(pos)
            self._has_cursor_pos = True

    def clear_hover(self) -> None:
        """Begin smooth fade-out of the cursor spotlight when pointer leaves."""
        self._hover_active = False

    def trigger_ripple(self, pos: QPointF, *, max_radius: float = 175.0) -> None:
        """Spawn a luminous expanding click ripple at pos."""
        self._ripples.append(
            ClickRipple(
                center=QPointF(pos),
                max_radius=max_radius,
                color=QColor(self._current_palette.ripple),
            )
        )
        if len(self._ripples) > 6:
            self._ripples = self._ripples[-6:]

    def step(self, dt_s: float) -> None:
        """Advance orbital aurora motion, palette morphing, cursor easing, and ripples."""
        dt = max(0.001, min(0.08, dt_s))
        speed_mult = 1.65 if self._target_key == "TRANSLATING" else (
            1.25 if self._target_key in (
                OverlayState.TTS_SPEAKING.value,
                OverlayState.STT_LISTENING.value,
            ) else 0.78
        )
        self._phase = (self._phase + dt * 0.95 * speed_mult) % (2.0 * math.pi * 12.0)
        self._rim_angle = (self._rim_angle + dt * 44.0 * speed_mult) % 360.0
        self._shimmer_angle = (self._shimmer_angle - dt * 112.0 * speed_mult) % 360.0

        # Smooth palette morph (~420ms exponential easing)
        blend = min(1.0, dt * 6.5)
        cur = self._current_palette
        tgt = self._target_palette
        self._current_palette = AuraPalette(
            orb_a=lerp_color(cur.orb_a, tgt.orb_a, blend),
            orb_b=lerp_color(cur.orb_b, tgt.orb_b, blend),
            orb_c=lerp_color(cur.orb_c, tgt.orb_c, blend),
            spotlight=lerp_color(cur.spotlight, tgt.spotlight, blend),
            ripple=lerp_color(cur.ripple, tgt.ripple, blend),
            rim_colors=(
                lerp_color(cur.rim_colors[0], tgt.rim_colors[0], blend),
                lerp_color(cur.rim_colors[1], tgt.rim_colors[1], blend),
                lerp_color(cur.rim_colors[2], tgt.rim_colors[2], blend),
                lerp_color(cur.rim_colors[3], tgt.rim_colors[3], blend),
            ),
            intensity=lerp(cur.intensity, tgt.intensity, blend),
        )

        # Cursor spotlight spring/lerp tracking
        target_alpha = 1.0 if self._hover_active else 0.0
        self._hover_alpha = lerp(self._hover_alpha, target_alpha, min(1.0, dt * 11.0))
        if self._has_cursor_pos:
            follow = min(1.0, dt * 16.0)
            self._smooth_cursor = QPointF(
                lerp(self._smooth_cursor.x(), self._target_cursor.x(), follow),
                lerp(self._smooth_cursor.y(), self._target_cursor.y(), follow),
            )

        # Advance click ripples
        if self._ripples:
            for r in self._ripples:
                r.age_s += dt
            self._ripples = [r for r in self._ripples if r.alive]

    def paint_backdrop(
        self,
        painter: QPainter,
        rect: QRect,
        corner_radius: float,
        *,
        halo_margin: float = NEON_HALO_MARGIN,
    ) -> None:
        """Paint shimmering outer neon halo, obsidian frosted glass, aurora orbs, spotlight, and ripples."""
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        margin = max(0.0, float(halo_margin))
        bounds = (
            QRectF(rect).adjusted(margin, margin, -margin, -margin)
            if margin > 0.0
            else QRectF(rect)
        )
        card_w = max(1.0, bounds.width())
        card_h = max(1.0, bounds.height())

        clip_path = QPainterPath()
        clip_path.addRoundedRect(bounds, corner_radius, corner_radius)

        pal = self._current_palette
        breath = 0.90 + 0.14 * math.sin(self._phase * 1.4)
        shimmer_pulse = 0.88 + 0.18 * math.sin(self._phase * 3.2)
        scale_alpha = pal.intensity * breath

        # 0) Outer feathered shimmering neon lights bloom halo (in the transparent gutter!)
        if margin >= 2.0:
            self._paint_neon_box_glow(
                painter,
                clip_path,
                bounds,
                pal,
                shimmer_pulse,
                outer_only=True,
            )

        painter.save()
        painter.setClipPath(clip_path)

        # 1) Deep obsidian frosted glass base gradient
        base_grad = QLinearGradient(bounds.left(), bounds.top(), bounds.right(), bounds.bottom())
        base_grad.setColorAt(0.0, QColor(11, 12, 20, 232))
        base_grad.setColorAt(0.55, QColor(9, 10, 17, 226))
        base_grad.setColorAt(1.0, QColor(14, 11, 24, 232))
        painter.fillPath(clip_path, base_grad)

        # 2) Three drifting iridescent aurora orbs (Lissajous orbits)
        orb_specs = (
            (
                bounds.left() + card_w * (0.20 + 0.17 * math.cos(self._phase * 0.72)),
                bounds.top() + card_h * (0.26 + 0.24 * math.sin(self._phase * 0.58)),
                max(card_w * 0.44, 220.0),
                pal.orb_a,
            ),
            (
                bounds.left() + card_w * (0.76 + 0.16 * math.sin(self._phase * 0.64 + 1.4)),
                bounds.top() + card_h * (0.68 + 0.22 * math.cos(self._phase * 0.82 + 0.8)),
                max(card_w * 0.46, 230.0),
                pal.orb_b,
            ),
            (
                bounds.left() + card_w * (0.50 + 0.25 * math.cos(self._phase * 0.48 + 2.8)),
                bounds.top() + card_h * (0.18 + 0.30 * math.sin(self._phase * 0.91 + 2.1)),
                max(card_w * 0.38, 195.0),
                pal.orb_c,
            ),
        )
        for cx, cy, radius, base_col in orb_specs:
            orb = QRadialGradient(cx, cy, radius)
            c_center = QColor(base_col)
            c_center.setAlpha(min(255, int(base_col.alpha() * scale_alpha)))
            c_mid = QColor(base_col)
            c_mid.setAlpha(min(255, int(base_col.alpha() * 0.38 * scale_alpha)))
            c_edge = QColor(base_col.red(), base_col.green(), base_col.blue(), 0)
            orb.setColorAt(0.0, c_center)
            orb.setColorAt(0.52, c_mid)
            orb.setColorAt(1.0, c_edge)
            painter.fillRect(bounds, orb)

        # 3) Magnetic interactive mouse-hover spotlight
        if self._hover_alpha > 0.01 and self._has_cursor_pos:
            spot_radius = 185.0
            spot = QRadialGradient(self._smooth_cursor, spot_radius)
            s_core = QColor(pal.spotlight)
            s_core.setAlpha(min(255, int(pal.spotlight.alpha() * self._hover_alpha * 1.15)))
            s_mid = QColor(pal.orb_c)
            s_mid.setAlpha(min(255, int(36 * self._hover_alpha)))
            s_out = QColor(s_core.red(), s_core.green(), s_core.blue(), 0)
            spot.setColorAt(0.0, s_core)
            spot.setColorAt(0.42, s_mid)
            spot.setColorAt(1.0, s_out)
            painter.fillRect(bounds, spot)

        # 4) Subtle upper glass specular reflection highlight
        sheen_h = min(68.0, card_h * 0.35)
        sheen = QLinearGradient(bounds.left(), bounds.top(), bounds.left(), bounds.top() + sheen_h)
        sheen.setColorAt(0.0, QColor(255, 255, 255, 22))
        sheen.setColorAt(0.45, QColor(255, 255, 255, 6))
        sheen.setColorAt(1.0, QColor(255, 255, 255, 0))
        painter.fillRect(QRectF(bounds.left(), bounds.top(), card_w, sheen_h), sheen)

        # 5) Interactive expanding click ripples
        for ripple in self._ripples:
            p = ripple.progress
            eased = 1.0 - (1.0 - p) ** 3  # OutCubic
            fade = max(0.0, 1.0 - p) ** 1.45
            rad = max(6.0, ripple.max_radius * eased)

            burst = QRadialGradient(ripple.center, rad)
            inner_col = QColor(ripple.color)
            inner_col.setAlpha(int(52 * fade))
            ring_col = QColor(ripple.color)
            ring_col.setAlpha(int(135 * fade))
            zero_col = QColor(ripple.color.red(), ripple.color.green(), ripple.color.blue(), 0)
            burst.setColorAt(0.0, zero_col)
            burst.setColorAt(0.68, inner_col)
            burst.setColorAt(0.92, ring_col)
            burst.setColorAt(1.0, zero_col)
            painter.fillRect(bounds, burst)

            ring_pen_col = QColor(255, 255, 255, int(125 * fade))
            painter.setPen(QPen(ring_pen_col, 1.4))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(ripple.center, rad * 0.92, rad * 0.92)

        painter.restore()

        # 6) Shimmering neon tube border line + traveling white-hot shimmer comet + cursor hotspot
        self._paint_neon_box_glow(
            painter,
            clip_path,
            bounds,
            pal,
            shimmer_pulse,
            outer_only=False,
        )

        painter.restore()

    def _make_conical_rim(
        self,
        bounds: QRectF,
        colors: tuple[QColor, QColor, QColor, QColor],
        angle: float,
        alpha: int,
    ) -> QConicalGradient:
        grad = QConicalGradient(bounds.center(), angle)
        stops = (0.00, 0.25, 0.50, 0.75, 1.00)
        seq = (colors[0], colors[1], colors[2], colors[3], colors[0])
        for stop, col in zip(stops, seq, strict=True):
            c = QColor(col)
            c.setAlpha(max(0, min(255, alpha)))
            grad.setColorAt(stop, c)
        return grad

    def _paint_neon_box_glow(
        self,
        painter: QPainter,
        border_path: QPainterPath,
        bounds: QRectF,
        pal: AuraPalette,
        shimmer_pulse: float,
        *,
        outer_only: bool,
    ) -> None:
        hover_boost = 1.0 + 0.24 * self._hover_alpha
        painter.setBrush(Qt.BrushStyle.NoBrush)

        if outer_only:
            # Multi-pass feathered neon bloom radiating outward into the transparent halo gutter
            bloom_passes = (
                (16.0, int(18 * shimmer_pulse * hover_boost)),
                (11.0, int(34 * shimmer_pulse * hover_boost)),
                (7.0, int(62 * shimmer_pulse * hover_boost)),
                (4.0, int(112 * shimmer_pulse * hover_boost)),
            )
            for width, alpha in bloom_passes:
                grad = self._make_conical_rim(bounds, pal.rim_colors, self._rim_angle, alpha)
                pen = QPen(grad, width)
                pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
                painter.setPen(pen)
                painter.drawPath(border_path)
            return

        # Crisp neon tube spine + inner glow
        tube_width = 2.0
        tube_grad = self._make_conical_rim(
            bounds,
            pal.rim_colors,
            self._rim_angle,
            min(255, int(235 * shimmer_pulse)),
        )
        tube_pen = QPen(tube_grad, tube_width)
        tube_pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(tube_pen)
        painter.drawPath(border_path)

        # Crisp luminous inner white-neon filament along the center of the tube
        filament = QConicalGradient(bounds.center(), self._shimmer_angle)
        filament.setColorAt(0.00, QColor(255, 255, 255, 42))
        filament.setColorAt(0.08, QColor(255, 255, 255, int(230 * shimmer_pulse)))
        filament.setColorAt(0.14, QColor(186, 242, 255, 160))
        filament.setColorAt(0.24, QColor(255, 255, 255, 26))
        filament.setColorAt(0.50, QColor(255, 255, 255, 38))
        filament.setColorAt(0.57, QColor(255, 255, 255, int(195 * shimmer_pulse)))
        filament.setColorAt(0.64, QColor(244, 180, 255, 130))
        filament.setColorAt(0.74, QColor(255, 255, 255, 24))
        filament.setColorAt(1.00, QColor(255, 255, 255, 42))
        painter.setPen(QPen(filament, 1.35))
        painter.drawPath(border_path)

        # Extra bright outer shimmer comet sparks racing along the neon line
        comet = QConicalGradient(bounds.center(), self._shimmer_angle)
        comet.setColorAt(0.00, QColor(255, 255, 255, 0))
        comet.setColorAt(0.06, QColor(0, 245, 255, int(115 * shimmer_pulse)))
        comet.setColorAt(0.09, QColor(255, 255, 255, int(170 * shimmer_pulse)))
        comet.setColorAt(0.13, QColor(255, 70, 210, int(95 * shimmer_pulse)))
        comet.setColorAt(0.20, QColor(255, 255, 255, 0))
        comet.setColorAt(0.54, QColor(255, 255, 255, 0))
        comet.setColorAt(0.58, QColor(255, 255, 255, int(130 * shimmer_pulse)))
        comet.setColorAt(0.63, QColor(0, 245, 255, 0))
        comet.setColorAt(1.00, QColor(255, 255, 255, 0))
        painter.setPen(QPen(comet, 5.2))
        painter.drawPath(border_path)

        # Magnetic mouse-hover edge glow hotspot
        if self._hover_alpha > 0.05 and self._has_cursor_pos:
            edge_spot = QRadialGradient(self._smooth_cursor, 145.0)
            edge_spot.setColorAt(0.0, QColor(255, 255, 255, int(215 * self._hover_alpha)))
            edge_spot.setColorAt(0.45, QColor(0, 240, 255, int(125 * self._hover_alpha)))
            edge_spot.setColorAt(1.0, QColor(255, 255, 255, 0))
            painter.setPen(QPen(edge_spot, 3.0))
            painter.drawPath(border_path)


class InteractiveGlassButton(QPushButton):
    """Animated glass button with hover iridescent sheen, magnetic glow, and click ripple."""

    def __init__(
        self,
        label: str,
        *,
        variant: str = "control",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(label, parent)
        self._variant = variant
        self._hover_progress: float = 0.0
        self._press_progress: float = 0.0
        self._active_glow: bool = False
        self._shimmer_phase: float = 0.0
        self._local_cursor: QPointF = QPointF(0.0, 0.0)
        self._has_local_cursor: bool = False
        self._ripple_center: QPointF = QPointF(0.0, 0.0)
        self._ripple_progress: float = 1.0

        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMouseTracking(True)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setFlat(True)

        font = QFont("Segoe UI")
        font.setPixelSize(12)
        font.setWeight(QFont.Weight.DemiBold if variant in ("pill", "accent") else QFont.Weight.Medium)
        self.setFont(font)
        self.setMinimumHeight(28)

        # Hover transition animation
        self._hover_anim = QVariantAnimation(self)
        self._hover_anim.setDuration(180)
        self._hover_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._hover_anim.valueChanged.connect(self._on_hover_value)

        # Press spring feedback animation
        self._press_anim = QVariantAnimation(self)
        self._press_anim.setDuration(120)
        self._press_anim.setEasingCurve(QEasingCurve.Type.OutQuad)
        self._press_anim.valueChanged.connect(self._on_press_value)

        # Click ripple wave animation
        self._ripple_anim = QVariantAnimation(self)
        self._ripple_anim.setDuration(380)
        self._ripple_anim.setStartValue(0.0)
        self._ripple_anim.setEndValue(1.0)
        self._ripple_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._ripple_anim.valueChanged.connect(self._on_ripple_value)

        self.setStyleSheet("QPushButton { background: transparent; border: none; padding: 4px 10px; }")

    @property
    def hover_progress(self) -> float:
        return self._hover_progress

    @property
    def ripple_progress(self) -> float:
        return self._ripple_progress

    def set_active_glow(self, active: bool) -> None:
        """Highlight button with active cyan/violet aura (e.g., speaking or translating)."""
        if self._active_glow != active:
            self._active_glow = active
            self.update()

    def advance_shimmer(self, phase: float) -> None:
        """Advance shared iridescent phase from parent window animation loop."""
        self._shimmer_phase = phase
        if self._active_glow or self._hover_progress > 0.02:
            self.update()

    def _on_hover_value(self, value: object) -> None:
        if isinstance(value, (int, float)):
            self._hover_progress = float(value)
            self.update()

    def _on_press_value(self, value: object) -> None:
        if isinstance(value, (int, float)):
            self._press_progress = float(value)
            self.update()

    def _on_ripple_value(self, value: object) -> None:
        if isinstance(value, (int, float)):
            self._ripple_progress = float(value)
            self.update()

    def _animate_hover(self, target: float) -> None:
        if _is_offscreen():
            self._hover_progress = target
            self.update()
            return
        self._hover_anim.stop()
        self._hover_anim.setStartValue(self._hover_progress)
        self._hover_anim.setEndValue(target)
        self._hover_anim.start()

    def _animate_press(self, target: float) -> None:
        if _is_offscreen():
            self._press_progress = target
            self.update()
            return
        self._press_anim.stop()
        self._press_anim.setStartValue(self._press_progress)
        self._press_anim.setEndValue(target)
        self._press_anim.start()

    def trigger_click_ripple(self, pos: QPointF | None = None) -> None:
        """Start an internal circular ripple from pos (or button center)."""
        self._ripple_center = (
            QPointF(pos)
            if pos is not None
            else QPointF(self.width() / 2.0, self.height() / 2.0)
        )
        if _is_offscreen():
            self._ripple_progress = 0.45
            self.update()
            return
        self._ripple_anim.stop()
        self._ripple_progress = 0.0
        self._ripple_anim.start()

    def enterEvent(self, event: QEnterEvent) -> None:  # noqa: N802
        self._local_cursor = event.position()
        self._has_local_cursor = True
        self._animate_hover(1.0)
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._has_local_cursor = False
        self._animate_hover(0.0)
        self._animate_press(0.0)
        super().leaveEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self._local_cursor = event.position()
        self._has_local_cursor = True
        self.update()
        super().mouseMoveEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self.isEnabled():
            self._animate_press(1.0)
            self.trigger_click_ripple(event.position())
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self._animate_press(0.0)
        super().mouseReleaseEvent(event)

    def _corner_radius(self) -> float:
        return min(14.0, self.height() / 2.0)

    def _paint_button_surface(self, painter: QPainter, rect: QRectF, radius: float) -> None:
        enabled = self.isEnabled()
        h = self._hover_progress if enabled else 0.0
        p = self._press_progress if enabled else 0.0
        active = 1.0 if (self._active_glow and enabled) else 0.0

        path = QPainterPath()
        path.addRoundedRect(rect, radius, radius)

        painter.save()
        painter.setClipPath(path)

        # Base translucent glass fill
        if self._variant == "danger":
            bg = lerp_color(QColor(255, 255, 255, 16), QColor(239, 68, 68, 175), h)
            painter.fillPath(path, bg)
        elif self._variant == "accent":
            grad = QLinearGradient(0.0, 0.0, rect.width(), rect.height())
            shift = 0.5 + 0.5 * math.sin(self._shimmer_phase)
            c_left = lerp_color(QColor(56, 189, 248, 42), QColor(56, 189, 248, 118), max(h, active))
            c_right = lerp_color(QColor(168, 85, 247, 42), QColor(232, 121, 249, 115), max(h, active * shift))
            grad.setColorAt(0.0, c_left)
            grad.setColorAt(1.0, c_right)
            painter.fillPath(path, grad)
        else:
            grad = QLinearGradient(0.0, 0.0, rect.width(), rect.height())
            c_a = lerp_color(QColor(255, 255, 255, 14), QColor(56, 189, 248, 62), max(h * 0.85, active * 0.95))
            c_b = lerp_color(QColor(255, 255, 255, 10), QColor(168, 85, 247, 56), max(h * 0.75, active * 0.85))
            grad.setColorAt(0.0, c_a)
            grad.setColorAt(1.0, c_b)
            painter.fillPath(path, grad)

        # Local cursor sheen inside button
        if h > 0.02 and self._has_local_cursor:
            spot = QRadialGradient(self._local_cursor, max(rect.width() * 0.7, 36.0))
            spot_col = QColor(255, 210, 210, int(90 * h)) if self._variant == "danger" else QColor(255, 255, 255, int(72 * h))
            spot.setColorAt(0.0, spot_col)
            spot.setColorAt(1.0, QColor(255, 255, 255, 0))
            painter.fillPath(path, spot)

        # Press flash luminance
        if p > 0.02:
            painter.fillPath(path, QColor(255, 255, 255, int(44 * p)))

        # Expanding click ripple inside pill
        if self._ripple_progress < 0.99:
            max_r = max(rect.width(), rect.height()) * 1.15
            rad = max(3.0, max_r * self._ripple_progress)
            fade = max(0.0, 1.0 - self._ripple_progress)
            rip_color = QColor(254, 202, 202, int(155 * fade)) if self._variant == "danger" else QColor(125, 211, 252, int(165 * fade))
            rg = QRadialGradient(self._ripple_center, rad)
            rg.setColorAt(0.0, QColor(rip_color.red(), rip_color.green(), rip_color.blue(), int(rip_color.alpha() * 0.45)))
            rg.setColorAt(0.75, rip_color)
            rg.setColorAt(1.0, QColor(rip_color.red(), rip_color.green(), rip_color.blue(), 0))
            painter.fillPath(path, rg)

        painter.restore()

        # Luminous hover / active border
        if self._variant == "danger":
            border_col = lerp_color(QColor(255, 255, 255, 36), QColor(252, 165, 165, 230), h)
            painter.setPen(QPen(border_col, 1.1))
        elif h > 0.05 or active > 0.05:
            border_grad = QLinearGradient(0.0, 0.0, rect.width(), rect.height())
            boost = max(h, active)
            border_grad.setColorAt(0.0, QColor(56, 189, 248, int(80 + 150 * boost)))
            border_grad.setColorAt(0.5, QColor(167, 139, 250, int(70 + 145 * boost)))
            border_grad.setColorAt(1.0, QColor(244, 114, 182, int(70 + 145 * boost)))
            painter.setPen(QPen(border_grad, 1.25))
        else:
            alpha = 42 if enabled else 20
            painter.setPen(QPen(QColor(255, 255, 255, alpha), 1.0))

        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(path)

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        inset = 0.75 + 0.55 * self._press_progress
        rect = QRectF(self.rect()).adjusted(inset, inset, -inset, -inset)
        radius = self._corner_radius()
        self._paint_button_surface(painter, rect, radius)

        text_color = QColor("#FFFFFF") if self.isEnabled() else QColor(255, 255, 255, 95)
        painter.setPen(text_color)
        painter.setFont(self.font())
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, self.text())


class IridescentLanguagePill(InteractiveGlassButton):
    """Top-left rounded pill with crisp white/prismatic border and glowing pulsing mic beacon."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("👄 Auto · EN", variant="pill", parent=parent)
        self.setObjectName("LanguagePill")
        self._listening = False
        self._translating = False
        self._pulse_phase = 0.0
        self._audio_level = 0.0
        self.setMinimumHeight(28)

    def set_listening(self, listening: bool) -> None:
        if self._listening != listening:
            self._listening = listening
            if not listening:
                self._audio_level = 0.0
            self.updateGeometry()
            self.update()

    def set_audio_level(self, level: float) -> None:
        """Modulate the listening indicator halo with live RMS input level (0.0..1.0)."""
        clamped = max(0.0, min(1.0, float(level)))
        if abs(self._audio_level - clamped) > 0.02:
            self._audio_level = clamped
            if self._listening:
                self.update()

    def set_translating(self, translating: bool) -> None:
        if self._translating != translating:
            self._translating = translating
            self.set_active_glow(translating)
            self.update()

    def advance_shimmer(self, phase: float) -> None:
        self._shimmer_phase = phase
        self._pulse_phase = phase * 2.2
        if self._listening or self._translating or self._hover_progress > 0.02:
            self.update()

    def sizeHint(self):  # noqa: N802
        base = super().sizeHint()
        extra_left = 14 if self._listening else 0
        return base.grownBy(
            # QMargins(left, top, right, bottom)
            self._pill_margins(extra_left)
        )

    @staticmethod
    def _pill_margins(extra_left: int):
        from PySide6.QtCore import QMargins

        return QMargins(8 + extra_left, 0, 8, 0)

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        inset = 0.85 + 0.45 * self._press_progress
        rect = QRectF(self.rect()).adjusted(inset, inset, -inset, -inset)
        radius = rect.height() / 2.0

        self._paint_button_surface(painter, rect, radius)

        # Crisp white border by default; animated rotating prism border while listening/translating
        path = QPainterPath()
        path.addRoundedRect(rect, radius, radius)
        if self._listening or self._translating:
            angle = (self._shimmer_phase * 70.0) % 360.0
            prism = QConicalGradient(rect.center(), angle)
            if self._listening:
                prism.setColorAt(0.0, QColor(52, 211, 153, 245))
                prism.setColorAt(0.35, QColor(34, 211, 238, 245))
                prism.setColorAt(0.70, QColor(167, 139, 250, 235))
                prism.setColorAt(1.0, QColor(52, 211, 153, 245))
            else:
                prism.setColorAt(0.0, QColor(56, 189, 248, 245))
                prism.setColorAt(0.33, QColor(232, 121, 249, 245))
                prism.setColorAt(0.66, QColor(251, 191, 36, 235))
                prism.setColorAt(1.0, QColor(56, 189, 248, 245))
            painter.setPen(QPen(prism, 1.5))
        else:
            painter.setPen(QPen(QColor(255, 255, 255, 218), 1.15))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(path)

        # Glowing pulsing concentric mic beacon while STT_LISTENING
        text_rect = QRectF(rect)
        if self._listening:
            pulse = 0.5 + 0.5 * math.sin(self._pulse_phase)
            energy = self._audio_level
            center = QPointF(rect.left() + 13.0, rect.center().y())

            halo_r = 9.0 + 3.0 * pulse + 4.5 * energy
            halo = QRadialGradient(center, halo_r)
            halo.setColorAt(
                0.0,
                QColor(52, 211, 153, min(255, int((155 + 85 * energy) * (0.65 + 0.35 * pulse)))),
            )
            halo.setColorAt(1.0, QColor(52, 211, 153, 0))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(halo)
            painter.drawEllipse(center, halo_r, halo_r)

            core_col = lerp_color(QColor(52, 211, 153, 255), QColor(167, 243, 208, 255), max(pulse, energy))
            painter.setBrush(core_col)
            painter.drawEllipse(center, 3.2 + 0.9 * energy, 3.2 + 0.9 * energy)
            text_rect.setLeft(rect.left() + 16.0)

        painter.setPen(QColor("#FFFFFF"))
        painter.setFont(self.font())
        painter.drawText(text_rect, Qt.AlignmentFlag.AlignCenter, self.text())
