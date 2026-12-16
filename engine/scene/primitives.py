"""Pure-functional scene animation primitives (evaluate(u, dt, spec, seed))."""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

from engine.render.backend import Canvas2D, Point, RGBA, create_canvas

INK_DARK: RGBA = (28, 26, 24, 255)
INK_MUTED: RGBA = (82, 74, 66, 255)
PAPER_BASE: RGBA = (246, 240, 228, 255)
PAPER_WARM_WASH: RGBA = (228, 212, 184, 150)
WATERCOLOR_TEAL: RGBA = (78, 132, 146, 175)
WATERCOLOR_OCHRE: RGBA = (214, 156, 66, 165)
HIGHLIGHT_GOLD: RGBA = (245, 206, 92, 125)
CRIMSON_INK: RGBA = (178, 56, 48, 255)

_PATH_D_RE = re.compile(r'<path[^>]*\sd="([^"]+)"', re.IGNORECASE)


def _clamp01(u: float) -> float:
    return max(0.0, min(1.0, float(u)))


def _hash_signed(seed: int, key: int) -> float:
    digest = hashlib.sha256(f"{seed}:{key}".encode("utf-8")).digest()
    return (int.from_bytes(digest[:4], "big") / 0xFFFFFFFF) * 2.0 - 1.0


# ---------------------------------------------------------------------------
# 1. Camera State & Pure-Functional Camera Primitives
# ---------------------------------------------------------------------------


@dataclass
class CameraState:
    zoom: float = 1.0
    pan_x_px: float = 0.0
    pan_y_px: float = 0.0
    rumble_dx: float = 0.0
    rumble_dy: float = 0.0
    focus_plane: str = "hero_actor"
    desaturate_bg: float = 0.0  # 0..1
    split_ratio: float | None = None
    pip_rect: tuple[float, float, float, float] | None = None  # normalized (x, y, w, h)
    focus_x: float = 0.5  # normalized 0.0..1.0 focal target X
    focus_y: float = 0.5  # normalized 0.0..1.0 focal target Y


def eval_ken_burns_drift(u: float, dt: float, spec: dict[str, Any], seed: int) -> dict[str, float]:
    """Mandatory baseline slow drift so zero frames remain pixel-identical > 2.5 s (capped to zoom_max)."""
    t = _clamp01(u)
    zoom_cap = max(1.0, min(1.16, float(spec.get("zoom_max", 1.07))))
    z0 = min(zoom_cap, float(spec.get("zoom_start", 1.0)))
    z1 = min(zoom_cap, float(spec.get("zoom_end", 1.04)))
    dx = float(spec.get("pan_x_px", 18.0 * _hash_signed(seed, 101)))
    dy = float(spec.get("pan_y_px", 10.0 * _hash_signed(seed, 102)))
    return {
        "zoom": z0 + (z1 - z0) * t,
        "pan_x_px": dx * t,
        "pan_y_px": dy * t,
    }


def eval_pan(u: float, dt: float, spec: dict[str, Any], seed: int) -> dict[str, float]:
    t = _clamp01(u)
    ease = t * t * (3.0 - 2.0 * t)
    x0, y0 = spec.get("start_px", (0.0, 0.0))
    x1, y1 = spec.get("end_px", (60.0, 0.0))
    return {
        "pan_x_px": float(x0) + (float(x1) - float(x0)) * ease,
        "pan_y_px": float(y0) + (float(y1) - float(y0)) * ease,
    }


def eval_punch_emphasis(u: float, dt: float, spec: dict[str, Any], seed: int) -> dict[str, float]:
    t = _clamp01(u)
    peak = float(spec.get("peak_zoom", 1.14))
    pulse = math.sin(t * math.pi)
    return {"zoom": 1.0 + (peak - 1.0) * pulse}


def eval_handheld_rumble(u: float, dt: float, spec: dict[str, Any], seed: int) -> dict[str, float]:
    t = _clamp01(u)
    amp = float(spec.get("amplitude_px", 4.5)) * (1.0 - 0.5 * t)
    step = int(t * 24.0)
    return {
        "rumble_dx": _hash_signed(seed, step * 2 + 11) * amp,
        "rumble_dy": _hash_signed(seed, step * 2 + 12) * amp,
    }


def eval_rack_focus(u: float, dt: float, spec: dict[str, Any], seed: int) -> dict[str, Any]:
    t = _clamp01(u)
    target = str(spec.get("target_plane", "hero_actor"))
    return {
        "focus_plane": target if t >= 0.35 else "midground_props",
        "desaturate_bg": 0.45 * math.sin(min(1.0, t * 1.4) * math.pi * 0.5),
    }


# ---------------------------------------------------------------------------
# 2. Object & Prop Physics (Closed-form analytical)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PropTransform:
    x_px: float
    y_px: float
    scale: float = 1.0
    angle_deg: float = 0.0


def eval_spring_pop(u: float, dt: float, spec: dict[str, Any], seed: int) -> PropTransform:
    """Closed-form underdamped analytical spring pop."""
    t = _clamp01(u)
    damping = float(spec.get("damping", 7.0))
    freq = float(spec.get("freq", 14.0))
    scale = 1.0 - math.exp(-damping * t) * math.cos(freq * t)
    cx = float(spec.get("x_px", 960.0))
    cy = float(spec.get("y_px", 540.0))
    return PropTransform(x_px=cx, y_px=cy, scale=max(0.05, scale), angle_deg=0.0)


def eval_gravity_drop(u: float, dt: float, spec: dict[str, Any], seed: int) -> PropTransform:
    """Ballistic gravity drop with damped ground bounce."""
    t = _clamp01(u)
    x = float(spec.get("x_px", 960.0))
    y_start = float(spec.get("y_start_px", 120.0))
    y_ground = float(spec.get("y_ground_px", 720.0))
    if t < 0.65:
        p = t / 0.65
        y = y_start + (y_ground - y_start) * (p * p)
    else:
        p = (t - 0.65) / 0.35
        bounce = abs(math.sin(p * math.pi * 1.5)) * math.exp(-3.0 * p) * 65.0
        y = y_ground - bounce
    return PropTransform(x_px=x, y_px=y, scale=1.0, angle_deg=0.0)


def eval_spline_path(u: float, dt: float, spec: dict[str, Any], seed: int) -> PropTransform:
    """Cubic Catmull-Rom / piecewise spline flight path with tangent orientation."""
    t = _clamp01(u)
    waypoints: Sequence[Sequence[float]] = spec.get(
        "waypoints", [[0.2, 0.45], [0.5, 0.25], [0.85, 0.32]]
    )
    w_px = float(spec.get("canvas_w", 1920.0))
    h_px = float(spec.get("canvas_h", 1080.0))
    pts = [(float(p[0]) * w_px, float(p[1]) * h_px) for p in waypoints]
    if len(pts) < 2:
        pts = [(0.2 * w_px, 0.4 * h_px), (0.8 * w_px, 0.3 * h_px)]

    # Pad endpoints for Catmull-Rom
    ext = [pts[0], *pts, pts[-1]]
    segs = len(pts) - 1
    scaled = t * segs
    idx = min(segs - 1, int(scaled))
    lt = scaled - idx
    p0, p1, p2, p3 = ext[idx], ext[idx + 1], ext[idx + 2], ext[idx + 3]

    def _catmull(v0: float, v1: float, v2: float, v3: float, s: float) -> tuple[float, float]:
        s2 = s * s
        s3 = s2 * s
        pos = 0.5 * (
            (2.0 * v1)
            + (-v0 + v2) * s
            + (2.0 * v0 - 5.0 * v1 + 4.0 * v2 - v3) * s2
            + (-v0 + 3.0 * v1 - 3.0 * v2 + v3) * s3
        )
        vel = 0.5 * (
            (-v0 + v2)
            + 2.0 * (2.0 * v0 - 5.0 * v1 + 4.0 * v2 - v3) * s
            + 3.0 * (-v0 + 3.0 * v1 - 3.0 * v2 + v3) * s2
        )
        return pos, vel

    x, vx = _catmull(p0[0], p1[0], p2[0], p3[0], lt)
    y, vy = _catmull(p0[1], p1[1], p2[1], p3[1], lt)
    bob_amp = float(spec.get("bob_amp_px", 4.0))
    bob_hz = float(spec.get("bob_hz", 1.2))
    y += bob_amp * math.sin(2.0 * math.pi * bob_hz * t * max(1.0, dt))

    angle_deg = 0.0
    if spec.get("orient_to_tangent", True) and (abs(vx) + abs(vy) > 1e-4):
        angle_deg = math.degrees(math.atan2(vy, vx))
    return PropTransform(x_px=x, y_px=y, scale=1.0, angle_deg=angle_deg)


def eval_gear_rotation(u: float, dt: float, spec: dict[str, Any], seed: int) -> PropTransform:
    t = _clamp01(u)
    cx = float(spec.get("x_px", 960.0))
    cy = float(spec.get("y_px", 540.0))
    rpm = float(spec.get("rpm", 18.0))
    angle = t * max(0.1, dt) * (rpm * 6.0)
    return PropTransform(x_px=cx, y_px=cy, scale=1.0, angle_deg=angle)


# ---------------------------------------------------------------------------
# 3. 3-Tier Ink-Draw Reveals (Native SVG -> VTracer 1.0.0 -> Feathered Wipe)
# ---------------------------------------------------------------------------


def vectorize_raster_with_vtracer(rgba_array: np.ndarray) -> list[str]:
    """Tier 2: Automated raster-to-SVG vectorization using VTracer 1.0.0 (MIT)."""
    import vtracer  # type: ignore[import-not-found]

    arr = np.ascontiguousarray(rgba_array, dtype=np.uint8)
    h, w = arr.shape[:2]
    svg_xml = vtracer.convert_pixels(arr.tobytes(), w, h)
    return _PATH_D_RE.findall(svg_xml)


def render_ink_draw_reveal(
    canvas: Canvas2D,
    u: float,
    svg_paths: Sequence[str] | None = None,
    raster_rgba: np.ndarray | None = None,
    origin: Point = (0.0, 0.0),
    stroke: RGBA = INK_DARK,
    stroke_width: float = 3.0,
    allow_vtracer: bool = True,
) -> int:
    """3-Tier ink-draw reveal: returns tier used (1=SVG, 2=VTracer, 3=Feathered wipe)."""
    t = _clamp01(u)
    canvas.save()
    canvas.translate(origin[0], origin[1])

    # Tier 1: Native SVG stroke reveal (SkTrimPathEffect on Skia)
    if svg_paths:
        for d in svg_paths:
            canvas.draw_svg_path(d, stroke=stroke, stroke_width=stroke_width, trim_end=t)
        canvas.restore()
        return 1

    # Tier 2: VTracer automated vectorization of raster asset
    if raster_rgba is not None and allow_vtracer:
        paths = vectorize_raster_with_vtracer(raster_rgba)
        if paths:
            for d in paths[:24]:
                canvas.draw_svg_path(d, stroke=stroke, stroke_width=stroke_width, trim_end=t)
            canvas.restore()
            return 2

    # Tier 3: Paper-grain feathered wipe fallback
    if raster_rgba is not None:
        ih, iw = raster_rgba.shape[:2]
        reveal_w = max(1.0, iw * t)
        canvas.clip_rect(0.0, 0.0, reveal_w, float(ih))
        canvas.draw_image_rgba(raster_rgba, 0.0, 0.0, float(iw), float(ih), alpha=min(1.0, 0.25 + 0.75 * t))
    canvas.restore()
    return 3


# ---------------------------------------------------------------------------
# 4. Editorial Data, Maps & Ink-and-Paper Chapter Cards
# ---------------------------------------------------------------------------


def render_editorial_counter(
    canvas: Canvas2D,
    u: float,
    from_val: float,
    to_val: float,
    label: str,
    x: float,
    y: float,
    suffix: str = "",
) -> None:
    t = _clamp01(u)
    ease = 1.0 - (1.0 - t) ** 3
    val = int(round(from_val + (to_val - from_val) * ease))
    canvas.draw_text(f"{val:,}{suffix}", x, y, size=64.0, color=INK_DARK, serif=True)
    canvas.draw_line(x, y + 14.0, x + 280.0 * max(0.15, ease), y + 14.0, stroke=CRIMSON_INK, stroke_width=3.0)
    canvas.draw_text(label.upper(), x, y + 44.0, size=20.0, color=INK_MUTED, serif=False)


def render_scrolling_timeline(
    canvas: Canvas2D,
    u: float,
    milestones: Sequence[tuple[str, str]],
    y_center: float = 540.0,
) -> None:
    t = _clamp01(u)
    w = float(canvas.width)
    offset_x = -t * 320.0
    canvas.draw_line(120.0, y_center, w - 120.0, y_center, stroke=INK_DARK, stroke_width=3.5)
    spacing = 360.0
    for idx, (year, title) in enumerate(milestones):
        mx = 280.0 + idx * spacing + offset_x
        if mx < 80.0 or mx > w - 80.0:
            continue
        canvas.draw_circle(mx, y_center, 10.0, fill=WATERCOLOR_OCHRE, stroke=INK_DARK, stroke_width=3.0)
        canvas.draw_text(year, mx - 32.0, y_center - 28.0, size=26.0, color=INK_DARK, serif=True)
        canvas.draw_text(title, mx - 60.0, y_center + 40.0, size=18.0, color=INK_MUTED, serif=False)


def render_map_route_trace(
    canvas: Canvas2D,
    u: float,
    route_points: Sequence[Point],
    labels: Sequence[str] = (),
) -> None:
    """Ink-styled editorial map landmass wash + animated route trace."""
    t = _clamp01(u)
    # Subtle stylized landmass wash
    canvas.draw_polyline(
        [(260, 320), (540, 240), (920, 290), (1180, 420), (1050, 740), (620, 790), (310, 620)],
        stroke=INK_MUTED,
        stroke_width=2.0,
        fill=PAPER_WARM_WASH,
        closed=True,
    )
    if len(route_points) < 2:
        return
    total_segs = len(route_points) - 1
    prog = t * total_segs
    drawn: list[Point] = [route_points[0]]
    for i in range(total_segs):
        if prog >= i + 1:
            drawn.append(route_points[i + 1])
        elif prog > i:
            frac = prog - i
            p0, p1 = route_points[i], route_points[i + 1]
            drawn.append((p0[0] + (p1[0] - p0[0]) * frac, p0[1] + (p1[1] - p0[1]) * frac))
            break
    if len(drawn) >= 2:
        canvas.draw_polyline(drawn, stroke=CRIMSON_INK, stroke_width=4.5, closed=False)
    for idx, pt in enumerate(route_points):
        if prog >= idx:
            canvas.draw_circle(pt[0], pt[1], 7.0, fill=WATERCOLOR_TEAL, stroke=INK_DARK, stroke_width=2.2)
            if idx < len(labels):
                canvas.draw_text(labels[idx], pt[0] + 12.0, pt[1] - 10.0, size=18.0, color=INK_DARK)


CHAPTER_CARD_FONT_STEPS: tuple[float, ...] = (70.0, 58.0, 52.0, 46.0, 40.0)
CHAPTER_CARD_MEDALLION_SAFE_WIDTH_RATIO: float = 0.34


def layout_chapter_card_title(
    canvas: Canvas2D,
    title: str,
    max_width_px: float | None = None,
) -> tuple[list[str], float, list[float]]:
    """Wrap and auto-fit a chapter title strictly inside the circular medallion safe inner width.

    Measures single-line width at 70pt first; if it exceeds the medallion safe inner width,
    wraps onto 2 balanced lines near the midpoint word boundary and steps down font size
    (70 -> 58 -> 52 -> 46 -> 40pt, with proportional fallback below 40pt) until every line fits.
    """
    w = float(canvas.width)
    h = float(canvas.height)
    safe_w = float(max_width_px) if max_width_px is not None else min(w * CHAPTER_CARD_MEDALLION_SAFE_WIDTH_RATIO, h * 0.60)
    safe_w = max(120.0, safe_w)

    title_str = " ".join(title.strip().split())
    if not title_str:
        return [""], CHAPTER_CARD_FONT_STEPS[0], [0.0]

    single_w = canvas.measure_text_width(title_str, size=CHAPTER_CARD_FONT_STEPS[0], serif=True)
    if single_w <= safe_w:
        return [title_str], CHAPTER_CARD_FONT_STEPS[0], [single_w]

    words = title_str.split(" ")
    if len(words) >= 2:
        # Choose the most balanced 2-line split near the midpoint word boundary
        best_lines = [words[0], " ".join(words[1:])]
        best_score = (float("inf"), float("inf"), float("inf"))
        mid_idx = len(words) / 2.0
        for split_i in range(1, len(words)):
            l1 = " ".join(words[:split_i])
            l2 = " ".join(words[split_i:])
            w1 = canvas.measure_text_width(l1, size=58.0, serif=True)
            w2 = canvas.measure_text_width(l2, size=58.0, serif=True)
            score = (max(w1, w2), abs(w1 - w2), abs(split_i - mid_idx))
            if score < best_score:
                best_score = score
                best_lines = [l1, l2]
        lines = best_lines
    else:
        lines = [title_str]

    for sz in CHAPTER_CARD_FONT_STEPS:
        widths = [canvas.measure_text_width(ln, size=sz, serif=True) for ln in lines]
        if max(widths) <= safe_w:
            return lines, sz, widths

    # Proportional fallback below 40pt for exceptionally long tokens
    min_step = CHAPTER_CARD_FONT_STEPS[-1]
    widths_min = [canvas.measure_text_width(ln, size=min_step, serif=True) for ln in lines]
    max_w_min = max(1.0, max(widths_min))
    fitted_sz = max(24.0, min_step * (safe_w / max_w_min) * 0.98)
    fitted_widths = [canvas.measure_text_width(ln, size=fitted_sz, serif=True) for ln in lines]
    return lines, fitted_sz, fitted_widths


CHAPTER_CARD_THEMES: frozenset[str] = frozenset(
    {
        "historical_parchment",
        "engineering_blueprint",
        "aerospace_classified",
        "scientific_editorial",
    }
)


def resolve_chapter_card_theme(
    scene: dict[str, Any] | None = None,
    episode_meta: dict[str, Any] | None = None,
) -> str:
    """Resolve chapter card visual theme from scene, episode_meta, or pillar auto-inference."""
    sc = scene or {}
    meta = episode_meta or {}
    vdata = sc.get("visual_data") if isinstance(sc.get("visual_data"), dict) else {}
    for candidate in (
        sc.get("chapter_card_theme"),
        vdata.get("chapter_card_theme"),
        meta.get("chapter_card_theme"),
    ):
        c_str = str(candidate or "").strip().lower()
        if c_str in CHAPTER_CARD_THEMES:
            return c_str

    pillar = str(meta.get("pillar") or sc.get("pillar") or "").strip().lower()
    if pillar.startswith("r2") or any(k in pillar for k in ("engineering", "aerospace", "tech")):
        return "engineering_blueprint"
    if pillar.startswith("r1") or any(k in pillar for k in ("science", "scientific", "body", "brain")):
        return "scientific_editorial"
    return "historical_parchment"


def render_chapter_card(
    canvas: Canvas2D,
    u: float,
    chapter_num: str,
    title: str,
    max_title_width_px: float | None = None,
    theme: str = "historical_parchment",
    chapter_art_rgba: np.ndarray | None = None,
    has_custom_bg: bool = False,
) -> None:
    """Centered animated theme-adaptive editorial chapter/end card with optional custom art compositing."""
    t = _clamp01(u)
    fade_in = min(1.0, t / 0.25) if t < 0.25 else 1.0
    fade_out = min(1.0, (1.0 - t) / 0.15) if t > 0.85 else 1.0
    alpha_f = max(0.18, min(fade_in, fade_out))
    # Progressive ink-rule draw-in continuing smoothly across 0..0.90 so every frame evolves
    rule_prog = min(1.0, t / 0.90)
    ease = 1.0 - (1.0 - rule_prog) ** 3
    subtle_drift_y = -10.0 * (t - 0.5)

    w = float(canvas.width)
    h = float(canvas.height)
    center_x = w * 0.5
    center_y = h * 0.50 + subtle_drift_y
    eff_theme = str(theme or "historical_parchment").strip().lower()
    if eff_theme not in CHAPTER_CARD_THEMES:
        eff_theme = "historical_parchment"

    safe_w = (
        float(max_title_width_px)
        if max_title_width_px is not None
        else min(w * CHAPTER_CARD_MEDALLION_SAFE_WIDTH_RATIO, h * 0.60)
    )

    # 1. Optional custom chapter illustration composited cleanly inside the chapter card frame
    if chapter_art_rgba is not None:
        ih, iw = chapter_art_rgba.shape[:2]
        if iw > 0 and ih > 0:
            cover_s = max(w / float(iw), h / float(ih))
            dw = iw * cover_s
            dh = ih * cover_s
            canvas.draw_image_rgba(
                chapter_art_rgba,
                (w - dw) * 0.5,
                (h - dh) * 0.5,
                dw,
                dh,
                alpha=0.92,
            )
            has_custom_bg = True

    # 2. Theme-specific wash, drafting/editorial ornaments, and palette
    if eff_theme == "engineering_blueprint":
        wash_alpha = 52 if has_custom_bg else 44
        canvas.draw_rect(0.0, 0.0, w, h, fill=(232, 240, 248, wash_alpha))
        # Subtle architectural drafting grid & crisp geometric corner brackets
        grid_col = (54, 96, 138, int(round(32 * alpha_f)))
        step = max(60.0, round(w / 16.0))
        gx = step
        while gx < w:
            canvas.draw_line(gx, 0.0, gx, h, stroke=grid_col, stroke_width=1.0)
            gx += step
        gy = step
        while gy < h:
            canvas.draw_line(0.0, gy, w, gy, stroke=grid_col, stroke_width=1.0)
            gy += step

        panel_w = min(w * 0.56, max(safe_w + 140.0, 620.0))
        panel_h = min(h * 0.44, 340.0)
        px = center_x - panel_w * 0.5
        py = center_y - panel_h * 0.5
        panel_fill = (242, 246, 250, int(round((224 if has_custom_bg else 188) * alpha_f)))
        frame_col = (32, 74, 118, int(round(230 * alpha_f)))
        canvas.draw_rect(px, py, panel_w, panel_h, fill=panel_fill, stroke=frame_col, stroke_width=2.5)
        # Technical corner registration ticks
        tick = 22.0 * (0.4 + 0.6 * ease)
        for bx, sx in ((px - 10.0, 1.0), (px + panel_w + 10.0, -1.0)):
            for by, sy in ((py - 10.0, 1.0), (py + panel_h + 10.0, -1.0)):
                canvas.draw_line(bx, by, bx + sx * tick, by, stroke=frame_col, stroke_width=2.5)
                canvas.draw_line(bx, by, bx, by + sy * tick, stroke=frame_col, stroke_width=2.5)

        badge_color = (28, 92, 148, int(round(255 * alpha_f)))
        ink_color = (20, 32, 48, int(round(255 * alpha_f)))
        use_serif_title = False
    elif eff_theme == "aerospace_classified":
        wash_alpha = 112 if has_custom_bg else 210
        canvas.draw_rect(0.0, 0.0, w, h, fill=(16, 22, 32, wash_alpha))
        panel_w = min(w * 0.58, max(safe_w + 150.0, 640.0))
        panel_h = min(h * 0.44, 340.0)
        px = center_x - panel_w * 0.5
        py = center_y - panel_h * 0.5
        frame_col = (196, 162, 88, int(round(220 * alpha_f)))
        canvas.draw_rect(
            px,
            py,
            panel_w,
            panel_h,
            fill=(22, 30, 44, int(round(226 * alpha_f))),
            stroke=frame_col,
            stroke_width=2.5,
        )
        # Precision aerospace crosshairs at corners
        tick = 24.0 * (0.4 + 0.6 * ease)
        for bx, sx in ((px + 12.0, 1.0), (px + panel_w - 12.0, -1.0)):
            for by, sy in ((py + 12.0, 1.0), (py + panel_h - 12.0, -1.0)):
                canvas.draw_line(bx, by, bx + sx * tick, by, stroke=frame_col, stroke_width=2.0)
                canvas.draw_line(bx, by, bx, by + sy * tick, stroke=frame_col, stroke_width=2.0)
        badge_color = (224, 88, 64, int(round(255 * alpha_f)))
        ink_color = (242, 245, 250, int(round(255 * alpha_f)))
        use_serif_title = False
    elif eff_theme == "scientific_editorial":
        wash_alpha = 40 if has_custom_bg else 28
        canvas.draw_rect(0.0, 0.0, w, h, fill=(246, 248, 250, wash_alpha))
        if has_custom_bg:
            panel_w = min(w * 0.54, max(safe_w + 120.0, 580.0))
            panel_h = min(h * 0.42, 320.0)
            canvas.draw_rounded_rect(
                center_x - panel_w * 0.5,
                center_y - panel_h * 0.5,
                panel_w,
                panel_h,
                14.0,
                fill=(248, 250, 252, int(round(218 * alpha_f))),
                stroke=(44, 118, 132, int(round(180 * alpha_f))),
                stroke_width=2.0,
            )
        badge_color = (38, 118, 132, int(round(255 * alpha_f)))
        ink_color = (24, 34, 44, int(round(255 * alpha_f)))
        use_serif_title = True
    else:
        # historical_parchment (classic warm parchment + brass/crimson ink)
        canvas.draw_rect(0.0, 0.0, w, h, fill=(244, 239, 230, 36 if has_custom_bg else 24))
        if has_custom_bg:
            panel_w = min(w * 0.54, max(safe_w + 120.0, 580.0))
            panel_h = min(h * 0.42, 320.0)
            canvas.draw_rounded_rect(
                center_x - panel_w * 0.5,
                center_y - panel_h * 0.5,
                panel_w,
                panel_h,
                16.0,
                fill=(246, 240, 228, int(round(212 * alpha_f))),
                stroke=(142, 108, 64, int(round(190 * alpha_f))),
                stroke_width=2.5,
            )
        badge_color = (CRIMSON_INK[0], CRIMSON_INK[1], CRIMSON_INK[2], int(round(255 * alpha_f)))
        ink_color = (INK_DARK[0], INK_DARK[1], INK_DARK[2], int(round(255 * alpha_f)))
        use_serif_title = True

    lines, title_size, line_widths = layout_chapter_card_title(canvas, title, max_width_px=safe_w)
    max_line_w = max(line_widths) if line_widths else 0.0

    badge_text = chapter_num.upper().strip()
    badge_size = 26.0
    badge_w = canvas.measure_text_width(badge_text, size=badge_size, serif=False)

    if len(lines) == 1:
        badge_y = center_y - 64.0
        top_rule_y = center_y - 98.0
        lower_rule_y = center_y + 54.0
        canvas.draw_text(badge_text, center_x - badge_w * 0.5, badge_y, size=badge_size, color=badge_color, serif=False)
        canvas.draw_text(
            lines[0],
            center_x - line_widths[0] * 0.5,
            center_y + 18.0,
            size=title_size,
            color=ink_color,
            serif=use_serif_title,
        )
    else:
        line_height = title_size * 1.18
        # Vertically center the 2-line title block cleanly inside the safe frame
        first_line_y = center_y - 8.0
        second_line_y = first_line_y + line_height
        badge_y = first_line_y - title_size * 0.95 - 24.0
        top_rule_y = badge_y - 32.0
        lower_rule_y = second_line_y + 34.0
        canvas.draw_text(badge_text, center_x - badge_w * 0.5, badge_y, size=badge_size, color=badge_color, serif=False)
        canvas.draw_text(
            lines[0],
            center_x - line_widths[0] * 0.5,
            first_line_y,
            size=title_size,
            color=ink_color,
            serif=use_serif_title,
        )
        canvas.draw_text(
            lines[1],
            center_x - line_widths[1] * 0.5,
            second_line_y,
            size=title_size,
            color=ink_color,
            serif=use_serif_title,
        )

    # Progressive lower rule + top accent rule bounded cleanly inside the safe width
    max_rule_half = min(safe_w * 0.44, max(140.0, max_line_w * 0.52 + 24.0))
    rule_half = max(12.0, max_rule_half * (0.12 + 0.88 * ease))
    canvas.draw_line(center_x - rule_half, lower_rule_y, center_x + rule_half, lower_rule_y, stroke=ink_color, stroke_width=3.0)
    top_rule_half = max(8.0, min(140.0, badge_w * 0.65 + 24.0) * (0.20 + 0.80 * t))
    canvas.draw_line(center_x - top_rule_half, top_rule_y, center_x + top_rule_half, top_rule_y, stroke=badge_color, stroke_width=2.0)


# ---------------------------------------------------------------------------
# 5. 6-Plane 2.5D Parallax Stack with Automatic Overscan Edge-Bleed Guards
# ---------------------------------------------------------------------------

PLANE_ORDER = (
    "bg_paper",
    "distant_wash",
    "midground_props",
    "hero_actor",
    "foreground_vignette",
    "typography_overlay",
)

PLANE_DEPTH = {
    "bg_paper": 0.15,
    "distant_wash": 0.35,
    "midground_props": 0.65,
    "hero_actor": 1.00,
    "foreground_vignette": 1.20,
    "typography_overlay": 0.0,  # Locked to screen-space safe zone
}


@dataclass
class ParallaxPlane:
    name: str
    draw_fn: Callable[[Canvas2D, float], None]


def build_warm_paper_texture(width: int = 1920, height: int = 1080, seed: int = 2026) -> np.ndarray:
    """Generate a deterministic warm parchment paper RGBA buffer with subtle grain."""
    rng = np.random.default_rng(seed)
    base = np.empty((height, width, 4), dtype=np.uint8)
    noise = rng.integers(-4, 5, size=((height + 3) // 4, (width + 3) // 4, 1), dtype=np.int16)
    noise_full = np.repeat(np.repeat(noise, 4, axis=0), 4, axis=1)[:height, :width, :]
    base[:, :, 0] = np.clip(246 + noise_full[:, :, 0], 0, 255).astype(np.uint8)
    base[:, :, 1] = np.clip(240 + noise_full[:, :, 0], 0, 255).astype(np.uint8)
    base[:, :, 2] = np.clip(228 + noise_full[:, :, 0], 0, 255).astype(np.uint8)
    base[:, :, 3] = 255
    return base


class ParallaxStack:
    """6-plane 2.5D parallax compositor with automatic overscan edge-bleed guards."""

    def __init__(self, overscan_scale: float = 1.12) -> None:
        self.overscan_scale = max(1.04, overscan_scale)

    def render(
        self,
        canvas: Canvas2D,
        camera: CameraState,
        planes: Sequence[ParallaxPlane],
        u: float,
    ) -> None:
        plane_map = {p.name: p for p in planes}
        w, h = float(canvas.width), float(canvas.height)

        for name in PLANE_ORDER:
            plane = plane_map.get(name)
            if plane is None:
                continue
            depth = PLANE_DEPTH[name]
            canvas.save()
            if depth > 0.0:
                # Overscan edge-bleed guard applies camera zoom delta ON TOP of overscan base so
                # slow_zoom_in / slow_zoom_out (1.00..1.12) animate smoothly without exposing borders
                base_scale = self.overscan_scale if depth < 1.0 else 1.0
                eff_zoom = max(base_scale, base_scale + (camera.zoom - 1.0))
                fx = max(0.0, min(1.0, float(camera.focus_x)))
                fy = max(0.0, min(1.0, float(camera.focus_y)))
                piv_x = w * fx
                piv_y = h * fy
                min_pan_x = -max(0.0, (eff_zoom - 1.0) * (w - piv_x) * 0.96)
                max_pan_x = max(0.0, (eff_zoom - 1.0) * piv_x * 0.96)
                min_pan_y = -max(0.0, (eff_zoom - 1.0) * (h - piv_y) * 0.96)
                max_pan_y = max(0.0, (eff_zoom - 1.0) * piv_y * 0.96)
                dx = max(min_pan_x, min(max_pan_x, (camera.pan_x_px + camera.rumble_dx) * depth))
                dy = max(min_pan_y, min(max_pan_y, (camera.pan_y_px + camera.rumble_dy) * depth))
                canvas.translate(piv_x + dx, piv_y + dy)
                canvas.scale(eff_zoom, eff_zoom)
                canvas.translate(-piv_x, -piv_y)
            plane.draw_fn(canvas, u)
            canvas.restore()
