"""Signature CPU-fast Ink & Watercolor Cinema Transitions and Reveal Effects (OpenCV + NumPy)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

# Warm parchment (#F4EFE6) in BGR, deep sepia ink (#1C1815) in BGR, wet pigment rim (#3A2E25) in BGR
PARCHMENT_BGR = np.array([230, 239, 244], dtype=np.uint8)
SEPIA_INK_BGR = np.array([21, 24, 28], dtype=np.uint8)
WET_PIGMENT_RIM_BGR = np.array([37, 46, 58], dtype=np.uint8)


def ease_in_out_cubic(t: float) -> float:
    u = max(0.0, min(1.0, float(t)))
    if u < 0.5:
        return 4.0 * u * u * u
    return 1.0 - ((-2.0 * u + 2.0) ** 3) / 2.0


def ease_out_cubic(t: float) -> float:
    u = max(0.0, min(1.0, float(t)))
    return 1.0 - (1.0 - u) ** 3


def _smooth_noise_field(height: int, width: int, seed: int, octaves: tuple[int, ...] = (6, 14, 32)) -> np.ndarray:
    """Generate deterministic multi-octave smooth value noise in [0.0, 1.0]."""
    rng = np.random.default_rng(seed)
    acc = np.zeros((height, width), dtype=np.float32)
    weight_sum = 0.0
    for idx, grid in enumerate(octaves):
        gh = max(2, grid)
        gw = max(2, int(round(grid * (width / max(1.0, float(height))))))
        low = rng.random((gh, gw), dtype=np.float32)
        up = cv2.resize(low, (width, height), interpolation=cv2.INTER_CUBIC)
        w = 1.0 / (2.0 ** idx)
        acc += up * w
        weight_sum += w
    acc /= max(1e-6, weight_sum)
    lo = float(acc.min())
    hi = float(acc.max())
    if hi - lo < 1e-6:
        return np.zeros((height, width), dtype=np.float32)
    return np.clip((acc - lo) / (hi - lo), 0.0, 1.0)


def build_parchment_grain_bgr(height: int, width: int, seed: int = 2026) -> np.ndarray:
    """Build warm parchment (#F4EFE6) BGR canvas with subtle deterministic paper grain."""
    rng = np.random.default_rng(seed)
    noise = rng.integers(-4, 5, size=((height + 3) // 4, (width + 3) // 4, 1), dtype=np.int16)
    grain = np.repeat(np.repeat(noise, 4, axis=0), 4, axis=1)[:height, :width, 0]
    paper = np.empty((height, width, 3), dtype=np.uint8)
    paper[:, :, 0] = np.clip(int(PARCHMENT_BGR[0]) + grain, 0, 255).astype(np.uint8)
    paper[:, :, 1] = np.clip(int(PARCHMENT_BGR[1]) + grain, 0, 255).astype(np.uint8)
    paper[:, :, 2] = np.clip(int(PARCHMENT_BGR[2]) + grain, 0, 255).astype(np.uint8)
    return paper


@dataclass
class InkDrawRevealState:
    """Precomputed linework, paper canvas, and organic reveal fields for fast per-frame evaluation."""

    target_f: np.ndarray
    paper_f: np.ndarray
    ink_line_f: np.ndarray
    ink_alpha: np.ndarray
    ink_field: np.ndarray
    bloom_field: np.ndarray
    duration_s: float
    height: int
    width: int

    @classmethod
    def prepare(
        cls,
        target_bgr: np.ndarray,
        duration_s: float = 0.85,
        seed: int = 2026,
        paper_bgr: np.ndarray | None = None,
    ) -> InkDrawRevealState:
        h, w = target_bgr.shape[:2]
        if paper_bgr is None:
            paper_bgr = build_parchment_grain_bgr(h, w, seed=seed)

        gray = cv2.cvtColor(target_bgr, cv2.COLOR_BGR2GRAY)
        adap = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            15,
            6,
        )
        blurred = cv2.GaussianBlur(gray, (3, 3), 0.8)
        edges = cv2.Canny(blurred, 65, 165)
        raw_ink = cv2.bitwise_or(adap, edges)
        ink_alpha = cv2.GaussianBlur(raw_ink.astype(np.float32) / 255.0, (3, 3), 0.6)
        ink_alpha = np.clip(ink_alpha * 1.15, 0.0, 1.0)[..., None]

        # Dark ink linework tinted with target's deepest strokes
        sepia_f = np.broadcast_to(SEPIA_INK_BGR.astype(np.float32), (h, w, 3))
        target_f = target_bgr.astype(np.float32)
        ink_line_f = sepia_f * 0.65 + np.minimum(target_f, 95.0) * 0.35

        # Organic multi-front noise fields (non-linear sweep so strokes sketch in naturally)
        noise_ink = _smooth_noise_field(h, w, seed=seed + 101, octaves=(5, 12, 26))
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        nx = xx / max(1.0, float(w - 1))
        ny = yy / max(1.0, float(h - 1))
        radial = np.sqrt((nx - 0.5) ** 2 + (ny - 0.5) ** 2) * 0.85
        ink_field = np.clip(noise_ink * 0.72 + radial * 0.28, 0.0, 1.0)

        noise_bloom = _smooth_noise_field(h, w, seed=seed + 211, octaves=(4, 10, 20))
        bloom_field = np.clip(noise_bloom * 0.76 + (1.0 - radial) * 0.14 + nx * 0.10, 0.0, 1.0)

        return cls(
            target_f=target_f,
            paper_f=paper_bgr.astype(np.float32),
            ink_line_f=ink_line_f,
            ink_alpha=ink_alpha,
            ink_field=ink_field,
            bloom_field=bloom_field,
            duration_s=max(0.25, float(duration_s)),
            height=h,
            width=w,
        )

    def render_at_time(self, t_s: float) -> np.ndarray:
        """Render single BGR uint8 frame at elapsed time t_s in [0, duration_s]."""
        if t_s >= self.duration_s - 1e-4:
            return np.clip(self.target_f, 0, 255).astype(np.uint8)

        # Stage 1 (0.00s - 0.45s): Sketch dark ink lines onto warm parchment
        ink_end = min(0.45, self.duration_s * 0.55)
        u_ink = max(0.0, min(1.0, t_s / max(0.1, ink_end)))
        ink_prog = ease_out_cubic(u_ink)
        stroke_mask = np.clip((ink_prog * 1.24 - 0.12 - self.ink_field) / 0.14 + 0.5, 0.0, 1.0)[..., None]
        eff_ink = self.ink_alpha * stroke_mask
        sketched = self.paper_f * (1.0 - eff_ink) + self.ink_line_f * eff_ink

        # Stage 2 (0.35s - duration_s): Smooth watercolor bloom into the inked contours
        bloom_start = min(0.35, self.duration_s * 0.40)
        if t_s <= bloom_start:
            return np.clip(sketched, 0, 255).astype(np.uint8)

        u_bloom = max(0.0, min(1.0, (t_s - bloom_start) / max(0.1, self.duration_s - bloom_start)))
        bloom_prog = ease_in_out_cubic(u_bloom)
        bloom_raw = np.clip((bloom_prog * 1.28 - 0.14 - self.bloom_field) / 0.22 + 0.5, 0.0, 1.0)
        # Fast feathered wet-edge bloom at half-resolution
        hw, hh = max(2, self.width // 2), max(2, self.height // 2)
        small = cv2.resize(bloom_raw, (hw, hh), interpolation=cv2.INTER_LINEAR)
        small = cv2.GaussianBlur(small, (17, 17), 5.0)
        bloom_mask = cv2.resize(small, (self.width, self.height), interpolation=cv2.INTER_LINEAR)[..., None]
        bloom_mask = np.clip(bloom_mask * (0.85 + 0.15 * bloom_prog), 0.0, 1.0)
        if u_bloom > 0.80:
            bloom_mask = np.clip(bloom_mask + (u_bloom - 0.80) / 0.18, 0.0, 1.0)

        out = sketched * (1.0 - bloom_mask) + self.target_f * bloom_mask
        return np.clip(out, 0, 255).astype(np.uint8)


def ink_draw_reveal(
    target_bgr: np.ndarray,
    duration_s: float = 0.85,
    fps: int = 30,
    seed: int = 2026,
    paper_bgr: np.ndarray | None = None,
) -> list[np.ndarray]:
    """Render full 2-stage Sketchbook Ink-Draw + Watercolor Bloom reveal sequence."""
    state = InkDrawRevealState.prepare(target_bgr, duration_s=duration_s, seed=seed, paper_bgr=paper_bgr)
    n_frames = max(2, int(round(duration_s * fps)))
    frames: list[np.ndarray] = []
    for i in range(n_frames):
        t_s = ((i + 1) / float(n_frames)) * duration_s
        frames.append(state.render_at_time(t_s))
    return frames


def build_watercolor_brush_field(height: int, width: int, seed: int = 2026, direction: str = "diagonal") -> np.ndarray:
    """Precompute a continuous curved spline watercolor brush-sweep matte with fine organic bristle striations.

    Zero horizontal band striping: every row-to-row variation is smooth C1/C2 spline + continuous bristle fiber noise.
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    nx = xx / max(1.0, float(width - 1))
    ny = yy / max(1.0, float(height - 1))

    # Smooth curved spline arc along the vertical axis (replaces discrete horizontal bands)
    phase1 = float(rng.uniform(0.0, math.pi * 2.0))
    phase2 = float(rng.uniform(0.0, math.pi * 2.0))
    spline_curve = (
        0.075 * np.sin(math.pi * 1.25 * ny + phase1)
        + 0.035 * np.cos(math.pi * 2.35 * ny + phase2)
    )

    if direction == "horizontal":
        sweep = nx + spline_curve
    else:
        sweep = 0.74 * nx + 0.26 * ny + spline_curve

    # Fine organic bristle striations stretched along the brush stroke direction (continuous, non-banded)
    bristle_h = max(8, min(96, height // 8))
    bristle_w = max(4, min(18, width // 96))
    bristle_low = rng.random((bristle_h, bristle_w), dtype=np.float32)
    bristle_fibers = cv2.resize(bristle_low, (width, height), interpolation=cv2.INTER_CUBIC)
    bristle_fibers = cv2.GaussianBlur(bristle_fibers, (0, 0), sigmaX=7.0, sigmaY=1.2)
    b_lo, b_hi = float(bristle_fibers.min()), float(bristle_fibers.max())
    if b_hi - b_lo > 1e-6:
        bristle_fibers = (bristle_fibers - b_lo) / (b_hi - b_lo)

    # Organic wet-paper watercolor bleed noise
    wet_noise = _smooth_noise_field(height, width, seed=seed + 37, octaves=(5, 13, 29))

    field = sweep * 0.68 + (bristle_fibers - 0.5) * 0.14 + wet_noise * 0.24
    lo, hi = float(field.min()), float(field.max())
    if hi - lo > 1e-6:
        field = (field - lo) / (hi - lo)
    return np.clip(field, 0.0, 1.0).astype(np.float32)


def watercolor_brush_wipe(
    frame_a: np.ndarray,
    frame_b: np.ndarray,
    u: float,
    seed: int = 2026,
    brush_field: np.ndarray | None = None,
) -> np.ndarray:
    """Organic watercolor brush-stroke matte wipe with subtle dark wet-pigment edge rim (#3A2E25)."""
    h, w = frame_a.shape[:2]
    uc = max(0.0, min(1.0, float(u)))
    if uc <= 1e-5:
        return frame_a.copy()
    if uc >= 1.0 - 1e-5:
        return frame_b.copy()

    if brush_field is None:
        brush_field = build_watercolor_brush_field(h, w, seed=seed)

    prog = ease_in_out_cubic(uc)
    alpha_2d = np.clip((prog * 1.28 - 0.14 - brush_field) / 0.14 + 0.5, 0.0, 1.0)
    alpha = alpha_2d[..., None]

    # Subtle wet-pigment edge rim (#3A2E25) concentrated along the advancing brush front
    rim_weight = 4.0 * alpha_2d * (1.0 - alpha_2d)
    rim_strength = (rim_weight * (0.36 * math.sin(math.pi * prog)))[..., None]
    rim_color = WET_PIGMENT_RIM_BGR.astype(np.float32)[None, None, :]

    blended = frame_a.astype(np.float32) * (1.0 - alpha) + frame_b.astype(np.float32) * alpha
    out = blended * (1.0 - rim_strength) + rim_color * rim_strength
    return np.clip(out, 0, 255).astype(np.uint8)


WHIP_PAN_DIRECTIONS: tuple[str, ...] = ("left", "right", "up", "down")


def select_whip_pan_direction(scene_seed: int) -> str:
    """Deterministically alternate whip-pan directions across consecutive scenes."""
    return WHIP_PAN_DIRECTIONS[abs(int(scene_seed)) % len(WHIP_PAN_DIRECTIONS)]


def _directional_gaussian_blur(img: np.ndarray, ksize: int, horizontal: bool) -> np.ndarray:
    """Smooth multi-tap Gaussian-tapered directional motion blur (eliminates boxy cv2.blur artifacts)."""
    k = max(1, int(ksize) | 1)
    if k <= 1:
        return img
    sigma = max(0.8, k * 0.28)
    kernel_1d = cv2.getGaussianKernel(k, sigma, ktype=cv2.CV_32F)
    unit_1d = np.array([[1.0]], dtype=np.float32)
    if horizontal:
        return cv2.sepFilter2D(img, -1, kernel_1d.T, unit_1d, borderType=cv2.BORDER_REFLECT_101)
    return cv2.sepFilter2D(img, -1, unit_1d, kernel_1d, borderType=cv2.BORDER_REFLECT_101)


def _whip_pan_spring_curve(uc: float) -> tuple[float, float]:
    """Return (travel_progress, velocity_norm) with rapid speed ramp and 4-frame damped spring settle."""
    if uc <= 0.78:
        s = uc / 0.78
        # Smooth cubic ramp peaking in velocity around s=0.5, overshooting gently to 1.026 at s=1.0
        pos = ease_in_out_cubic(s) * 1.026
        vel = max(0.0, min(1.0, 4.0 * s * (1.0 - s)))
        return pos, vel
    # Damped 4-frame spring settle back from 1.026 -> 1.000
    s = (uc - 0.78) / 0.22
    overshoot = 0.026 * math.exp(-3.6 * s) * math.cos(math.pi * 0.5 * s) * (1.0 - s)
    pos = 1.0 + overshoot
    vel = max(0.0, 0.14 * (1.0 - s))
    return pos, vel


def whip_pan(
    frame_a: np.ndarray,
    frame_b: np.ndarray,
    u: float,
    direction: str = "left",
) -> np.ndarray:
    """Cinema whip-pan with speed ramp, velocity stretch, soft cross-feathered join, multi-tap directional blur & spring settle."""
    h, w = frame_a.shape[:2]
    uc = max(0.0, min(1.0, float(u)))
    if uc <= 1e-5:
        return frame_a.copy()
    if uc >= 1.0 - 1e-5:
        return frame_b.copy()

    pos, v_norm = _whip_pan_spring_curve(uc)
    horizontal = direction in ("left", "right")

    if horizontal:
        # Subtle velocity stretch along travel axis peaking at u=0.5
        sx = 1.0 + 0.045 * v_norm
        dx_px = pos * w
        # Shift frame_a out and frame_b in (handles subtle overshoot > 1.0 cleanly via BORDER_REFLECT_101)
        sign = -1.0 if direction == "left" else 1.0
        shift_a = sign * dx_px
        shift_b = sign * (dx_px - w)

        mat_a = np.array([[sx, 0.0, shift_a - (sx - 1.0) * w * 0.5], [0.0, 1.0, 0.0]], dtype=np.float32)
        mat_b = np.array([[sx, 0.0, shift_b - (sx - 1.0) * w * 0.5], [0.0, 1.0, 0.0]], dtype=np.float32)
        wa = cv2.warpAffine(frame_a, mat_a, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        wb = cv2.warpAffine(frame_b, mat_b, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

        # Soft cross-feather across the join (eliminates hard sliding seam)
        seam_x = (w - dx_px) if direction == "left" else dx_px
        feather_w = max(24.0, w * (0.04 + 0.14 * v_norm))
        xx = np.arange(w, dtype=np.float32)[None, :]
        if direction == "left":
            alpha_b = np.clip((xx - (seam_x - feather_w * 0.5)) / feather_w, 0.0, 1.0)
        else:
            alpha_b = np.clip(((seam_x + feather_w * 0.5) - xx) / feather_w, 0.0, 1.0)
        if pos >= 1.0:
            alpha_b = np.ones((1, w), dtype=np.float32)
        a3 = alpha_b[:, :, None]
        comp = np.clip(wa.astype(np.float32) * (1.0 - a3) + wb.astype(np.float32) * a3, 0, 255).astype(np.uint8)

        k = max(1, int(round(v_norm * 45)) | 1)
        return _directional_gaussian_blur(comp, k, horizontal=True)

    # Vertical whip-pan ("up" or "down")
    sy = 1.0 + 0.045 * v_norm
    dy_px = pos * h
    sign = -1.0 if direction == "up" else 1.0
    shift_a = sign * dy_px
    shift_b = sign * (dy_px - h)

    mat_a = np.array([[1.0, 0.0, 0.0], [0.0, sy, shift_a - (sy - 1.0) * h * 0.5]], dtype=np.float32)
    mat_b = np.array([[1.0, 0.0, 0.0], [0.0, sy, shift_b - (sy - 1.0) * h * 0.5]], dtype=np.float32)
    wa = cv2.warpAffine(frame_a, mat_a, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    wb = cv2.warpAffine(frame_b, mat_b, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    seam_y = (h - dy_px) if direction == "up" else dy_px
    feather_h = max(18.0, h * (0.04 + 0.14 * v_norm))
    yy = np.arange(h, dtype=np.float32)[:, None]
    if direction == "up":
        alpha_b = np.clip((yy - (seam_y - feather_h * 0.5)) / feather_h, 0.0, 1.0)
    else:
        alpha_b = np.clip(((seam_y + feather_h * 0.5) - yy) / feather_h, 0.0, 1.0)
    if pos >= 1.0:
        alpha_b = np.ones((h, 1), dtype=np.float32)
    a3 = alpha_b[:, :, None]
    comp = np.clip(wa.astype(np.float32) * (1.0 - a3) + wb.astype(np.float32) * a3, 0, 255).astype(np.uint8)

    k = max(1, int(round(v_norm * 35)) | 1)
    return _directional_gaussian_blur(comp, k, horizontal=False)


def _apply_radial_zoom_blur(img: np.ndarray, strength: float, n_taps: int = 7) -> np.ndarray:
    """True radial zoom blur emanating from focal center (center stays sharp, corners streak radially)."""
    if strength <= 1e-4 or n_taps <= 1:
        return img
    h, w = img.shape[:2]
    cx, cy = w * 0.5, h * 0.5
    acc = np.zeros((h, w, 3), dtype=np.float32)
    offsets = np.linspace(-strength, strength, n_taps, dtype=np.float32)
    weights = np.exp(-2.2 * (np.linspace(-1.0, 1.0, n_taps, dtype=np.float32) ** 2))
    weights /= float(weights.sum())

    for off, wt in zip(offsets, weights):
        s = 1.0 + float(off)
        if abs(s - 1.0) < 1e-5:
            sample = img
        else:
            mat = cv2.getRotationMatrix2D((cx, cy), 0.0, s)
            sample = cv2.warpAffine(img, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        acc += sample.astype(np.float32) * float(wt)
    return np.clip(acc, 0, 255).astype(np.uint8)


def zoom_through(frame_a: np.ndarray, frame_b: np.ndarray, u: float) -> np.ndarray:
    """Strong focal pull-through (1.00->1.85 outgoing, 1.42->1.00 incoming) with true radial zoom blur."""
    h, w = frame_a.shape[:2]
    uc = max(0.0, min(1.0, float(u)))
    if uc <= 1e-5:
        return frame_a.copy()
    if uc >= 1.0 - 1e-5:
        return frame_b.copy()

    ease = ease_in_out_cubic(uc)
    v_norm = max(0.0, min(1.0, 4.0 * uc * (1.0 - uc)))

    za = 1.00 + 0.85 * ease
    zb = 1.42 - 0.42 * ease
    mat_a = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), 0.0, za)
    mat_b = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), 0.0, zb)
    wa = cv2.warpAffine(frame_a, mat_a, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    wb = cv2.warpAffine(frame_b, mat_b, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    comp = cv2.addWeighted(wa, 1.0 - ease, wb, ease, 0.0)
    radial_strength = 0.095 * v_norm
    return _apply_radial_zoom_blur(comp, radial_strength, n_taps=11)


def page_curl(frame_a: np.ndarray, frame_b: np.ndarray, u: float) -> np.ndarray:
    """Real cylindrical back-of-page curl via cv2.remap with warm-parchment reverse fold, specular crest & cast shadow."""
    h, w = frame_a.shape[:2]
    ease = ease_in_out_cubic(u)
    if ease <= 1e-5:
        return frame_a.copy()
    if ease >= 1.0 - 1e-5:
        return frame_b.copy()

    sin_e = math.sin(math.pi * ease)
    ny = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]  # (h, 1)

    # Non-linear curved & slanted fold axis across y
    slant = (0.18 * w) * sin_e
    bow = (0.048 * w) * np.sin(math.pi * ny) * sin_e
    fold_x_col = w * (1.0 - ease) + slant * (0.5 - ny) - bow  # (h, 1)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dist = xx - fold_x_col  # < 0 on page A / curled flap side, > 0 on revealed page B side

    # Cylinder radius & curled back-of-page flap width
    radius = max(24.0, 0.058 * w * (0.42 + 0.58 * sin_e))
    curl_w = radius * 1.95

    # Map curled back-of-page region (-curl_w <= dist <= 0) by mirroring across fold_x with cylindrical arc projection
    d_in = np.clip(-dist, 0.0, curl_w)
    frac = d_in / max(1.0, curl_w)  # 0 at fold crest -> 1 at outer lifted edge of curled flap
    theta = frac * (math.pi * 0.92)
    arc_offset = radius * (theta + 0.65 * np.sin(theta))
    map_x = np.clip(fold_x_col + arc_offset, 0.0, float(w - 1)).astype(np.float32)
    map_y = np.clip(yy - 0.025 * float(h) * sin_e * frac, 0.0, float(h - 1)).astype(np.float32)

    curled_src = cv2.remap(frame_a, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    # Desaturated warm-parchment reverse side of the curled page
    src_f = curled_src.astype(np.float32)
    luma = (0.114 * src_f[:, :, 0] + 0.587 * src_f[:, :, 1] + 0.299 * src_f[:, :, 2])[..., None]
    desat = src_f * 0.22 + luma * 0.78
    parchment_f = PARCHMENT_BGR.astype(np.float32)[None, None, :]
    back_base = desat * 0.28 + parchment_f * 0.72

    # Cylindrical Lambertian shading + warm specular highlight along the curved crest
    crest_light = (0.80 + 0.24 * np.sin(theta) ** 1.4 - 0.14 * frac)[..., None]
    spec_crest = (np.exp(-((frac - 0.34) / 0.16) ** 2) * 0.28 * sin_e)[..., None]
    back_lit = np.clip(back_base * crest_light + 255.0 * spec_crest, 0.0, 255.0)

    # Soft cast shadow from the lifted outer edge of the curled flap onto flat frame_a (dist < -curl_w)
    flap_shadow_dist = np.maximum(0.0, -(dist + curl_w))
    flap_shadow_len = max(14.0, 0.024 * w)
    flap_shadow = np.where(dist < -curl_w, np.exp(-flap_shadow_dist / (flap_shadow_len * 0.55)), 0.0)
    fa_lit = frame_a.astype(np.float32) * (1.0 - 0.30 * flap_shadow * sin_e)[..., None]

    # Soft exponential cast shadow onto revealed frame_b underneath the turning fold (dist > 0)
    shadow_len = max(26.0, 0.052 * w)
    shadow_decay = np.where(dist > 0.0, np.exp(-np.maximum(dist, 0.0) / (shadow_len * 0.45)), 0.0)
    fb_lit = frame_b.astype(np.float32) * (1.0 - 0.48 * shadow_decay * sin_e)[..., None]

    # Anti-aliased composite: flat frame_a -> curled reverse page -> revealed frame_b
    mask_flap_outer = np.clip((dist + curl_w + 1.2) / 2.4, 0.0, 1.0)[..., None]
    mask_b = np.clip((dist + 1.0) * 0.5, 0.0, 1.0)[..., None]

    page_a_with_curl = fa_lit * (1.0 - mask_flap_outer) + back_lit * mask_flap_outer
    comp = page_a_with_curl * (1.0 - mask_b) + fb_lit * mask_b
    return np.clip(comp, 0, 255).astype(np.uint8)


def foreground_wipe(
    frame_a: np.ndarray,
    frame_b: np.ndarray,
    u: float,
    direction: str = "left",
    fg_rgba: np.ndarray | None = None,
    seed: int = 2026,
) -> np.ndarray:
    """Rapid foreground silhouette / parchment ribbon wipe (z=1.5 parallax speed) with directional motion blur."""
    h, w = frame_a.shape[:2]
    uc = max(0.0, min(1.0, float(u)))
    if uc <= 1e-5:
        return frame_a.copy()
    if uc >= 1.0 - 1e-5:
        return frame_b.copy()

    ease = ease_in_out_cubic(uc)
    v_norm = max(0.0, min(1.0, 4.0 * uc * (1.0 - uc)))

    # Parallax z=1.5 sweep: foreground element crosses 1.5x frame span from -0.25w to +1.25w
    span_pos = -0.25 + 1.50 * ease
    center_x = (1.0 - span_pos) * w if direction == "left" else span_pos * w

    # Uncover frame_b cleanly behind the trailing edge of the sweeping foreground element
    xx = np.arange(w, dtype=np.float32)[None, :]
    ny = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    slant_x = (0.06 * w) * (ny - 0.5)
    edge_x = center_x + slant_x

    if direction == "left":
        mask_b = np.clip((xx - edge_x) / 14.0 + 0.5, 0.0, 1.0)[..., None]
    else:
        mask_b = np.clip((edge_x - xx) / 14.0 + 0.5, 0.0, 1.0)[..., None]
    base = frame_a.astype(np.float32) * (1.0 - mask_b) + frame_b.astype(np.float32) * mask_b

    # Build or position the sweeping foreground wiper
    wiper_bgr = np.zeros((h, w, 3), dtype=np.float32)
    wiper_alpha = np.zeros((h, w), dtype=np.float32)

    if fg_rgba is not None and fg_rgba.ndim == 3 and fg_rgba.shape[2] == 4:
        fh, fw = fg_rgba.shape[:2]
        scale = (h * 1.12) / max(1.0, float(fh))
        nw, nh = max(2, int(round(fw * scale))), max(2, int(round(fh * scale)))
        resized = cv2.resize(fg_rgba, (nw, nh), interpolation=cv2.INTER_LINEAR)
        x0 = int(round(center_x - nw * 0.5))
        y0 = int(round((h - nh) * 0.5))
        sx0, sy0 = max(0, -x0), max(0, -y0)
        dx0, dy0 = max(0, x0), max(0, y0)
        cw = min(nw - sx0, w - dx0)
        ch = min(nh - sy0, h - dy0)
        if cw > 0 and ch > 0:
            crop = resized[sy0 : sy0 + ch, sx0 : sx0 + cw]
            wiper_bgr[dy0 : dy0 + ch, dx0 : dx0 + cw] = crop[:, :, 2::-1].astype(np.float32)
            wiper_alpha[dy0 : dy0 + ch, dx0 : dx0 + cw] = crop[:, :, 3].astype(np.float32) / 255.0
    else:
        # Signature Ink & Logic hand-torn dark-ink parchment ribbon silhouette
        rng = np.random.default_rng(seed)
        edge_wave = (
            0.018 * w * np.sin(ny * math.pi * 5.0 + float(rng.uniform(0, 6.28)))
            + 0.008 * w * np.cos(ny * math.pi * 11.0 + float(rng.uniform(0, 6.28)))
        )
        ribbon_half_w = max(48.0, 0.14 * w)
        d_ribbon = np.abs(xx - (edge_x + edge_wave))
        wiper_alpha = np.clip((ribbon_half_w - d_ribbon) / 10.0 + 0.5, 0.0, 1.0)
        # Warm dark sepia ink ribbon with subtle parchment inner stripe
        inner_stripe = np.clip((ribbon_half_w * 0.68 - d_ribbon) / 12.0 + 0.5, 0.0, 1.0)[..., None]
        dark_ink = np.array([26.0, 30.0, 36.0], dtype=np.float32)[None, None, :]
        warm_parch = np.array([196.0, 208.0, 218.0], dtype=np.float32)[None, None, :]
        wiper_bgr = dark_ink * (1.0 - 0.35 * inner_stripe) + warm_parch * (0.35 * inner_stripe)

    # Apply directional motion blur to the sweeping foreground wiper
    blur_k = max(1, int(round(13 + v_norm * 38)) | 1)
    wiper_bgr_u8 = _directional_gaussian_blur(np.clip(wiper_bgr, 0, 255).astype(np.uint8), blur_k, horizontal=True)
    wiper_a_u8 = _directional_gaussian_blur(
        np.clip(wiper_alpha * 255.0, 0, 255).astype(np.uint8), blur_k, horizontal=True
    )
    wa_f = (wiper_a_u8.astype(np.float32) / 255.0)[..., None]

    # Soft cast shadow behind the foreground wiper
    shadow_shift = int(round(18.0 * (-1.0 if direction == "left" else 1.0)))
    shadow_a = np.roll(wa_f[:, :, 0], shadow_shift, axis=1) * 0.32 * v_norm
    base = base * (1.0 - shadow_a[..., None])

    comp = base * (1.0 - wa_f) + wiper_bgr_u8.astype(np.float32) * wa_f
    return np.clip(comp, 0, 255).astype(np.uint8)


def parchment_dip(
    frame_a: np.ndarray,
    frame_b: np.ndarray,
    u: float,
    mode: str = "parchment",
) -> np.ndarray:
    """Smooth exposure/tint transition through warm parchment (#F4EFE6) or warm sepia."""
    uc = max(0.0, min(1.0, float(u)))
    # Safe dip target above blackdetect threshold
    dip_bgr = PARCHMENT_BGR if mode == "parchment" else np.array([38, 44, 52], dtype=np.uint8)
    dip_canvas = np.broadcast_to(dip_bgr, frame_a.shape)

    if uc < 0.5:
        p = ease_in_out_cubic(uc * 2.0)
        return cv2.addWeighted(frame_a, 1.0 - p, dip_canvas, p, 0.0)
    p = ease_in_out_cubic((uc - 0.5) * 2.0)
    return cv2.addWeighted(dip_canvas, 1.0 - p, frame_b, p, 0.0)
