"""Signature CPU-fast Ink & Watercolor Transitions and Reveal Effects (OpenCV + NumPy)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

# Warm parchment (#F4EFE6) in BGR and deep sepia ink (#1C1815) in BGR
PARCHMENT_BGR = np.array([230, 239, 244], dtype=np.uint8)
SEPIA_INK_BGR = np.array([21, 24, 28], dtype=np.uint8)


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
    """Precompute a procedural multi-stroke feathered grayscale brush-sweep luma matte in [0, 1]."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    nx = xx / max(1.0, float(width - 1))
    ny = yy / max(1.0, float(height - 1))

    if direction == "horizontal":
        sweep = nx
    else:
        sweep = 0.72 * nx + 0.28 * ny

    # Multi-stroke horizontal/diagonal brush bands with staggered offsets
    n_bands = 9
    band_idx = np.clip((ny * n_bands).astype(np.int32), 0, n_bands - 1)
    band_offsets = rng.uniform(-0.14, 0.14, size=n_bands).astype(np.float32)
    band_bias = band_offsets[band_idx]

    wet_noise = _smooth_noise_field(height, width, seed=seed + 37, octaves=(7, 16, 36))
    field = np.clip(sweep * 0.70 + band_bias + wet_noise * 0.30, 0.0, 1.0)
    return field


def watercolor_brush_wipe(
    frame_a: np.ndarray,
    frame_b: np.ndarray,
    u: float,
    seed: int = 2026,
    brush_field: np.ndarray | None = None,
) -> np.ndarray:
    """Organic watercolor brush-stroke luma matte wipe from frame_a to frame_b."""
    h, w = frame_a.shape[:2]
    if brush_field is None:
        brush_field = build_watercolor_brush_field(h, w, seed=seed)
    prog = ease_in_out_cubic(u)
    alpha = np.clip((prog * 1.28 - 0.14 - brush_field) / 0.15 + 0.5, 0.0, 1.0)[..., None]
    out = frame_a.astype(np.float32) * (1.0 - alpha) + frame_b.astype(np.float32) * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


WHIP_PAN_DIRECTIONS: tuple[str, ...] = ("left", "right", "up", "down")


def select_whip_pan_direction(scene_seed: int) -> str:
    """Deterministically alternate whip-pan directions across consecutive scenes."""
    return WHIP_PAN_DIRECTIONS[abs(int(scene_seed)) % len(WHIP_PAN_DIRECTIONS)]


def whip_pan(
    frame_a: np.ndarray,
    frame_b: np.ndarray,
    u: float,
    direction: str = "left",
) -> np.ndarray:
    """Cubic ease-in-out directional whip-pan with velocity-scaled directional motion blur."""
    h, w = frame_a.shape[:2]
    uc = max(0.0, min(1.0, float(u)))
    ease = ease_in_out_cubic(uc)
    # Velocity peaks at uc=0.5 (v_norm in [0, 1])
    v_norm = max(0.0, min(1.0, 4.0 * uc * (1.0 - uc)))
    comp = np.empty_like(frame_a)

    if direction == "right":
        shift = int(round(w * ease))
        if shift < w:
            comp[:, shift:] = frame_a[:, : w - shift]
        if shift > 0:
            comp[:, :shift] = frame_b[:, w - shift :]
        k = max(1, int(round(v_norm * 39)) | 1)
        if k > 1:
            comp = cv2.blur(comp, (k, 1))
    elif direction == "up":
        shift = int(round(h * ease))
        if shift < h:
            comp[: h - shift, :] = frame_a[shift:, :]
        if shift > 0:
            comp[h - shift :, :] = frame_b[:shift, :]
        k = max(1, int(round(v_norm * 29)) | 1)
        if k > 1:
            comp = cv2.blur(comp, (1, k))
    elif direction == "down":
        shift = int(round(h * ease))
        if shift < h:
            comp[shift:, :] = frame_a[: h - shift, :]
        if shift > 0:
            comp[:shift, :] = frame_b[h - shift :, :]
        k = max(1, int(round(v_norm * 29)) | 1)
        if k > 1:
            comp = cv2.blur(comp, (1, k))
    else:
        # left (default)
        shift = int(round(w * ease))
        if shift < w:
            comp[:, : w - shift] = frame_a[:, shift:]
        if shift > 0:
            comp[:, w - shift :] = frame_b[:, :shift]
        k = max(1, int(round(v_norm * 39)) | 1)
        if k > 1:
            comp = cv2.blur(comp, (k, 1))

    return comp


def zoom_through(frame_a: np.ndarray, frame_b: np.ndarray, u: float) -> np.ndarray:
    """Focal zoom-in on outgoing frame into settling zoom on incoming frame with peak-velocity blur."""
    h, w = frame_a.shape[:2]
    uc = max(0.0, min(1.0, float(u)))
    ease = ease_in_out_cubic(uc)
    v_norm = max(0.0, min(1.0, 4.0 * uc * (1.0 - uc)))

    za = 1.0 + 0.34 * ease
    zb = 1.18 - 0.18 * ease
    mat_a = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), 0.0, za)
    mat_b = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), 0.0, zb)
    wa = cv2.warpAffine(frame_a, mat_a, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    wb = cv2.warpAffine(frame_b, mat_b, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    comp = cv2.addWeighted(wa, 1.0 - ease, wb, ease, 0.0)
    k = max(1, int(round(v_norm * 13)) | 1)
    if k > 1:
        comp = cv2.GaussianBlur(comp, (k, k), 0)
    return comp


def page_curl(frame_a: np.ndarray, frame_b: np.ndarray, u: float) -> np.ndarray:
    """Slanted cylindrical page-peel revealing frame_b with diagonal curved fold, cast shadow & highlight."""
    h, w = frame_a.shape[:2]
    ease = ease_in_out_cubic(u)
    if ease <= 1e-5:
        return frame_a.copy()
    if ease >= 1.0 - 1e-5:
        return frame_b.copy()

    # Slanted diagonal + subtle cylindrical bow along the vertical axis
    sin_e = math.sin(math.pi * ease)
    ny = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]  # (h, 1)
    slant = (0.22 * w) * sin_e
    bow = (0.045 * w) * np.sin(math.pi * ny) * sin_e
    fold_x_col = w * (1.0 - ease) + slant * (0.5 - ny) - bow  # (h, 1)

    xx = np.arange(w, dtype=np.float32)[None, :]  # (1, w)
    dist = xx - fold_x_col  # < 0 on frame_a side, > 0 on revealed frame_b side

    # Anti-aliased 2px fold seam mask
    mask_b = np.clip((dist + 1.0) * 0.5, 0.0, 1.0)[..., None]

    # Realistic exponential cast shadow on underlying frame_b (dist > 0)
    shadow_len = max(24.0, 0.048 * w)
    shadow_decay = np.where(dist > 0.0, np.exp(-np.maximum(dist, 0.0) / (shadow_len * 0.45)), 0.0)
    shadow_factor = (1.0 - 0.44 * shadow_decay * sin_e)[..., None]
    fb_lit = frame_b.astype(np.float32) * shadow_factor

    # Warm parchment cylindrical highlight band along the turning fold on frame_a (-curl_w <= dist <= 0)
    curl_w = max(32.0, 0.055 * w)
    in_curl = (dist <= 0.0) & (dist >= -curl_w)
    t_curl = np.clip((-dist) / curl_w, 0.0, 1.0)
    highlight = np.where(in_curl, np.sin(t_curl * math.pi) * 0.42 * sin_e, 0.0)[..., None]
    paper_tint = PARCHMENT_BGR.astype(np.float32)[None, None, :]
    fa_lit = frame_a.astype(np.float32) * (1.0 - highlight) + paper_tint * highlight

    comp = fa_lit * (1.0 - mask_b) + fb_lit * mask_b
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
