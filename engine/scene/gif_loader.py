"""Bounded-memory animated GIF loader, timing resolver, and compositing helpers (v5.4.0)."""

from __future__ import annotations

from bisect import bisect_right
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from engine.storage import AssetFetchError

GIF_MAGIC_HEADERS: tuple[bytes, bytes] = (b"GIF87a", b"GIF89a")
VALID_LOOP_MODES: frozenset[str] = frozenset({"ping_pong", "loop", "once_hold"})
VALID_BLEND_MODES: frozenset[str] = frozenset({"normal", "multiply", "auto_paper_blend"})
VALID_FIT_MODES: frozenset[str] = frozenset({"cover", "contain"})

DEFAULT_MAX_CACHE_BYTES: int = 64 * 1024 * 1024  # 64 MB per scene decoder
MIN_FRAME_DELAY_MS: int = 40
RAW_ZERO_THRESHOLD_MS: int = 20
MAX_FRAME_DELAY_MS: int = 2000
AUTO_BLEND_MEAN_THRESHOLD: float = 235.0
AUTO_BLEND_STD_THRESHOLD: float = 12.0


def is_gif_file(path: Path) -> bool:
    """Detect GIF files by magic bytes (GIF87a / GIF89a) regardless of filename extension."""
    try:
        with Path(path).open("rb") as fh:
            header = fh.read(6)
        return header in GIF_MAGIC_HEADERS
    except OSError:
        return False


def validate_media_payload_not_html(path: Path, ref: str = "") -> None:
    """Reject HTML/text error pages accidentally downloaded from Drive instead of media."""
    p = Path(path)
    if not p.is_file():
        raise AssetFetchError(f"ERR_ASSET_FETCH: Missing downloaded asset '{ref or p}'")
    try:
        with p.open("rb") as fh:
            head = fh.read(512)
    except OSError as exc:
        raise AssetFetchError(f"ERR_ASSET_FETCH: Failed reading asset '{ref or p}': {exc}") from exc

    if len(head) < 6:
        raise AssetFetchError(
            f"ERR_ASSET_FETCH: Asset '{ref or p.name}' is truncated/empty ({len(head)} bytes)"
        )
    stripped = head.lstrip().lower()
    if (
        stripped.startswith(b"<!doctype html")
        or stripped.startswith(b"<html")
        or stripped.startswith(b"<?xml")
        or (b"<html" in stripped[:256] and b"</html>" in stripped)
    ):
        raise AssetFetchError(
            f"ERR_ASSET_FETCH: Asset '{ref or p.name}' appears to be an HTML/error response rather than media"
        )


def compute_fitted_rect(
    src_w: int,
    src_h: int,
    dst_w: float,
    dst_h: float,
    fit_mode: str = "cover",
) -> tuple[float, float, float, float]:
    """Compute aspect-preserving centered (x, y, w, h) rect inside (dst_w, dst_h).

    - 'cover': fills the entire target rect without stretching, centered on (dst_w/2, dst_h/2).
    - 'contain': fits completely inside the target rect without cropping, centered.
    """
    iw = max(1.0, float(src_w))
    ih = max(1.0, float(src_h))
    tw = max(1.0, float(dst_w))
    th = max(1.0, float(dst_h))

    mode = str(fit_mode or "cover").strip().lower()
    if mode == "contain":
        scale = min(tw / iw, th / ih)
    else:
        scale = max(tw / iw, th / ih)

    rw = iw * scale
    rh = ih * scale
    rx = (tw - rw) * 0.5
    ry = (th - rh) * 0.5
    return rx, ry, rw, rh


def normalize_gif_delay_ms(raw_duration: Any, fallback_fps: float = 15.0) -> int:
    """Normalize per-frame GIF delay in ms with safe clamping.

    - <= 0 or missing -> round(1000 / fallback_fps) (default 15 fps -> 67 ms)
    - < 20 ms         -> 40 ms (matches browser/player floor)
    - > 2000 ms       -> 2000 ms
    """
    fps_clamped = max(6.0, min(30.0, float(fallback_fps)))
    fallback_ms = max(MIN_FRAME_DELAY_MS, int(round(1000.0 / fps_clamped)))
    try:
        val = int(round(float(raw_duration))) if raw_duration is not None else 0
    except (TypeError, ValueError):
        val = 0

    if val <= 0:
        return fallback_ms
    if val < RAW_ZERO_THRESHOLD_MS:
        return MIN_FRAME_DELAY_MS
    if val > MAX_FRAME_DELAY_MS:
        return MAX_FRAME_DELAY_MS
    return val


def analyze_paper_blend_border(rgba: np.ndarray) -> tuple[bool, float, float, float]:
    """Sample a 4px border ring on frame 0 to determine if multiply + white-point lift is safe.

    Returns (use_multiply, border_mean_luma, border_std_luma, lift_scale).
    Activates multiply ONLY when border luminance mean >= 235 and std < 12.
    lift_scale = 255.0 / max(235.0, border_mean) so #FFFFFF is a 1.0 no-op and #F5F0E6 lifts cleanly.
    """
    if rgba.ndim != 3 or rgba.shape[2] < 3 or rgba.shape[0] < 4 or rgba.shape[1] < 4:
        return False, 0.0, 255.0, 1.0

    h, w = rgba.shape[:2]
    ring = min(4, max(1, min(h, w) // 8))
    top = rgba[:ring, :, :3].reshape(-1, 3)
    bot = rgba[h - ring :, :, :3].reshape(-1, 3)
    left = rgba[ring : h - ring, :ring, :3].reshape(-1, 3)
    right = rgba[ring : h - ring, w - ring :, :3].reshape(-1, 3)
    border_rgb = np.concatenate([top, bot, left, right], axis=0).astype(np.float32)

    luma = 0.299 * border_rgb[:, 0] + 0.587 * border_rgb[:, 1] + 0.114 * border_rgb[:, 2]
    mean_luma = float(np.mean(luma))
    std_luma = float(np.std(luma))
    use_multiply = (mean_luma >= AUTO_BLEND_MEAN_THRESHOLD) and (std_luma < AUTO_BLEND_STD_THRESHOLD)
    lift_scale = 255.0 / max(AUTO_BLEND_MEAN_THRESHOLD, mean_luma) if use_multiply else 1.0
    return use_multiply, mean_luma, std_luma, lift_scale


def apply_white_point_lift_rgba(rgba: np.ndarray, lift_scale: float) -> np.ndarray:
    """Scale RGB channels by lift_scale (clamped to [0, 255]) preserving alpha."""
    if lift_scale <= 1.0005:
        return rgba
    out = rgba.copy()
    rgb_f = out[:, :, :3].astype(np.float32) * float(lift_scale)
    out[:, :, :3] = np.clip(np.round(rgb_f), 0.0, 255.0).astype(np.uint8)
    return out


def denoise_gif_dither_rgba(
    rgba: np.ndarray,
    target_w: int = 1920,
    enabled: bool = True,
) -> np.ndarray:
    """Apply fast native-resolution bilateral filter to RGB when upscaling low-res dithered GIFs.

    Gated on iw < target_w * 0.75 so native 1080p GIFs remain completely untouched.
    """
    if not enabled:
        return rgba
    ih, iw = rgba.shape[:2]
    if iw >= int(round(float(target_w) * 0.75)):
        return rgba
    rgb = np.ascontiguousarray(rgba[:, :, :3], dtype=np.uint8)
    filtered = cv2.bilateralFilter(rgb, d=5, sigmaColor=24.0, sigmaSpace=24.0)
    out = np.empty_like(rgba)
    out[:, :, :3] = filtered
    out[:, :, 3] = rgba[:, :, 3]
    return out


@dataclass(frozen=True)
class GifTimelineLookup:
    frame_idx: int
    crossfade_next_idx: int | None
    crossfade_alpha: float
    effective_speed: float


class BoundedGifDecoder:
    """Memory-bounded, disposal-accurate animated GIF decoder for 30fps timeline playback.

    - Opens a single PIL.Image handle per scene and closes it cleanly in close().
    - Decodes frames sequentially 0..N-1 on that open handle calling .convert('RGBA') so
      disposal=2 (restore background) and disposal=3 (restore previous) composite with zero ghosting.
    - Stores frames at native GIF resolution in an LRU OrderedDict capped at max_cache_bytes (default 64 MB).
    - Never eagerly upscales to 1920x1080; Skia/Cairo upscales on draw with CatmullRom.
    """

    def __init__(
        self,
        path: Path,
        *,
        max_cache_bytes: int = DEFAULT_MAX_CACHE_BYTES,
        fallback_fps: float = 15.0,
        blend_mode: str = "normal",
        denoise_dither: bool = True,
        target_w: int = 1920,
    ) -> None:
        self.path = Path(path)
        validate_media_payload_not_html(self.path, str(self.path))
        if not is_gif_file(self.path):
            raise AssetFetchError(f"ERR_ASSET_FETCH: File '{self.path.name}' is not a valid GIF (missing GIF87a/GIF89a header)")

        self.max_cache_bytes = max(1024 * 1024, int(max_cache_bytes))
        self.fallback_fps = max(6.0, min(30.0, float(fallback_fps)))
        self.requested_blend_mode = str(blend_mode or "normal").strip().lower()
        if self.requested_blend_mode not in VALID_BLEND_MODES:
            self.requested_blend_mode = "normal"
        self.denoise_dither = bool(denoise_dither)
        self.target_w = int(target_w)

        self._img: Image.Image | None = Image.open(self.path)
        self.width, self.height = self._img.size
        self.n_frames: int = max(1, int(getattr(self._img, "n_frames", 1)))

        # Scan per-frame durations without retaining all pixels in RAM
        self.durations_ms: list[int] = []
        for idx in range(self.n_frames):
            self._img.seek(idx)
            raw_dur = self._img.info.get("duration", 0)
            self.durations_ms.append(normalize_gif_delay_ms(raw_dur, fallback_fps=self.fallback_fps))

        # Rewind to start so sequential RGBA decoding starts clean at frame 0
        self._img.seek(0)
        self._cursor: int = -1

        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._cache_bytes: int = 0
        self._closed: bool = False

        # Decode frame 0 to determine effective blend mode & white-point lift
        frame0 = self.get_frame_rgba(0)
        self.effective_blend_mode: str = "normal"
        self.white_lift_scale: float = 1.0
        self.border_mean_luma: float = 0.0
        self.border_std_luma: float = 255.0

        if self.requested_blend_mode == "multiply":
            self.effective_blend_mode = "multiply"
            _use, m_luma, s_luma, lift = analyze_paper_blend_border(frame0)
            self.border_mean_luma = m_luma
            self.border_std_luma = s_luma
            self.white_lift_scale = lift if _use else 1.0
        elif self.requested_blend_mode == "auto_paper_blend":
            use_mul, m_luma, s_luma, lift = analyze_paper_blend_border(frame0)
            self.border_mean_luma = m_luma
            self.border_std_luma = s_luma
            self.effective_blend_mode = "multiply" if use_mul else "normal"
            self.white_lift_scale = lift

        # Apply post-processing to cached frame 0 now that white_lift_scale is known
        if 0 in self._cache:
            self._cache[0] = self._postprocess_frame(self._cache[0])

    @property
    def total_duration_s(self) -> float:
        return sum(self.durations_ms) / 1000.0

    @property
    def cache_bytes(self) -> int:
        return self._cache_bytes

    def _postprocess_frame(self, rgba: np.ndarray) -> np.ndarray:
        out = denoise_gif_dither_rgba(rgba, target_w=self.target_w, enabled=self.denoise_dither)
        if self.effective_blend_mode == "multiply" and self.white_lift_scale > 1.0005:
            out = apply_white_point_lift_rgba(out, self.white_lift_scale)
        return np.ascontiguousarray(out, dtype=np.uint8)

    def _put_cache(self, idx: int, arr: np.ndarray) -> None:
        nbytes = int(arr.nbytes)
        if idx in self._cache:
            old = self._cache.pop(idx)
            self._cache_bytes -= int(old.nbytes)
        while self._cache and (self._cache_bytes + nbytes > self.max_cache_bytes):
            _old_k, old_v = self._cache.popitem(last=False)
            self._cache_bytes -= int(old_v.nbytes)
        self._cache[idx] = arr
        self._cache_bytes += nbytes

    def _decode_sequential_to(self, target_idx: int) -> np.ndarray:
        """Advance sequentially from _cursor+1 (or 0 if rewinding) to target_idx for exact disposal compositing."""
        if self._closed or self._img is None:
            raise RuntimeError("BoundedGifDecoder is already closed")

        if target_idx <= self._cursor:
            # Rewind cleanly by reopening handle so Pillow's internal disposal state resets completely
            self._img.close()
            self._img = Image.open(self.path)
            self._cursor = -1

        last_arr: np.ndarray | None = None
        for i in range(self._cursor + 1, target_idx + 1):
            self._img.seek(i)
            rgba_img = self._img.convert("RGBA")
            raw_arr = np.array(rgba_img, dtype=np.uint8, copy=True)
            # Only post-process after init has resolved effective_blend_mode
            if hasattr(self, "effective_blend_mode"):
                arr = self._postprocess_frame(raw_arr)
            else:
                arr = np.ascontiguousarray(raw_arr, dtype=np.uint8)
            self._cursor = i
            self._put_cache(i, arr)
            last_arr = arr

        assert last_arr is not None
        return last_arr

    def get_frame_rgba(self, frame_idx: int) -> np.ndarray:
        """Return composited native-resolution RGBA frame at frame_idx (LRU-cached)."""
        idx = max(0, min(self.n_frames - 1, int(frame_idx)))
        if idx in self._cache:
            self._cache.move_to_end(idx)
            return self._cache[idx]
        return self._decode_sequential_to(idx)

    def resolve_timeline(
        self,
        t_s: float,
        *,
        scene_duration_s: float | None = None,
        loop_mode: str = "ping_pong",
        playback_speed: float = 1.0,
        loop_crossfade_ms: int | None = None,
    ) -> GifTimelineLookup:
        """Map scene playback time t_s onto (frame_idx, crossfade_next_idx, crossfade_alpha, effective_speed).

        - ping_pong: deduplicated turnaround schedule range(N) + range(N-2, 0, -1).
        - loop: wraps with optional loop_crossfade_ms (default 150ms) blending tail into frame 0.
        - once_hold: auto-slows effective_speed (floor 0.25) if hold tail would exceed 2.0s.
        """
        mode = str(loop_mode or "ping_pong").strip().lower()
        if mode not in VALID_LOOP_MODES:
            mode = "ping_pong"

        speed = max(0.25, min(2.0, float(playback_speed)))
        if self.n_frames <= 1:
            return GifTimelineLookup(0, None, 0.0, speed)

        if mode == "ping_pong" and self.n_frames > 2:
            seq_indices = list(range(self.n_frames)) + list(range(self.n_frames - 2, 0, -1))
        else:
            seq_indices = list(range(self.n_frames))

        seq_durs_s = [self.durations_ms[i] / 1000.0 for i in seq_indices]
        cycle_base_s = max(1e-4, sum(seq_durs_s))

        # H1: If once_hold would leave > 2.0s freeze tail, auto-slow effective_speed (floor 0.25)
        eff_speed = speed
        if mode == "once_hold" and scene_duration_s is not None and float(scene_duration_s) > 0.0:
            dur_at_speed = cycle_base_s / eff_speed
            tail_freeze = float(scene_duration_s) - dur_at_speed
            if tail_freeze > 2.0:
                target_play_s = max(0.1, float(scene_duration_s) - 1.5)
                eff_speed = max(0.25, min(eff_speed, cycle_base_s / target_play_s))

        scaled_durs = [d / eff_speed for d in seq_durs_s]
        cum_ends: list[float] = []
        acc = 0.0
        for d in scaled_durs:
            acc += d
            cum_ends.append(acc)
        cycle_s = max(1e-4, cum_ends[-1])

        t_clamped = max(0.0, float(t_s))
        if mode == "once_hold":
            if t_clamped >= cycle_s:
                return GifTimelineLookup(seq_indices[-1], None, 0.0, eff_speed)
            local_t = t_clamped
        else:
            local_t = t_clamped % cycle_s

        pos = bisect_right(cum_ends, local_t)
        if pos >= len(seq_indices):
            pos = len(seq_indices) - 1
        frame_idx = seq_indices[pos]

        # M2: Smooth loop crossfade into frame 0 at the end of a 'loop' cycle
        xfade_next: int | None = None
        xfade_alpha = 0.0
        if mode == "loop":
            xf_ms = 150 if loop_crossfade_ms is None else max(0, min(500, int(loop_crossfade_ms)))
            xf_s = min(cycle_s * 0.35, xf_ms / 1000.0)
            if xf_s > 1e-4 and local_t >= (cycle_s - xf_s) and frame_idx != seq_indices[0]:
                xfade_next = seq_indices[0]
                xfade_alpha = max(0.0, min(1.0, (local_t - (cycle_s - xf_s)) / xf_s))

        return GifTimelineLookup(frame_idx, xfade_next, xfade_alpha, eff_speed)

    def get_frame_at_time(
        self,
        t_s: float,
        *,
        scene_duration_s: float | None = None,
        loop_mode: str = "ping_pong",
        playback_speed: float = 1.0,
        loop_crossfade_ms: int | None = None,
    ) -> np.ndarray:
        """Fetch composited RGBA frame (with optional loop crossfade blend) for timeline time t_s."""
        lookup = self.resolve_timeline(
            t_s,
            scene_duration_s=scene_duration_s,
            loop_mode=loop_mode,
            playback_speed=playback_speed,
            loop_crossfade_ms=loop_crossfade_ms,
        )
        base = self.get_frame_rgba(lookup.frame_idx)
        if lookup.crossfade_next_idx is not None and lookup.crossfade_alpha > 1e-3:
            nxt = self.get_frame_rgba(lookup.crossfade_next_idx)
            a = float(lookup.crossfade_alpha)
            blended = cv2.addWeighted(base, 1.0 - a, nxt, a, 0.0)
            return np.ascontiguousarray(blended, dtype=np.uint8)
        return base

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            if self._img is not None:
                try:
                    self._img.close()
                except Exception:
                    pass
                self._img = None
            self._cache.clear()
            self._cache_bytes = 0

    def __enter__(self) -> "BoundedGifDecoder":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
