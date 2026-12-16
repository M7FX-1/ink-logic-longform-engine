"""Stage 2: Deterministic Content-Addressed Chunk Renderer (skia-python + FFmpegVideoPipe)."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import cv2
import numpy as np

from engine.characters.expressions import resolve_look
from engine.characters.rigs import (
    LayeredAnchor3ARig,
    PlateCalibration,
    generate_synthetic_3a_plates,
)
from engine.effects.registry import EffectRegistry, EffectRenderContext
from engine.render.backend import create_canvas
from engine.render.pipe import FFmpegVideoPipe
from engine.scene.primitives import (
    CRIMSON_INK,
    INK_DARK,
    PAPER_BASE,
    PAPER_WARM_WASH,
    CameraState,
    ParallaxPlane,
    ParallaxStack,
    PropTransform,
    build_warm_paper_texture,
    eval_gear_rotation,
    eval_gravity_drop,
    eval_ken_burns_drift,
    eval_spline_path,
    eval_spring_pop,
    render_chapter_card,
    resolve_chapter_card_theme,
    render_editorial_counter,
    render_map_route_trace,
    render_scrolling_timeline,
)
from engine.scene.gif_loader import (
    BoundedGifDecoder,
    compute_fitted_rect,
    is_gif_file,
    validate_media_payload_not_html,
)
from engine.storage import AssetFetchError, StorageBackend, build_storage_backend
from engine.transitions.effects import (
    InkDrawRevealState,
    build_parchment_grain_bgr,
    build_watercolor_brush_field,
    ease_in_out_cubic,
    foreground_wipe,
    page_curl,
    parchment_dip,
    select_whip_pan_direction,
    watercolor_brush_wipe,
    whip_pan,
    zoom_through,
)
from engine.transitions.rules import resolve_transition

# Only camera-transform and subtle color/atmosphere effects may run on illustrated scenes.
ALLOWED_ILLUSTRATED_EFFECTS: frozenset[str] = frozenset(
    {
        "fx_cam_ken_burns_drift",
        "fx_cam_punch_emphasis",
        "fx_sepia_age_wash",
    }
)

SPRITE_EMOTION_MAP: dict[str, str] = {
    "neutral": "neutral",
    "calm": "neutral",
    "explaining": "explaining",
    "excited": "explaining",
    "happy": "explaining",
    "confident": "explaining",
    "warm": "explaining",
    "curious": "curious",
    "skeptical": "curious",
    "questioning": "curious",
    "intrigued": "curious",
    "surprised": "surprised",
    "amazed": "surprised",
    "shocked": "surprised",
    "astonished": "surprised",
    "thinking": "thinking",
    "pondering": "thinking",
    "reflective": "thinking",
    "serious": "thinking",
}


CAMERA_PRESETS: tuple[str, ...] = (
    "slow_zoom_in",
    "slow_zoom_out",
    "gentle_pan_left",
    "gentle_pan_right",
    "emphasis_punch_in",
)


def _ease_in_out_sine(t: float) -> float:
    clamped = max(0.0, min(1.0, float(t)))
    return 0.5 * (1.0 - math.cos(math.pi * clamped))


HOST_3A_FRAMING_PRESETS: dict[str, tuple[tuple[float, float], float]] = {
    "bottom_left": ((0.17, 0.72), 0.62),
    "bottom_right": ((0.83, 0.72), 0.62),
    "side_presenter": ((0.21, 0.64), 0.78),
}


def resolve_host_3a_placement(
    ch: dict[str, Any],
    canvas_w: float,
    canvas_h: float,
    sprite_shape: tuple[int, int] = (512, 512),
) -> tuple[tuple[float, float], float, tuple[float, float, float, float]] | None:
    """Resolve Host 3A anchor_xy, scale, and pixel bounding box (x1, y1, x2, y2), or None if off_screen."""
    preset = str(ch.get("framing_preset") or "").strip().lower()
    if preset == "off_screen":
        return None
    if preset in HOST_3A_FRAMING_PRESETS:
        anchor_xy, scale = HOST_3A_FRAMING_PRESETS[preset]
    else:
        raw_anchor = ch.get("anchor_xy", [0.17, 0.72])
        anchor_xy = (float(raw_anchor[0]), float(raw_anchor[1]))
        scale = float(ch.get("scale", 0.62))

    ih, iw = sprite_shape[:2]
    dw = max(1.0, iw * scale)
    dh = max(1.0, ih * scale)
    cx = anchor_xy[0] * canvas_w
    cy = anchor_xy[1] * canvas_h
    bbox = (cx - dw * 0.5, cy - dh * 0.5, cx + dw * 0.5, cy + dh * 0.5)
    return anchor_xy, scale, bbox


def compute_callout_fade_alpha(
    t_cur: float,
    fade_in_s: float = 0.0,
    hold_end_s: float = 2.8,
    fade_out_s: float = 0.6,
) -> float:
    """Compute smooth callout badge opacity: instant full visibility 0..2.8s, ease-out 2.8..3.4s."""
    t = float(t_cur)
    if t < 0.0:
        return 0.0
    if fade_in_s > 0.0 and t < fade_in_s:
        return _ease_in_out_sine(t / fade_in_s)
    if t <= hold_end_s:
        return 1.0
    fade_end_s = hold_end_s + max(1e-6, fade_out_s)
    if t >= fade_end_s:
        return 0.0
    return 1.0 - _ease_in_out_sine((t - hold_end_s) / (fade_end_s - hold_end_s))


def compute_callout_layout(
    text_w: float,
    canvas_w: float,
    canvas_h: float,
    host_3a_bbox: tuple[float, float, float, float] | None,
) -> tuple[float, float, float, float]:
    """Compute compact top-corner (rx, ry, rw, rh) inside top safe zone with zero Host 3A overlap."""
    rw = min(680.0, max(220.0, text_w + 48.0))
    rh = 44.0
    margin_x = 64.0
    # Default top-left safe corner so lower-third artwork is never obscured
    rx = margin_x
    ry = 48.0

    if host_3a_bbox is not None:
        hx1, hy1, hx2, hy2 = host_3a_bbox
        h_center_x = (hx1 + hx2) * 0.5
        # Place in the top corner opposite Host 3A's horizontal half
        if h_center_x < canvas_w * 0.5:
            rx = max(margin_x, canvas_w - margin_x - rw)
        else:
            rx = margin_x

        # Verify zero bounding-box overlap; if still intersecting, flip corner or shift down cleanly
        overlaps_x = rx < hx2 + 24.0 and (rx + rw) > hx1 - 24.0
        overlaps_y = ry < hy2 + 24.0 and (ry + rh) > hy1 - 24.0
        if overlaps_x and overlaps_y:
            alt_rx = margin_x if rx > margin_x else max(margin_x, canvas_w - margin_x - rw)
            alt_overlaps_x = alt_rx < hx2 + 24.0 and (alt_rx + rw) > hx1 - 24.0
            if not alt_overlaps_x:
                rx = alt_rx
            else:
                ry = min(880.0 - rh, max(48.0, hy2 + 24.0))

    max_y = max(48.0, min(880.0 - rh, float(canvas_h) - rh - 16.0))
    ry = max(48.0, min(max_y, ry))
    return rx, ry, rw, rh


DEFAULT_DOC_ZOOM_CAP: float = 1.07
RESTRICTED_LAYOUT_ZOOM_CAP: float = 1.03
RESTRICTED_ZOOM_LAYOUT_TOKENS: tuple[str, ...] = (
    "split_screen",
    "diagram",
    "blueprint",
    "comparison",
    "callout",
)


def resolve_camera_zoom_cap(scene: dict[str, Any]) -> float:
    """Resolve safe documentary zoom cap: <=1.03x for diagrams/blueprints/split-screens/callouts, <=1.07x standard, or verified zoom_max."""
    raw_override = scene.get("zoom_max")
    if raw_override is not None:
        try:
            return max(1.0, min(1.16, float(raw_override)))
        except (TypeError, ValueError):
            pass

    layout = str(scene.get("layout_archetype") or "").strip().lower()
    callout = scene.get("burn_in_callout") or {}
    callout_enabled = isinstance(callout, dict) and bool(callout.get("enabled", False))
    if layout != "chapter_card_editorial" and (
        callout_enabled or any(tok in layout for tok in RESTRICTED_ZOOM_LAYOUT_TOKENS)
    ):
        return RESTRICTED_LAYOUT_ZOOM_CAP
    return DEFAULT_DOC_ZOOM_CAP


def resolve_camera_focus(scene: dict[str, Any]) -> tuple[float, float]:
    """Resolve optional normalized camera_focus [fx, fy] in [0.0, 1.0] (default [0.5, 0.5])."""
    raw = scene.get("camera_focus")
    if isinstance(raw, (list, tuple)) and len(raw) == 2:
        try:
            fx = max(0.0, min(1.0, float(raw[0])))
            fy = max(0.0, min(1.0, float(raw[1])))
            return fx, fy
        except (TypeError, ValueError):
            pass
    return 0.5, 0.5


def _eval_cinematic_camera(
    u: float,
    dt: float,
    scene: dict[str, Any],
    seed: int,
    width: float,
    height: float,
) -> tuple[float, float, float]:
    """Evaluate smooth documentary camera choreography with conservative v5.3.5 zoom caps."""
    layout = str(scene.get("layout_archetype", ""))
    u_eff = max(0.0, min(1.0, float(u)))
    dt_f = max(0.01, float(dt))
    zoom_cap = resolve_camera_zoom_cap(scene)
    zoom_span = max(0.0, zoom_cap - 1.0)

    # Hold camera stationary during ink_draw_reveal (0.0s .. reveal_dur_s) so sketched ink lines align 1:1 with bloom
    if str(scene.get("entry_reveal", "none")) == "ink_draw_reveal":
        reveal_dur_s = max(0.0, float(scene.get("entry_reveal_duration_s", 0.85)))
        if dt_f > reveal_dur_s + 0.05:
            t_cur_raw = u_eff * dt_f
            if t_cur_raw <= reveal_dur_s + 1e-6:
                u_eff = 0.0
            else:
                u_eff = (t_cur_raw - reveal_dur_s) / (dt_f - reveal_dur_s)

    e = ease_in_out_cubic(u_eff)
    if layout == "chapter_card_editorial":
        return 1.00 + min(0.04, zoom_span) * e, 0.0, -5.0 * (e - 0.5)

    preset = str(scene.get("camera_preset") or "").strip()
    if preset not in CAMERA_PRESETS:
        preset = CAMERA_PRESETS[abs(seed) % len(CAMERA_PRESETS)]

    post_reveal_mult = 1.0
    if str(scene.get("entry_reveal", "none")) == "ink_draw_reveal":
        reveal_dur_s = max(0.0, float(scene.get("entry_reveal_duration_s", 0.85)))
        if max(0.0, min(1.0, float(u))) * dt_f > reveal_dur_s + 1e-6:
            post_reveal_mult = 1.0 + 0.012 * (1.0 - e)

    if preset == "slow_zoom_in":
        z = min(zoom_cap, (1.00 + zoom_span * e) * post_reveal_mult)
        return z, 0.0, -6.0 * (e - 0.5)
    if preset == "slow_zoom_out":
        z = min(zoom_cap, (1.00 + zoom_span * (1.0 - e)) * post_reveal_mult)
        return z, 0.0, 6.0 * (e - 0.5)
    if preset == "gentle_pan_left":
        z = min(zoom_cap, (1.00 + zoom_span * 0.90) * post_reveal_mult)
        pan_amp = min(0.045, 0.025 + 0.28 * zoom_span)
        return z, (pan_amp - 2.0 * pan_amp * e) * width, (-0.008 + 0.016 * e) * height
    if preset == "gentle_pan_right":
        z = min(zoom_cap, (1.00 + zoom_span * 0.90) * post_reveal_mult)
        pan_amp = min(0.045, 0.025 + 0.28 * zoom_span)
        return z, (-pan_amp + 2.0 * pan_amp * e) * width, (0.008 - 0.016 * e) * height

    # emphasis_punch_in: smooth 0.45 s eased punch at punch_at_s, capped cleanly to zoom_cap
    t_cur = max(0.0, min(dt_f, u_eff * dt_f))
    punch_at = float(scene.get("punch_at_s", dt_f * 0.42))
    punch_dur = 0.45
    if t_cur < punch_at:
        p = ease_in_out_cubic(t_cur / max(0.1, punch_at))
        zoom = 1.00 + (0.20 * zoom_span) * p
    elif t_cur < punch_at + punch_dur:
        p = ease_in_out_cubic((t_cur - punch_at) / punch_dur)
        zoom = 1.00 + (0.20 * zoom_span) + (0.68 * zoom_span) * p
    else:
        rem = max(0.1, dt_f - (punch_at + punch_dur))
        p = ease_in_out_cubic((t_cur - (punch_at + punch_dur)) / rem)
        zoom = 1.00 + (0.88 * zoom_span) + (0.12 * zoom_span) * p
    return min(zoom_cap, zoom * post_reveal_mult), 0.0, -6.0 * (e - 0.5)


CEL_CADENCE_HOLDS: dict[str, int] = {
    "on_1s": 1,
    "on_2s": 2,
    "on_3s": 3,
    "on_4s": 4,
    "on_6s": 6,
    "on_8s": 8,
}


def resolve_cel_sequence_frame(
    cel_seq: dict[str, Any],
    frame_idx: int,
    fps: int = 30,
    dt_s: float | None = None,
) -> tuple[int, int | None, bool]:
    """Resolve (cel_idx, smear_next_idx, is_smear) for an anime limited-animation cel_sequence.

    Supports cel_cadence ('on_1s', 'on_2s', 'on_3s', 'on_4s', 'on_6s', 'on_8s'), explicit hold_frames
    (Anticipation -> Snap -> Hold), loop_mode ('loop', 'ping_pong', 'once_hold'), scene-paced
    once_hold scheduling when dt_s >= 1.5, and 1-frame ('On Ones') smear_on_snap bridges.
    """
    frames_refs = cel_seq.get("frames_refs") or []
    n_cels = len(frames_refs)
    if n_cels <= 1:
        return 0, None, False

    loop_mode = str(cel_seq.get("loop_mode") or "loop").strip().lower()
    raw_holds = cel_seq.get("hold_frames")
    if isinstance(raw_holds, list) and len(raw_holds) > 0:
        base_holds = [max(1, int(raw_holds[i % len(raw_holds)])) for i in range(n_cels)]
    else:
        cadence = str(cel_seq.get("cel_cadence") or "on_3s").strip().lower()
        h_val = CEL_CADENCE_HOLDS.get(cadence, 3)
        if loop_mode == "once_hold" and dt_s is not None and float(dt_s) >= 1.5:
            fps_i = max(1, int(fps))
            total_frames = max(1, int(round(float(dt_s) * fps_i)))
            min_step = max(4, h_val)
            target_land = int(round(0.58 * total_frames))
            if n_cels == 2:
                anticipation = max(min_step, target_land)
                final_hold = max(min_step, total_frames - anticipation)
                base_holds = [anticipation, final_hold]
            else:
                n_mid = n_cels - 2
                anticipation = max(min_step, min(int(round(0.45 * fps_i)), max(min_step, target_land - n_mid * min_step)))
                mid_budget = max(n_mid * min_step, target_land - anticipation)
                q, rem = divmod(mid_budget, n_mid)
                mid_holds = [q + (1 if i < rem else 0) for i in range(n_mid)]
                final_hold = max(min_step, total_frames - anticipation - sum(mid_holds))
                base_holds = [anticipation, *mid_holds, final_hold]
        else:
            base_holds = [h_val] * n_cels

    # Build expanded timeline schedule of (cel_idx, hold_len)
    if loop_mode == "ping_pong" and n_cels > 2:
        seq_indices = list(range(n_cels)) + list(range(n_cels - 2, 0, -1))
    else:
        seq_indices = list(range(n_cels))
    seq_holds = [base_holds[idx] for idx in seq_indices]
    cycle_len = max(1, sum(seq_holds))

    f = max(0, int(frame_idx))
    smear_enabled = bool(cel_seq.get("smear_on_snap", False))

    if loop_mode == "once_hold":
        if f >= cycle_len:
            return seq_indices[-1], None, False
        local_f = f
    else:
        local_f = f % cycle_len

    acc = 0
    for step_i, (c_idx, h_len) in enumerate(zip(seq_indices, seq_holds)):
        if local_f < acc + h_len:
            remaining = (acc + h_len) - local_f
            if smear_enabled and remaining == 1:
                if loop_mode == "once_hold":
                    if step_i + 1 < len(seq_indices):
                        nxt = seq_indices[step_i + 1]
                        if nxt != c_idx:
                            return c_idx, nxt, True
                else:
                    nxt = seq_indices[(step_i + 1) % len(seq_indices)]
                    if nxt != c_idx:
                        return c_idx, nxt, True
            return c_idx, None, False
        acc += h_len

    return seq_indices[-1], None, False


def build_smear_bridge_rgba(curr_rgba: np.ndarray, next_rgba: np.ndarray) -> np.ndarray:
    """Create a 1-frame ('On Ones') anime directional motion-smear bridge diff-masked ONLY to changed pixels."""
    if curr_rgba.shape != next_rgba.shape:
        next_resized = cv2.resize(next_rgba, (curr_rgba.shape[1], curr_rgba.shape[0]), interpolation=cv2.INTER_LINEAR)
    else:
        next_resized = next_rgba
    blended = cv2.addWeighted(curr_rgba, 0.52, next_resized, 0.48, 0.0)
    # 9-pixel horizontal directional smear kernel
    k = np.zeros((1, 9), dtype=np.float32)
    k[0, :] = np.array([0.05, 0.09, 0.13, 0.16, 0.14, 0.16, 0.13, 0.09, 0.05], dtype=np.float32)
    smeared = cv2.filter2D(blended, -1, k, borderType=cv2.BORDER_REPLICATE)

    diff = (np.max(np.abs(curr_rgba.astype(np.int16) - next_resized.astype(np.int16)), axis=2) > 18).astype(np.uint8) * 255
    ellip = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    dilated = cv2.dilate(diff, ellip, iterations=1)
    mask = cv2.GaussianBlur(dilated.astype(np.float32) / 255.0, (7, 7), 1.8)[..., None]
    out = curr_rgba.astype(np.float32) * (1.0 - mask) + smeared.astype(np.float32) * mask
    return np.clip(out, 0, 255).astype(np.uint8)


def _apply_reveal_zoom_bgr(bgr: np.ndarray, reveal_u: float) -> np.ndarray:
    """Apply subtle continuous zoom-in (1.00 -> 1.018 eased) to composited ink_draw_reveal output."""
    z = 1.0 + 0.018 * ease_in_out_cubic(max(0.0, min(1.0, float(reveal_u))))
    if z <= 1.0001:
        return bgr
    ih, iw = bgr.shape[:2]
    mat = cv2.getRotationMatrix2D((iw * 0.5, ih * 0.5), 0.0, z)
    return cv2.warpAffine(bgr, mat, (iw, ih), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


GROUNDED_STATIC_ALLOWED_PRESETS: frozenset[str] = frozenset(
    {"none", "impact_micro_shake", "draw_on", "cel_overlay"}
)


def layer_in_scene_movers(scene: dict[str, Any], layer: dict[str, Any]) -> bool:
    """Return True if scene has no explicit movers list, or if layer matches an entry in scene['movers']."""
    movers = scene.get("movers")
    if not isinstance(movers, list):
        return True
    mover_set = {str(m).strip() for m in movers if str(m).strip()}
    if not mover_set:
        return False
    candidates: set[str] = set()
    for key in ("id", "layer_id", "asset_ref", "image_ref"):
        val = str(layer.get(key) or "").strip()
        if val:
            candidates.add(val)
            base = val.rsplit("/", 1)[-1]
            if base:
                candidates.add(base)
    if layer.get("cel_sequence"):
        candidates.add("cel_sequence")
    agif = layer.get("animated_gif")
    if isinstance(agif, dict) and agif.get("gif_ref"):
        candidates.add("animated_gif")
        gref = str(agif["gif_ref"]).strip()
        if gref:
            candidates.add(gref)
            gbase = gref.rsplit("/", 1)[-1]
            if gbase:
                candidates.add(gbase)
    return bool(candidates & mover_set)


def resolve_layer_motion_preset(scene: dict[str, Any], layer: dict[str, Any]) -> str:
    """Resolve effective layer motion_preset honoring camera_only, explicit movers, and GROUNDED_STATIC."""
    preset = str(layer.get("motion_preset") or "none").strip().lower() or "none"
    if bool(scene.get("camera_only", False)):
        return "none"
    if isinstance(scene.get("movers"), list) and not layer_in_scene_movers(scene, layer):
        return "none"
    physics_class = str(layer.get("physics_class") or "").strip().upper()
    if physics_class == "GROUNDED_STATIC" and preset not in GROUNDED_STATIC_ALLOWED_PRESETS:
        return "none"
    return preset


def resolve_layer_facing_motion(
    motion_preset: str,
    facing_dir: str = "none",
    travel_dir: str = "none",
    flippable: bool = True,
    reverse_motion: bool = False,
) -> tuple[float, bool]:
    """Resolve (dir_sign, mirror_sprite_x) for directional motion presets (sail_forward, fly_across, jet_cruise, aircraft_glide)."""
    preset = str(motion_preset or "none").strip().lower()
    if preset not in ("sail_forward", "fly_across", "jet_cruise", "aircraft_glide"):
        return 1.0, False

    fdir = str(facing_dir or "none").strip().lower()
    tdir = str(travel_dir or "none").strip().lower()
    can_flip = bool(flippable)
    rev = bool(reverse_motion)

    if tdir in ("left", "right"):
        dir_sign = -1.0 if tdir == "left" else 1.0
        mirror_sprite_x = False
        if not rev and can_flip:
            if (tdir == "left" and fdir == "right") or (tdir == "right" and fdir == "left"):
                mirror_sprite_x = True
        return dir_sign, mirror_sprite_x

    if tdir in ("toward", "away"):
        return 0.0, False

    if fdir == "left":
        return (1.0 if rev else -1.0), False
    if fdir == "right":
        return (-1.0 if rev else 1.0), False
    if fdir in ("toward", "away"):
        return 0.0, False
    return (-1.0 if rev else 1.0), False


def resolve_fg_wave_travel_dir(
    scene: dict[str, Any],
    layer: dict[str, Any],
    peers: Sequence[dict[str, Any]],
) -> str:
    """Resolve effective travel_dir for fg_waves, drifting opposite active moving peers only."""
    travel_dir = str(layer.get("travel_dir") or "none")
    motion_preset = resolve_layer_motion_preset(scene, layer)
    if motion_preset in ("wave_scroll", "wave_drift") and travel_dir.strip().lower() in ("", "none"):
        for peer in peers:
            if peer is layer:
                continue
            p_preset = resolve_layer_motion_preset(scene, peer)
            if p_preset in ("sail_forward", "bob_sea", "fly_across"):
                p_sign, _ = resolve_layer_facing_motion(
                    "sail_forward",
                    facing_dir=str(peer.get("facing_dir") or "none"),
                    travel_dir=str(peer.get("travel_dir") or "none"),
                    flippable=bool(peer.get("flippable", True)),
                    reverse_motion=bool(peer.get("reverse_motion", False)),
                )
                return "left" if p_sign >= 0.0 else "right"
    return travel_dir


def compute_parallax_layer_transform(
    cam: CameraState,
    depth_z: float,
    motion_preset: str,
    t_s: float,
    canvas_w: float,
    canvas_h: float,
    is_bg: bool = False,
    seed: int = 0,
    u: float | None = None,
    dt: float = 3.6,
    facing_dir: str = "none",
    travel_dir: str = "none",
    flippable: bool = True,
    reverse_motion: bool = False,
    ground_locked: bool = False,
    step_frames: int = 1,
) -> tuple[float, float, float, float]:
    """Compute (dx_px, dy_px, zoom, angle_deg) for a 2.5D parallax layer at depth_z in [0.0, 1.4].

    Higher depth_z produces strictly larger camera-driven parallax displacement than lower depth_z.
    When ground_locked=True, applies the exact same zoom floor and pan clamp as is_bg=True so
    grounded static layers and stationary-base cel plates move 1:1 with the painted background.
    """
    z = max(0.0, min(1.4, float(depth_z)))
    zoom_delta = cam.zoom - 1.0
    if is_bg or ground_locked:
        # Keep a 1.08x bleed overscan floor (BG_FAR.min_overscan_pct: 8) so pans
        # and zoom-outs (< 1.0) never expose black borders, while applying camera
        # zoom delta ON TOP instead of clamping flat at 1.16x.
        layer_zoom = max(1.08, 1.08 + zoom_delta * (0.78 + 0.22 * z))
    else:
        layer_zoom = 1.0 + zoom_delta * (0.45 + 0.55 * z)

    # Strictly monotonic depth-to-pan mapping (pan_z(1.0) == 1.0) so
    # 0 <= z_bg < z_mid < z_fg always preserves |dx_bg| < |dx_mid| < |dx_fg|
    # while keeping bg pans clearly visible.
    pan_z = 0.35 + 0.65 * z
    dx = (cam.pan_x_px + cam.rumble_dx) * pan_z
    dy = (cam.pan_y_px + cam.rumble_dy) * pan_z

    if is_bg or ground_locked:
        fx = max(0.0, min(1.0, float(getattr(cam, "focus_x", 0.5))))
        fy = max(0.0, min(1.0, float(getattr(cam, "focus_y", 0.5))))
        piv_x = canvas_w * fx
        piv_y = canvas_h * fy
        min_px = -max(0.0, (layer_zoom - 1.0) * (canvas_w - piv_x) * 0.96)
        max_px = max(0.0, (layer_zoom - 1.0) * piv_x * 0.96)
        min_py = -max(0.0, (layer_zoom - 1.0) * (canvas_h - piv_y) * 0.96)
        max_py = max(0.0, (layer_zoom - 1.0) * piv_y * 0.96)
        dx = max(min_px, min(max_px, dx))
        dy = max(min_py, min(max_py, dy))

    angle_deg = 0.0
    preset = str(motion_preset or "none").strip().lower()
    phase = (abs(int(seed)) % 100) * 0.0628
    u_prog = max(0.0, min(1.0, float(u) if u is not None else (max(0.0, float(t_s)) / max(0.1, float(dt)))))
    e_prog = ease_in_out_cubic(u_prog)
    # v5.3.4 smooth 30fps (on_1s, step_frames=1) clock for all continuous transform presets so
    # vehicles/fluids/props interpolate cleanly every frame against the 30fps camera without stair-step jitter.
    # Anime stepped cadences (on_2s/on_3s/on_4s) remain strictly on cel_sequence frame animation.
    step_n = max(1, int(step_frames))
    if step_n == 1:
        t_motion = float(t_s)
    else:
        step_hz = 30.0 / float(step_n)
        t_motion = math.floor(float(t_s) * step_hz + 1e-9) / step_hz
    dt_eff = max(0.1, float(dt))
    scale_x = float(canvas_w) / 1920.0
    smoothstep_u = u_prog * u_prog * (3.0 - 2.0 * u_prog)
    dir_sign, _mirror_x = resolve_layer_facing_motion(
        preset,
        facing_dir=facing_dir,
        travel_dir=travel_dir,
        flippable=flippable,
        reverse_motion=reverse_motion,
    )

    if preset == "fly_across":
        # Bold traversal [-140px .. +160px] (300px span), altitude arc +-28px, banking roll -2.5 -> +1.5 deg, scale 0.94 -> 1.07
        dx += dir_sign * (-140.0 + 300.0 * e_prog)
        dy += -28.0 * math.sin(math.pi * u_prog)
        angle_deg += dir_sign * (-2.5 + 4.0 * e_prog)
        layer_zoom *= 0.94 + 0.13 * e_prog
    elif preset == "sail_forward":
        # v5.3.4 smooth 30fps (on_1s) documentary sailing: ~36 px/s clamped [140, 340] px on 1920w,
        # blended linear+smoothstep curve (0.70*t + 0.30*smoothstep(t)), smooth 4.0s-period coupled buoyancy
        # heave +-9px and pitch +-1.9 deg (+pi/2 phase offset). Neutralize horizontal camera pan so pan_left/right
        # never cancels or reverses net screen-space sailing direction.
        sail_prog = 0.70 * u_prog + 0.30 * smoothstep_u
        buoyancy_phase = 2.0 * math.pi * 0.25 * t_motion + phase
        dy += 9.0 * math.sin(buoyancy_phase)
        pitch_sign = dir_sign if dir_sign != 0.0 else 1.0
        angle_deg += pitch_sign * (1.9 * math.sin(buoyancy_phase + math.pi * 0.5))
        if dir_sign != 0.0:
            travel_span = max(140.0, min(340.0, 36.0 * dt_eff)) * scale_x
            dx = cam.rumble_dx * pan_z + dir_sign * ((-0.46 + sail_prog) * travel_span)
            layer_zoom *= 1.00 + 0.015 * e_prog
        else:
            # facing_dir / travel_dir is "toward" or "away": 0px horizontal drift + subtle depth approach/recede
            f_eff = str(travel_dir or "none").strip().lower()
            if f_eff not in ("toward", "away"):
                f_eff = str(facing_dir or "none").strip().lower()
            approaching = (f_eff == "toward") != bool(reverse_motion)
            layer_zoom *= (1.00 + 0.08 * sail_prog) if approaching else (1.04 - 0.08 * sail_prog)
    elif preset == "rope_pull":
        # Rhythmic Anticipation -> Pull -> Hold horizontal haul across [-90px .. +90px]
        cycle_s = 1.2
        n_cycles = int(t_s // cycle_s)
        c_u = (t_s % cycle_s) / cycle_s
        if c_u < 0.20:
            # Anticipation dip
            tug = -0.15 * (c_u / 0.20)
        elif c_u < 0.55:
            # Fast snap pull
            tug = -0.15 + 1.15 * ease_in_out_cubic((c_u - 0.20) / 0.35)
        else:
            # Hold
            tug = 1.0
        base_haul = -90.0 + 180.0 * e_prog
        dx += base_haul + 24.0 * (tug - 0.5)
        dy += 10.0 * math.sin(2.0 * math.pi * 0.42 * t_motion + phase)
    elif preset == "bob_sea":
        # v5.3.4 smooth 30fps (on_1s) majestic heavy-vessel swell (~4.55s period / 0.22 Hz):
        # +-9px heave, +-1.5 deg pitch (+pi/2 phase), +-4.5px gentle orbital surge (zero stepped trembling)
        bob_phase = 2.0 * math.pi * 0.22 * t_motion + phase
        dy += 9.0 * math.sin(bob_phase)
        angle_deg += 1.5 * math.sin(bob_phase + math.pi * 0.5)
        dx += 4.5 * math.sin(bob_phase + math.pi * 0.5) * scale_x
    elif preset == "jet_cruise":
        # v5.3.5 dedicated supersonic/jet aerodynamic cruise (on_1s 30fps):
        # smooth linear forward travel aligned with facing_dir/travel_dir, ultra-subtle atmospheric
        # micro-trim (<= 1.2 px vertical max, strictly 0.0 deg roll — ZERO nautical heave/pitch).
        cruise_prog = 0.88 * u_prog + 0.12 * smoothstep_u
        dy += 1.2 * math.sin(2.0 * math.pi * 0.35 * t_motion + phase)
        if dir_sign != 0.0:
            travel_span = max(180.0, min(380.0, 62.0 * dt_eff)) * scale_x
            dx = cam.rumble_dx * pan_z + dir_sign * ((-0.45 + cruise_prog) * travel_span)
        else:
            f_eff = str(travel_dir or "none").strip().lower()
            if f_eff not in ("toward", "away"):
                f_eff = str(facing_dir or "none").strip().lower()
            approaching = (f_eff == "toward") != bool(reverse_motion)
            layer_zoom *= (1.00 + 0.06 * cruise_prog) if approaching else (1.04 - 0.06 * cruise_prog)
    elif preset == "aircraft_glide":
        # v5.3.5 dedicated steady aircraft glide (on_1s 30fps):
        # smooth linear forward travel aligned with facing_dir/travel_dir, gentle altitude trim
        # (<= 1.4 px vertical max) and ultra-subtle aerodynamic wing-trim (<= 0.18 deg max roll).
        glide_prog = 0.80 * u_prog + 0.20 * smoothstep_u
        dy += 1.4 * math.sin(2.0 * math.pi * 0.22 * t_motion + phase)
        roll_sign = dir_sign if dir_sign != 0.0 else 1.0
        angle_deg += roll_sign * (0.18 * math.sin(2.0 * math.pi * 0.16 * t_motion + phase))
        if dir_sign != 0.0:
            travel_span = max(130.0, min(280.0, 42.0 * dt_eff)) * scale_x
            dx = cam.rumble_dx * pan_z + dir_sign * ((-0.45 + glide_prog) * travel_span)
        else:
            f_eff = str(travel_dir or "none").strip().lower()
            if f_eff not in ("toward", "away"):
                f_eff = str(facing_dir or "none").strip().lower()
            approaching = (f_eff == "toward") != bool(reverse_motion)
            layer_zoom *= (1.00 + 0.05 * glide_prog) if approaching else (1.03 - 0.05 * glide_prog)
    elif preset == "float_air":
        # v5.3.5 refined gentle aerodynamic float (on_1s 30fps): subtle atmospheric drift, zero ship-like rocking
        dy += 4.5 * math.sin(2.0 * math.pi * 0.24 * t_motion + phase)
        dx += 10.0 * math.cos(2.0 * math.pi * 0.16 * t_motion + phase) * scale_x
        angle_deg += 0.35 * math.sin(2.0 * math.pi * 0.18 * t_motion + phase + 0.2)
    elif preset == "pendulum_sway":
        # Smooth 30fps (on_1s) pendulum swing
        angle_deg += 5.5 * math.sin(2.0 * math.pi * 0.35 * t_motion + phase)
    elif preset == "spin_dial":
        # Smooth 30fps (on_1s) orbital rock +-5.0 deg + subtle float +-8px (never flips Earth/Mars diagrams upside-down)
        angle_deg += 5.0 * math.sin(2.0 * math.pi * 0.18 * t_motion + phase)
        dy += 8.0 * math.sin(2.0 * math.pi * 0.25 * t_motion + phase)
    elif preset in ("wave_scroll", "wave_drift"):
        # v5.3.4 smooth 30fps (on_1s) foreground wave occluder: ~58 px/s (wave_scroll) / ~40 px/s (wave_drift)
        # counter-scroll, heave +-5px (<= 6px), 180 deg out of phase with ship heave. Neutralize horizontal
        # camera pan so camera pan never reverses foreground wave counter-scroll.
        tdir_w = str(travel_dir or "none").strip().lower()
        if tdir_w == "right":
            wave_dir = 1.0
        elif tdir_w == "left":
            wave_dir = -1.0
        else:
            wave_dir = 1.0 if reverse_motion else -1.0
        if preset == "wave_scroll":
            dx = cam.rumble_dx * pan_z + wave_dir * (58.0 * dt_eff * u_prog * scale_x)
            dy = cam.rumble_dy * pan_z + 5.0 * math.sin(2.0 * math.pi * 0.25 * t_motion + phase + math.pi)
        else:
            dx = cam.rumble_dx * pan_z + wave_dir * (40.0 * dt_eff * u_prog * scale_x)
            dy = cam.rumble_dy * pan_z + 5.0 * math.sin(2.0 * math.pi * 0.22 * t_motion + phase + math.pi)

    return dx, dy, layer_zoom, angle_deg


def compute_wave_tile_geometry(
    iw: int,
    ih: int,
    canvas_w: float,
    canvas_h: float,
    user_scale: float = 1.0,
    lz: float = 1.0,
    y_norm: float | None = None,
    dy: float = 0.0,
) -> tuple[float, float, float]:
    """Compute (draw_w, draw_h, top_y) for foreground wave wrap-tiling without blowing up narrow strips.

    Uses width-fit scaling (canvas_w / iw) so full 1920x1080 overlays preserve native 1920x1080 scale
    while narrow wave strips (e.g. 1920x300 or 960x180) fit cleanly to canvas width instead of scaling
    3.6x vertically via max(w/iw, h/ih).
    """
    fit_scale = float(canvas_w) / max(1.0, float(iw))
    eff_scale = max(fit_scale, fit_scale * float(user_scale) * max(1.0, float(lz)))
    draw_w = float(iw) * eff_scale
    draw_h = float(ih) * eff_scale
    is_narrow_strip = (float(ih) * fit_scale) < (float(canvas_h) - 1.0)
    if y_norm is None and is_narrow_strip:
        top_y = float(canvas_h) - draw_h + 6.0 + float(dy)
    else:
        yn = 0.5 if y_norm is None else float(y_norm)
        top_y = yn * float(canvas_h) + float(dy) - draw_h * 0.5
    return draw_w, draw_h, top_y


def _single_layer_entry_spring_and_tilt(
    u: float,
    dt: float,
    scene: dict[str, Any],
    seed: int,
) -> tuple[float, float]:
    """Return (extra_zoom_mult, tilt_deg) for speed-ramped documentary camera (1.06->1.00 cubic ease-out over 0.28s + 1.2 deg tilt)."""
    layout = str(scene.get("layout_archetype", ""))
    if layout == "chapter_card_editorial" or str(scene.get("entry_reveal", "none")) == "ink_draw_reveal":
        return 1.0, 0.0
    t_cur = max(0.0, float(u) * max(0.01, float(dt)))
    # Smooth 1.06 -> 1.00 cubic ease-out entry settle over 0.28s (zero bounce)
    settle_dur = 0.28
    e = ease_in_out_cubic(max(0.0, min(1.0, float(u))))
    if t_cur < settle_dur:
        s = t_cur / settle_dur
        extra_zoom = 1.0 + 0.022 * ((1.0 - s) ** 3)
    else:
        extra_zoom = 1.0 + 0.010 * e
    # Subtle 0.6 deg eased perspective tilt across shot
    sign = 1.0 if (abs(int(seed)) % 2 == 0) else -1.0
    tilt_deg = 0.6 * math.sin(math.pi * e) * sign
    return extra_zoom, tilt_deg


def _draw_parchment_ink_motes(canvas, t_cur: float, seed: int, count: int = 9) -> None:
    """Draw subtle drifting sepia parchment ink-motes so single-layer scenes feel alive."""
    w = float(canvas.width)
    h = float(canvas.height)
    for i in range(count):
        h_val = (abs(int(seed)) * 131 + i * 977) % 10000
        x0 = ((h_val % 997) / 997.0) * w
        y0 = (((h_val * 7) % 991) / 991.0) * h
        vx = 7.0 + (i % 4) * 3.2
        vy = -5.0 - (i % 3) * 2.5
        px = (x0 + vx * t_cur + 12.0 * math.sin(0.55 * t_cur + i)) % w
        py = (y0 + vy * t_cur + 8.0 * math.cos(0.45 * t_cur + i * 1.3)) % h
        rad = 1.6 + (i % 3) * 0.65
        alpha = 26 + (i % 4) * 5
        canvas.draw_circle(px, py, rad, fill=(46, 38, 30, alpha))


def compute_chunk_frame_plan(
    scene_n_frames: list[int],
    trans_between: list[tuple[str, int, int]],
) -> list[dict[str, Any]]:
    """Compute strictly monotonic, non-repeating per-scene frame slices locked to sum(scene_n_frames).

    For each scene i:
      - incoming transition blends prev_tail_bgr[0..in_tf-1] with Scene i source frames [0 .. in_tf-1]
      - body emits Scene i source frames [in_tf .. src_n - out_tf - 1]
      - outgoing tail buffers Scene i source frames [src_n - out_tf .. src_n - 1]
    With src_n[i] = N[i] + in_half[i] + (out_tf[i] - out_half[i]), total emitted frames across
    the chunk telescope to sum(scene_n_frames) with zero frame drift and zero backward jumps.
    """
    n_scenes = len(scene_n_frames)
    plan: list[dict[str, Any]] = []
    for sc_idx, n_frames in enumerate(scene_n_frames):
        in_type, in_tf, in_half = trans_between[sc_idx - 1] if sc_idx > 0 else ("hard_cut", 0, 0)
        out_type, out_tf, out_half = trans_between[sc_idx] if sc_idx < n_scenes - 1 else ("hard_cut", 0, 0)
        src_n = max(1, n_frames + in_half + (out_tf - out_half))
        start_body_f = in_tf
        end_body_f = max(start_body_f, src_n - out_tf)
        tail_start_f = end_body_f
        plan.append(
            {
                "scene_index": sc_idx,
                "nominal_n_frames": n_frames,
                "src_n_frames": src_n,
                "in_type": in_type,
                "in_tf": in_tf,
                "out_type": out_type,
                "out_tf": out_tf,
                "start_body_f": start_body_f,
                "end_body_f": end_body_f,
                "tail_start_f": tail_start_f,
            }
        )
    return plan


def _decode_rgba_file(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError(f"ERR_ASSET_FETCH: Failed to decode image {path}")
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGBA)
    if img.shape[2] == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGBA)
    return cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)


def _make_drop_shadow_rgba(rgba: np.ndarray, opacity: float = 0.26) -> np.ndarray:
    """Create a warm-parchment outer halo + soft dark drop shadow behind Host 3A for clean separation."""
    alpha_f = rgba[:, :, 3].astype(np.float32)
    halo_alpha = cv2.GaussianBlur(alpha_f, (35, 35), 11.0)
    shadow_alpha = cv2.GaussianBlur(alpha_f, (17, 17), 5.5)

    out = np.zeros_like(rgba, dtype=np.float32)
    # Warm parchment halo (#F4EFE6)
    h_a = np.clip(halo_alpha * 0.58, 0.0, 255.0) / 255.0
    s_a = np.clip(shadow_alpha * opacity, 0.0, 255.0) / 255.0
    # Composite dark shadow over warm halo
    out[:, :, 0] = 244.0 * h_a * (1.0 - s_a) + 28.0 * s_a
    out[:, :, 1] = 239.0 * h_a * (1.0 - s_a) + 24.0 * s_a
    out[:, :, 2] = 230.0 * h_a * (1.0 - s_a) + 20.0 * s_a
    out[:, :, 3] = np.clip((h_a + s_a * (1.0 - h_a)) * 255.0, 0.0, 255.0)
    return out.astype(np.uint8)


def _download_drive_ref(
    ref: str,
    cache_dir: Path,
    storage: StorageBackend,
) -> Path | None:
    if not ref or not isinstance(ref, str):
        return None
    if ref.startswith("drive://"):
        file_id = ref.split("drive://", 1)[1].strip()
        if not file_id:
            return None
        local_path = cache_dir / file_id
        if not local_path.is_file():
            if hasattr(storage, "download_by_id"):
                storage.download_by_id(file_id, local_path)
            else:
                storage.download(file_id, local_path)
        return local_path
    p = Path(ref)
    if p.is_file():
        return p
    return None


def _prescale_bg_if_oversized(rgba: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Pre-scale oversized background textures once during hydration to ceil(1.16x) target resolution."""
    max_w = int(math.ceil(target_w * 1.16))
    max_h = int(math.ceil(target_h * 1.16))
    ih, iw = rgba.shape[:2]
    if iw <= max_w and ih <= max_h:
        return rgba
    scale = min(max_w / float(iw), max_h / float(ih))
    nw = max(2, int(round(iw * scale)))
    nh = max(2, int(round(ih * scale)))
    return cv2.resize(rgba, (nw, nh), interpolation=cv2.INTER_AREA)


def _hydrate_chunk_assets(
    manifest: dict[str, Any],
    scenes: list[dict[str, Any]],
    work_dir: Path,
    storage: StorageBackend,
    target_w: int = 1920,
    target_h: int = 1080,
) -> tuple[
    dict[str, np.ndarray],
    LayeredAnchor3ARig | None,
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, Path],
]:
    """Download and decode static scene images/sprites, and stage animated GIFs as path-only refs."""
    cache_dir = work_dir / "assets_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    rgba_cache: dict[str, np.ndarray] = {}
    gif_paths: dict[str, Path] = {}

    refs_to_load: set[str] = set()
    bg_refs: set[str] = set()
    gif_refs: set[str] = set()
    needs_3a = False
    for sc in scenes:
        if sc.get("bg_image_ref"):
            ref_s = str(sc["bg_image_ref"])
            refs_to_load.add(ref_s)
            bg_refs.add(ref_s)
        sc_gif = sc.get("animated_gif")
        if isinstance(sc_gif, dict) and sc_gif.get("gif_ref"):
            g_s = str(sc_gif["gif_ref"])
            refs_to_load.add(g_s)
            gif_refs.add(g_s)
        ch_art_ref = sc.get("chapter_art_ref") or (sc.get("visual_data") or {}).get("chapter_art_ref")
        if ch_art_ref:
            ref_s = str(ch_art_ref)
            refs_to_load.add(ref_s)
            bg_refs.add(ref_s)
        for prop in sc.get("props", []):
            if prop.get("asset_ref"):
                refs_to_load.add(str(prop["asset_ref"]))
        for layer in [*sc.get("parallax_layers", []), *sc.get("layers", [])]:
            role = str(layer.get("role") or layer.get("depth_plane") or "").lower()
            is_bg_r = role in ("bg", "distant") or float(layer.get("depth_z", 0.5)) <= 0.35
            l_ref = layer.get("image_ref") or layer.get("asset_ref")
            if l_ref:
                ref_s = str(l_ref)
                refs_to_load.add(ref_s)
                if is_bg_r:
                    bg_refs.add(ref_s)
            cel_seq = layer.get("cel_sequence")
            if isinstance(cel_seq, dict):
                for cf in cel_seq.get("frames_refs", []):
                    if cf:
                        cf_s = str(cf)
                        refs_to_load.add(cf_s)
                        if is_bg_r:
                            bg_refs.add(cf_s)
            ly_gif = layer.get("animated_gif")
            if isinstance(ly_gif, dict) and ly_gif.get("gif_ref"):
                g_s = str(ly_gif["gif_ref"])
                refs_to_load.add(g_s)
                gif_refs.add(g_s)
        for ch in sc.get("characters", []):
            if ch.get("rig_type") == "layered_anchor_3a" or ch.get("actor_id") == "host_3a":
                needs_3a = True

    for ref in sorted(refs_to_load):
        if ref.startswith("builtin://") or ref in rgba_cache or ref in gif_paths:
            continue
        local_p = _download_drive_ref(ref, cache_dir, storage)
        if local_p is not None:
            validate_media_payload_not_html(local_p, ref)
            if is_gif_file(local_p):
                gif_paths[ref] = local_p
            elif ref in gif_refs:
                raise AssetFetchError(
                    f"ERR_ASSET_FETCH: Expected animated GIF for '{ref}' but file lacks GIF87a/GIF89a magic bytes"
                )
            else:
                decoded = _decode_rgba_file(local_p)
                if ref in bg_refs:
                    decoded = _prescale_bg_if_oversized(decoded, target_w, target_h)
                rgba_cache[ref] = decoded

    host_3a_sprites: dict[str, np.ndarray] = {}
    host_3a_shadows: dict[str, np.ndarray] = {}
    host_3a_rig: LayeredAnchor3ARig | None = None

    if needs_3a:
        assets = manifest.get("assets", {})
        sprites_cfg = assets.get("host_3a_sprites")
        if isinstance(sprites_cfg, dict) and sprites_cfg:
            for key, ref in sprites_cfg.items():
                if not ref:
                    continue
                sp_path = _download_drive_ref(str(ref), cache_dir, storage)
                if sp_path is not None:
                    sp_rgba = _decode_rgba_file(sp_path)
                    host_3a_sprites[str(key).lower()] = sp_rgba
                    host_3a_shadows[str(key).lower()] = _make_drop_shadow_rgba(sp_rgba)

        if not host_3a_sprites:
            body_ref = assets.get("host_3a_body_plate")
            head_ref = assets.get("host_3a_head_plate")
            cfg_ref = assets.get("host_3a_rig_config")
            if body_ref and head_ref and cfg_ref:
                body_p = _download_drive_ref(str(body_ref), cache_dir, storage)
                head_p = _download_drive_ref(str(head_ref), cache_dir, storage)
                cfg_p = _download_drive_ref(str(cfg_ref), cache_dir, storage)
                if body_p and head_p and cfg_p:
                    cal_raw = json.loads(cfg_p.read_text(encoding="utf-8"))
                    cal = PlateCalibration(
                        neck_pivot=(float(cal_raw["neck_pivot"][0]), float(cal_raw["neck_pivot"][1])),
                        head_pivot=(float(cal_raw["head_pivot"][0]), float(cal_raw["head_pivot"][1])),
                        face_anchor_box=(
                            float(cal_raw["face_anchor_box"][0]),
                            float(cal_raw["face_anchor_box"][1]),
                            float(cal_raw["face_anchor_box"][2]),
                            float(cal_raw["face_anchor_box"][3]),
                        ),
                    )
                    host_3a_rig = LayeredAnchor3ARig(
                        body_rgba=_decode_rgba_file(body_p),
                        head_rgba=_decode_rgba_file(head_p),
                        calibration=cal,
                    )
            if host_3a_rig is None:
                host_3a_rig = generate_synthetic_3a_plates(work_dir / "synth_3a")

    return rgba_cache, host_3a_rig, host_3a_sprites, host_3a_shadows, gif_paths


def _open_scene_gif_decoders(
    scene: dict[str, Any],
    gif_paths: dict[str, Path],
    target_w: int = 1920,
) -> dict[str, BoundedGifDecoder]:
    """Open BoundedGifDecoder instances for all animated GIFs referenced by a single scene."""
    decoders: dict[str, BoundedGifDecoder] = {}
    if not gif_paths:
        return decoders

    def _register(ref: str, cfg: dict[str, Any] | None) -> None:
        if not ref or ref in decoders or ref not in gif_paths:
            return
        gcfg = cfg or {}
        decoders[ref] = BoundedGifDecoder(
            gif_paths[ref],
            fallback_fps=float(gcfg.get("fallback_fps", 15.0)),
            blend_mode=str(gcfg.get("blend_mode", "normal")),
            denoise_dither=bool(gcfg.get("denoise_dither", True)),
            target_w=target_w,
        )

    sc_gif = scene.get("animated_gif")
    if isinstance(sc_gif, dict) and sc_gif.get("gif_ref"):
        _register(str(sc_gif["gif_ref"]), sc_gif)
    if scene.get("bg_image_ref") and str(scene["bg_image_ref"]) in gif_paths:
        _register(str(scene["bg_image_ref"]), None)

    for layer in [*scene.get("parallax_layers", []), *scene.get("layers", [])]:
        if not isinstance(layer, dict):
            continue
        ly_gif = layer.get("animated_gif")
        if isinstance(ly_gif, dict) and ly_gif.get("gif_ref"):
            _register(str(ly_gif["gif_ref"]), ly_gif)
        l_ref = layer.get("image_ref") or layer.get("asset_ref")
        if l_ref and str(l_ref) in gif_paths:
            _register(str(l_ref), None)

    return decoders


def _active_expression(char_spec: dict[str, Any], t_cur: float) -> tuple[str, float, str | None]:
    beats = char_spec.get("expression_beats", [])
    emotion = "neutral"
    intensity = 0.65
    pose: str | None = None
    for b in sorted(beats, key=lambda item: float(item.get("start_s", 0.0))):
        if float(b.get("start_s", 0.0)) <= t_cur + 1e-6:
            emotion = str(b.get("emotion", emotion))
            intensity = float(b.get("intensity", intensity))
            if b.get("pose"):
                pose = str(b["pose"])
    return emotion, intensity, pose


def _map_sprite_key(emotion: str, available: dict[str, np.ndarray]) -> str:
    mapped = SPRITE_EMOTION_MAP.get(emotion.lower(), "neutral")
    if mapped in available:
        return mapped
    if "neutral" in available:
        return "neutral"
    return next(iter(available))


def _resolve_sprite_crossfade(
    char_spec: dict[str, Any],
    t_cur: float,
    available: dict[str, np.ndarray],
    fade_s: float = 0.18,
) -> tuple[str, str | None, float]:
    beats = sorted(
        char_spec.get("expression_beats", []),
        key=lambda item: float(item.get("start_s", 0.0)),
    )
    if not beats:
        return _map_sprite_key("neutral", available), None, 1.0

    curr_idx = 0
    for idx, b in enumerate(beats):
        if float(b.get("start_s", 0.0)) <= t_cur + 1e-6:
            curr_idx = idx

    curr_beat = beats[curr_idx]
    curr_key = _map_sprite_key(str(curr_beat.get("emotion", "neutral")), available)
    curr_start = float(curr_beat.get("start_s", 0.0))

    if curr_idx > 0:
        prev_key = _map_sprite_key(str(beats[curr_idx - 1].get("emotion", "neutral")), available)
        elapsed = t_cur - curr_start
        if prev_key != curr_key and 0.0 <= elapsed < fade_s:
            return curr_key, prev_key, max(0.0, min(1.0, elapsed / fade_s))

    return curr_key, None, 1.0


def _active_viseme(scene: dict[str, Any], t_cur: float) -> str:
    visemes = (scene.get("narration") or {}).get("visemes", [])
    for v in visemes:
        if float(v.get("start_s", 0.0)) <= t_cur <= float(v.get("end_s", 0.0)):
            return str(v.get("viseme", "X"))
    return "X"


def _eval_prop_transform(
    prop: dict[str, Any],
    pu: float,
    dur_p: float,
    w: float,
    h: float,
    seed: int,
) -> PropTransform:
    m_cfg = prop.get("motion") if isinstance(prop.get("motion"), dict) else {}
    motion = str(prop.get("motion_type") or m_cfg.get("type") or "spring_pop")
    anchor = prop.get("anchor_xy") or m_cfg.get("anchor_xy") or [0.5, 0.5]
    ax = float(anchor[0]) * w
    ay = float(anchor[1]) * h
    mspec = dict(prop.get("motion_spec") or {})
    mspec.setdefault("x_px", ax)
    mspec.setdefault("y_px", ay)
    mspec.setdefault("canvas_w", w)
    mspec.setdefault("canvas_h", h)

    if motion == "gravity_drop":
        mspec.setdefault("y_start_px", max(80.0, ay - 360.0))
        mspec.setdefault("y_ground_px", ay)
        return eval_gravity_drop(pu, dur_p, mspec, seed)
    if motion == "spline_path":
        return eval_spline_path(pu, dur_p, mspec, seed)
    if motion == "gear_spin":
        return eval_gear_rotation(pu, dur_p, mspec, seed)
    if motion == "bobbing":
        amp_px = float(mspec.get("bob_amp_px", 10.0))
        hz = float(mspec.get("bob_hz", 0.9))
        roll_deg = float(mspec.get("roll_deg", 2.5))
        t_s = pu * max(0.1, dur_p)
        dy = amp_px * math.sin(2.0 * math.pi * hz * t_s)
        ang = roll_deg * math.sin(2.0 * math.pi * hz * 0.75 * t_s)
        return PropTransform(x_px=ax, y_px=ay + dy, scale=1.0, angle_deg=ang)
    if motion == "ink_wipe":
        ease = 1.0 - (1.0 - max(0.0, min(1.0, pu))) ** 3
        return PropTransform(x_px=ax, y_px=ay, scale=0.88 + 0.12 * ease, angle_deg=0.0)
    return eval_spring_pop(pu, dur_p, mspec, seed)


def _draw_rgba_centered(
    canvas,
    rgba: np.ndarray,
    cx: float,
    cy: float,
    scale: float,
    angle_deg: float = 0.0,
    alpha: float = 1.0,
) -> None:
    ih, iw = rgba.shape[:2]
    dw = max(1.0, iw * scale)
    dh = max(1.0, ih * scale)
    canvas.save()
    canvas.translate(cx, cy)
    if abs(angle_deg) > 1e-3:
        canvas.rotate(angle_deg)
    canvas.draw_image_rgba(rgba, -dw * 0.5, -dh * 0.5, dw, dh, alpha=alpha)
    canvas.restore()


def _render_scene_frame(
    canvas,
    scene: dict[str, Any],
    u: float,
    dt: float,
    seed: int,
    paper_tex,
    registry: EffectRegistry,
    parallax: ParallaxStack,
    rgba_cache: dict[str, np.ndarray],
    host_3a_rig: LayeredAnchor3ARig | None,
    host_3a_sprites: dict[str, np.ndarray] | None = None,
    host_3a_shadows: dict[str, np.ndarray] | None = None,
    episode_meta: dict[str, Any] | None = None,
    gif_decoders: dict[str, BoundedGifDecoder] | None = None,
) -> None:
    canvas.clear(PAPER_BASE)
    cam = CameraState()
    cam.zoom, cam.pan_x_px, cam.pan_y_px = _eval_cinematic_camera(
        u, dt, scene, seed, float(canvas.width), float(canvas.height)
    )
    cam.focus_x, cam.focus_y = resolve_camera_focus(scene)

    layout = str(scene.get("layout_archetype", "full_bleed_diagram"))
    scene_id = str(scene.get("scene_id", "scene"))
    callout = scene.get("burn_in_callout") or {}
    title_text = str(callout.get("text") or scene_id.replace("_", " ").title())
    vdata = dict(scene.get("visual_data") or {})
    t_cur = u * dt

    active_gifs = gif_decoders or {}
    bg_ref = scene.get("bg_image_ref")
    has_bg_image = bool(bg_ref and str(bg_ref) in rgba_cache)
    sc_gif_cfg = scene.get("animated_gif") if isinstance(scene.get("animated_gif"), dict) else None
    sc_gif_ref = str(sc_gif_cfg.get("gif_ref") or "") if sc_gif_cfg else ""
    sc_gif_dec = active_gifs.get(sc_gif_ref) if sc_gif_ref else (active_gifs.get(str(bg_ref)) if bg_ref else None)
    has_scene_gif = sc_gif_dec is not None
    has_bg_visual = has_bg_image or has_scene_gif

    def _layer_has_loaded_asset(ly: dict[str, Any]) -> bool:
        l_ref = str(ly.get("image_ref") or ly.get("asset_ref") or "")
        if l_ref in rgba_cache or l_ref in active_gifs:
            return True
        cseq = ly.get("cel_sequence")
        if isinstance(cseq, dict):
            return any(str(r) in rgba_cache for r in cseq.get("frames_refs", []))
        agif = ly.get("animated_gif")
        if isinstance(agif, dict) and str(agif.get("gif_ref") or "") in active_gifs:
            return True
        return False

    raw_parallax_layers = [
        ly for ly in scene.get("parallax_layers", [])
        if isinstance(ly, dict) and _layer_has_loaded_asset(ly)
    ]
    has_v5_parallax = any(
        ("depth_z" in ly or "image_ref" in ly or "role" in ly or "cel_sequence" in ly or "animated_gif" in ly)
        for ly in raw_parallax_layers
    )

    # Freeze parallax layer animation time during ink_draw_reveal (0..reveal_dur_s) to eliminate ghosting/jump
    t_layer = t_cur
    u_layer = max(0.0, min(1.0, float(u)))
    dt_layer = max(0.05, float(dt))
    if str(scene.get("entry_reveal", "none")) == "ink_draw_reveal":
        reveal_dur_s = max(0.0, float(scene.get("entry_reveal_duration_s", 0.85)))
        if t_cur <= reveal_dur_s + 1e-6:
            t_layer = 0.0
            u_layer = 0.0
        else:
            t_layer = max(0.0, t_cur - reveal_dur_s)
            dt_layer = max(0.05, float(dt) - reveal_dur_s)
            u_layer = max(0.0, min(1.0, t_layer / dt_layer))

    # CPU Optimization: skip blitting paper_tex when an opaque full-bleed bg covers 100% of canvas.
    # Never skip paper_tex when an animated GIF uses multiply blend mode (paper_tex IS the multiply backdrop).
    bg_is_opaque = False
    if has_bg_image and layout != "chapter_card_editorial":
        bg_arr = rgba_cache[str(bg_ref)]
        if bg_arr.ndim == 3 and bg_arr.shape[2] == 4:
            bg_is_opaque = int(bg_arr[::16, ::16, 3].min()) >= 255
    if has_scene_gif and not has_bg_image:
        bg_is_opaque = False

    callout_z_order = str(
        scene.get("callout_z_order")
        or (callout.get("callout_z_order") if isinstance(callout, dict) else "")
        or "above_all"
    ).strip().lower()

    bg_depth_z: float | None = None
    for _bg_idx, _bg_ly in enumerate(raw_parallax_layers):
        _bg_role = str(_bg_ly.get("role") or _bg_ly.get("depth_plane") or "").lower()
        _bg_dz = float(_bg_ly.get("depth_z", 0.24 if _bg_role in ("bg", "distant") else 0.65))
        if _bg_role in ("bg", "distant") or (_bg_idx == 0 and _bg_dz <= 0.35):
            bg_depth_z = float(_bg_ly.get("depth_z", 0.24))
            break

    def _draw_v5_parallax_layer(c, layer: dict[str, Any], l_idx: int) -> None:
        rgba = None
        is_gif_layer = False
        gif_blend_mode = "normal"
        gif_fit_mode = "cover"

        ly_gif = layer.get("animated_gif") if isinstance(layer.get("animated_gif"), dict) else None
        gif_ref = str(ly_gif.get("gif_ref") or "") if ly_gif else str(layer.get("image_ref") or layer.get("asset_ref") or "")
        if gif_ref and gif_ref in active_gifs:
            dec = active_gifs[gif_ref]
            rgba = dec.get_frame_at_time(
                t_layer,
                scene_duration_s=dt_layer,
                loop_mode=str((ly_gif or {}).get("loop_mode") or "ping_pong"),
                playback_speed=float((ly_gif or {}).get("playback_speed", 1.0)),
                loop_crossfade_ms=(ly_gif or {}).get("loop_crossfade_ms"),
            )
            is_gif_layer = True
            gif_blend_mode = dec.effective_blend_mode
            gif_fit_mode = str((ly_gif or {}).get("fit_mode") or "cover")

        if rgba is None:
            cel_seq = layer.get("cel_sequence")
            if isinstance(cel_seq, dict) and cel_seq.get("frames_refs"):
                f_refs = [str(r) for r in cel_seq["frames_refs"] if str(r) in rgba_cache]
                if f_refs:
                    cel_frame_idx = int(round(t_layer * 30.0))
                    c_idx, nxt_idx, is_smear = resolve_cel_sequence_frame(
                        {**cel_seq, "frames_refs": f_refs}, cel_frame_idx, fps=30, dt_s=dt_layer
                    )
                    rgba = rgba_cache[f_refs[c_idx]]
                    if is_smear and nxt_idx is not None and nxt_idx < len(f_refs):
                        rgba = build_smear_bridge_rgba(rgba, rgba_cache[f_refs[nxt_idx]])
        if rgba is None:
            ref = str(layer.get("image_ref") or layer.get("asset_ref") or "")
            rgba = rgba_cache.get(ref)
        if rgba is None:
            return
        role = str(layer.get("role") or layer.get("depth_plane") or "").lower()
        default_z = {"bg": 0.25, "distant": 0.25, "mid": 0.60, "midground": 0.60, "mid_ship": 0.60, "subject": 0.95, "fg": 1.25, "foreground": 1.25, "fg_waves": 1.25}.get(role, 0.65)
        depth_z = float(layer.get("depth_z", default_z))
        is_bg_layer = role in ("bg", "distant") or (l_idx == 0 and depth_z <= 0.35)
        motion_preset = resolve_layer_motion_preset(scene, layer)
        ground_locked = (
            (not is_bg_layer)
            and (bg_depth_z is not None)
            and (motion_preset == "none")
            and (not bool(layer.get("parallax_float", False)))
        )
        eff_depth_z = bg_depth_z if (ground_locked and bg_depth_z is not None) else depth_z
        facing_dir = str(layer.get("facing_dir") or "none")
        travel_dir = str(layer.get("travel_dir") or "none")
        flippable = bool(layer.get("flippable", True))
        reverse_motion = bool(layer.get("reverse_motion", False))
        # For maritime_sandwich_3layer fg_waves without explicit travel_dir, drift opposite active moving peers
        travel_dir = resolve_fg_wave_travel_dir(scene, layer, raw_parallax_layers)
        _dir_sign, mirror_sprite_x = resolve_layer_facing_motion(
            motion_preset,
            facing_dir=facing_dir,
            travel_dir=travel_dir,
            flippable=flippable,
            reverse_motion=reverse_motion,
        )
        if mirror_sprite_x:
            rgba = np.ascontiguousarray(rgba[:, ::-1, :])
        layer_seed = (
            seed
            if motion_preset in ("sail_forward", "bob_sea", "wave_scroll", "wave_drift")
            else (seed + l_idx * 19)
        )
        dx, dy, lz, ang = compute_parallax_layer_transform(
            cam,
            eff_depth_z,
            motion_preset,
            t_layer,
            float(c.width),
            float(c.height),
            is_bg=is_bg_layer,
            seed=layer_seed,
            u=u_layer,
            dt=dt_layer,
            facing_dir=facing_dir,
            travel_dir=travel_dir,
            flippable=flippable,
            reverse_motion=reverse_motion,
            ground_locked=ground_locked,
        )
        alpha_val = float(layer.get("opacity", layer.get("alpha", 1.0)))
        user_scale = float(layer.get("scale", 1.0))
        x_norm = float(layer.get("x_norm", 0.5))
        raw_y_norm = layer.get("y_norm")
        y_norm = float(raw_y_norm) if raw_y_norm is not None else 0.5

        c.save()
        if is_bg_layer or ground_locked:
            piv_x = c.width * cam.focus_x
            piv_y = c.height * cam.focus_y
            c.translate(piv_x + dx, piv_y + dy)
            c.scale(lz * user_scale, lz * user_scale)
            if abs(ang) > 1e-3:
                c.rotate(ang)
            c.translate(-piv_x, -piv_y)
            if is_gif_layer:
                ih, iw = rgba.shape[:2]
                rx, ry, rw, rh = compute_fitted_rect(iw, ih, float(c.width), float(c.height), fit_mode=gif_fit_mode)
                c.draw_image_rgba(
                    rgba,
                    rx,
                    ry,
                    rw,
                    rh,
                    alpha=alpha_val,
                    cache_image=False,
                    blend_mode=gif_blend_mode,
                    high_quality_scale=True,
                )
            else:
                c.draw_image_rgba(rgba, 0.0, 0.0, float(c.width), float(c.height), alpha=alpha_val)
        elif motion_preset in ("wave_scroll", "wave_drift"):
            # Seamless horizontal wrap tiling for both full 1920x1080 overlays and narrow wave strips
            ih, iw = rgba.shape[:2]
            draw_w, draw_h, top_y = compute_wave_tile_geometry(
                iw=iw,
                ih=ih,
                canvas_w=float(c.width),
                canvas_h=float(c.height),
                user_scale=user_scale,
                lz=lz,
                y_norm=float(raw_y_norm) if raw_y_norm is not None else None,
                dy=dy,
            )
            base_left = (x_norm * float(c.width) + dx - draw_w * 0.5) % draw_w
            tile_x = base_left - draw_w
            while tile_x < float(c.width) + 1.0:
                if tile_x + draw_w > -1.0:
                    c.draw_image_rgba(rgba, tile_x, top_y, draw_w, draw_h, alpha=alpha_val)
                tile_x += draw_w
        else:
            # Full-frame RGBA cutout or positioned layer with depth-scaled parallax displacement
            ih, iw = rgba.shape[:2]
            fit_scale = min(float(c.width) / max(1.0, float(iw)), float(c.height) / max(1.0, float(ih)))
            draw_w = iw * fit_scale * user_scale * lz
            draw_h = ih * fit_scale * user_scale * lz
            cx = x_norm * c.width + dx
            cy = y_norm * c.height + dy
            default_anchor_y = 0.80 if motion_preset in ("sail_forward", "bob_sea") else 0.50
            raw_anchor_y = layer.get("anchor_y")
            anchor_y = float(default_anchor_y if raw_anchor_y is None else raw_anchor_y)
            pivot_y = (anchor_y - 0.5) * draw_h
            c.translate(cx, cy + pivot_y)
            if abs(ang) > 1e-3:
                c.rotate(ang)
            if is_gif_layer:
                c.draw_image_rgba(
                    rgba,
                    -draw_w * 0.5,
                    -draw_h * 0.5 - pivot_y,
                    draw_w,
                    draw_h,
                    alpha=alpha_val,
                    cache_image=False,
                    blend_mode=gif_blend_mode,
                    high_quality_scale=True,
                )
            else:
                c.draw_image_rgba(rgba, -draw_w * 0.5, -draw_h * 0.5 - pivot_y, draw_w, draw_h, alpha=alpha_val)
        c.restore()

    def draw_bg(c, _u: float) -> None:
        if bg_is_opaque:
            return
        c.draw_image_rgba(paper_tex, 0.0, 0.0, float(c.width), float(c.height))

    def draw_wash(c, _u: float) -> None:
        if has_bg_visual:
            if has_bg_image:
                # Clean-Canvas Rule: full-bleed Nano Banana 3 illustration with upgraded single-layer spring settle & tilt.
                extra_z, tilt_deg = _single_layer_entry_spring_and_tilt(u, dt, scene, seed)
                if abs(extra_z - 1.0) > 1e-4 or abs(tilt_deg) > 1e-3:
                    c.save()
                    c.translate(c.width * 0.5, c.height * 0.5)
                    if abs(tilt_deg) > 1e-3:
                        c.rotate(tilt_deg)
                    c.scale(extra_z, extra_z)
                    c.translate(-c.width * 0.5, -c.height * 0.5)
                    c.draw_image_rgba(rgba_cache[str(bg_ref)], 0.0, 0.0, float(c.width), float(c.height), alpha=1.0)
                    c.restore()
                else:
                    c.draw_image_rgba(rgba_cache[str(bg_ref)], 0.0, 0.0, float(c.width), float(c.height), alpha=1.0)
            if has_scene_gif and sc_gif_dec is not None:
                gif_rgba = sc_gif_dec.get_frame_at_time(
                    t_layer,
                    scene_duration_s=dt_layer,
                    loop_mode=str((sc_gif_cfg or {}).get("loop_mode") or "ping_pong"),
                    playback_speed=float((sc_gif_cfg or {}).get("playback_speed", 1.0)),
                    loop_crossfade_ms=(sc_gif_cfg or {}).get("loop_crossfade_ms"),
                )
                ih, iw = gif_rgba.shape[:2]
                fit_mode = str((sc_gif_cfg or {}).get("fit_mode") or "cover")
                rx, ry, rw, rh = compute_fitted_rect(iw, ih, float(c.width), float(c.height), fit_mode=fit_mode)
                c.draw_image_rgba(
                    gif_rgba,
                    rx,
                    ry,
                    rw,
                    rh,
                    alpha=1.0,
                    cache_image=False,
                    blend_mode=sc_gif_dec.effective_blend_mode,
                    high_quality_scale=True,
                )
            if not has_v5_parallax and str(scene.get("entry_reveal", "none")) != "ink_draw_reveal":
                _draw_parchment_ink_motes(c, t_cur, seed)
        else:
            if layout == "split_screen_comparison":
                c.draw_rect(c.width * 0.5, 0.0, c.width * 0.5, float(c.height), fill=PAPER_WARM_WASH)
                c.draw_line(c.width * 0.5, 90.0, c.width * 0.5, c.height - 120.0, stroke=INK_DARK, stroke_width=3.5)
            elif layout == "parchment_pip_inset":
                c.draw_rounded_rect(
                    c.width * 0.58,
                    c.height * 0.16,
                    c.width * 0.34,
                    c.height * 0.52,
                    16.0,
                    fill=(246, 240, 228, 228),
                    stroke=INK_DARK,
                    stroke_width=3.0,
                )

        for layer in [*scene.get("parallax_layers", []), *scene.get("layers", [])]:
            if str(layer.get("depth_plane", "midground")) in ("distant", "bg"):
                ref = str(layer.get("asset_ref", ""))
                if ref in rgba_cache:
                    _draw_rgba_centered(
                        c,
                        rgba_cache[ref],
                        float(layer.get("x_norm", 0.5)) * c.width,
                        float(layer.get("y_norm", 0.5)) * c.height,
                        float(layer.get("scale", 1.0)),
                        alpha=float(layer.get("alpha", 0.9)),
                    )

    def draw_mid(c, t_u: float) -> None:
        # Chapter cards MUST always render typography regardless of has_bg_image so they never appear blank.
        if layout == "chapter_card_editorial":
            ch_num = (
                str(
                    vdata.get("chapter_num")
                    or scene.get("chapter_num")
                    or scene.get("chapter_id")
                    or "CHAPTER"
                ).strip()
                or "CHAPTER"
            )
            ch_title = (
                str(
                    vdata.get("title")
                    or scene.get("title")
                    or scene.get("chapter_title")
                    or title_text
                    or scene_id.replace("_", " ").title()
                ).strip()
                or "Chapter"
            )
            cc_theme = resolve_chapter_card_theme(scene, episode_meta)
            ch_art_ref = scene.get("chapter_art_ref") or vdata.get("chapter_art_ref")
            ch_art_rgba = rgba_cache.get(str(ch_art_ref)) if ch_art_ref else None
            if ch_art_rgba is None and not has_v5_parallax and has_bg_image:
                ch_art_rgba = rgba_cache.get(str(bg_ref))
            render_chapter_card(
                c,
                t_u,
                ch_num,
                ch_title[:40],
                theme=cc_theme,
                chapter_art_rgba=ch_art_rgba,
                has_custom_bg=bool(has_v5_parallax or has_bg_image or ch_art_rgba is not None),
            )
        # Procedural counters, timelines, and map traces ONLY render on clean parchment
        # (when has_bg_visual is False), never clobbering full-bleed illustrations or animated GIFs.
        elif not has_bg_visual:
            if layout == "counter_callout_focus":
                render_editorial_counter(
                    c,
                    t_u,
                    from_val=float(vdata.get("from_val", 0)),
                    to_val=float(vdata.get("to_val", 1852)),
                    label=str(vdata.get("label", title_text)),
                    x=float(vdata.get("x_px", c.width * 0.54)),
                    y=float(vdata.get("y_px", c.height * 0.44)),
                    suffix=str(vdata.get("suffix", "")),
                )
            elif layout in ("timeline_scroll", "timeline_scroll_editorial"):
                raw_ms = vdata.get(
                    "milestones",
                    [("1500s", "Chip Log"), ("1910s", "Pitot Tube"), ("1946", "ICAO Standard"), ("Today", "Knots")],
                )
                milestones = [(str(m[0]), str(m[1])) for m in raw_ms]
                render_scrolling_timeline(c, t_u, milestones, y_center=c.height * 0.62)
            elif layout in ("map_route_canvas", "map_route_trace"):
                raw_pts = vdata.get("route_points", [[340, 560], [640, 420], [980, 480], [1340, 340]])
                pts = [(float(p[0]), float(p[1])) for p in raw_pts]
                labels = [str(lb) for lb in vdata.get("labels", ["Origin", "Waypoint", "Checkpoint", "Target"])]
                render_map_route_trace(c, t_u, pts, labels=labels)

        if not has_v5_parallax:
            for layer in [*scene.get("parallax_layers", []), *scene.get("layers", [])]:
                if str(layer.get("depth_plane", "midground")) == "midground":
                    ref = str(layer.get("asset_ref", ""))
                    if ref in rgba_cache:
                        _draw_rgba_centered(
                            c,
                            rgba_cache[ref],
                            float(layer.get("x_norm", 0.5)) * c.width,
                            float(layer.get("y_norm", 0.5)) * c.height,
                            float(layer.get("scale", 1.0)),
                            alpha=float(layer.get("alpha", 1.0)),
                        )

        for p_idx, prop in enumerate(scene.get("props", [])):
            ref = str(prop.get("asset_ref", ""))
            if ref not in rgba_cache:
                continue
            ps = float(prop.get("start_s", 0.0))
            pd = max(0.1, float(prop.get("duration_s", dt)))
            if not (ps <= t_cur <= ps + pd):
                continue
            pu = (t_cur - ps) / pd
            tf = _eval_prop_transform(prop, pu, pd, float(c.width), float(c.height), seed + p_idx * 17)
            base_scale = float(prop.get("scale", 0.45))
            _draw_rgba_centered(
                c,
                rgba_cache[ref],
                tf.x_px,
                tf.y_px,
                scale=tf.scale * base_scale,
                angle_deg=tf.angle_deg,
            )

    def draw_hero(c, _t_u: float) -> None:
        viseme = _active_viseme(scene, t_cur)
        sprites_map = host_3a_sprites or {}
        shadows_map = host_3a_shadows or {}

        for c_idx, ch in enumerate(scene.get("characters", [])):
            rig_type = str(ch.get("rig_type", "stickman"))
            actor_id = str(ch.get("actor_id", ""))
            acting_mode = str(ch.get("acting_mode", "lip_sync"))
            anchor = ch.get("anchor_xy", [0.17, 0.72])
            anchor_xy = (float(anchor[0]), float(anchor[1]))
            scale = float(ch.get("scale", 0.62))

            if (rig_type == "layered_anchor_3a" or actor_id == "host_3a") and sprites_map:
                curr_key, prev_key, blend = _resolve_sprite_crossfade(ch, t_cur, sprites_map, fade_s=0.18)
                placed = resolve_host_3a_placement(
                    ch, float(c.width), float(c.height), sprites_map[curr_key].shape[:2]
                )
                if placed is None:
                    continue
                anchor_xy, scale, _ = placed
                # Smooth 250 ms eased fade + subtle vertical slide-in/out for Host 3A
                fade_io_s = 0.25
                alpha_io = 1.0
                slide_y = 0.0
                if t_cur < fade_io_s:
                    p_in = _ease_in_out_sine(t_cur / fade_io_s)
                    alpha_io = min(alpha_io, p_in)
                    slide_y += 22.0 * (1.0 - p_in)
                if (dt - t_cur) < fade_io_s:
                    p_out = _ease_in_out_sine(max(0.0, dt - t_cur) / fade_io_s)
                    alpha_io = min(alpha_io, p_out)
                    slide_y += 22.0 * (1.0 - p_out)

                cx = anchor_xy[0] * c.width
                # Natural breathing scale (+-0.8%), gentle micro-sway, subtle bob & periodic blink/nod pulse (~3.2s)
                breath_scale = 1.0 + 0.008 * math.sin(2.0 * math.pi * 0.28 * t_cur + c_idx * 0.7)
                blink_period = 3.2 + (abs(int(seed)) % 5) * 0.1
                blink_phase = (t_cur + 0.8) % blink_period
                blink_pulse = math.sin(math.pi * (blink_phase / 0.14)) if blink_phase < 0.14 else 0.0
                sway_deg = 0.95 * math.sin(2.0 * math.pi * 0.22 * t_cur + c_idx * 1.1) + 0.35 * blink_pulse
                eff_scale = scale * breath_scale * (1.0 - 0.004 * blink_pulse)
                bob_px = 3.8 * math.sin(2.0 * math.pi * 0.36 * t_cur + c_idx * 0.7) + 1.8 * blink_pulse
                cy = anchor_xy[1] * c.height + bob_px + slide_y

                curr_img = sprites_map[curr_key]
                curr_sh = shadows_map.get(curr_key)
                if prev_key is not None and prev_key in sprites_map and blend < 1.0:
                    prev_img = sprites_map[prev_key]
                    prev_sh = shadows_map.get(prev_key)
                    if prev_sh is not None:
                        _draw_rgba_centered(c, prev_sh, cx + 8.0, cy + 12.0, scale=eff_scale, angle_deg=sway_deg, alpha=(1.0 - blend) * alpha_io)
                    if curr_sh is not None:
                        _draw_rgba_centered(c, curr_sh, cx + 8.0, cy + 12.0, scale=eff_scale, angle_deg=sway_deg, alpha=blend * alpha_io)
                    _draw_rgba_centered(c, prev_img, cx, cy, scale=eff_scale, angle_deg=sway_deg, alpha=(1.0 - blend) * alpha_io)
                    _draw_rgba_centered(c, curr_img, cx, cy, scale=eff_scale, angle_deg=sway_deg, alpha=blend * alpha_io)
                else:
                    if curr_sh is not None:
                        _draw_rgba_centered(c, curr_sh, cx + 8.0, cy + 12.0, scale=eff_scale, angle_deg=sway_deg, alpha=alpha_io)
                    _draw_rgba_centered(c, curr_img, cx, cy, scale=eff_scale, angle_deg=sway_deg, alpha=alpha_io)
            elif rig_type == "layered_anchor_3a" and host_3a_rig is not None:
                emotion, intensity, pose = _active_expression(ch, t_cur)
                params = resolve_look(emotion, intensity=intensity)
                if pose:
                    params = replace(params, pose=pose)
                host_3a_rig.render(
                    c,
                    anchor_xy=anchor_xy,
                    scale=scale,
                    params=params,
                    t_s=t_cur,
                    seed=seed + c_idx * 31,
                    viseme=viseme if acting_mode == "lip_sync" else None,
                    acting_mode=acting_mode,  # type: ignore[arg-type]
                )

        has_camera_preset = bool(str(scene.get("camera_preset") or "").strip())
        for eff in scene.get("effects", []):
            eid = str(eff["effect_id"])
            if eid not in registry.list_ids():
                continue
            # Do not let legacy fx_cam_ken_burns_drift mutate camera mid-frame when camera_preset is active
            if has_camera_preset and eid == "fx_cam_ken_burns_drift":
                continue
            # Clean-Canvas Rule: forbid shape-drawing plugins over illustrated or animated-GIF scenes
            if has_bg_visual and eid not in ALLOWED_ILLUSTRATED_EFFECTS:
                continue
            es = float(eff.get("start_s", 0.0))
            ed = max(0.05, float(eff.get("duration_s", dt)))
            if es <= t_cur <= es + ed:
                eu = (t_cur - es) / ed
                ctx = EffectRenderContext(canvas=c, camera=cam)
                registry.execute_sandboxed(
                    eid, eu, ed, ctx, params=dict(eff.get("params", {})), seed=seed
                )

    def draw_fg(c, _u: float) -> None:
        for layer in [*scene.get("parallax_layers", []), *scene.get("layers", [])]:
            if str(layer.get("depth_plane", "")) == "foreground":
                ref = str(layer.get("asset_ref", ""))
                if ref in rgba_cache:
                    _draw_rgba_centered(
                        c,
                        rgba_cache[ref],
                        float(layer.get("x_norm", 0.5)) * c.width,
                        float(layer.get("y_norm", 0.5)) * c.height,
                        float(layer.get("scale", 1.0)),
                        alpha=float(layer.get("alpha", 0.85)),
                    )

    def draw_typo(c, _u: float) -> None:
        if not callout.get("enabled", False) or layout == "chapter_card_editorial":
            return
        label = title_text[:48]
        if not label:
            return

        fade_alpha = compute_callout_fade_alpha(t_cur)
        if fade_alpha <= 0.01:
            return

        # Determine active Host 3A bounding box to guarantee zero overlap
        host_3a_bbox: tuple[float, float, float, float] | None = None
        sprites_map = host_3a_sprites or {}
        for ch in scene.get("characters", []):
            if ch.get("rig_type") == "layered_anchor_3a" or ch.get("actor_id") == "host_3a":
                sp_shape = next(iter(sprites_map.values())).shape[:2] if sprites_map else (512, 512)
                placed = resolve_host_3a_placement(ch, float(c.width), float(c.height), sp_shape)
                if placed is not None:
                    host_3a_bbox = placed[2]
                break

        def _scale_rgba(col: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
            return (col[0], col[1], col[2], max(0, min(255, int(round(col[3] * fade_alpha)))))

        font_size = 24.0
        text_w = c.measure_text_width(label, size=font_size, serif=True)
        rx, ry, rw, rh = compute_callout_layout(text_w, float(c.width), float(c.height), host_3a_bbox)
        # Subtle drop shadow scaled by fade_alpha
        c.draw_rounded_rect(
            rx + 4.0,
            ry + 5.0,
            rw,
            rh,
            8.0,
            fill=(28, 24, 20, max(0, min(255, int(round(36 * fade_alpha))))),
        )
        # Lighter translucent warm-paper badge with crisp dark-ink border
        c.draw_rounded_rect(
            rx,
            ry,
            rw,
            rh,
            8.0,
            fill=(247, 243, 234, max(0, min(255, int(round(215 * fade_alpha))))),
            stroke=_scale_rgba(INK_DARK),
            stroke_width=2.0,
        )
        c.draw_line(
            rx + 14.0,
            ry + rh - 5.0,
            rx + rw - 14.0,
            ry + rh - 5.0,
            stroke=_scale_rgba(CRIMSON_INK),
            stroke_width=2.0,
        )
        c.draw_text(
            label,
            rx + (rw - text_w) * 0.5,
            ry + 30.0,
            size=font_size,
            color=_scale_rgba(INK_DARK),
            serif=True,
        )

    if has_v5_parallax:
        # Check if first bg parallax layer is fully opaque so we can skip paper_tex blit
        first_ly = raw_parallax_layers[0]
        first_cseq = first_ly.get("cel_sequence") if isinstance(first_ly.get("cel_sequence"), dict) else {}
        first_cseq_refs = first_cseq.get("frames_refs") or []
        first_ref = str(first_ly.get("image_ref") or first_ly.get("asset_ref") or (first_cseq_refs[0] if first_cseq_refs else ""))
        first_arr = rgba_cache.get(first_ref)
        first_opaque = bool(
            first_arr is not None
            and first_arr.ndim == 3
            and first_arr.shape[2] == 4
            and int(first_arr[::16, ::16, 3].min()) >= 255
            and float(first_ly.get("opacity", first_ly.get("alpha", 1.0))) >= 0.999
        )
        first_gif_cfg = first_ly.get("animated_gif") if isinstance(first_ly.get("animated_gif"), dict) else None
        first_gif_ref = str(first_gif_cfg.get("gif_ref") or "") if first_gif_cfg else first_ref
        if first_gif_ref in active_gifs:
            first_opaque = False
        if not first_opaque:
            canvas.draw_image_rgba(paper_tex, 0.0, 0.0, float(canvas.width), float(canvas.height))

        def _layer_sort_z(item: tuple[int, dict[str, Any]]) -> tuple[float, int]:
            idx_i, ly_i = item
            r_i = str(ly_i.get("role") or ly_i.get("depth_plane") or "").lower()
            def_z = {"bg": 0.25, "distant": 0.25, "mid": 0.60, "midground": 0.60, "subject": 0.95, "fg": 1.25, "foreground": 1.25}.get(r_i, 0.65)
            return (float(ly_i.get("depth_z", def_z)), idx_i)

        sorted_parallax_layers = sorted(enumerate(raw_parallax_layers), key=_layer_sort_z)

        if callout_z_order == "behind_foreground":
            # Split into back/mid layers (drawn behind callout) and subject/fg cutouts (drawn in front of callout)
            back_layers: list[tuple[int, dict[str, Any]]] = []
            front_layers: list[tuple[int, dict[str, Any]]] = []
            for l_idx, ly in sorted_parallax_layers:
                role = str(ly.get("role") or ly.get("depth_plane") or "").lower()
                dz = float(ly.get("depth_z", 0.5))
                if role in ("subject", "fg", "foreground") or (role not in ("bg", "mid", "distant") and dz >= 0.85):
                    front_layers.append((l_idx, ly))
                else:
                    back_layers.append((l_idx, ly))
            for l_idx, ly in back_layers:
                _draw_v5_parallax_layer(canvas, ly, l_idx)
            # Editorial callout sandwiched behind foreground RGBA cutouts
            draw_typo(canvas, u)
            for l_idx, ly in front_layers:
                _draw_v5_parallax_layer(canvas, ly, l_idx)
            if layout == "chapter_card_editorial":
                draw_mid(canvas, u)
            draw_hero(canvas, u)
        else:
            for l_idx, ly in sorted_parallax_layers:
                _draw_v5_parallax_layer(canvas, ly, l_idx)
            if layout == "chapter_card_editorial":
                draw_mid(canvas, u)
            draw_hero(canvas, u)
            draw_typo(canvas, u)
        return

    planes = [
        ParallaxPlane("bg_paper", draw_bg),
        ParallaxPlane("distant_wash", draw_wash),
        ParallaxPlane("midground_props", draw_mid),
        ParallaxPlane("hero_actor", draw_hero),
        ParallaxPlane("foreground_vignette", draw_fg),
        ParallaxPlane("typography_overlay", draw_typo),
    ]
    parallax.render(canvas, cam, planes, u)


def render_chunk_from_manifest(
    manifest: dict[str, Any],
    chunk_index: int,
    work_dir: Path,
    storage: StorageBackend,
    plugins_dir: Path | None = None,
    backend: str = "auto",
) -> dict[str, Any]:
    """Render a single chunk or skip immediately on SHA-256 cache hit."""
    chunks = manifest["chunks"]
    chunk = next((c for c in chunks if c["chunk_index"] == chunk_index), None)
    if chunk is None:
        raise KeyError(f"Chunk index {chunk_index} not found in manifest")

    chunk_t0 = time.perf_counter()
    remote_key = str(chunk["remote_key"])
    if storage.exists(remote_key):
        return {
            "chunk_index": chunk_index,
            "remote_key": remote_key,
            "cache_hit": True,
            "frames_rendered": 0,
            "timing": {
                "asset_hydrate_s": 0.0,
                "skia_draw_s": 0.0,
                "frame_convert_copy_s": 0.0,
                "ink_reveal_s": 0.0,
                "transitions_s": 0.0,
                "pipe_write_s": 0.0,
                "ffmpeg_finalize_s": 0.0,
                "upload_s": 0.0,
                "total_chunk_s": round(time.perf_counter() - chunk_t0, 4),
                "frames_rendered": 0,
            },
        }

    t_asset_hydrate_s = 0.0
    t_skia_draw_s = 0.0
    t_frame_convert_copy_s = 0.0
    t_ink_reveal_s = 0.0
    t_transitions_s = 0.0
    t_pipe_write_s = 0.0
    t_ffmpeg_finalize_s = 0.0
    t_upload_s = 0.0

    meta = manifest["episode_meta"]
    w, h = int(meta["target_resolution"][0]), int(meta["target_resolution"][1])
    fps = int(meta["fps"])
    base_seed = int(meta["seed"])

    work_dir = Path(work_dir)
    _t0 = time.perf_counter()
    rgba_cache, host_3a_rig, host_3a_sprites, host_3a_shadows, gif_paths = _hydrate_chunk_assets(
        manifest, chunk["scenes"], work_dir, storage, target_w=w, target_h=h
    )
    t_asset_hydrate_s += time.perf_counter() - _t0

    registry = (EffectRegistry(plugins_dir) if plugins_dir else EffectRegistry()).discover()
    canvas = create_canvas(w, h, backend=backend)  # type: ignore[arg-type]
    paper_tex = build_warm_paper_texture(w, h, seed=base_seed)
    paper_bgr = build_parchment_grain_bgr(h, w, seed=base_seed)
    parallax = ParallaxStack(overscan_scale=1.12)

    scenes_list = chunk["scenes"]
    n_scenes = len(scenes_list)
    scene_n_frames = [max(1, int(round(float(sc["duration_s"]) * fps))) for sc in scenes_list]

    # Precompute within-chunk transition slices between consecutive scenes
    trans_between: list[tuple[str, int, int]] = []  # (t_type, t_frames, half_frames)
    for sc_idx in range(max(0, n_scenes - 1)):
        t_out = scenes_list[sc_idx].get("transition_out", {})
        rule = resolve_transition(
            str(t_out.get("situation_tag", "same_topic_continuation")),
            override_type=t_out.get("type"),
            override_duration_ms=t_out.get("duration_ms"),
        )
        t_type = rule.transition_type
        if (
            rule.duration_ms > 0
            and t_type
            in (
                "watercolor_brush_wipe",
                "ink_wipe",
                "whip_pan",
                "zoom_through",
                "page_turn",
                "page_curl",
                "fade_to_paper",
                "parchment_dip",
                "cross_dissolve",
                "foreground_wipe",
            )
        ):
            max_tf = min(scene_n_frames[sc_idx] // 3, scene_n_frames[sc_idx + 1] // 3)
            tf = min(max_tf, max(2, int(round((rule.duration_ms / 1000.0) * fps))))
            if tf >= 2:
                trans_between.append((t_type, tf, tf // 2))
            else:
                trans_between.append(("hard_cut", 0, 0))
        else:
            trans_between.append(("hard_cut", 0, 0))

    def _render_frame_bgr(
        sc_obj: dict[str, Any],
        f_idx: int,
        total_f: int,
        s_seed: int,
        scene_gifs: dict[str, BoundedGifDecoder] | None = None,
    ) -> np.ndarray:
        nonlocal t_skia_draw_s, t_frame_convert_copy_s
        u_val = f_idx / float(max(1, total_f - 1)) if total_f > 1 else 0.0
        _ts = time.perf_counter()
        _render_scene_frame(
            canvas,
            sc_obj,
            u_val,
            float(sc_obj["duration_s"]),
            s_seed,
            paper_tex,
            registry,
            parallax,
            rgba_cache=rgba_cache,
            host_3a_rig=host_3a_rig,
            host_3a_sprites=host_3a_sprites,
            host_3a_shadows=host_3a_shadows,
            episode_meta=meta,
            gif_decoders=scene_gifs,
        )
        t_skia_draw_s += time.perf_counter() - _ts
        _tc = time.perf_counter()
        rgba_arr = canvas.to_numpy_rgba()
        bgr = cv2.cvtColor(rgba_arr, cv2.COLOR_RGBA2BGR)
        t_frame_convert_copy_s += time.perf_counter() - _tc
        return bgr

    def _bgr_to_rgba_bytes(bgr: np.ndarray) -> bytes:
        nonlocal t_frame_convert_copy_s
        _tc = time.perf_counter()
        rgba_out = np.empty((h, w, 4), dtype=np.uint8)
        rgba_out[:, :, :3] = bgr[:, :, ::-1]
        rgba_out[:, :, 3] = 255
        out_bytes = rgba_out.tobytes()
        t_frame_convert_copy_s += time.perf_counter() - _tc
        return out_bytes

    frame_plan = compute_chunk_frame_plan(scene_n_frames, trans_between)
    local_chunk = work_dir / "chunks" / f"chunk_{chunk_index:04d}_{chunk['chunk_hash']}.mp4"
    frames_written = 0
    prev_tail_bgr: list[np.ndarray] = []

    pipe = FFmpegVideoPipe(local_chunk, width=w, height=h, fps=fps)
    pipe.__enter__()
    _pipe_exc: tuple[Any, Any, Any] = (None, None, None)
    try:
        for sc_idx, sc in enumerate(scenes_list):
            dur_s = float(sc["duration_s"])
            fp = frame_plan[sc_idx]
            src_n = int(fp["src_n_frames"])
            in_type, in_tf = str(fp["in_type"]), int(fp["in_tf"])
            out_tf = int(fp["out_tf"])
            start_body_f = int(fp["start_body_f"])
            end_body_f = int(fp["end_body_f"])
            tail_start_f = int(fp["tail_start_f"])
            scene_seed = base_seed + chunk_index * 1000 + sc_idx

            scene_gif_decoders = _open_scene_gif_decoders(sc, gif_paths, target_w=w)
            try:
                # Optional shot-entry ink_draw_reveal state (camera held stationary for 0..reveal_dur_s)
                reveal_state: InkDrawRevealState | None = None
                reveal_frames = 0
                if str(sc.get("entry_reveal", "none")) == "ink_draw_reveal":
                    reveal_dur_s = float(sc.get("entry_reveal_duration_s", 0.85))
                    reveal_frames = min(src_n // 2, max(2, int(math.floor(reveal_dur_s * fps))))
                    first_bgr = _render_frame_bgr(sc, 0, src_n, scene_seed, scene_gif_decoders)
                    _ti = time.perf_counter()
                    reveal_state = InkDrawRevealState.prepare(
                        first_bgr, duration_s=reveal_dur_s, seed=scene_seed, paper_bgr=paper_bgr
                    )
                    t_ink_reveal_s += time.perf_counter() - _ti

                # 1. Incoming transition from previous scene (Scene B source frames [0 .. in_tf - 1])
                if in_tf > 0 and len(prev_tail_bgr) == in_tf:
                    _tt = time.perf_counter()
                    brush_field = (
                        build_watercolor_brush_field(h, w, seed=scene_seed)
                        if in_type in ("watercolor_brush_wipe", "ink_wipe")
                        else None
                    )
                    t_transitions_s += time.perf_counter() - _tt
                    for ti in range(in_tf):
                        tu = (ti + 1) / float(in_tf)
                        fa = prev_tail_bgr[ti]
                        fb = _render_frame_bgr(sc, ti, src_n, scene_seed, scene_gif_decoders)
                        if reveal_state is not None and ti < reveal_frames:
                            _ti = time.perf_counter()
                            reveal_state.target_f = fb.astype(np.float32)
                            rev_t = (ti + 1) / float(fps)
                            fb = _apply_reveal_zoom_bgr(
                                reveal_state.render_at_time(rev_t),
                                rev_t / max(0.05, reveal_state.duration_s),
                            )
                            t_ink_reveal_s += time.perf_counter() - _ti
                        _tt = time.perf_counter()
                        if in_type in ("watercolor_brush_wipe", "ink_wipe"):
                            comp = watercolor_brush_wipe(fa, fb, tu, seed=scene_seed, brush_field=brush_field)
                        elif in_type == "whip_pan":
                            comp = whip_pan(fa, fb, tu, direction=select_whip_pan_direction(scene_seed))
                        elif in_type == "zoom_through":
                            comp = zoom_through(fa, fb, tu)
                        elif in_type in ("page_turn", "page_curl"):
                            comp = page_curl(fa, fb, tu)
                        elif in_type == "foreground_wipe":
                            fg_dir = "left" if (scene_seed % 2 == 0) else "right"
                            comp = foreground_wipe(fa, fb, tu, direction=fg_dir, seed=scene_seed)
                        elif in_type == "cross_dissolve":
                            comp = cv2.addWeighted(fa, 1.0 - tu, fb, tu, 0.0)
                        else:
                            comp = parchment_dip(fa, fb, tu, mode="parchment")
                        t_transitions_s += time.perf_counter() - _tt
                        raw_frame = _bgr_to_rgba_bytes(comp)
                        _tp = time.perf_counter()
                        pipe.write_frame(raw_frame)
                        t_pipe_write_s += time.perf_counter() - _tp
                        frames_written += 1
                    prev_tail_bgr = []

                # 2. Main body frames of current scene ([in_tf .. src_n - out_tf - 1])
                for f in range(start_body_f, end_body_f):
                    if reveal_state is not None and f < reveal_frames:
                        cur_bgr = _render_frame_bgr(sc, f, src_n, scene_seed, scene_gif_decoders)
                        _ti = time.perf_counter()
                        reveal_state.target_f = cur_bgr.astype(np.float32)
                        rev_t = (f + 1) / float(fps)
                        comp = _apply_reveal_zoom_bgr(
                            reveal_state.render_at_time(rev_t),
                            rev_t / max(0.05, reveal_state.duration_s),
                        )
                        t_ink_reveal_s += time.perf_counter() - _ti
                        raw_frame = _bgr_to_rgba_bytes(comp)
                        _tp = time.perf_counter()
                        pipe.write_frame(raw_frame)
                        t_pipe_write_s += time.perf_counter() - _tp
                    else:
                        u = f / float(max(1, src_n - 1)) if src_n > 1 else 0.0
                        _ts = time.perf_counter()
                        _render_scene_frame(
                            canvas,
                            sc,
                            u,
                            dur_s,
                            scene_seed,
                            paper_tex,
                            registry,
                            parallax,
                            rgba_cache=rgba_cache,
                            host_3a_rig=host_3a_rig,
                            host_3a_sprites=host_3a_sprites,
                            host_3a_shadows=host_3a_shadows,
                            episode_meta=meta,
                            gif_decoders=scene_gif_decoders,
                        )
                        t_skia_draw_s += time.perf_counter() - _ts
                        _tc = time.perf_counter()
                        raw_frame = canvas.to_raw_rgba_bytes()
                        t_frame_convert_copy_s += time.perf_counter() - _tc
                        _tp = time.perf_counter()
                        pipe.write_frame(raw_frame)
                        t_pipe_write_s += time.perf_counter() - _tp
                    frames_written += 1

                # 3. Buffer tail frames ([src_n - out_tf .. src_n - 1]) for outgoing transition
                if out_tf > 0:
                    prev_tail_bgr = []
                    for tf_i in range(out_tf):
                        f_src = min(src_n - 1, tail_start_f + tf_i)
                        prev_tail_bgr.append(_render_frame_bgr(sc, f_src, src_n, scene_seed, scene_gif_decoders))
            finally:
                for dec in scene_gif_decoders.values():
                    dec.close()
                if scene_gif_decoders:
                    canvas.clear_image_cache()
    except BaseException:
        _pipe_exc = sys.exc_info()
        raise
    finally:
        _tf = time.perf_counter()
        pipe.__exit__(*_pipe_exc)
        t_ffmpeg_finalize_s += time.perf_counter() - _tf

    _tu = time.perf_counter()
    storage.upload(local_chunk, remote_key)
    t_upload_s += time.perf_counter() - _tu
    local_chunk.unlink(missing_ok=True)

    total_chunk_s = time.perf_counter() - chunk_t0
    timing = {
        "asset_hydrate_s": round(t_asset_hydrate_s, 4),
        "skia_draw_s": round(t_skia_draw_s, 4),
        "frame_convert_copy_s": round(t_frame_convert_copy_s, 4),
        "ink_reveal_s": round(t_ink_reveal_s, 4),
        "transitions_s": round(t_transitions_s, 4),
        "pipe_write_s": round(t_pipe_write_s, 4),
        "ffmpeg_finalize_s": round(t_ffmpeg_finalize_s, 4),
        "upload_s": round(t_upload_s, 4),
        "total_chunk_s": round(total_chunk_s, 4),
        "frames_rendered": frames_written,
    }
    res = {
        "chunk_index": chunk_index,
        "remote_key": remote_key,
        "cache_hit": False,
        "frames_rendered": frames_written,
        "timing": timing,
    }
    profile_local = work_dir / "chunks" / f"chunk_{chunk_index:04d}_{chunk['chunk_hash']}.profile.json"
    profile_local.parent.mkdir(parents=True, exist_ok=True)
    profile_local.write_text(json.dumps(res, indent=2), encoding="utf-8")
    try:
        storage.upload(profile_local, f"{remote_key}.profile.json")
    finally:
        profile_local.unlink(missing_ok=True)
    return res


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 2: Render single chunk from plan_manifest.json")
    parser.add_argument("manifest_path", type=Path, nargs="?", default=None)
    parser.add_argument("--manifest-remote-key", type=str, default=None)
    parser.add_argument("--chunk-index", type=int, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--storage-dir", type=Path, default=None)
    parser.add_argument("--drive-folder-id", type=str, default=None)
    args = parser.parse_args(argv)

    storage = build_storage_backend(storage_dir=args.storage_dir, drive_folder_id=args.drive_folder_id)
    manifest_path = args.manifest_path
    if args.manifest_remote_key:
        manifest_path = Path(args.work_dir) / "plan_manifest.json"
        storage.download(args.manifest_remote_key, manifest_path)
    if manifest_path is None:
        raise ValueError("Either manifest_path or --manifest-remote-key must be provided")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    res = render_chunk_from_manifest(manifest, args.chunk_index, args.work_dir, storage)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
