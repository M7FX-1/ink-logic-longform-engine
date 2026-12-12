"""Stage 2: Deterministic Content-Addressed Chunk Renderer (skia-python + FFmpegVideoPipe)."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
from typing import Any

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
    render_editorial_counter,
    render_map_route_trace,
    render_scrolling_timeline,
)
from engine.storage import StorageBackend, build_storage_backend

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


def _eval_cinematic_camera(
    u: float,
    dt: float,
    scene: dict[str, Any],
    seed: int,
    width: float,
    height: float,
) -> tuple[float, float, float]:
    """Evaluate film-grade eased camera choreography across 5 presets."""
    layout = str(scene.get("layout_archetype", ""))
    e = _ease_in_out_sine(u)
    if layout == "chapter_card_editorial":
        return 1.0 + 0.025 * e, 0.0, 0.0

    preset = str(scene.get("camera_preset") or "").strip()
    if preset not in CAMERA_PRESETS:
        preset = CAMERA_PRESETS[abs(seed) % len(CAMERA_PRESETS)]

    if preset == "slow_zoom_in":
        return 1.00 + 0.07 * e, 0.0, -6.0 * (e - 0.5)
    if preset == "slow_zoom_out":
        return 1.07 - 0.07 * e, 0.0, 6.0 * (e - 0.5)
    if preset == "gentle_pan_left":
        return 1.08, (0.035 - 0.070 * e) * width, 0.0
    if preset == "gentle_pan_right":
        return 1.08, (-0.035 + 0.070 * e) * width, 0.0

    # emphasis_punch_in: smooth 0.45 s eased punch at punch_at_s, then gentle drift
    t_cur = max(0.0, min(dt, u * dt))
    punch_at = float(scene.get("punch_at_s", dt * 0.45))
    punch_dur = 0.45
    if t_cur < punch_at:
        p = _ease_in_out_sine(t_cur / max(0.1, punch_at))
        zoom = 1.00 + 0.02 * p
    elif t_cur < punch_at + punch_dur:
        p = _ease_in_out_sine((t_cur - punch_at) / punch_dur)
        zoom = 1.02 + 0.12 * p
    else:
        rem = max(0.1, dt - (punch_at + punch_dur))
        p = _ease_in_out_sine((t_cur - (punch_at + punch_dur)) / rem)
        zoom = 1.14 + 0.015 * p
    return zoom, 0.0, -4.0 * e


def _decode_rgba_file(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError(f"ERR_ASSET_FETCH: Failed to decode image {path}")
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGBA)
    if img.shape[2] == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGBA)
    return cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)


def _make_drop_shadow_rgba(rgba: np.ndarray, opacity: float = 0.22) -> np.ndarray:
    shadow = np.zeros_like(rgba)
    shadow[:, :, 0] = 28
    shadow[:, :, 1] = 24
    shadow[:, :, 2] = 20
    alpha = cv2.GaussianBlur(rgba[:, :, 3].astype(np.float32), (15, 15), 5.0)
    shadow[:, :, 3] = np.clip(alpha * opacity, 0, 255).astype(np.uint8)
    return shadow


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


def _hydrate_chunk_assets(
    manifest: dict[str, Any],
    scenes: list[dict[str, Any]],
    work_dir: Path,
    storage: StorageBackend,
) -> tuple[dict[str, np.ndarray], LayeredAnchor3ARig | None, dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Download and decode all drive:// scene images, props, parallax layers, and Host 3A sprites."""
    cache_dir = work_dir / "assets_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    rgba_cache: dict[str, np.ndarray] = {}

    refs_to_load: set[str] = set()
    needs_3a = False
    for sc in scenes:
        if sc.get("bg_image_ref"):
            refs_to_load.add(str(sc["bg_image_ref"]))
        for prop in sc.get("props", []):
            if prop.get("asset_ref"):
                refs_to_load.add(str(prop["asset_ref"]))
        for layer in [*sc.get("parallax_layers", []), *sc.get("layers", [])]:
            if layer.get("asset_ref"):
                refs_to_load.add(str(layer["asset_ref"]))
        for ch in sc.get("characters", []):
            if ch.get("rig_type") == "layered_anchor_3a" or ch.get("actor_id") == "host_3a":
                needs_3a = True

    for ref in sorted(refs_to_load):
        if ref.startswith("builtin://") or ref in rgba_cache:
            continue
        local_p = _download_drive_ref(ref, cache_dir, storage)
        if local_p is not None:
            rgba_cache[ref] = _decode_rgba_file(local_p)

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

    return rgba_cache, host_3a_rig, host_3a_sprites, host_3a_shadows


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
) -> None:
    canvas.clear(PAPER_BASE)
    cam = CameraState()
    cam.zoom, cam.pan_x_px, cam.pan_y_px = _eval_cinematic_camera(
        u, dt, scene, seed, float(canvas.width), float(canvas.height)
    )

    layout = str(scene.get("layout_archetype", "full_bleed_diagram"))
    scene_id = str(scene.get("scene_id", "scene"))
    callout = scene.get("burn_in_callout") or {}
    title_text = str(callout.get("text") or scene_id.replace("_", " ").title())
    vdata = dict(scene.get("visual_data") or {})
    t_cur = u * dt

    bg_ref = scene.get("bg_image_ref")
    has_bg_image = bool(bg_ref and str(bg_ref) in rgba_cache)

    def draw_bg(c, _u: float) -> None:
        c.draw_image_rgba(paper_tex, 0.0, 0.0, float(c.width), float(c.height))

    def draw_wash(c, _u: float) -> None:
        if has_bg_image:
            # Clean-Canvas Rule: full-bleed Nano Banana 3 illustration with zero procedural boxes over it.
            c.draw_image_rgba(rgba_cache[str(bg_ref)], 0.0, 0.0, float(c.width), float(c.height), alpha=1.0)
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
        # Procedural chapter cards, counters, timelines, and map traces ONLY render on clean parchment
        # (when has_bg_image is False), never clobbering full-bleed Nano Banana illustrations.
        if not has_bg_image:
            if layout == "chapter_card_editorial":
                ch_num = str(vdata.get("chapter_num") or "CHAPTER")
                ch_title = str(vdata.get("title") or title_text)
                render_chapter_card(c, t_u, ch_num, ch_title[:40])
            elif layout == "counter_callout_focus":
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
            anchor = ch.get("anchor_xy", [0.19, 0.68])
            anchor_xy = (float(anchor[0]), float(anchor[1]))
            scale = float(ch.get("scale", 0.64))

            if (rig_type == "layered_anchor_3a" or actor_id == "host_3a") and sprites_map:
                curr_key, prev_key, blend = _resolve_sprite_crossfade(ch, t_cur, sprites_map, fade_s=0.18)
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
                # Subtle breathing bob so Host 3A feels alive without distorting his face
                bob_px = 3.5 * math.sin(2.0 * math.pi * 0.36 * t_cur + c_idx * 0.7)
                cy = anchor_xy[1] * c.height + bob_px + slide_y

                curr_img = sprites_map[curr_key]
                curr_sh = shadows_map.get(curr_key)
                if prev_key is not None and prev_key in sprites_map and blend < 1.0:
                    prev_img = sprites_map[prev_key]
                    prev_sh = shadows_map.get(prev_key)
                    if prev_sh is not None:
                        _draw_rgba_centered(c, prev_sh, cx + 8.0, cy + 12.0, scale=scale, alpha=(1.0 - blend) * alpha_io)
                    if curr_sh is not None:
                        _draw_rgba_centered(c, curr_sh, cx + 8.0, cy + 12.0, scale=scale, alpha=blend * alpha_io)
                    _draw_rgba_centered(c, prev_img, cx, cy, scale=scale, alpha=(1.0 - blend) * alpha_io)
                    _draw_rgba_centered(c, curr_img, cx, cy, scale=scale, alpha=blend * alpha_io)
                else:
                    if curr_sh is not None:
                        _draw_rgba_centered(c, curr_sh, cx + 8.0, cy + 12.0, scale=scale, alpha=alpha_io)
                    _draw_rgba_centered(c, curr_img, cx, cy, scale=scale, alpha=alpha_io)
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

        for eff in scene.get("effects", []):
            eid = str(eff["effect_id"])
            if eid not in registry.list_ids():
                continue
            # Clean-Canvas Rule: forbid shape-drawing plugins over illustrated scenes
            if has_bg_image and eid not in ALLOWED_ILLUSTRATED_EFFECTS:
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
        # Crisp lower-third editorial stat ribbon (safe zone x >= 120, y <= 940)
        ribbon_w = min(820.0, max(280.0, len(label) * 16.5 + 52.0))
        rx = 120.0
        ry = float(c.height) - 148.0
        c.draw_rounded_rect(rx, ry, ribbon_w, 50.0, 8.0, fill=(247, 243, 234, 232))
        c.draw_line(rx + 12.0, ry + 44.0, rx + ribbon_w - 12.0, ry + 44.0, stroke=CRIMSON_INK, stroke_width=2.5)
        c.draw_text(label, rx + 20.0, ry + 33.0, size=26.0, color=INK_DARK, serif=True)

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

    remote_key = str(chunk["remote_key"])
    if storage.exists(remote_key):
        return {
            "chunk_index": chunk_index,
            "remote_key": remote_key,
            "cache_hit": True,
            "frames_rendered": 0,
        }

    meta = manifest["episode_meta"]
    w, h = int(meta["target_resolution"][0]), int(meta["target_resolution"][1])
    fps = int(meta["fps"])
    base_seed = int(meta["seed"])

    work_dir = Path(work_dir)
    rgba_cache, host_3a_rig, host_3a_sprites, host_3a_shadows = _hydrate_chunk_assets(
        manifest, chunk["scenes"], work_dir, storage
    )

    registry = (EffectRegistry(plugins_dir) if plugins_dir else EffectRegistry()).discover()
    canvas = create_canvas(w, h, backend=backend)  # type: ignore[arg-type]
    paper_tex = build_warm_paper_texture(w, h, seed=base_seed)
    parallax = ParallaxStack(overscan_scale=1.08)

    local_chunk = work_dir / "chunks" / f"chunk_{chunk_index:04d}_{chunk['chunk_hash']}.mp4"
    frames_written = 0
    with FFmpegVideoPipe(local_chunk, width=w, height=h, fps=fps) as pipe:
        for sc_idx, sc in enumerate(chunk["scenes"]):
            dur_s = float(sc["duration_s"])
            n_frames = max(1, int(round(dur_s * fps)))
            scene_seed = base_seed + chunk_index * 1000 + sc_idx
            for f in range(n_frames):
                u = f / float(max(1, n_frames - 1)) if n_frames > 1 else 0.0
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
                )
                pipe.write_frame(canvas.to_raw_rgba_bytes())
                frames_written += 1

    storage.upload(local_chunk, remote_key)
    local_chunk.unlink(missing_ok=True)
    return {
        "chunk_index": chunk_index,
        "remote_key": remote_key,
        "cache_hit": False,
        "frames_rendered": frames_written,
    }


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
