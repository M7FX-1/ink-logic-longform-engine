"""v5.4.0 Unit & Integration Tests: hero_animated_gif support, BoundedGifDecoder, blend modes, and QA gates."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw

from engine.effects.registry import EffectRegistry
from engine.pipeline.plan_and_audio import ENGINE_VERSION
from engine.pipeline.render_chunk import (
    _hydrate_chunk_assets,
    _open_scene_gif_decoders,
    _render_scene_frame,
    layer_in_scene_movers,
    render_chunk_from_manifest,
)
from engine.pipeline.stitch_and_deliver import _collect_resolved_layer_presets
from engine.policy.firewall import run_policy_firewall
from engine.policy.r12_physics import validate_r12_and_limited_animation
from engine.render.backend import create_canvas
from engine.scene.gif_loader import (
    BoundedGifDecoder,
    analyze_paper_blend_border,
    compute_fitted_rect,
    denoise_gif_dither_rgba,
    is_gif_file,
    normalize_gif_delay_ms,
    validate_media_payload_not_html,
)
from engine.scene.primitives import ParallaxStack, build_warm_paper_texture
from engine.storage import AssetFetchError, LocalStorageBackend
from engine.validate_spec import SpecValidationError, load_schema, validate_job_spec


# ---------------------------------------------------------------------------
# Helpers to synthesize realistic multi-frame animated GIFs with Pillow
# ---------------------------------------------------------------------------


def _make_moving_dot_gif(
    path: Path,
    *,
    size: tuple[int, int] = (320, 180),
    n_frames: int = 4,
    durations: list[int] | int = 100,
    bg_color: tuple[int, int, int, int] = (255, 255, 255, 255),
    dot_color: tuple[int, int, int, int] = (20, 20, 20, 255),
    disposal: int = 2,
) -> Path:
    """Create a synthetic multi-frame animated GIF with distinct moving ink squares."""
    frames: list[Image.Image] = []
    w, h = size
    for i in range(n_frames):
        im = Image.new("RGBA", (w, h), bg_color)
        draw = ImageDraw.Draw(im)
        cx = int(w * (0.20 + 0.60 * (i / max(1, n_frames - 1))))
        cy = h // 2
        r = max(12, min(w, h) // 8)
        draw.rectangle([cx - r, cy - r, cx + r, cy + r], fill=dot_color)
        frames.append(im.convert("P", palette=Image.ADAPTIVE))

    path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        disposal=disposal,
    )
    return path


def _make_minimal_valid_spec(scene_overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build a minimal 6-scene valid spec (satisfies layout diversity floor) with customizable scene 0."""
    layouts = [
        "full_bleed_diagram",
        "annotated_blueprint",
        "split_screen_comparison",
        "timeline_scroll_editorial",
        "counter_callout_focus",
        "chapter_card_editorial",
    ]
    scenes = []
    for idx, lay in enumerate(layouts):
        sc: dict[str, Any] = {
            "scene_id": f"s0{idx + 1}",
            "layout_archetype": lay,
            "duration_s": 3.5 if idx < 5 else 2.0,
            "narration": {"text": f"Narration for scene {idx + 1}."},
            "transition_out": {"type": "hard_cut", "duration_ms": 0, "situation_tag": "same_topic_continuation"},
            "effects": [
                {
                    "effect_id": "fx_cam_ken_burns_drift",
                    "start_s": 0.0,
                    "duration_s": 3.5 if idx < 5 else 2.0,
                }
            ],
        }
        if idx == 0 and scene_overrides:
            sc.update(scene_overrides)
        scenes.append(sc)

    return {
        "schema_version": "5.4.0",
        "job_id": "R4-TEST-GIF",
        "episode_meta": {
            "title": "Animated GIF Test Episode",
            "pillar": "R2_engineering",
            "seed": 42,
            "target_resolution": [1920, 1080],
            "fps": 30,
            "audio_loudness_lufs": -14.0,
        },
        "voice": {"engine": "kokoro_82m", "voice_id": "am_michael", "speed": 1.0},
        "chapters": [{"chapter_id": "ch_01", "title": "Chapter One", "scenes": scenes}],
        "delivery": {"drive_folder_id": "test-folder"},
    }


# ---------------------------------------------------------------------------
# 1. Version & Schema Defaults
# ---------------------------------------------------------------------------


def test_v540_engine_version_and_schema_defaults() -> None:
    assert ENGINE_VERSION == "5.4.0"
    schema = load_schema()
    asset_tiers = schema["$defs"]["scene"]["properties"]["asset_tier"]["enum"]
    assert "hero_animated_gif" in asset_tiers

    agif_def = schema["$defs"]["animated_gif"]
    props = agif_def["properties"]
    assert props["loop_mode"]["default"] == "ping_pong"
    assert props["playback_speed"]["default"] == 1.0
    assert props["blend_mode"]["default"] == "normal"
    assert props["fit_mode"]["default"] == "cover"
    assert props["loop_crossfade_ms"]["default"] == 150
    assert props["denoise_dither"]["default"] is True
    assert props["fallback_fps"]["default"] == 15.0


# ---------------------------------------------------------------------------
# 2. Magic-byte Detection & Drive Payload Validation
# ---------------------------------------------------------------------------


def test_magic_byte_gif_detection_extensionless_and_html_rejection(tmp_path: Path) -> None:
    gif_file = _make_moving_dot_gif(tmp_path / "sample.gif")
    # Copy to an extensionless Drive-style file ID
    drive_id_file = tmp_path / "1AbCdEfGhIjKlMnOpQrStUvWxYz"
    drive_id_file.write_bytes(gif_file.read_bytes())

    assert is_gif_file(gif_file) is True
    assert is_gif_file(drive_id_file) is True
    validate_media_payload_not_html(drive_id_file, "drive://1AbCdEfGhIjKlMnOpQrStUvWxYz")

    # HTML error page from Drive must raise AssetFetchError
    html_file = tmp_path / "bad_drive_id"
    html_file.write_text("<!DOCTYPE html><html><body>403 Forbidden</body></html>", encoding="utf-8")
    assert is_gif_file(html_file) is False
    with pytest.raises(AssetFetchError):
        validate_media_payload_not_html(html_file, "drive://bad_drive_id")


def test_hydrate_chunk_assets_routes_extensionless_drive_gif_to_gif_paths(tmp_path: Path) -> None:
    storage = LocalStorageBackend(tmp_path / "storage")
    src_gif = _make_moving_dot_gif(tmp_path / "src.gif", n_frames=3)
    storage.upload(src_gif, "drive_gif_no_ext")

    scenes = [
        {
            "scene_id": "s01",
            "asset_tier": "hero_animated_gif",
            "animated_gif": {"gif_ref": "drive://drive_gif_no_ext"},
        }
    ]
    rgba_cache, _rig, _sp, _sh, gif_paths = _hydrate_chunk_assets(
        manifest={"assets": {}},
        scenes=scenes,
        work_dir=tmp_path / "work",
        storage=storage,
    )
    assert "drive://drive_gif_no_ext" in gif_paths
    assert "drive://drive_gif_no_ext" not in rgba_cache
    assert is_gif_file(gif_paths["drive://drive_gif_no_ext"])


# ---------------------------------------------------------------------------
# 3. Disposal Compositing (disposal=2 and disposal=3) - Zero Ghosting
# ---------------------------------------------------------------------------


def test_bounded_gif_decoder_disposal2_no_ghosting(tmp_path: Path) -> None:
    gif_path = _make_moving_dot_gif(
        tmp_path / "disp_2.gif",
        size=(240, 120),
        n_frames=4,
        durations=100,
        bg_color=(255, 255, 255, 255),
        dot_color=(15, 15, 15, 255),
        disposal=2,
    )
    with BoundedGifDecoder(gif_path, denoise_dither=False) as dec:
        assert dec.n_frames == 4
        f0 = dec.get_frame_rgba(0)
        f3 = dec.get_frame_rgba(3)

        assert float(f0[60, 48, :3].mean()) < 60.0
        assert float(f0[60, 192, :3].mean()) > 240.0
        # Frame 3 must have NO ghosting left over at x=48
        assert float(f3[60, 48, :3].mean()) > 240.0
        assert float(f3[60, 192, :3].mean()) < 60.0


def test_bounded_gif_decoder_disposal3_restore_previous_no_ghosting(tmp_path: Path) -> None:
    # Frame 0 = clean warm background (disposal=1); frames 1..3 = moving overlay (disposal=3 -> restore to Frame 0)
    w, h = 240, 120
    frames: list[Image.Image] = []
    bg = Image.new("RGBA", (w, h), (245, 240, 230, 255))
    frames.append(bg.convert("P", palette=Image.ADAPTIVE))
    for cx in (60, 120, 180):
        im = bg.copy()
        draw = ImageDraw.Draw(im)
        draw.rectangle([cx - 14, 46, cx + 14, 74], fill=(15, 15, 15, 255))
        frames.append(im.convert("P", palette=Image.ADAPTIVE))

    gif_path = tmp_path / "disp_3.gif"
    frames[0].save(
        gif_path,
        save_all=True,
        append_images=frames[1:],
        duration=100,
        loop=0,
        disposal=[1, 3, 3, 3],
        optimize=False,
    )
    with BoundedGifDecoder(gif_path, denoise_dither=False) as dec:
        assert dec.n_frames == 4
        f1 = dec.get_frame_rgba(1)
        f3 = dec.get_frame_rgba(3)
        assert float(f1[60, 60, :3].mean()) < 60.0
        # Frame 3 must restore Frame 0 cleanly at x=60 and x=120 (zero ghosting) and draw at x=180
        assert float(f3[60, 60, :3].mean()) > 230.0
        assert float(f3[60, 120, :3].mean()) > 230.0
        assert float(f3[60, 180, :3].mean()) < 60.0


# ---------------------------------------------------------------------------
# 4. Timing Normalization, ping_pong, loop crossfade, once_hold auto-slow, speed
# ---------------------------------------------------------------------------


def test_delay_normalization_clamps_correctly() -> None:
    assert normalize_gif_delay_ms(0, fallback_fps=15.0) == 67
    assert normalize_gif_delay_ms(None, fallback_fps=10.0) == 100
    assert normalize_gif_delay_ms(10, fallback_fps=15.0) == 40
    assert normalize_gif_delay_ms(120, fallback_fps=15.0) == 120
    assert normalize_gif_delay_ms(5000, fallback_fps=15.0) == 2000


def test_timeline_modes_ping_pong_loop_once_hold_and_speed(tmp_path: Path) -> None:
    gif_path = _make_moving_dot_gif(tmp_path / "timing.gif", n_frames=4, durations=[100, 100, 100, 100])
    with BoundedGifDecoder(gif_path, denoise_dither=False) as dec:
        # ping_pong deduplicated turnaround: 0, 1, 2, 3, 2, 1 (6 steps * 0.1s = 0.6s cycle)
        pp_seq = [
            dec.resolve_timeline(t, loop_mode="ping_pong", playback_speed=1.0).frame_idx
            for t in [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65]
        ]
        assert pp_seq == [0, 1, 2, 3, 2, 1, 0]

        # playback_speed=2.0 doubles rate (0.3s cycle)
        fast_seq = [
            dec.resolve_timeline(t, loop_mode="ping_pong", playback_speed=2.0).frame_idx
            for t in [0.02, 0.07, 0.12, 0.17, 0.22, 0.27]
        ]
        assert fast_seq == [0, 1, 2, 3, 2, 1]

        # loop mode with loop_crossfade_ms=150 blends tail into frame 0
        lk_xf = dec.resolve_timeline(0.36, loop_mode="loop", playback_speed=1.0, loop_crossfade_ms=150)
        assert lk_xf.frame_idx == 3
        assert lk_xf.crossfade_next_idx == 0
        assert 0.0 < lk_xf.crossfade_alpha < 1.0

        # once_hold on a 5.0s scene with 0.4s GIF auto-slows effective_speed down toward 0.25 floor
        lk_oh = dec.resolve_timeline(0.5, scene_duration_s=5.0, loop_mode="once_hold", playback_speed=1.0)
        assert lk_oh.effective_speed == pytest.approx(0.25, abs=1e-4)
        # At end of 5.0s scene, holds final frame cleanly
        lk_end = dec.resolve_timeline(4.9, scene_duration_s=5.0, loop_mode="once_hold", playback_speed=1.0)
        assert lk_end.frame_idx == 3


# ---------------------------------------------------------------------------
# 5. auto_paper_blend, White-Point Lift, Dither Denoise & Aspect Fit
# ---------------------------------------------------------------------------


def test_auto_paper_blend_white_point_lift_and_dark_fallback(tmp_path: Path) -> None:
    # Pure white border -> multiply with lift_scale == 1.0 (no-op)
    white_rgba = np.full((64, 64, 4), 255, dtype=np.uint8)
    white_rgba[20:44, 20:44, :3] = 20
    use_m, mean_l, std_l, lift = analyze_paper_blend_border(white_rgba)
    assert use_m is True
    assert mean_l == pytest.approx(255.0, abs=0.1)
    assert std_l < 1.0
    assert lift == pytest.approx(1.0, abs=1e-4)

    # Warm parchment #F5F0E6 border (~241 luma) -> multiply with lift_scale = 255 / border_mean
    parch_gif = _make_moving_dot_gif(
        tmp_path / "parch.gif",
        size=(160, 90),
        bg_color=(245, 240, 230, 255),
        dot_color=(20, 20, 20, 255),
    )
    with BoundedGifDecoder(parch_gif, blend_mode="auto_paper_blend", denoise_dither=False) as dec:
        assert dec.effective_blend_mode == "multiply"
        expected_lift = 255.0 / max(235.0, dec.border_mean_luma)
        assert dec.white_lift_scale == pytest.approx(expected_lift, abs=1e-3)
        f0 = dec.get_frame_rgba(0)
        # Corner lifted cleanly close to white while dark ink remains dark
        assert float(f0[2, 2, :3].mean()) >= 250.0
        assert float(f0[45, 32, :3].mean()) < 40.0

    # Dark painted border -> falls back safely to normal
    dark_gif = _make_moving_dot_gif(
        tmp_path / "dark.gif",
        size=(160, 90),
        bg_color=(35, 45, 65, 255),
        dot_color=(220, 200, 160, 255),
    )
    with BoundedGifDecoder(dark_gif, blend_mode="auto_paper_blend", denoise_dither=False) as dec:
        assert dec.effective_blend_mode == "normal"
        assert dec.white_lift_scale == pytest.approx(1.0, abs=1e-4)


def test_denoise_dither_gated_on_low_res_only() -> None:
    rng = np.random.default_rng(7)
    low_res = rng.integers(0, 255, size=(360, 640, 4), dtype=np.uint8)
    low_res[:, :, 3] = 255
    denoised = denoise_gif_dither_rgba(low_res, target_w=1920, enabled=True)
    assert not np.array_equal(low_res, denoised)

    # Native 1080p (1920 >= 1920 * 0.75) must be returned untouched
    hd = np.full((1080, 1920, 4), 128, dtype=np.uint8)
    untouched = denoise_gif_dither_rgba(hd, target_w=1920, enabled=True)
    assert untouched is hd


def test_compute_fitted_rect_cover_and_contain_preserve_aspect_ratio() -> None:
    # 1:1 square GIF into 1920x1080
    rx, ry, rw, rh = compute_fitted_rect(480, 480, 1920.0, 1080.0, fit_mode="cover")
    assert rw == pytest.approx(1920.0)
    assert rh == pytest.approx(1920.0)
    assert rx == pytest.approx(0.0)
    assert ry == pytest.approx(-420.0)  # centered vertically

    rx2, ry2, rw2, rh2 = compute_fitted_rect(480, 480, 1920.0, 1080.0, fit_mode="contain")
    assert rw2 == pytest.approx(1080.0)
    assert rh2 == pytest.approx(1080.0)
    assert rx2 == pytest.approx(420.0)  # centered horizontally
    assert ry2 == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# 6. Canvas Backend: cache_image=False, clear_image_cache, multiply blend
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend_name", ["skia", "cairo"])
def test_canvas_backend_multiply_and_no_cache_leak(backend_name: str) -> None:
    canvas = create_canvas(128, 128, backend=backend_name)  # type: ignore[arg-type]
    # Fill canvas with warm parchment (240, 230, 210)
    canvas.clear((240, 230, 210, 255))

    # Ink-on-white image: white left half, black right half
    img = np.full((64, 64, 4), 255, dtype=np.uint8)
    img[:, 32:, :3] = 10

    canvas.draw_image_rgba(
        img,
        0.0,
        0.0,
        128.0,
        128.0,
        cache_image=False,
        blend_mode="multiply",
        high_quality_scale=True,
    )
    out = canvas.to_numpy_rgba()

    # Left half (white * parchment) must preserve warm parchment color!
    left_rgb = out[64, 24, :3].astype(float)
    assert abs(left_rgb[0] - 240.0) < 6.0
    assert abs(left_rgb[1] - 230.0) < 6.0
    assert abs(left_rgb[2] - 210.0) < 6.0

    # Right half (dark ink * parchment) must be dark!
    right_rgb = out[64, 96, :3].astype(float)
    assert float(right_rgb.mean()) < 25.0

    if backend_name == "skia":
        assert len(canvas._img_cache) == 0  # type: ignore[attr-defined]
        canvas.draw_image_rgba(img, 0.0, 0.0, 64.0, 64.0, cache_image=True)
        assert len(canvas._img_cache) == 1  # type: ignore[attr-defined]
        canvas.clear_image_cache()
        assert len(canvas._img_cache) == 0  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# 7. Bounded LRU Memory Cap
# ---------------------------------------------------------------------------


def test_bounded_gif_decoder_lru_eviction_respects_cap(tmp_path: Path) -> None:
    # 12 frames of 512x512 RGBA = ~1 MB each (~12 MB total); cap at 3 MB
    gif_path = _make_moving_dot_gif(tmp_path / "lru.gif", size=(512, 512), n_frames=12, durations=80)
    cap = 3 * 1024 * 1024
    with BoundedGifDecoder(gif_path, max_cache_bytes=cap, denoise_dither=False) as dec:
        for i in range(12):
            _ = dec.get_frame_rgba(i)
            assert dec.cache_bytes <= cap
    assert dec.cache_bytes == 0


# ---------------------------------------------------------------------------
# 8. validate_spec, Policy Firewall, R-12 Physics & Stitch Metadata
# ---------------------------------------------------------------------------


def test_validate_spec_and_policy_firewall_accept_hero_animated_gif() -> None:
    spec = _make_minimal_valid_spec(
        {
            "asset_tier": "hero_animated_gif",
            "effects": [],  # No effects — animated_gif alone must satisfy static-hold floor!
            "animated_gif": {
                "gif_ref": "drive://1TestGifId",
                "loop_mode": "ping_pong",
                "playback_speed": 1.0,
                "blend_mode": "auto_paper_blend",
                "fit_mode": "cover",
            },
        }
    )
    assert validate_job_spec(spec) == []
    fw = run_policy_firewall(spec)
    assert fw.passed is True
    assert fw.max_static_hold_s == 0.0

    # Stitch metadata collector includes scene_animated_gif row
    rows = _collect_resolved_layer_presets(spec)
    gif_rows = [r for r in rows if r.get("animated_gif") is True]
    assert len(gif_rows) == 1
    assert gif_rows[0]["asset_ref"] == "drive://1TestGifId"


def test_validate_spec_rejects_invalid_hero_animated_gif_configs() -> None:
    # Missing animated_gif on hero_animated_gif tier
    spec_missing = _make_minimal_valid_spec({"asset_tier": "hero_animated_gif"})
    with pytest.raises(SpecValidationError, match="hero_animated_gif"):
        validate_job_spec(spec_missing)

    # once_hold + camera_only=True + duration_s > 4.5 risks Gate-4 freeze
    spec_freeze = _make_minimal_valid_spec(
        {
            "asset_tier": "hero_animated_gif",
            "duration_s": 5.5,
            "camera_only": True,
            "animated_gif": {"gif_ref": "drive://1TestGifId", "loop_mode": "once_hold"},
        }
    )
    with pytest.raises(SpecValidationError, match="freezedetect"):
        validate_job_spec(spec_freeze)

    # playback_speed out of bounds (0.25..2.0)
    spec_speed = _make_minimal_valid_spec(
        {
            "asset_tier": "hero_animated_gif",
            "animated_gif": {"gif_ref": "drive://1TestGifId", "playback_speed": 3.5},
        }
    )
    with pytest.raises(SpecValidationError):
        validate_job_spec(spec_speed)


def test_r12_physics_recognizes_layer_animated_gif_in_movers() -> None:
    spec = _make_minimal_valid_spec(
        {
            "asset_tier": "hero_animated_gif",
            "movers": ["layer_gif_hero"],
            "parallax_layers": [
                {
                    "layer_id": "layer_0_bg",
                    "role": "bg",
                    "image_ref": "drive://bg_paper",
                    "depth_z": 0.25,
                    "physics_class": "GROUNDED_STATIC",
                    "motion_preset": "none",
                },
                {
                    "layer_id": "layer_gif_hero",
                    "role": "subject",
                    "depth_z": 0.90,
                    "animated_gif": {
                        "gif_ref": "drive://1HeroGif",
                        "blend_mode": "multiply",
                    },
                    "motion_preset": "none",
                },
            ],
        }
    )
    assert validate_job_spec(spec) == []
    r12 = validate_r12_and_limited_animation(spec)
    assert r12.passed is True
    gif_row = next(r for r in r12.resolved_layer_presets if r["layer_id"] == "layer_gif_hero")
    assert gif_row["limited_animation_mode"] == "animated_gif"
    assert layer_in_scene_movers(spec["chapters"][0]["scenes"][0], spec["chapters"][0]["scenes"][0]["parallax_layers"][1])


# ---------------------------------------------------------------------------
# 9. End-to-End 1920x1080 Scene Render + ink_draw_reveal + Chunk MP4 Render
# ---------------------------------------------------------------------------


def test_ink_draw_reveal_holds_gif_frame_zero_and_chunk_renders_mp4(tmp_path: Path) -> None:
    gif_path = _make_moving_dot_gif(
        tmp_path / "hero_loop.gif",
        size=(320, 180),
        n_frames=4,
        durations=100,
        bg_color=(245, 240, 230, 255),
        dot_color=(25, 25, 25, 255),
    )

    # 1. Verify ink_draw_reveal holds GIF frame 0 during reveal window
    scene_rev = {
        "scene_id": "s01_rev",
        "asset_tier": "hero_animated_gif",
        "layout_archetype": "full_bleed_diagram",
        "duration_s": 3.0,
        "camera_preset": "slow_zoom_in",
        "entry_reveal": "ink_draw_reveal",
        "entry_reveal_duration_s": 0.8,
        "animated_gif": {
            "gif_ref": str(gif_path),
            "loop_mode": "ping_pong",
            "blend_mode": "auto_paper_blend",
            "fit_mode": "cover",
        },
    }
    canvas = create_canvas(640, 360, backend="skia")
    paper_tex = build_warm_paper_texture(640, 360, seed=1)
    registry = EffectRegistry().discover()
    parallax = ParallaxStack()

    with BoundedGifDecoder(gif_path, blend_mode="auto_paper_blend", target_w=640) as dec:
        decs = {str(gif_path): dec}
        _render_scene_frame(canvas, scene_rev, 0.0, 3.0, 1, paper_tex, registry, parallax, {}, None, gif_decoders=decs)
        img_t0 = canvas.to_numpy_rgba().copy()
        _render_scene_frame(canvas, scene_rev, 0.2, 3.0, 1, paper_tex, registry, parallax, {}, None, gif_decoders=decs)
        img_t06 = canvas.to_numpy_rgba().copy()
        _render_scene_frame(canvas, scene_rev, 0.5, 3.0, 1, paper_tex, registry, parallax, {}, None, gif_decoders=decs)
        img_t15 = canvas.to_numpy_rgba().copy()

        # Both t=0.0s and t=0.6s are inside 0.8s reveal -> identical frame 0
        assert np.array_equal(img_t0, img_t06)
        # t=1.5s is past reveal -> visibly animated
        assert float(np.mean(np.abs(img_t15.astype(float) - img_t0.astype(float)))) > 1.0

    # 2. End-to-end 1920x1080 render_chunk_from_manifest with extensionless Drive GIF
    storage = LocalStorageBackend(tmp_path / "storage")
    storage.upload(gif_path, "drive_hero_gif_1080p")

    manifest = {
        "engine_version": ENGINE_VERSION,
        "job_id": "R4-TEST-GIF-E2E",
        "episode_meta": {
            "title": "E2E GIF Render",
            "pillar": "R2_engineering",
            "seed": 11,
            "target_resolution": [1920, 1080],
            "fps": 30,
            "audio_loudness_lufs": -14.0,
        },
        "assets": {},
        "chunks": [
            {
                "chunk_index": 0,
                "chunk_hash": "giftest0001",
                "remote_key": "chunks/R4-TEST-GIF-E2E/chunk_0000_giftest0001.mp4",
                "scenes": [
                    {
                        "scene_id": "s01_gif_hero",
                        "asset_tier": "hero_animated_gif",
                        "layout_archetype": "full_bleed_diagram",
                        "duration_s": 1.0,
                        "camera_preset": "slow_zoom_in",
                        "camera_focus": [0.55, 0.48],
                        "animated_gif": {
                            "gif_ref": "drive://drive_hero_gif_1080p",
                            "loop_mode": "ping_pong",
                            "playback_speed": 1.0,
                            "blend_mode": "auto_paper_blend",
                            "fit_mode": "cover",
                        },
                        "narration": {"text": "Animated hero diagram."},
                        "transition_out": {"type": "hard_cut", "situation_tag": "same_topic_continuation"},
                    }
                ],
            }
        ],
    }

    res = render_chunk_from_manifest(
        manifest=manifest,
        chunk_index=0,
        work_dir=tmp_path / "render_work",
        storage=storage,
        backend="skia",
    )
    assert res["frames_rendered"] == 30
    out_mp4 = storage._resolve("chunks/R4-TEST-GIF-E2E/chunk_0000_giftest0001.mp4")
    assert out_mp4.is_file() and out_mp4.stat().st_size > 1024

    cap = cv2.VideoCapture(str(out_mp4))
    ok0, f_start = cap.read()
    cap.set(cv2.CAP_PROP_POS_FRAMES, 10)
    ok1, f_mid = cap.read()
    cap.release()
    assert ok0 and ok1 and f_start is not None and f_mid is not None
    assert f_start.shape == (1080, 1920, 3)
    assert float(np.mean(np.abs(f_mid.astype(float) - f_start.astype(float)))) > 0.5
