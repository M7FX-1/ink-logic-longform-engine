"""v5.3.0 regression tests: chapter card medallion wrapping/auto-fit & maritime_sandwich_3layer fg_waves."""

from __future__ import annotations

import numpy as np

from engine.effects.registry import EffectRegistry
from engine.pipeline.plan_and_audio import ENGINE_VERSION
from engine.pipeline.render_chunk import (
    _render_scene_frame,
    compute_parallax_layer_transform,
    resolve_layer_motion_preset,
)
from engine.policy.r12_physics import validate_r12_and_limited_animation
from engine.render.backend import create_canvas
from engine.scene.primitives import (
    CHAPTER_CARD_FONT_STEPS,
    CHAPTER_CARD_MEDALLION_SAFE_WIDTH_RATIO,
    CameraState,
    ParallaxStack,
    layout_chapter_card_title,
    render_chapter_card,
)
from engine.validate_spec import validate_job_spec


def test_engine_version_is_v532() -> None:
    assert ENGINE_VERSION == "5.3.3"


def test_chapter_card_title_wrapping_and_medallion_safe_bounds() -> None:
    """Verify S20/S50 and standard chapter titles wrap cleanly inside the circular medallion safe bounds."""
    w, h = 1920, 1080
    safe_w = min(w * CHAPTER_CARD_MEDALLION_SAFE_WIDTH_RATIO, h * 0.60)
    cx, cy = w * 0.5, h * 0.5
    medallion_safe_radius = 380.0  # Inner safe circle radius inside 1080p circular medallion border

    titles = [
        "THE INVISIBLE WALL",
        "THE FORTY-YEAR OBSESSION",
        "THE KING'S VERDICT",
    ]

    for title in titles:
        canvas = create_canvas(w, h, backend="auto")
        lines, font_size, widths = layout_chapter_card_title(canvas, title)

        assert 1 <= len(lines) <= 2, f"{title}: expected 1-2 lines, got {lines}"
        assert font_size in CHAPTER_CARD_FONT_STEPS or font_size < CHAPTER_CARD_FONT_STEPS[-1]
        assert all(lw <= safe_w + 1e-3 for lw in widths), (
            f"{title}: line widths {widths} exceed medallion safe inner width {safe_w}"
        )
        # Reconstructed text preserves all words
        assert " ".join(lines) == title

        # Render full chapter card over neutral parchment and verify zero dark ink pixels collide with medallion border
        canvas.clear((246, 240, 228, 255))
        render_chapter_card(canvas, 0.5, "CHAPTER 02", title)
        rgba = canvas.to_numpy_rgba()

        # Detect drawn ink/badge pixels (significantly darker than parchment wash)
        luma = 0.299 * rgba[:, :, 0] + 0.587 * rgba[:, :, 1] + 0.114 * rgba[:, :, 2]
        ink_ys, ink_xs = np.where(luma < 200.0)
        assert ink_xs.size > 200, f"{title}: expected rendered typography pixels"

        max_dist = float(np.sqrt((ink_xs - cx) ** 2 + (ink_ys - cy) ** 2).max())
        assert max_dist <= medallion_safe_radius, (
            f"{title}: ink pixel reached radius {max_dist:.1f}px > medallion safe radius {medallion_safe_radius}px"
        )

    # Specifically verify the long S20 title wraps onto 2 balanced lines
    c2 = create_canvas(w, h, backend="auto")
    s20_lines, s20_size, _ = layout_chapter_card_title(c2, "THE FORTY-YEAR OBSESSION")
    assert len(s20_lines) == 2
    assert s20_size in CHAPTER_CARD_FONT_STEPS


def _build_maritime_sandwich_spec() -> dict:
    return {
        "schema_version": "1.0.0",
        "job_id": "R4-TEST-MARITIME-V53",
        "episode_meta": {
            "title": "Maritime Sandwich 3-Layer Test",
            "pillar": "R3_historical_blunders",
            "seed": 5301,
            "target_resolution": [1920, 1080],
            "fps": 30,
            "audio_loudness_lufs": -14.0,
        },
        "voice": {
            "engine": "gemini_tts_charon",
            "voice_id": "Charon",
            "speed": 1.0,
        },
        "chapters": [
            {
                "chapter_id": "CH01",
                "title": "THE INVISIBLE WALL",
                "scenes": [
                    {
                        "scene_id": "S01_SAIL",
                        "layout_archetype": "full_bleed_diagram",
                        "asset_tier": "maritime_sandwich_3layer",
                        "duration_s": 4.0,
                        "narration": {"text": "A wooden ship sails across the Atlantic swell."},
                        "transition_out": {"situation_tag": "same_topic_continuation", "type": "hard_cut", "duration_ms": 0},
                        "ground_depth_z": 0.25,
                        "movers": ["mid_ship", "fg_waves"],
                        "parallax_layers": [
                            {
                                "layer_id": "bg_sky_horizon",
                                "role": "bg",
                                "image_ref": "builtin://bg_sky_horizon.png",
                                "depth_z": 0.25,
                                "physics_class": "GROUNDED_STATIC",
                                "motion_preset": "none",
                            },
                            {
                                "layer_id": "mid_ship",
                                "role": "subject",
                                "image_ref": "builtin://mid_ship.png",
                                "depth_z": 0.80,
                                "physics_class": "FLUID_BUOYANT",
                                "motion_preset": "sail_forward",
                                "facing_dir": "right",
                                "flippable": True,
                            },
                            {
                                "layer_id": "fg_waves",
                                "role": "fg",
                                "image_ref": "builtin://fg_waves.png",
                                "depth_z": 1.25,
                                "physics_class": "FLUID_BUOYANT",
                                "motion_preset": "wave_scroll",
                            },
                        ],
                    },
                    {
                        "scene_id": "S02_BOB",
                        "layout_archetype": "full_bleed_diagram",
                        "asset_tier": "maritime_sandwich_3layer",
                        "duration_s": 4.0,
                        "narration": {"text": "Foreground waves roll across the lower hull."},
                        "transition_out": {"situation_tag": "same_topic_continuation", "type": "hard_cut", "duration_ms": 0},
                        "ground_depth_z": 0.25,
                        "movers": ["mid_ship", "fg_waves"],
                        "parallax_layers": [
                            {
                                "layer_id": "bg_sky_horizon",
                                "role": "bg",
                                "image_ref": "builtin://bg_sky_horizon.png",
                                "depth_z": 0.25,
                                "physics_class": "GROUNDED_STATIC",
                                "motion_preset": "none",
                            },
                            {
                                "layer_id": "mid_ship",
                                "role": "subject",
                                "image_ref": "builtin://mid_ship.png",
                                "depth_z": 0.80,
                                "physics_class": "FLUID_BUOYANT",
                                "motion_preset": "bob_sea",
                            },
                            {
                                "layer_id": "fg_waves",
                                "role": "fg",
                                "image_ref": "builtin://fg_waves.png",
                                "depth_z": 1.25,
                                "physics_class": "FLUID_BUOYANT",
                                "motion_preset": "wave_drift",
                            },
                        ],
                    },
                ],
            }
        ],
        "delivery": {"drive_folder_id": "local-test-folder"},
    }


def test_maritime_sandwich_3layer_validation_and_compositing() -> None:
    """Confirm maritime_sandwich_3layer validates with 0 R-12 violations and composites fg_waves in front of mid_ship."""
    spec = _build_maritime_sandwich_spec()

    # 1. Full schema + R-12 validation passes with 0 errors/violations
    assert validate_job_spec(spec) == []
    r12 = validate_r12_and_limited_animation(spec)
    assert r12.passed is True
    assert r12.violations == []

    by_key = {(r["scene_id"], r["layer_id"]): r for r in r12.resolved_layer_presets}
    assert by_key[("S01_SAIL", "bg_sky_horizon")]["resolved_preset"] == "none"
    assert by_key[("S01_SAIL", "mid_ship")]["resolved_preset"] == "sail_forward"
    assert by_key[("S01_SAIL", "fg_waves")]["resolved_preset"] == "wave_scroll"
    assert by_key[("S02_BOB", "mid_ship")]["resolved_preset"] == "bob_sea"
    assert by_key[("S02_BOB", "fg_waves")]["resolved_preset"] == "wave_drift"

    # 2. Verify wave_scroll / wave_drift horizontal drift and vertical heave <= 6px
    cam_static = CameraState(zoom=1.0, pan_x_px=0.0, pan_y_px=0.0)
    for preset in ("wave_scroll", "wave_drift"):
        dx_start, _, _, _ = compute_parallax_layer_transform(
            cam_static, 1.25, preset, t_s=0.0, canvas_w=1920.0, canvas_h=1080.0, u=0.0, dt=4.0
        )
        dx_end, _, _, _ = compute_parallax_layer_transform(
            cam_static, 1.25, preset, t_s=4.0, canvas_w=1920.0, canvas_h=1080.0, u=1.0, dt=4.0
        )
        assert abs(dx_end - dx_start) >= 50.0, f"{preset} should drift horizontally across shot"
        for step in range(41):
            t_s = step * 0.1
            _, dy_w, _, ang_w = compute_parallax_layer_transform(
                cam_static, 1.25, preset, t_s=t_s, canvas_w=1920.0, canvas_h=1080.0, u=t_s / 4.0, dt=4.0
            )
            assert abs(dy_w) <= 6.0 + 1e-6, f"{preset} vertical wave heave {dy_w:.2f}px exceeds 6px cap"
            assert ang_w == 0.0

    # 3. End-to-end compositing check: fg_waves MUST occlude lower hull of mid_ship even if listed earlier
    w, h = 640, 360
    bg_sky = np.full((h, w, 4), (180, 210, 240, 255), dtype=np.uint8)
    mid_ship = np.zeros((h, w, 4), dtype=np.uint8)
    # Ship occupies center horizontally (x=220..420), upper sails y=100..220, lower hull y=220..300
    mid_ship[100:300, 220:420] = (200, 30, 30, 255)  # Crimson ship
    fg_waves = np.zeros((h, w, 4), dtype=np.uint8)
    # Foreground waves occupy full width along bottom third y=240..360
    fg_waves[240:360, :] = (20, 120, 140, 255)  # Teal ocean wave band

    # Deliberately place fg_waves BEFORE mid_ship in list to verify z-order sorting by depth_z
    scene = {
        "scene_id": "S01_COMPOSITE",
        "layout_archetype": "full_bleed_diagram",
        "asset_tier": "maritime_sandwich_3layer",
        "camera_preset": "slow_zoom_in",
        "movers": ["mid_ship", "fg_waves"],
        "parallax_layers": [
            {
                "layer_id": "bg_sky_horizon",
                "role": "bg",
                "image_ref": "mem://bg_sky",
                "depth_z": 0.25,
                "physics_class": "GROUNDED_STATIC",
                "motion_preset": "none",
            },
            {
                "layer_id": "fg_waves",
                "role": "fg",
                "image_ref": "mem://fg_waves",
                "depth_z": 1.25,
                "physics_class": "FLUID_BUOYANT",
                "motion_preset": "wave_scroll",
            },
            {
                "layer_id": "mid_ship",
                "role": "subject",
                "image_ref": "mem://mid_ship",
                "depth_z": 0.80,
                "physics_class": "FLUID_BUOYANT",
                "motion_preset": "sail_forward",
                "facing_dir": "right",
            },
        ],
    }

    assert resolve_layer_motion_preset(scene, scene["parallax_layers"][0]) == "none"
    assert resolve_layer_motion_preset(scene, scene["parallax_layers"][1]) == "wave_scroll"
    assert resolve_layer_motion_preset(scene, scene["parallax_layers"][2]) == "sail_forward"

    canvas = create_canvas(w, h, backend="auto")
    paper_tex = np.full((h, w, 4), (246, 240, 228, 255), dtype=np.uint8)
    registry = EffectRegistry()
    parallax = ParallaxStack(overscan_scale=1.12)
    rgba_cache = {
        "mem://bg_sky": bg_sky,
        "mem://mid_ship": mid_ship,
        "mem://fg_waves": fg_waves,
    }

    for u_val in (0.0, 0.5, 1.0):
        _render_scene_frame(
            canvas,
            scene,
            u=u_val,
            dt=4.0,
            seed=42,
            paper_tex=paper_tex,
            registry=registry,
            parallax=parallax,
            rgba_cache=rgba_cache,
            host_3a_rig=None,
        )
        out = canvas.to_numpy_rgba()
        # Lower hull overlap region (y=280, center x=320): must be teal fg_waves, NOT crimson mid_ship
        lower_px = out[280, w // 2, :3]
        assert int(lower_px[2]) > int(lower_px[0]) + 60, (
            f"u={u_val}: expected fg_waves teal to occlude mid_ship lower hull, got RGB={lower_px.tolist()}"
        )
        # Seamless horizontal wrap: left edge (x=4) and right edge (x=w-5) in wave band (y=300) must remain teal
        left_wave = out[300, 4, :3]
        right_wave = out[300, w - 5, :3]
        assert int(left_wave[2]) > int(left_wave[0]) + 60, f"u={u_val}: left wave edge gap RGB={left_wave.tolist()}"
        assert int(right_wave[2]) > int(right_wave[0]) + 60, f"u={u_val}: right wave edge gap RGB={right_wave.tolist()}"
        # Upper sail region (y=150, center x=320): crimson mid_ship remains visible above waves
        upper_band = out[140:190, 180:460, :3]
        crimson_mask = (upper_band[:, :, 0] > 160) & (upper_band[:, :, 2] < 80)
        assert int(crimson_mask.sum()) > 500, f"u={u_val}: mid_ship upper hull/sail should be visible above fg_waves"
