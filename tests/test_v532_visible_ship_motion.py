"""Regression tests for v5.3.2 visible maritime motion, camera pan neutralization, tiling, zoom, and QA-08."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from engine.pipeline.plan_and_audio import ENGINE_VERSION
from engine.pipeline.render_chunk import (
    _eval_cinematic_camera,
    compute_parallax_layer_transform,
    compute_wave_tile_geometry,
    layer_in_scene_movers,
    resolve_layer_facing_motion,
    resolve_layer_motion_preset,
)
from engine.policy.r12_physics import (
    validate_qa08_maritime_motion,
    validate_r12_and_limited_animation,
)
from engine.qc.gates import validate_qa08_maritime_motion as gates_validate_qa08
from engine.scene.primitives import CameraState, ParallaxPlane, ParallaxStack
from engine.validate_spec import validate_job_spec


class _RecordingCanvas:
    """Minimal Canvas2D spy recording scale/translate calls for ParallaxStack.render verification."""

    def __init__(self, width: int = 1920, height: int = 1080) -> None:
        self.width = width
        self.height = height
        self.scales: list[tuple[float, float]] = []

    def save(self) -> None:
        pass

    def restore(self) -> None:
        pass

    def translate(self, x: float, y: float) -> None:
        pass

    def scale(self, sx: float, sy: float) -> None:
        self.scales.append((sx, sy))


# ---------------------------------------------------------------------------
# 1. sail_forward kinematics & camera pan neutralization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("camera_preset", ["gentle_pan_left", "gentle_pan_right", "slow_zoom_in", "slow_zoom_out"])
@pytest.mark.parametrize(("facing_dir", "expected_sign"), [("right", 1.0), ("left", -1.0)])
@pytest.mark.parametrize("dt", [4.5, 5.5, 6.5])
def test_sail_forward_net_screen_dx_under_all_cameras(
    camera_preset: str, facing_dir: str, expected_sign: float, dt: float
) -> None:
    """sail_forward must achieve >= 120px net screen dx matching dir_sign under gentle_pan_left/right."""
    sc = {"camera_preset": camera_preset, "layout_archetype": "full_bleed_diagram"}
    z0, px0, py0 = _eval_cinematic_camera(0.0, dt, sc, 1, 1920.0, 1080.0)
    z1, px1, py1 = _eval_cinematic_camera(1.0, dt, sc, 1, 1920.0, 1080.0)

    dx0, _, _, _ = compute_parallax_layer_transform(
        CameraState(zoom=z0, pan_x_px=px0, pan_y_px=py0),
        0.95,
        "sail_forward",
        0.0,
        1920.0,
        1080.0,
        seed=42,
        u=0.0,
        dt=dt,
        facing_dir=facing_dir,
    )
    dx1, _, _, _ = compute_parallax_layer_transform(
        CameraState(zoom=z1, pan_x_px=px1, pan_y_px=py1),
        0.95,
        "sail_forward",
        dt,
        1920.0,
        1080.0,
        seed=42,
        u=1.0,
        dt=dt,
        facing_dir=facing_dir,
    )
    net_dx = dx1 - dx0
    assert math.copysign(1.0, net_dx) == expected_sign, (
        f"{camera_preset} reversed sail_forward ({facing_dir}): net_dx={net_dx:.2f}px"
    )
    assert abs(net_dx) >= 120.0, f"{camera_preset} net_dx={net_dx:.2f}px < 120px"
    expected_span = max(140.0, min(340.0, 36.0 * dt))
    assert abs(abs(net_dx) - expected_span) < 1e-6


def test_sail_forward_immediate_visibility_clamp_and_phase_offset() -> None:
    """Verify 0.70*t+0.30*smoothstep(t) curve avoids stall, clamps [140,340]px, and has +pi/2 heave-pitch phase."""
    cam = CameraState(zoom=1.0, pan_x_px=0.0, pan_y_px=0.0)

    # Clamp bounds on 1920w
    for dt, expected in [(2.5, 140.0), (5.5, 198.0), (6.5, 234.0), (12.0, 340.0)]:
        dx0, _, _, _ = compute_parallax_layer_transform(cam, 0.95, "sail_forward", 0.0, 1920.0, 1080.0, u=0.0, dt=dt, facing_dir="right")
        dx1, _, _, _ = compute_parallax_layer_transform(cam, 0.95, "sail_forward", dt, 1920.0, 1080.0, u=1.0, dt=dt, facing_dir="right")
        assert abs((dx1 - dx0) - expected) < 1e-6

    # First 0.5s on a 5.5s shot @ 30fps: zero stalled frames (< 0.5 px/f) and >= 12px travel in first 0.5s
    dt = 5.5
    n_frames = int(round(dt * 30))
    frames = [
        compute_parallax_layer_transform(cam, 0.95, "sail_forward", f / 30.0, 1920.0, 1080.0, seed=0, u=(f / 30.0) / dt, dt=dt, facing_dir="right")
        for f in range(n_frames + 1)
    ]
    step_dxs = [abs(frames[i + 1][0] - frames[i][0]) for i in range(n_frames)]
    stalled = sum(1 for d in step_dxs if d < 0.5)
    assert stalled == 0, f"Expected 0 stalled frames (< 0.5 px/f), got {stalled}/{n_frames}"
    assert abs(frames[15][0] - frames[0][0]) >= 12.0

    # Heave +-9px, pitch +-1.9 deg, +pi/2 phase offset (orthogonal quadrature: sin(0)=0, sin(pi/2)=1)
    max_heave = max(abs(x[1]) for x in frames)
    max_pitch = max(abs(x[3]) for x in frames)
    assert 8.8 <= max_heave <= 9.01
    assert 1.85 <= max_pitch <= 1.91
    # At t=0 with seed=0 (phase=0): heave == 0.0 and pitch == +1.9 deg (+pi/2 offset)
    assert abs(frames[0][1]) < 1e-6
    assert abs(frames[0][3] - 1.9) < 1e-6


def test_facing_dir_toward_and_away_do_not_slide_right() -> None:
    """facing_dir='toward'/'away' must yield 0px horizontal drift and subtle depth scale instead of sliding right."""
    assert resolve_layer_facing_motion("sail_forward", facing_dir="toward") == (0.0, False)
    assert resolve_layer_facing_motion("sail_forward", facing_dir="away") == (0.0, False)

    cam = CameraState(zoom=1.0, pan_x_px=0.0, pan_y_px=0.0)
    dx0_t, _, z0_t, _ = compute_parallax_layer_transform(cam, 0.95, "sail_forward", 0.0, 1920.0, 1080.0, u=0.0, dt=5.5, facing_dir="toward")
    dx1_t, _, z1_t, _ = compute_parallax_layer_transform(cam, 0.95, "sail_forward", 5.5, 1920.0, 1080.0, u=1.0, dt=5.5, facing_dir="toward")
    assert abs(dx1_t - dx0_t) < 1e-6
    assert z1_t > z0_t + 0.05

    dx0_a, _, z0_a, _ = compute_parallax_layer_transform(cam, 0.95, "sail_forward", 0.0, 1920.0, 1080.0, u=0.0, dt=5.5, facing_dir="away")
    dx1_a, _, z1_a, _ = compute_parallax_layer_transform(cam, 0.95, "sail_forward", 5.5, 1920.0, 1080.0, u=1.0, dt=5.5, facing_dir="away")
    assert abs(dx1_a - dx0_a) < 1e-6
    assert z1_a < z0_a - 0.05


# ---------------------------------------------------------------------------
# 2. bob_sea & wave_scroll / wave_drift kinematics
# ---------------------------------------------------------------------------


def test_bob_sea_upgraded_amplitudes_and_on2s_cadence() -> None:
    """bob_sea must reach +-9px heave, +-1.5 deg pitch (+pi/2 phase), +-4.5px surge on smooth on_1s 30fps cadence (v5.3.4)."""
    cam = CameraState(zoom=1.0, pan_x_px=0.0, pan_y_px=0.0)
    dt = 5.5
    frames = [
        compute_parallax_layer_transform(cam, 0.95, "bob_sea", f / 30.0, 1920.0, 1080.0, seed=0, u=(f / 30.0) / dt, dt=dt)
        for f in range(165)
    ]
    assert frames[0] != frames[1], "v5.3.4 bob_sea must interpolate smoothly every frame (on_1s)"
    assert frames[2] != frames[1], "v5.3.4 bob_sea must interpolate smoothly every frame (on_1s)"
    assert 8.8 <= max(abs(x[1]) for x in frames) <= 9.01
    assert 1.45 <= max(abs(x[3]) for x in frames) <= 1.51
    assert 4.4 <= max(abs(x[0]) for x in frames) <= 4.51
    # At t=0, seed=0: heave=0, pitch=+1.5 deg, surge=+4.5 px (+pi/2 out of phase with heave)
    assert abs(frames[0][1]) < 1e-6
    assert abs(frames[0][3] - 1.5) < 1e-6
    assert abs(frames[0][0] - 4.5) < 1e-6


@pytest.mark.parametrize("camera_preset", ["gentle_pan_left", "gentle_pan_right"])
@pytest.mark.parametrize(("preset", "expected_rate"), [("wave_scroll", 58.0), ("wave_drift", 40.0)])
def test_wave_scroll_and_drift_counter_scroll_not_reversed_by_camera_pan(
    camera_preset: str, preset: str, expected_rate: float
) -> None:
    """wave_scroll (~58px/s) and wave_drift (~40px/s) must counter-scroll cleanly under pan_left/right with anti-phase heave <= 6px."""
    dt = 5.5
    sc = {"camera_preset": camera_preset, "layout_archetype": "full_bleed_diagram"}
    z0, px0, py0 = _eval_cinematic_camera(0.0, dt, sc, 1, 1920.0, 1080.0)
    z1, px1, py1 = _eval_cinematic_camera(1.0, dt, sc, 1, 1920.0, 1080.0)

    dx0, _, _, _ = compute_parallax_layer_transform(
        CameraState(zoom=z0, pan_x_px=px0, pan_y_px=py0),
        1.25,
        preset,
        0.0,
        1920.0,
        1080.0,
        seed=0,
        u=0.0,
        dt=dt,
        travel_dir="left",
    )
    dx1, _, _, _ = compute_parallax_layer_transform(
        CameraState(zoom=z1, pan_x_px=px1, pan_y_px=py1),
        1.25,
        preset,
        dt,
        1920.0,
        1080.0,
        seed=0,
        u=1.0,
        dt=dt,
        travel_dir="left",
    )
    net_dx = dx1 - dx0
    assert net_dx < 0.0, f"{camera_preset} reversed {preset}: net_dx={net_dx:.2f}px"
    assert abs(abs(net_dx) - expected_rate * dt) < 1e-6

    # Anti-phase (180 deg) with ship heave and bounded <= 6px
    cam_static = CameraState(zoom=1.0, pan_x_px=0.0, pan_y_px=0.0)
    ship_preset = "sail_forward" if preset == "wave_scroll" else "bob_sea"
    for f in range(90):
        t_s = f / 30.0
        _, ship_dy, _, _ = compute_parallax_layer_transform(cam_static, 0.95, ship_preset, t_s, 1920.0, 1080.0, seed=5, u=t_s / dt, dt=dt)
        _, wave_dy, _, _ = compute_parallax_layer_transform(cam_static, 1.25, preset, t_s, 1920.0, 1080.0, seed=5, u=t_s / dt, dt=dt)
        assert abs(wave_dy) <= 5.01 <= 6.0
        if abs(ship_dy) > 0.5:
            assert ship_dy * wave_dy < 0.0, f"Expected 180 deg anti-phase heave at f={f}: ship={ship_dy:.2f}, wave={wave_dy:.2f}"


# ---------------------------------------------------------------------------
# 3. Silent freeze & tiling bug regressions
# ---------------------------------------------------------------------------


def test_cel_sequence_mover_parity_in_render_chunk() -> None:
    """render_chunk.layer_in_scene_movers must match 'cel_sequence' in movers like r12_physics.py."""
    scene = {"scene_id": "S_CEL", "movers": ["cel_sequence"]}
    layer = {
        "layer_id": "hero_ship_cel",
        "physics_class": "FLUID_BUOYANT",
        "motion_preset": "sail_forward",
        "cel_sequence": {"frames_refs": ["builtin://f1.png", "builtin://f2.png"], "cel_cadence": "on_3s"},
    }
    assert layer_in_scene_movers(scene, layer) is True
    assert resolve_layer_motion_preset(scene, layer) == "sail_forward"


def test_parallax_stack_render_animates_slow_zoom_without_flattening() -> None:
    """ParallaxStack.render must animate slow_zoom_in/out (1.00..1.12) on depth<1 planes instead of clamping flat at 1.12."""
    stack = ParallaxStack(overscan_scale=1.12)
    plane = ParallaxPlane(name="bg_paper", draw_fn=lambda c, u: None)

    c_start = _RecordingCanvas()
    c_end = _RecordingCanvas()
    stack.render(c_start, CameraState(zoom=1.00), [plane], u=0.0)
    stack.render(c_end, CameraState(zoom=1.12), [plane], u=1.0)
    assert c_start.scales[0][0] == pytest.approx(1.12, abs=1e-6)
    assert c_end.scales[0][0] == pytest.approx(1.24, abs=1e-6)
    assert c_end.scales[0][0] > c_start.scales[0][0] + 0.10

    # Edge safety preserved on zoom < 1.0
    c_out = _RecordingCanvas()
    stack.render(c_out, CameraState(zoom=0.92), [plane], u=0.5)
    assert c_out.scales[0][0] >= 1.12 - 1e-9


def test_fg_waves_tiling_geometry_full_1080p_and_narrow_strip() -> None:
    """compute_wave_tile_geometry must preserve native 1920x1080 scale and never blow up narrow wave strips 3.6x."""
    # Full 1920x1080 overlay
    dw_full, dh_full, top_full = compute_wave_tile_geometry(1920, 1080, 1920.0, 1080.0, user_scale=1.0, lz=1.0)
    assert dw_full == pytest.approx(1920.0)
    assert dh_full == pytest.approx(1080.0)
    assert top_full == pytest.approx(0.0)

    # Narrow 1920x300 strip (old max(w/iw, h/ih) blew this up 3.6x to 6912x1080)
    # Includes +6.0px bottom-edge heave overscan so -5.0px upward heave never exposes a bottom gap.
    dw_strip, dh_strip, top_strip = compute_wave_tile_geometry(1920, 300, 1920.0, 1080.0, user_scale=1.0, lz=1.0)
    assert dw_strip == pytest.approx(1920.0)
    assert dh_strip == pytest.approx(300.0)
    assert top_strip == pytest.approx(786.0)
    # Peak upward heave (-5.0px) still covers bottom edge (y=1080)
    _, dh_heave, top_heave = compute_wave_tile_geometry(1920, 300, 1920.0, 1080.0, user_scale=1.0, lz=1.0, dy=-5.0)
    assert top_heave + dh_heave >= 1080.0 + 1.0 - 1e-6

    # Narrow 960x180 strip fits width to 1920 without vertical blowup and preserves aspect when user_scale < 1.0
    dw_narrow, dh_narrow, top_narrow = compute_wave_tile_geometry(960, 180, 1920.0, 1080.0, user_scale=0.5, lz=1.0)
    assert dw_narrow == pytest.approx(1920.0)
    assert dh_narrow == pytest.approx(360.0)
    assert top_narrow == pytest.approx(726.0)

    # Vertical camera pan is neutralized on wave_scroll / wave_drift so waves stay anchored at bottom edge
    cam_pan_y = CameraState(pan_x_px=0.0, pan_y_px=45.0, zoom=1.0)
    _, dy_scroll, _, _ = compute_parallax_layer_transform(cam_pan_y, 1.25, "wave_scroll", 0.0, 1920.0, 1080.0, seed=0, u=0.0, dt=5.5, travel_dir="left")
    _, dy_drift, _, _ = compute_parallax_layer_transform(cam_pan_y, 1.25, "wave_drift", 0.0, 1920.0, 1080.0, seed=0, u=0.0, dt=5.5, travel_dir="left")
    assert abs(dy_scroll) <= 6.0
    assert abs(dy_drift) <= 6.0


# ---------------------------------------------------------------------------
# 4. QA-08 pass/fail & constitution/schema sync
# ---------------------------------------------------------------------------


def _base_spec(scenes: list[dict], episode_tags: list[str] | None = None) -> dict:
    spec = {
        "schema_version": "1.0.0",
        "job_id": "R4-QA08-TEST",
        "episode_meta": {
            "title": "QA-08 Maritime Test",
            "pillar": "R3_historical_blunders",
            "seed": 5320,
            "target_resolution": [1920, 1080],
            "fps": 30,
            "audio_loudness_lufs": -14.0,
        },
        "voice": {"engine": "gemini_tts_charon", "voice_id": "Charon", "speed": 1.0},
        "chapters": [{"chapter_id": "CH01", "title": "SEA TRIALS", "scenes": scenes}],
        "delivery": {"drive_folder_id": "local-test-folder"},
    }
    if episode_tags is not None:
        spec["episode_meta"]["episode_tags"] = episode_tags
    return spec


def test_qa08_passes_complete_maritime_sandwich_and_non_maritime_specs() -> None:
    """QA-08 must pass complete maritime_sandwich_3layer specs and pass non-maritime specs cleanly."""
    # Non-maritime spec
    non_maritime = _base_spec(
        [
            {
                "scene_id": "S01_LAND",
                "layout_archetype": "full_bleed_diagram",
                "duration_s": 5.0,
                "narration": {"text": "A brick tower stands in London."},
                "transition_out": {"situation_tag": "same_topic_continuation", "type": "hard_cut", "duration_ms": 0},
                "movers": [],
                "parallax_layers": [
                    {
                        "layer_id": "bg",
                        "role": "bg",
                        "image_ref": "builtin://bg.png",
                        "depth_z": 0.25,
                        "physics_class": "GROUNDED_STATIC",
                        "motion_preset": "none",
                    }
                ],
            }
        ]
    )
    assert validate_qa08_maritime_motion(non_maritime) == []
    assert gates_validate_qa08(non_maritime) == []
    assert validate_job_spec(non_maritime) == []

    # Complete maritime_sandwich_3layer spec
    maritime_ok = _base_spec(
        [
            {
                "scene_id": "S01_SEA",
                "layout_archetype": "full_bleed_diagram",
                "asset_tier": "maritime_sandwich_3layer",
                "duration_s": 5.5,
                "narration": {"text": "The flagship cuts across the Atlantic swell."},
                "transition_out": {"situation_tag": "same_topic_continuation", "type": "hard_cut", "duration_ms": 0},
                "movers": ["mid_ship", "fg_waves"],
                "parallax_layers": [
                    {"layer_id": "bg", "role": "bg", "image_ref": "builtin://bg.png", "depth_z": 0.24, "physics_class": "GROUNDED_STATIC", "motion_preset": "none"},
                    {"layer_id": "mid_ship", "role": "subject", "image_ref": "builtin://ship.png", "depth_z": 0.95, "physics_class": "FLUID_BUOYANT", "motion_preset": "sail_forward", "facing_dir": "right"},
                    {"layer_id": "fg_waves", "role": "fg", "image_ref": "builtin://waves.png", "depth_z": 1.25, "physics_class": "FLUID_BUOYANT", "motion_preset": "wave_scroll"},
                ],
            }
        ],
        episode_tags=["maritime"],
    )
    assert validate_job_spec(maritime_ok) == []
    r12 = validate_r12_and_limited_animation(maritime_ok)
    assert r12.passed is True
    assert validate_qa08_maritime_motion(maritime_ok, r12.resolved_layer_presets) == []


def test_qa08_fails_on_no_maritime_motion_and_incomplete_sandwich() -> None:
    """QA-08 must raise ERR_QA08_MARITIME_NO_MOTION and ERR_QA08_SANDWICH_INCOMPLETE when maritime motion is missing."""
    # Case 1: episode_tags includes "maritime" but 0 active FLUID_BUOYANT layers
    no_motion = _base_spec(
        [
            {
                "scene_id": "S01_FROZEN",
                "layout_archetype": "full_bleed_diagram",
                "duration_s": 5.0,
                "narration": {"text": "The ship sits frozen in the harbor."},
                "transition_out": {"situation_tag": "same_topic_continuation", "type": "hard_cut", "duration_ms": 0},
                "movers": [],
                "parallax_layers": [
                    {"layer_id": "bg", "role": "bg", "image_ref": "builtin://bg.png", "depth_z": 0.24, "physics_class": "GROUNDED_STATIC", "motion_preset": "none"},
                    {"layer_id": "mid_ship", "role": "subject", "image_ref": "builtin://ship.png", "depth_z": 0.95, "physics_class": "FLUID_BUOYANT", "motion_preset": "none"},
                ],
            }
        ],
        episode_tags=["maritime"],
    )
    r12_no_motion = validate_r12_and_limited_animation(no_motion)
    assert r12_no_motion.passed is False
    assert any("ERR_QA08_MARITIME_NO_MOTION" in v for v in r12_no_motion.violations)

    # Case 2: maritime_sandwich_3layer with moving ship but frozen/missing fg_waves
    incomplete_sandwich = _base_spec(
        [
            {
                "scene_id": "S02_NO_WAVES",
                "layout_archetype": "full_bleed_diagram",
                "asset_tier": "maritime_sandwich_3layer",
                "duration_s": 5.5,
                "narration": {"text": "Waves are missing from the foreground."},
                "transition_out": {"situation_tag": "same_topic_continuation", "type": "hard_cut", "duration_ms": 0},
                "movers": ["mid_ship"],
                "parallax_layers": [
                    {"layer_id": "bg", "role": "bg", "image_ref": "builtin://bg.png", "depth_z": 0.24, "physics_class": "GROUNDED_STATIC", "motion_preset": "none"},
                    {"layer_id": "mid_ship", "role": "subject", "image_ref": "builtin://ship.png", "depth_z": 0.95, "physics_class": "FLUID_BUOYANT", "motion_preset": "sail_forward", "facing_dir": "right"},
                    {"layer_id": "fg_waves", "role": "fg", "image_ref": "builtin://waves.png", "depth_z": 1.25, "physics_class": "FLUID_BUOYANT", "motion_preset": "none"},
                ],
            }
        ]
    )
    r12_incomplete = validate_r12_and_limited_animation(incomplete_sandwich)
    assert r12_incomplete.passed is False
    assert any("ERR_QA08_SANDWICH_INCOMPLETE" in v for v in r12_incomplete.violations)


def test_v532_constitution_schema_and_version_sync() -> None:
    """ENGINE_VERSION, timeline.schema.json, constitution_config.json, and constitution doc must stay in sync."""
    assert ENGINE_VERSION == "5.3.4"
    root = Path(__file__).resolve().parents[1]

    cfg = json.loads((root / "constitution" / "constitution_config.json").read_text(encoding="utf-8"))
    assert "r12_maritime_motion" in cfg["physics"]
    assert cfg["physics"]["r12_maritime_motion"]["sail_forward_px_per_s"] == 36.0
    assert "QA-08" in cfg["qa_gates"]
    assert "qa08_maritime_resolved_presets" not in cfg["qa_gates"]

    qa_schema = json.loads((root / "constitution" / "schemas" / "qa_report.schema.json").read_text(encoding="utf-8"))
    assert "QA-08" in qa_schema["properties"]["gates"]["properties"]
    assert "QA-08" not in qa_schema["properties"]["gates"]["required"]

    tl_schema = json.loads((root / "constitution" / "schemas" / "timeline.schema.json").read_text(encoding="utf-8"))
    layer_props = tl_schema["properties"]["scenes"]["items"]["properties"]["layers"]["items"]["properties"]
    presets = set(layer_props["motion_preset"]["enum"])
    assert {"wave_scroll", "wave_drift"}.issubset(presets)

    doc = (root / "constitution" / "EDITING_ANIMATION_CONSTITUTION.md").read_text(encoding="utf-8")
    assert "R-12.5" in doc
    assert "QA-08" in doc
    assert "wave_scroll" in doc and "wave_drift" in doc
    assert len(doc.split()) <= int(cfg["constitution_doc"]["max_words"])


def test_schema_accepts_mid_ship_and_fg_waves_roles_and_guards_fg_ship_preset() -> None:
    """job_spec.schema.json must accept mid_ship/fg_waves roles, and fg+sail_forward must not count as fg_waves."""
    spec_roles = _base_spec(
        [
            {
                "scene_id": "S01_ROLES",
                "layout_archetype": "full_bleed_diagram",
                "asset_tier": "maritime_sandwich_3layer",
                "duration_s": 5.5,
                "narration": {"text": "The vessel rides the swell."},
                "transition_out": {"situation_tag": "same_topic_continuation", "type": "hard_cut", "duration_ms": 0},
                "movers": ["ship_body", "front_swell"],
                "parallax_layers": [
                    {"layer_id": "bg_ocean", "role": "bg", "image_ref": "builtin://bg.png", "depth_z": 0.25, "physics_class": "GROUNDED_STATIC", "motion_preset": "none"},
                    {"layer_id": "ship_body", "role": "mid_ship", "image_ref": "builtin://ship.png", "depth_z": 0.60, "physics_class": "FLUID_BUOYANT", "motion_preset": "sail_forward", "facing_dir": "right"},
                    {"layer_id": "front_swell", "role": "fg_waves", "image_ref": "builtin://waves.png", "depth_z": 1.25, "physics_class": "FLUID_BUOYANT", "motion_preset": "wave_scroll"},
                ],
            }
        ],
        episode_tags=["maritime"],
    )
    assert validate_job_spec(spec_roles) == []
    r12 = validate_r12_and_limited_animation(spec_roles)
    assert r12.passed is True
    assert validate_qa08_maritime_motion(spec_roles, r12.resolved_layer_presets) == []

    # A foreground layer with a ship preset (sail_forward) must NOT satisfy the fg_waves requirement
    fg_ship_only = _base_spec(
        [
            {
                "scene_id": "S02_FG_SHIP",
                "layout_archetype": "full_bleed_diagram",
                "asset_tier": "maritime_sandwich_3layer",
                "duration_s": 5.5,
                "narration": {"text": "Ship placed in fg without wave layer."},
                "transition_out": {"situation_tag": "same_topic_continuation", "type": "hard_cut", "duration_ms": 0},
                "movers": ["hero_hull"],
                "parallax_layers": [
                    {"layer_id": "bg", "role": "bg", "image_ref": "builtin://bg.png", "depth_z": 0.25, "physics_class": "GROUNDED_STATIC", "motion_preset": "none"},
                    {"layer_id": "hero_hull", "role": "fg", "image_ref": "builtin://ship.png", "depth_z": 1.20, "physics_class": "FLUID_BUOYANT", "motion_preset": "sail_forward", "facing_dir": "right"},
                ],
            }
        ],
        episode_tags=["maritime"],
    )
    r12_fg = validate_r12_and_limited_animation(fg_ship_only)
    assert r12_fg.passed is False
    assert any("ERR_QA08_SANDWICH_INCOMPLETE" in v for v in r12_fg.violations)
