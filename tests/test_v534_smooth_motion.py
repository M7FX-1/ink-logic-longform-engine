"""v5.3.4 Regression Tests: Smooth 30fps (on_1s) Continuous Motion Presets & Cel-Only Stepped Cadence."""

from __future__ import annotations

import math

import pytest

from engine.pipeline.plan_and_audio import ENGINE_VERSION
from engine.pipeline.render_chunk import (
    CameraState,
    compute_parallax_layer_transform,
    resolve_cel_sequence_frame,
)
from engine.policy.r12_physics import validate_qa08_maritime_motion, validate_r12_and_limited_animation


def test_engine_version_is_534() -> None:
    """ENGINE_VERSION must be bumped to 5.3.4 to invalidate stale stepped-motion caches."""
    assert ENGINE_VERSION == "5.4.0"


@pytest.mark.parametrize(
    "preset",
    [
        "bob_sea",
        "sail_forward",
        "wave_scroll",
        "wave_drift",
        "float_air",
        "pendulum_sway",
        "spin_dial",
    ],
)
def test_continuous_presets_run_smooth_on_1s_zero_stair_stepping(preset: str) -> None:
    """All continuous transform presets must evaluate smoothly every frame (on_1s, step_frames=1) with zero 2-frame holds."""
    cam = CameraState(zoom=1.0, pan_x_px=0.0, pan_y_px=0.0)
    dt = 5.5
    n_frames = 90  # 3.0s @ 30fps
    frames = [
        compute_parallax_layer_transform(
            cam,
            0.95,
            preset,
            f / 30.0,
            1920.0,
            1080.0,
            seed=7,
            u=(f / 30.0) / dt,
            dt=dt,
            facing_dir="right",
            travel_dir="left" if preset in ("wave_scroll", "wave_drift") else "none",
        )
        for f in range(n_frames)
    ]

    # Every consecutive frame pair (f, f+1) must have a non-zero transform delta (zero 2-frame/3-frame stair-stepping)
    zero_delta_pairs = 0
    for f in range(n_frames - 1):
        a = frames[f]
        b = frames[f + 1]
        delta = math.sqrt(
            (b[0] - a[0]) ** 2
            + (b[1] - a[1]) ** 2
            + ((b[2] - a[2]) * 1000.0) ** 2
            + (b[3] - a[3]) ** 2
        )
        if delta < 1e-6:
            zero_delta_pairs += 1

    assert zero_delta_pairs == 0, f"{preset} had {zero_delta_pairs}/{n_frames - 1} frozen consecutive frame pairs (stair-stepping)"


def test_bob_sea_majestic_period_gentle_amplitudes_and_qa08_pass() -> None:
    """bob_sea must have period >= 4.0s, gentler heave/pitch/surge without twitchiness, and pass QA-08."""
    cam = CameraState(zoom=1.0, pan_x_px=0.0, pan_y_px=0.0)
    dt = 6.0
    n_frames = int(dt * 30)
    frames = [
        compute_parallax_layer_transform(
            cam, 0.95, "bob_sea", f / 30.0, 1920.0, 1080.0, seed=0, u=(f / 30.0) / dt, dt=dt
        )
        for f in range(n_frames + 1)
    ]

    heaves = [x[1] for x in frames]
    pitches = [x[3] for x in frames]
    surges = [x[0] for x in frames]

    # Amplitudes: +-9px heave, +-1.5 deg pitch, +-4.5px surge
    assert 8.8 <= max(abs(v) for v in heaves) <= 9.01
    assert 1.45 <= max(abs(v) for v in pitches) <= 1.51
    assert 4.4 <= max(abs(v) for v in surges) <= 4.51

    # Measure full sinusoidal period from positive-going zero crossings of heave (t=0 -> next rising crossing)
    rising_crossings = [
        f / 30.0 for f in range(1, len(heaves)) if heaves[f - 1] < 0.0 and heaves[f] >= 0.0
    ]
    assert len(rising_crossings) >= 1
    period_s = rising_crossings[0]
    assert 4.0 <= period_s <= 5.5, f"Expected majestic heavy-vessel period in [4.0, 5.5]s, got {period_s:.3f}s"

    # Smoothness check: per-frame heave velocity changes smoothly (no alternating 0 / jump jitter)
    heave_deltas = [abs(heaves[i + 1] - heaves[i]) for i in range(1, 20)]
    assert min(heave_deltas) > 0.05, f"bob_sea had near-zero frame step in mid-swell: {min(heave_deltas):.4f}"

    # QA-08 maritime motion gate passes cleanly on a bob_sea + wave_drift maritime_sandwich_3layer scene
    spec = {
        "episode_meta": {"episode_tags": ["maritime"]},
        "chapters": [
            {
                "scenes": [
                    {
                        "scene_id": "S01_BOB_SMOOTH",
                        "asset_tier": "maritime_sandwich_3layer",
                        "movers": ["mid_ship", "fg_waves"],
                        "parallax_layers": [
                            {
                                "layer_id": "bg_ocean",
                                "role": "bg",
                                "image_ref": "builtin://ocean.png",
                                "depth_z": 0.15,
                                "physics_class": "GROUNDED_STATIC",
                                "motion_preset": "none",
                            },
                            {
                                "layer_id": "mid_ship",
                                "role": "mid_ship",
                                "image_ref": "builtin://ship.png",
                                "depth_z": 0.95,
                                "physics_class": "FLUID_BUOYANT",
                                "motion_preset": "bob_sea",
                                "facing_dir": "right",
                            },
                            {
                                "layer_id": "fg_waves",
                                "role": "fg_waves",
                                "image_ref": "builtin://waves.png",
                                "depth_z": 1.25,
                                "physics_class": "FLUID_BUOYANT",
                                "motion_preset": "wave_drift",
                            },
                        ],
                    }
                ]
            }
        ],
    }
    r12 = validate_r12_and_limited_animation(spec)
    assert r12.passed is True, f"R-12 failed: {r12.violations}"
    qa08_violations = validate_qa08_maritime_motion(spec, r12.resolved_layer_presets)
    assert qa08_violations == [], f"QA-08 failed: {qa08_violations}"


@pytest.mark.parametrize(
    ("cadence", "expected_hold"),
    [
        ("on_2s", 2),
        ("on_3s", 3),
        ("on_4s", 4),
    ],
)
def test_cel_sequence_still_respects_stepped_anime_cadences(cadence: str, expected_hold: int) -> None:
    """Anime stepped cadences (on_2s, on_3s, on_4s) must remain intact for cel_sequence frame animation."""
    cel_seq = {
        "frames_refs": ["cel_0.png", "cel_1.png", "cel_2.png", "cel_3.png"],
        "cel_cadence": cadence,
        "loop_mode": "loop",
        "smear_on_snap": False,
    }
    indices = [resolve_cel_sequence_frame(cel_seq, f, fps=30)[0] for f in range(expected_hold * 4)]
    expected = [cel_i for cel_i in range(4) for _ in range(expected_hold)]
    assert indices == expected, f"cel_sequence {cadence} expected {expected}, got {indices}"
