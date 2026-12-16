"""Regression tests for v5.3.1 camera zoom unfreeze, monotonic parallax, overscan floor, and fg_waves peer resolution."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from engine.pipeline.plan_and_audio import ENGINE_VERSION
from engine.pipeline.render_chunk import (
    CameraState,
    _eval_cinematic_camera,
    compute_parallax_layer_transform,
    resolve_fg_wave_travel_dir,
)
from engine.policy.r12_physics import R12_PHYSICS_ALLOWLIST


@pytest.mark.parametrize(
    ("preset", "min_zoom_span", "expect_increasing"),
    [
        ("slow_zoom_in", 0.05, True),
        ("slow_zoom_out", 0.05, False),
        ("emphasis_punch_in", 0.05, True),
    ],
)
def test_bg_camera_zoom_is_not_clamped_flat(
    preset: str, min_zoom_span: float, expect_increasing: bool
) -> None:
    """bg and ground_locked layers must visibly zoom within v5.3.5 documentary caps (<=1.07x standard)."""
    sc = {"camera_preset": preset, "layout_archetype": "host_3a_editorial"}
    dt = 5.0
    z0, px0, py0 = _eval_cinematic_camera(0.0, dt, sc, 1, 1920.0, 1080.0)
    z1, px1, py1 = _eval_cinematic_camera(1.0, dt, sc, 1, 1920.0, 1080.0)

    tf0_bg = compute_parallax_layer_transform(
        CameraState(zoom=z0, pan_x_px=px0, pan_y_px=py0), 0.24, "none", 0.0, 1920.0, 1080.0, is_bg=True, u=0.0, dt=dt
    )
    tf1_bg = compute_parallax_layer_transform(
        CameraState(zoom=z1, pan_x_px=px1, pan_y_px=py1), 0.24, "none", dt, 1920.0, 1080.0, is_bg=True, u=1.0, dt=dt
    )
    tf0_gl = compute_parallax_layer_transform(
        CameraState(zoom=z0, pan_x_px=px0, pan_y_px=py0), 0.24, "none", 0.0, 1920.0, 1080.0, is_bg=False, ground_locked=True, u=0.0, dt=dt
    )
    tf1_gl = compute_parallax_layer_transform(
        CameraState(zoom=z1, pan_x_px=px1, pan_y_px=py1), 0.24, "none", dt, 1920.0, 1080.0, is_bg=False, ground_locked=True, u=1.0, dt=dt
    )

    assert tf0_bg == tf0_gl
    assert tf1_bg == tf1_gl

    lz0, lz1 = tf0_bg[2], tf1_bg[2]
    assert lz0 >= 1.08 - 1e-9 and lz1 >= 1.08 - 1e-9, "Overscan floor must remain >= 1.08x to prevent black borders"
    if expect_increasing:
        assert (lz1 - lz0) >= min_zoom_span, f"{preset}: expected zoom-in >= {min_zoom_span}, got {lz0:.4f} -> {lz1:.4f}"
    else:
        assert (lz0 - lz1) >= min_zoom_span, f"{preset}: expected zoom-out >= {min_zoom_span}, got {lz0:.4f} -> {lz1:.4f}"


def test_bg_gentle_pan_moves_visibly_and_preserves_parallax_order() -> None:
    """gentle_pan_left/right must glide visibly at 1080p while keeping |dx_bg| < |dx_mid| < |dx_fg|."""
    sc = {"camera_preset": "gentle_pan_left", "layout_archetype": "host_3a_editorial"}
    dt = 5.0
    z0, px0, py0 = _eval_cinematic_camera(0.0, dt, sc, 1, 1920.0, 1080.0)
    z1, px1, py1 = _eval_cinematic_camera(1.0, dt, sc, 1, 1920.0, 1080.0)

    dx0_bg, _, lz0_bg, _ = compute_parallax_layer_transform(
        CameraState(zoom=z0, pan_x_px=px0, pan_y_px=py0), 0.24, "none", 0.0, 1920.0, 1080.0, is_bg=True, u=0.0, dt=dt
    )
    dx1_bg, _, _, _ = compute_parallax_layer_transform(
        CameraState(zoom=z1, pan_x_px=px1, pan_y_px=py1), 0.24, "none", dt, 1920.0, 1080.0, is_bg=True, u=1.0, dt=dt
    )
    assert abs(dx1_bg - dx0_bg) >= 80.0, f"Expected >= 80px pan span on bg, got {abs(dx1_bg - dx0_bg):.2f}px"
    assert lz0_bg >= 1.13

    cam = CameraState(zoom=z0, pan_x_px=px0, pan_y_px=py0)
    dx_bg, _, _, _ = compute_parallax_layer_transform(cam, 0.25, "none", 0.0, 1920.0, 1080.0, is_bg=True)
    dx_mid, _, _, _ = compute_parallax_layer_transform(cam, 0.65, "none", 0.0, 1920.0, 1080.0, is_bg=False)
    dx_fg, _, _, _ = compute_parallax_layer_transform(cam, 1.20, "none", 0.0, 1920.0, 1080.0, is_bg=False)
    assert abs(dx_bg) < abs(dx_mid) < abs(dx_fg)


def test_strict_monotonic_parallax_ordering_across_depths() -> None:
    """Strictly monotonic pan_z must guarantee |dx(0.25)| < |dx(0.45)| < |dx(0.55)| < |dx(0.65)| < |dx(1.0)|."""
    cam = CameraState(zoom=1.10, pan_x_px=80.0, pan_y_px=20.0)
    depths = [0.25, 0.45, 0.55, 0.65, 1.0]
    dxs = [
        abs(
            compute_parallax_layer_transform(
                cam, z, "none", 0.0, 1920.0, 1080.0, is_bg=(z <= 0.25)
            )[0]
        )
        for z in depths
    ]
    for i in range(len(dxs) - 1):
        assert dxs[i] < dxs[i + 1], (
            f"Parallax inversion between z={depths[i]} (|dx|={dxs[i]:.2f}) "
            f"and z={depths[i + 1]} (|dx|={dxs[i + 1]:.2f})"
        )


@pytest.mark.parametrize("cam_zoom", [1.0, 0.90])
@pytest.mark.parametrize(("is_bg", "ground_locked"), [(True, False), (False, True)])
def test_overscan_floor_clamped_at_108_including_zoom_out(
    cam_zoom: float, is_bg: bool, ground_locked: bool
) -> None:
    """bg and ground_locked layers must clamp layer_zoom >= 1.08 at cam.zoom=1.0 and cam.zoom=0.90."""
    cam = CameraState(zoom=cam_zoom, pan_x_px=40.0, pan_y_px=10.0)
    _, _, lz, _ = compute_parallax_layer_transform(
        cam, 0.24, "none", 0.0, 1920.0, 1080.0, is_bg=is_bg, ground_locked=ground_locked
    )
    assert lz >= 1.08, f"Expected layer_zoom >= 1.08 at cam.zoom={cam_zoom}, got {lz:.6f}"
    assert lz == pytest.approx(1.08, abs=1e-9)


def test_fg_waves_peer_lookup_ignores_frozen_movers_and_grounded_static_ship() -> None:
    """fg_waves auto-opposite peer scan must ignore ships frozen by movers or GROUNDED_STATIC."""
    fg_waves = {
        "layer_id": "fg_waves",
        "role": "fg",
        "depth_z": 1.25,
        "physics_class": "FLUID_BUOYANT",
        "motion_preset": "wave_scroll",
    }

    # Case 1: Ship excluded from movers -> resolved preset is "none", must NOT dictate fg_waves direction
    ship_not_in_movers = {
        "layer_id": "mid_ship",
        "role": "subject",
        "depth_z": 0.80,
        "physics_class": "FLUID_BUOYANT",
        "motion_preset": "sail_forward",
        "facing_dir": "left",
    }
    scene_frozen_by_movers = {
        "scene_id": "S_FROZEN_MOVERS",
        "movers": ["fg_waves"],
        "parallax_layers": [ship_not_in_movers, fg_waves],
    }
    assert resolve_fg_wave_travel_dir(scene_frozen_by_movers, fg_waves, scene_frozen_by_movers["parallax_layers"]) == "none"

    # Case 2: Ship marked GROUNDED_STATIC -> resolved preset is "none", must NOT dictate fg_waves direction
    ship_grounded_static = {
        "layer_id": "mid_ship",
        "role": "subject",
        "depth_z": 0.80,
        "physics_class": "GROUNDED_STATIC",
        "motion_preset": "sail_forward",
        "facing_dir": "left",
    }
    scene_grounded = {
        "scene_id": "S_GROUNDED_SHIP",
        "movers": ["mid_ship", "fg_waves"],
        "parallax_layers": [ship_grounded_static, fg_waves],
    }
    assert resolve_fg_wave_travel_dir(scene_grounded, fg_waves, scene_grounded["parallax_layers"]) == "none"

    # Case 3: Active FLUID_BUOYANT ship in movers sailing left -> fg_waves drifts opposite ("right")
    scene_active = {
        "scene_id": "S_ACTIVE_SHIP",
        "movers": ["mid_ship", "fg_waves"],
        "parallax_layers": [ship_not_in_movers, fg_waves],
    }
    assert resolve_fg_wave_travel_dir(scene_active, fg_waves, scene_active["parallax_layers"]) == "right"


def test_constitution_fluid_buoyant_allowlist_matches_r12_physics() -> None:
    """constitution_config.json physics.allowlist.FLUID_BUOYANT must match engine/policy/r12_physics.py."""
    cfg_path = Path(__file__).resolve().parents[1] / "constitution" / "constitution_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg_fluid = frozenset(cfg["physics"]["allowlist"]["FLUID_BUOYANT"])
    assert cfg_fluid == R12_PHYSICS_ALLOWLIST["FLUID_BUOYANT"]
    assert {"wave_scroll", "wave_drift"}.issubset(cfg_fluid)


def test_engine_version_is_532() -> None:
    """ENGINE_VERSION must be bumped to 5.3.2 to invalidate stale render caches."""
    assert ENGINE_VERSION == "5.4.0"
