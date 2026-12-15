"""Regression tests for v5.3.1 camera zoom unfreeze and pan visibility on bg/ground_locked layers."""

from __future__ import annotations

import pytest

from engine.pipeline.render_chunk import (
    CameraState,
    _eval_cinematic_camera,
    compute_parallax_layer_transform,
)


@pytest.mark.parametrize(
    ("preset", "min_zoom_span", "expect_increasing"),
    [
        ("slow_zoom_in", 0.08, True),
        ("slow_zoom_out", 0.08, False),
        ("emphasis_punch_in", 0.11, True),
    ],
)
def test_bg_camera_zoom_is_not_clamped_flat(
    preset: str, min_zoom_span: float, expect_increasing: bool
) -> None:
    """bg and ground_locked layers must visibly zoom instead of clamping flat at 1.16x."""
    sc = {"camera_preset": preset, "layout_archetype": "full_bleed_diagram"}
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
    assert lz0 >= 1.059 and lz1 >= 1.059, "Overscan floor must remain >= 1.06x to prevent black borders"
    if expect_increasing:
        assert (lz1 - lz0) >= min_zoom_span, f"{preset}: expected zoom-in >= {min_zoom_span}, got {lz0:.4f} -> {lz1:.4f}"
    else:
        assert (lz0 - lz1) >= min_zoom_span, f"{preset}: expected zoom-out >= {min_zoom_span}, got {lz0:.4f} -> {lz1:.4f}"


def test_bg_gentle_pan_moves_visibly_and_preserves_parallax_order() -> None:
    """gentle_pan_left/right must glide >= 80px at 1080p while keeping |dx_bg| < |dx_mid| < |dx_fg|."""
    sc = {"camera_preset": "gentle_pan_left", "layout_archetype": "full_bleed_diagram"}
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
    assert lz0_bg >= 1.159

    cam = CameraState(zoom=z0, pan_x_px=px0, pan_y_px=py0)
    dx_bg, _, _, _ = compute_parallax_layer_transform(cam, 0.25, "none", 0.0, 1920.0, 1080.0, is_bg=True)
    dx_mid, _, _, _ = compute_parallax_layer_transform(cam, 0.65, "none", 0.0, 1920.0, 1080.0, is_bg=False)
    dx_fg, _, _, _ = compute_parallax_layer_transform(cam, 1.20, "none", 0.0, 1920.0, 1080.0, is_bg=False)
    assert abs(dx_bg) < abs(dx_mid) < abs(dx_fg)
