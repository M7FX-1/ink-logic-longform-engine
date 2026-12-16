"""v5.1 Regression Gates: ink_draw_reveal parallax lock, anime cel_sequence cadence/smear, bold motion paths, gdrive:// validator guard."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from engine.effects.registry import EffectRegistry
from engine.pipeline.render_chunk import (
    _render_scene_frame,
    build_smear_bridge_rgba,
    compute_parallax_layer_transform,
    resolve_cel_sequence_frame,
)
from engine.render.backend import create_canvas
from engine.scene.primitives import CameraState, ParallaxStack, build_warm_paper_texture
from engine.validate_spec import SpecValidationError, validate_job_spec


def _make_textured_rgba(w: int, h: int, color_rgb: tuple[int, int, int], opaque: bool = True) -> np.ndarray:
    arr = np.zeros((h, w, 4), dtype=np.uint8)
    if opaque:
        arr[:, :, 0] = color_rgb[0]
        arr[:, :, 1] = color_rgb[1]
        arr[:, :, 2] = color_rgb[2]
        arr[:, :, 3] = 255
        # High-contrast crisp geometric edges for phaseCorrelate
        cv2.rectangle(arr, (w // 4, h // 4), (3 * w // 4, 3 * h // 4), (25, 25, 25, 255), 6)
        cv2.line(arr, (w // 4, h // 2), (3 * w // 4, h // 2), (25, 25, 25, 255), 4)
    else:
        cv2.circle(arr, (w // 2, h // 2), min(w, h) // 5, (*color_rgb, 255), -1)
        cv2.circle(arr, (w // 2, h // 2), min(w, h) // 5, (20, 20, 20, 255), 5)
    return arr


def test_ink_reveal_freezes_parallax_layer_time() -> None:
    """Combining ink_draw_reveal + parallax_layers produces <= 1.0 px edge shift across 0 .. reveal_dur_s."""
    w, h = 640, 360
    bg = _make_textured_rgba(w, h, (240, 234, 220), opaque=True)
    fg = _make_textured_rgba(w, h, (180, 90, 60), opaque=False)
    rgba_cache = {"drive://bg_test": bg, "drive://fg_test": fg}
    scene = {
        "scene_id": "s_reveal_parallax",
        "layout_archetype": "full_bleed_diagram",
        "duration_s": 4.0,
        "camera_preset": "gentle_pan_left",
        "entry_reveal": "ink_draw_reveal",
        "entry_reveal_duration_s": 0.85,
        "parallax_layers": [
            {"role": "bg", "image_ref": "drive://bg_test", "depth_z": 0.25, "motion_preset": "none"},
            {"role": "fg", "image_ref": "drive://fg_test", "depth_z": 1.15, "motion_preset": "fly_across"},
        ],
        "characters": [],
        "props": [],
        "effects": [],
    }
    canvas = create_canvas(w, h, backend="auto")
    paper_tex = build_warm_paper_texture(w, h, seed=7)
    registry = EffectRegistry().discover()
    parallax = ParallaxStack(overscan_scale=1.12)

    def _render_edges_at(t_s: float) -> np.ndarray:
        u = t_s / 4.0
        _render_scene_frame(
            canvas, scene, u, 4.0, 42, paper_tex, registry, parallax,
            rgba_cache=rgba_cache, host_3a_rig=None,
        )
        rgba = canvas.to_numpy_rgba()
        gray = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2GRAY)
        return cv2.Canny(gray, 50, 150).astype(np.float32)

    e0 = _render_edges_at(0.0)
    e_mid = _render_edges_at(0.45)
    e_end = _render_edges_at(0.84)

    (dx1, dy1), _ = cv2.phaseCorrelate(e0, e_mid)
    (dx2, dy2), _ = cv2.phaseCorrelate(e0, e_end)
    assert np.hypot(dx1, dy1) <= 1.0, f"Mid-reveal parallax shifted by ({dx1:.2f}, {dy1:.2f}) px"
    assert np.hypot(dx2, dy2) <= 1.0, f"End-reveal parallax shifted by ({dx2:.2f}, {dy2:.2f}) px"

    # After reveal ends (t=2.5s), parallax layer MUST move noticeably
    e_after = _render_edges_at(2.5)
    assert float(np.mean(np.abs(e_after - e0))) > 0.5, "Parallax layer failed to resume motion after reveal"


def test_cel_sequence_cadence_and_smear() -> None:
    """cel_sequence steps strictly on on_3s/on_4s/hold_frames, respects loop/once_hold, and smears 1 frame per snap."""
    refs = ["drive://c1", "drive://c2", "drive://c3", "drive://c4"]

    # 1. on_3s loop
    seq_3s = {"frames_refs": refs, "cel_cadence": "on_3s", "loop_mode": "loop", "smear_on_snap": False}
    got_3s = [resolve_cel_sequence_frame(seq_3s, f)[0] for f in range(15)]
    assert got_3s == [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 0, 0, 0]

    # 2. on_4s once_hold
    seq_4s = {"frames_refs": refs, "cel_cadence": "on_4s", "loop_mode": "once_hold", "smear_on_snap": False}
    got_4s = [resolve_cel_sequence_frame(seq_4s, f)[0] for f in range(20)]
    assert got_4s == [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3]

    # 3. explicit hold_frames + smear_on_snap (exactly 1 smear frame before each snap)
    seq_smear = {
        "frames_refs": refs,
        "hold_frames": [4, 2, 3, 5],
        "loop_mode": "once_hold",
        "smear_on_snap": True,
    }
    results = [resolve_cel_sequence_frame(seq_smear, f) for f in range(18)]
    smear_frames = [f for f, (_, _, is_smear) in enumerate(results) if is_smear]
    # Holds are [0..3], [4..5], [6..8], [9..13] -> snaps occur after frames 3, 5, 8 (no snap after final hold in once_hold)
    assert smear_frames == [3, 5, 8], f"Unexpected smear frames: {smear_frames}"
    assert results[3] == (0, 1, True)
    assert results[5] == (1, 2, True)
    assert results[8] == (2, 3, True)
    assert results[13] == (3, None, False)

    # Verify build_smear_bridge_rgba produces valid blended RGBA
    a = _make_textured_rgba(160, 90, (200, 100, 60), opaque=False)
    b = _make_textured_rgba(160, 90, (60, 140, 200), opaque=False)
    smear = build_smear_bridge_rgba(a, b)
    assert smear.shape == a.shape and smear.dtype == np.uint8
    assert not np.array_equal(smear, a) and not np.array_equal(smear, b)


def test_bold_motion_paths_displacement() -> None:
    """Across a 3.6s scene, fly_across displaces >= 200px horizontally and sail_forward displaces >= 100px with >= 2.5 deg roll."""
    cam = CameraState(zoom=1.0, pan_x_px=0.0, pan_y_px=0.0)
    dt = 3.6

    # fly_across
    dx0, dy0, z0, ang0 = compute_parallax_layer_transform(cam, 1.0, "fly_across", 0.0, 1920.0, 1080.0, u=0.0, dt=dt)
    dx1, dy1, z1, ang1 = compute_parallax_layer_transform(cam, 1.0, "fly_across", dt, 1920.0, 1080.0, u=1.0, dt=dt)
    assert abs(dx1 - dx0) >= 200.0, f"fly_across horizontal displacement too small: {abs(dx1 - dx0):.1f}px"
    assert z1 > z0 + 0.08

    # sail_forward (v5.3.2 unmistakable documentary sailing: ~36 px/s clamped [140, 340] px, +-9px heave, +-1.9 deg pitch, minimal zoom)
    s_dx0, _, s_z0, _ = compute_parallax_layer_transform(cam, 1.0, "sail_forward", 0.0, 1920.0, 1080.0, u=0.0, dt=dt)
    s_dx1, _, s_z1, _ = compute_parallax_layer_transform(cam, 1.0, "sail_forward", dt, 1920.0, 1080.0, u=1.0, dt=dt)
    samples = [
        compute_parallax_layer_transform(cam, 1.0, "sail_forward", i * 0.1, 1920.0, 1080.0, u=(i * 0.1) / dt, dt=dt)
        for i in range(37)
    ]
    max_roll = max(abs(s[3]) for s in samples)
    max_heave = max(abs(s[1]) for s in samples)
    assert 140.0 <= abs(s_dx1 - s_dx0) <= 340.0, f"sail_forward horizontal displacement out of bounds: {abs(s_dx1 - s_dx0):.1f}px"
    assert 1.5 <= max_roll <= 2.0, f"sail_forward pitch out of v5.3.2 bounds: {max_roll:.2f} deg"
    assert 7.0 <= max_heave <= 9.5, f"sail_forward heave out of v5.3.2 bounds: {max_heave:.2f}px"
    assert 0.01 <= (s_z1 - s_z0) <= 0.02

    # spin_dial (smooth orbital rock +-5 deg, never flips upside-down)
    spin_samples = [
        compute_parallax_layer_transform(cam, 1.0, "spin_dial", i * 0.2, 1920.0, 1080.0, u=(i * 0.2) / 6.5, dt=6.5)
        for i in range(33)
    ]
    assert max(abs(s[3]) for s in spin_samples) <= 5.5
    assert max(abs(s[1]) for s in spin_samples) <= 8.5

    # rope_pull
    r_dx0, _, _, _ = compute_parallax_layer_transform(cam, 1.0, "rope_pull", 0.0, 1920.0, 1080.0, u=0.0, dt=dt)
    r_dx1, _, _, _ = compute_parallax_layer_transform(cam, 1.0, "rope_pull", dt, 1920.0, 1080.0, u=1.0, dt=dt)
    assert abs(r_dx1 - r_dx0) >= 120.0


def test_validator_rejects_gdrive_uri_scheme() -> None:
    """validate_spec.py fails loudly on any gdrive:// URI anywhere in a job spec."""
    fixture = Path(__file__).resolve().parent / "fixtures" / "sample_job_spec.json"
    spec = json.loads(fixture.read_text(encoding="utf-8"))
    # Baseline valid
    assert validate_job_spec(spec) == []

    # Inject gdrive:// into a scene parallax_layer
    bad = copy.deepcopy(spec)
    bad["chapters"][0]["scenes"][0]["parallax_layers"] = [
        {"role": "bg", "image_ref": "gdrive://1234567890abcdef", "depth_z": 0.25}
    ]
    with pytest.raises(SpecValidationError) as exc_info:
        validate_job_spec(bad)
    assert any("gdrive://" in e["message"] for e in exc_info.value.errors)


def test_smear_bridge_preserves_stationary_pixels() -> None:
    """build_smear_bridge_rgba smears changed regions while keeping stationary regions 100% razor-sharp."""
    h, w = 180, 320
    a = np.zeros((h, w, 4), dtype=np.uint8)
    # Stationary left half: sharp checkerboard-like high-contrast vertical stripes
    a[:, :120, :3] = 220
    a[:, :120, 3] = 255
    a[20:160, 20:100:4, :3] = 25
    b = a.copy()
    # Moving element ONLY in right half (x=210..270)
    cv2.circle(a, (220, 90), 18, (190, 70, 50, 255), -1)
    cv2.circle(b, (255, 90), 18, (190, 70, 50, 255), -1)

    smear = build_smear_bridge_rgba(a, b)
    # Stationary left region (x < 105) must be bit-for-bit identical to curr_rgba (zero blur)
    assert np.array_equal(smear[:, :105], a[:, :105]), "Stationary region was blurred by smear bridge"
    # Moving right region must differ from both a and b
    assert not np.array_equal(smear[:, 190:], a[:, 190:])
    assert not np.array_equal(smear[:, 190:], b[:, 190:])


def test_ink_reveal_smooth_tail_convergence() -> None:
    """InkDrawRevealState converges smoothly to target_bgr by u_bloom=0.95 (mean_abs_diff < 2.0)."""
    from engine.transitions.effects import InkDrawRevealState

    h, w = 360, 640
    target = np.full((h, w, 3), (215, 226, 236), dtype=np.uint8)
    cv2.rectangle(target, (90, 70), (550, 290), (60, 85, 130), -1)
    cv2.circle(target, (320, 180), 65, (45, 55, 170), 6)

    dur = 0.55
    state = InkDrawRevealState.prepare(target, duration_s=dur, seed=42)
    bloom_start = min(0.35, dur * 0.40)
    t_95 = bloom_start + 0.95 * (dur - bloom_start)
    frame_95 = state.render_at_time(t_95)
    mad = float(np.mean(np.abs(frame_95.astype(np.float32) - target.astype(np.float32))))
    assert mad < 2.0, f"InkDrawRevealState tail did not converge at u_bloom=0.95: MAD={mad:.3f}"
