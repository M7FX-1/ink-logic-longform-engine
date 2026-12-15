"""Unit and 1080p30 CPU smoke tests for the 5 signature transitions and 6 forensic fixes."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from engine.effects.registry import EffectRegistry
from engine.pipeline.render_chunk import (
    _eval_cinematic_camera,
    _render_scene_frame,
    compute_callout_fade_alpha,
    compute_callout_layout,
    resolve_host_3a_placement,
)
from engine.qc.gates import evaluate_post_render_quality
from engine.render.backend import create_canvas
from engine.scene.primitives import CameraState, ParallaxPlane, ParallaxStack, render_chapter_card
from engine.transitions.effects import (
    ink_draw_reveal,
    page_curl,
    parchment_dip,
    watercolor_brush_wipe,
    whip_pan,
    zoom_through,
)


def _make_sample_1080p_art(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((1080, 1920, 3), (225, 236, 242), dtype=np.uint8)
    # Draw dark ink lines & watercolor patches
    img[200:880, 300:1620] = rng.integers(90, 210, size=(680, 1320, 3), dtype=np.uint8)
    img[240:255, 320:1580] = (22, 24, 28)
    img[500:512, 320:1580] = (22, 24, 28)
    img[240:840, 700:714] = (22, 24, 28)
    return img


def test_all_5_signature_transitions_1080p30_fast_and_clean() -> None:
    fa = _make_sample_1080p_art(11)
    fb = _make_sample_1080p_art(22)

    t0 = time.monotonic()
    reveal_frames = ink_draw_reveal(fb, duration_s=0.80, fps=30, seed=101)
    reveal_elapsed = time.monotonic() - t0
    assert len(reveal_frames) == 24
    assert reveal_elapsed < 3.5, f"ink_draw_reveal too slow: {reveal_elapsed:.2f}s"

    for fr in reveal_frames:
        assert fr.shape == (1080, 1920, 3)
        assert fr.dtype == np.uint8
        assert float(fr.mean()) > 40.0  # No black flash frames

    # Test single-slice transitions at 1080p
    for fn_name, fn in [
        ("watercolor_brush_wipe", lambda a, b, u: watercolor_brush_wipe(a, b, u, seed=7)),
        ("whip_pan", lambda a, b, u: whip_pan(a, b, u, direction="left")),
        ("zoom_through", zoom_through),
        ("page_curl", page_curl),
        ("parchment_dip", lambda a, b, u: parchment_dip(a, b, u, mode="parchment")),
    ]:
        ts = time.monotonic()
        mid = fn(fa, fb, 0.5)
        dt = time.monotonic() - ts
        assert mid.shape == (1080, 1920, 3), fn_name
        assert mid.dtype == np.uint8, fn_name
        assert float(mid.mean()) > 40.0, f"{fn_name} produced dark/black frame"
        assert dt < 1.0, f"{fn_name} single frame too slow: {dt:.3f}s"


def test_centered_chapter_card_and_callout_exclusion() -> None:
    canvas = create_canvas(1920, 1080, backend="auto")
    render_chapter_card(canvas, 0.5, "CHAPTER 01", "The 28-Second Sandglass")
    rgba = canvas.to_numpy_rgba()
    assert rgba.shape == (1080, 1920, 4)
    # Warm parchment #F4EFE6 at top-left margin
    assert int(rgba[40, 40, 0]) == 244 and int(rgba[40, 40, 1]) == 239 and int(rgba[40, 40, 2]) == 230

    # Verify top safe corner placement and zero overlap across all Host 3A framing presets
    for preset in ("bottom_left", "bottom_right", "side_presenter", "off_screen"):
        placed = resolve_host_3a_placement({"framing_preset": preset}, 1920.0, 1080.0, (512, 512))
        bbox = placed[2] if placed is not None else None
        rx, ry, rw, rh = compute_callout_layout(420.0, 1920.0, 1080.0, bbox)
        assert 40.0 <= ry <= 96.0
        assert rh == 44.0
        if bbox is not None:
            hx1, hy1, hx2, hy2 = bbox
            assert not (rx < hx2 and (rx + rw) > hx1 and ry < hy2 and (ry + rh) > hy1)


def test_callout_top_corner_and_fade_out_behavior() -> None:
    rx, ry, rw, rh = compute_callout_layout(300.0, 1920.0, 1080.0, None)
    assert ry == 48.0
    assert rh == 44.0
    assert rw == 348.0

    # Fade alpha envelope: visible at 1.0s, fading at 3.1s, gone at 3.6s
    assert compute_callout_fade_alpha(1.0) == 1.0
    mid_alpha = compute_callout_fade_alpha(3.1)
    assert 0.1 < mid_alpha < 0.9
    assert compute_callout_fade_alpha(3.6) == 0.0

    # End-to-end _render_scene_frame check on uniform background
    w, h = 1920, 1080
    bg_rgba = np.full((h, w, 4), (40, 80, 120, 255), dtype=np.uint8)
    paper_tex = np.full((h, w, 4), (246, 240, 228, 255), dtype=np.uint8)
    scene = {
        "scene_id": "callout_fade_test",
        "layout_archetype": "full_bleed_diagram",
        "bg_image_ref": "mem://bg",
        "burn_in_callout": {"enabled": True, "text": "28-SECOND SANDGLASS"},
        "characters": [],
    }
    registry = EffectRegistry()
    parallax = ParallaxStack(overscan_scale=1.12)
    rgba_cache = {"mem://bg": bg_rgba}
    dt = 5.0

    def _callout_region_diff(t_s: float) -> float:
        canvas = create_canvas(w, h, backend="auto")
        _render_scene_frame(
            canvas,
            scene,
            u=t_s / dt,
            dt=dt,
            seed=7,
            paper_tex=paper_tex,
            registry=registry,
            parallax=parallax,
            rgba_cache=rgba_cache,
            host_3a_rig=None,
        )
        frame = canvas.to_numpy_rgba()
        # Sample top-left callout badge region (x: 64..500, y: 48..92)
        patch = frame[48:92, 64:500, :3].astype(np.float32)
        ref = np.array([40.0, 80.0, 120.0], dtype=np.float32)
        return float(np.mean(np.abs(patch - ref)))

    diff_visible = _callout_region_diff(1.0)
    diff_fading = _callout_region_diff(3.1)
    diff_gone = _callout_region_diff(3.6)

    assert diff_visible > 40.0, f"Expected visible callout at t=1.0s, got diff={diff_visible:.2f}"
    assert 5.0 < diff_fading < diff_visible * 0.85, (
        f"Expected fading callout at t=3.1s, got diff={diff_fading:.2f} vs visible={diff_visible:.2f}"
    )
    assert diff_gone < 2.0, f"Expected no callout at t=3.6s, got diff={diff_gone:.2f}"


def test_documentary_camera_range_and_overscan() -> None:
    z0, _, _ = _eval_cinematic_camera(0.0, 5.0, {"camera_preset": "slow_zoom_in"}, 1, 1920.0, 1080.0)
    z1, _, _ = _eval_cinematic_camera(1.0, 5.0, {"camera_preset": "slow_zoom_in"}, 1, 1920.0, 1080.0)
    assert abs(z0 - 1.00) < 1e-4 and abs(z1 - 1.12) < 1e-4

    _, px0, _ = _eval_cinematic_camera(0.0, 5.0, {"camera_preset": "gentle_pan_left"}, 1, 1920.0, 1080.0)
    _, px1, _ = _eval_cinematic_camera(1.0, 5.0, {"camera_preset": "gentle_pan_left"}, 1, 1920.0, 1080.0)
    assert abs(px0 - px1) > 150.0  # ~9% horizontal pan

    stack = ParallaxStack(overscan_scale=1.12)
    assert stack.overscan_scale == 1.12
    canvas = create_canvas(640, 360, backend="auto")
    stack.render(
        canvas,
        CameraState(zoom=1.12, pan_x_px=80.0, pan_y_px=20.0),
        [ParallaxPlane("distant_wash", lambda c, _u: c.draw_rect(0, 0, c.width, c.height, fill=(200, 190, 175, 255)))],
        0.5,
    )


def test_post_render_quality_gate_checks(tmp_path: Path) -> None:
    dummy_mp4 = tmp_path / "dummy.mp4"
    dummy_mp4.write_bytes(b"\x00" * (1024 * 1024))  # 1 MB for 10s => 0.839 Mbps
    manifest = {
        "episode_meta": {"target_resolution": [1920, 1080]},
        "policy_firewall": {"max_static_hold_s": 0.0},
        "chunks": [
            {
                "scenes": [
                    {
                        "scene_id": "s01",
                        "duration_s": 5.0,
                        "entry_reveal": "ink_draw_reveal",
                        "burn_in_callout": {"enabled": True, "text": "TEST"},
                        "characters": [{"actor_id": "host_3a", "rig_type": "layered_anchor_3a", "framing_preset": "bottom_left"}],
                        "transition_out": {"type": "hard_cut"},
                    },
                    {
                        "scene_id": "s02",
                        "duration_s": 8.2,  # Violates 7.5s ceiling
                        "transition_out": {"type": "page_curl"},
                    },
                ]
            }
        ],
    }
    rep = evaluate_post_render_quality(dummy_mp4, manifest, video_duration_s=13.2)
    assert not rep.passed
    assert rep.callout_3a_overlap_count == 0
    assert rep.max_scene_duration_s == 8.2
    assert rep.transition_mix["ink_draw_reveal"] == 1
    assert rep.transition_mix["page_curl"] == 1
