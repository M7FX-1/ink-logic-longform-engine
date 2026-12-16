"""Automated regression gates for R4-003 v4.2 fixes (6 measurable acceptance criteria)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from engine.audio.captions import emit_srt
from engine.audio.visemes import WordTiming
from engine.effects.registry import EffectRegistry
from engine.pipeline.plan_and_audio import align_script_words_to_whisper_timings
from engine.pipeline.render_chunk import (
    _eval_cinematic_camera,
    _render_scene_frame,
    compute_chunk_frame_plan,
)
from engine.qc.gates import (
    DEFAULT_FORBIDDEN_SRT_PHRASES,
    check_srt_quality,
    detect_black_and_freeze_frames,
    evaluate_post_render_quality,
)
from engine.render.backend import create_canvas
from engine.render.pipe import FFmpegVideoPipe
from engine.scene.primitives import CameraState, ParallaxPlane, ParallaxStack, build_warm_paper_texture
from engine.transitions.effects import (
    InkDrawRevealState,
    build_parchment_grain_bgr,
    page_curl,
    select_whip_pan_direction,
)


# ---------------------------------------------------------------------------
# Gate 1: Within-chunk transition monotonic indexing & frame-count lock
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "trans_type",
    ["whip_pan", "page_curl", "watercolor_brush_wipe", "zoom_through", "parchment_dip"],
)
def test_fix1_monotonic_non_repeating_frame_plan_and_duration_lock(trans_type: str) -> None:
    scene_n_frames = [120, 150, 90, 135]
    trans_between = [
        (trans_type, 12, 6),
        (trans_type, 15, 7),
        (trans_type, 10, 5),
    ]
    plan = compute_chunk_frame_plan(scene_n_frames, trans_between)

    total_emitted = 0
    for idx, fp in enumerate(plan):
        src_n = fp["src_n_frames"]
        in_tf = fp["in_tf"]
        out_tf = fp["out_tf"]
        start_body = fp["start_body_f"]
        end_body = fp["end_body_f"]
        tail_start = fp["tail_start_f"]

        in_indices = list(range(0, in_tf))
        body_indices = list(range(start_body, end_body))
        out_indices = list(range(tail_start, tail_start + out_tf))

        all_used = in_indices + body_indices + out_indices
        # Strictly monotonic, contiguous, non-repeating source frame indices covering [0 .. src_n - 1]
        assert all_used == list(range(src_n)), f"Scene {idx} ({trans_type}) non-monotonic: {all_used[:20]}"
        assert len(all_used) == len(set(all_used))

        # Emitted frames for this scene: incoming transition + body
        total_emitted += len(in_indices) + len(body_indices)

    expected_frames = sum(scene_n_frames)
    assert abs(total_emitted - expected_frames) <= 2
    assert total_emitted == expected_frames


# ---------------------------------------------------------------------------
# Gate 2: ink_draw_reveal stationary camera & <= 1.0 px edge alignment
# ---------------------------------------------------------------------------


def test_fix2_ink_draw_reveal_zero_ghosting_edge_alignment() -> None:
    w, h = 640, 360
    fps = 30
    dur_s = 5.0
    reveal_dur_s = 0.85
    scene = {
        "scene_id": "test_ink_reveal",
        "duration_s": dur_s,
        "layout_archetype": "full_bleed_diagram",
        "camera_preset": "slow_zoom_in",
        "entry_reveal": "ink_draw_reveal",
        "entry_reveal_duration_s": reveal_dur_s,
        "bg_image_ref": "mem://test_bg",
        "characters": [],
        "props": [],
        "effects": [],
    }

    # Verify camera stays completely stationary during 0.0s .. reveal_dur_s, then drifts
    cam_0 = _eval_cinematic_camera(0.0, dur_s, scene, 42, float(w), float(h))
    cam_mid_reveal = _eval_cinematic_camera(0.35 / dur_s, dur_s, scene, 42, float(w), float(h))
    cam_end_reveal = _eval_cinematic_camera(reveal_dur_s / dur_s, dur_s, scene, 42, float(w), float(h))
    cam_end_scene = _eval_cinematic_camera(1.0, dur_s, scene, 42, float(w), float(h))

    assert cam_0 == cam_mid_reveal == cam_end_reveal
    assert cam_end_scene[0] >= cam_0[0] + 0.025

    # Build a crisp high-contrast synthetic ink illustration
    bg = np.full((h, w, 4), (244, 239, 230, 255), dtype=np.uint8)
    cv2.rectangle(bg, (120, 80), (520, 280), (28, 24, 20, 255), 4)
    cv2.circle(bg, (320, 180), 65, (28, 24, 20, 255), 4)
    cv2.line(bg, (160, 240), (480, 120), (178, 56, 48, 255), 4)

    canvas = create_canvas(w, h, backend="skia")
    paper_tex = build_warm_paper_texture(w, h, seed=42)
    paper_bgr = build_parchment_grain_bgr(h, w, seed=42)
    registry = EffectRegistry().discover()
    parallax = ParallaxStack(overscan_scale=1.12)
    rgba_cache = {"mem://test_bg": bg}

    def render_at_t(t_s: float) -> np.ndarray:
        u = t_s / dur_s
        _render_scene_frame(
            canvas, scene, u, dur_s, 42, paper_tex, registry, parallax, rgba_cache, host_3a_rig=None
        )
        return cv2.cvtColor(canvas.to_numpy_rgba(), cv2.COLOR_RGBA2BGR)

    f0 = render_at_t(0.0)
    state = InkDrawRevealState.prepare(f0, duration_s=reveal_dur_s, seed=42, paper_bgr=paper_bgr)

    f_035_target = render_at_t(0.35)
    state.target_f = f_035_target.astype(np.float32)
    frame_035 = state.render_at_time(0.35)

    f_end_target = render_at_t(reveal_dur_s)
    state.target_f = f_end_target.astype(np.float32)
    frame_end = state.render_at_time(reveal_dur_s)

    e_035 = cv2.Canny(cv2.cvtColor(frame_035, cv2.COLOR_BGR2GRAY), 50, 150).astype(np.float32)
    e_end = cv2.Canny(cv2.cvtColor(frame_end, cv2.COLOR_BGR2GRAY), 50, 150).astype(np.float32)
    (dx, dy), response = cv2.phaseCorrelate(e_035, e_end)
    shift_px = float(np.hypot(dx, dy))
    assert shift_px <= 1.0, f"Ink reveal edge shift {shift_px:.3f}px > 1.0px (dx={dx:.3f}, dy={dy:.3f})"
    assert response > 0.25


# ---------------------------------------------------------------------------
# Gate 3: Animated end-card passes freeze detection & non-zero frame diff
# ---------------------------------------------------------------------------


def test_fix3_animated_end_card_no_freeze_and_nonzero_diff(tmp_path: Path) -> None:
    w, h, fps = 640, 360, 30
    dur_s = 2.4
    n_frames = int(round(dur_s * fps))
    scene = {
        "scene_id": "s41c_ch4_end_card",
        "duration_s": dur_s,
        "layout_archetype": "chapter_card_editorial",
        "visual_data": {"chapter_num": "INK & LOGIC", "title": "Why Planes Use Knots"},
        "characters": [],
        "props": [],
        "effects": [],
    }
    canvas = create_canvas(w, h, backend="skia")
    paper_tex = build_warm_paper_texture(w, h, seed=2026)
    registry = EffectRegistry().discover()
    parallax = ParallaxStack(overscan_scale=1.12)

    out_mp4 = tmp_path / "end_card.mp4"
    prev_arr: np.ndarray | None = None
    diffs: list[float] = []
    with FFmpegVideoPipe(out_mp4, width=w, height=h, fps=fps) as pipe:
        for f in range(n_frames):
            u = f / float(max(1, n_frames - 1))
            _render_scene_frame(
                canvas, scene, u, dur_s, 2026, paper_tex, registry, parallax, {}, host_3a_rig=None
            )
            arr = canvas.to_numpy_rgba().copy()
            if prev_arr is not None:
                diffs.append(float(np.mean(np.abs(arr.astype(np.float32) - prev_arr.astype(np.float32)))))
            prev_arr = arr
            pipe.write_frame(canvas.to_raw_rgba_bytes())

    assert min(diffs) > 0.0, f"Found identical consecutive end-card frames: min_diff={min(diffs)}"
    black_spans, freeze_spans = detect_black_and_freeze_frames(out_mp4, max_black_s=0.3, max_freeze_s=2.8)
    assert black_spans == []
    assert freeze_spans == []


# ---------------------------------------------------------------------------
# Gate 4: Skip fx_cam_ken_burns_drift when camera_preset is specified
# ---------------------------------------------------------------------------


def test_fix4_camera_preset_not_mutated_by_legacy_ken_burns_effect() -> None:
    w, h = 640, 360
    scene = {
        "scene_id": "s_cam_preset",
        "duration_s": 5.0,
        "layout_archetype": "full_bleed_diagram",
        "camera_preset": "slow_zoom_in",
        "characters": [],
        "props": [],
        "effects": [
            {
                "effect_id": "fx_cam_ken_burns_drift",
                "start_s": 0.0,
                "duration_s": 5.0,
                "params": {"zoom_start": 1.0, "zoom_end": 1.25, "pan_x_px": 95.0, "pan_y_px": 45.0},
            }
        ],
    }

    observed: dict[str, tuple[float, float, float]] = {}

    class RecordingParallaxStack(ParallaxStack):
        def render(self, canvas: Any, camera: CameraState, planes: Any, u: float) -> None:
            plane_map = {p.name: p for p in planes}
            for name in ("bg_paper", "distant_wash", "midground_props", "hero_actor", "foreground_vignette"):
                plane = plane_map.get(name)
                if plane is None:
                    continue
                plane.draw_fn(canvas, u)
                observed[name] = (camera.zoom, camera.pan_x_px, camera.pan_y_px)

    canvas = create_canvas(w, h, backend="skia")
    paper_tex = build_warm_paper_texture(w, h, seed=7)
    registry = EffectRegistry().discover()
    parallax = RecordingParallaxStack(overscan_scale=1.12)

    _render_scene_frame(
        canvas, scene, 0.5, 5.0, 7, paper_tex, registry, parallax, {}, host_3a_rig=None
    )

    assert observed["bg_paper"] == observed["distant_wash"] == observed["hero_actor"] == observed["foreground_vignette"]


# ---------------------------------------------------------------------------
# Gate 5: Slanted/curved page_curl geometry & alternating whip_pan directions
# ---------------------------------------------------------------------------


def test_fix5_page_curl_slanted_fold_and_whip_pan_direction_variety() -> None:
    h, w = 360, 640
    # Frame A: solid blue; Frame B: solid red (distinct channels for exact fold edge detection)
    fa = np.zeros((h, w, 3), dtype=np.uint8)
    fa[:, :, 0] = 220
    fb = np.zeros((h, w, 3), dtype=np.uint8)
    fb[:, :, 2] = 220

    mid = page_curl(fa, fb, 0.5)
    # Find fold x-position where red channel overtakes blue channel at top, middle, and bottom rows
    def fold_x_at_row(y: int) -> int:
        row = mid[y]
        red_gt_blue = np.where(row[:, 2].astype(np.int16) > row[:, 0].astype(np.int16))[0]
        assert len(red_gt_blue) > 0
        return int(red_gt_blue[0])

    x_top = fold_x_at_row(int(h * 0.1))
    x_mid = fold_x_at_row(int(h * 0.5))
    x_bot = fold_x_at_row(int(h * 0.9))
    assert abs(x_top - x_bot) >= int(w * 0.10), (
        f"page_curl fold appears flat vertical (x_top={x_top}, x_mid={x_mid}, x_bot={x_bot})"
    )

    # Whip-pan direction alternation across 6 sequential seeds
    dirs = [select_whip_pan_direction(2026 + i) for i in range(6)]
    assert len(set(dirs)) >= 3, f"Expected >= 3 distinct whip_pan directions, got {dirs}"


# ---------------------------------------------------------------------------
# Gate 6: Authoritative script-to-Whisper SRT alignment & QC gate
# ---------------------------------------------------------------------------


def test_fix6_whisper_mishearing_alignment_and_srt_qc_gate(tmp_path: Path) -> None:
    script_text = (
        "Airspeed uses a pitot tube, measured knot by knot. "
        "The name knot stuck even mid-flight."
    )
    script_words = script_text.split()
    whisper_words = [
        WordTiming("w0", "Airspeed", 0.0, 0.4),
        WordTiming("w1", "uses", 0.4, 0.7),
        WordTiming("w2", "a", 0.7, 0.8),
        WordTiming("w3", "pedo", 0.8, 1.1),
        WordTiming("w4", "tube,", 1.1, 1.5),
        WordTiming("w5", "measured", 1.5, 1.9),
        WordTiming("w6", "Not", 1.9, 2.2),
        WordTiming("w7", "by", 2.2, 2.4),
        WordTiming("w8", "not.", 2.4, 2.7),
        WordTiming("w9", "The", 2.8, 3.0),
        WordTiming("w10", "name", 3.0, 3.3),
        WordTiming("w11", "not", 3.3, 3.6),
        WordTiming("w12", "stuck", 3.6, 3.9),
        WordTiming("w13", "even", 3.9, 4.2),
        WordTiming("w14", "made", 4.2, 4.5),
        WordTiming("w15", "flight.", 4.5, 4.9),
    ]

    aligned = align_script_words_to_whisper_timings(script_words, whisper_words)
    assert [w.word for w in aligned] == script_words
    for a, b in zip(aligned, aligned[1:]):
        assert a.start_s <= b.start_s

    clean_srt = tmp_path / "clean.srt"
    emit_srt(aligned, clean_srt)
    clean_violations = check_srt_quality(
        clean_srt,
        required_terms=("pitot tube", "knot by knot"),
        forbidden_phrases=DEFAULT_FORBIDDEN_SRT_PHRASES,
    )
    assert clean_violations == []

    # Verify gate catches raw Whisper mishearings
    bad_srt = tmp_path / "bad.srt"
    emit_srt(whisper_words, bad_srt)
    bad_violations = check_srt_quality(
        bad_srt,
        required_terms=("pitot tube", "knot by knot"),
        forbidden_phrases=DEFAULT_FORBIDDEN_SRT_PHRASES,
    )
    assert len(bad_violations) >= 4
    joined = "\n".join(bad_violations).lower()
    for bad in ("pedo tube", "not by not", "name not stuck", "made flight"):
        assert bad in joined

    # Verify evaluate_post_render_quality integrates SRT check
    dummy_mp4 = tmp_path / "dummy.mp4"
    dummy_mp4.write_bytes(b"\x00" * 1024)
    manifest: dict[str, Any] = {
        "episode_meta": {"target_resolution": [1920, 1080]},
        "policy_firewall": {"max_static_hold_s": 5.0},
        "chunks": [
            {
                "scenes": [
                    {
                        "scene_id": "s01",
                        "duration_s": 5.0,
                        "narration": {"text": script_text},
                        "transition_out": {"type": "hard_cut"},
                    }
                ]
            }
        ],
    }
    res_good = evaluate_post_render_quality(dummy_mp4, manifest, 5.0, srt_path=clean_srt)
    assert res_good.passed is True
    res_bad = evaluate_post_render_quality(dummy_mp4, manifest, 5.0, srt_path=bad_srt)
    assert res_bad.passed is False
    assert any("srt_forbidden_mishearing" in v for v in res_bad.violations)
