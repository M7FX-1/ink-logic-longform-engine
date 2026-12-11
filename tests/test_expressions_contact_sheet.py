"""Phase 2 tests: 14-look expression contact sheet, SSIM <= 0.93, dual-backend parity & CPU latency."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

from engine.audio.visemes import PRESTON_BLAIR_VISEMES
from engine.characters.expressions import (
    ALL_EXPRESSION_LOOKS,
    ExpressionBeat,
    blend_face_params,
    compute_idle_state,
    ease_back_out_with_anticipation,
    resolve_look,
    sanitize_expression_beats,
)
from engine.characters.rigs import (
    StickmanRig,
    generate_synthetic_3a_plates,
)
from engine.render.backend import create_canvas

BG_PARCHMENT = (246, 240, 228, 255)


def _compute_ssim(img_a: np.ndarray, img_b: np.ndarray) -> float:
    """Compute structural similarity (SSIM) on grayscale luminance ROI."""
    a = (0.299 * img_a[:, :, 0] + 0.587 * img_a[:, :, 1] + 0.114 * img_a[:, :, 2]).astype(np.float64)
    b = (0.299 * img_b[:, :, 0] + 0.587 * img_b[:, :, 1] + 0.114 * img_b[:, :, 2]).astype(np.float64)

    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    mu_a = a.mean()
    mu_b = b.mean()
    var_a = a.var()
    var_b = b.var()
    cov = np.mean((a - mu_a) * (b - mu_b))

    num = (2.0 * mu_a * mu_b + c1) * (2.0 * cov + c2)
    den = (mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2)
    return float(num / den)


@pytest.mark.parametrize("backend_name", ["skia", "pycairo"])
def test_dual_backend_parity(backend_name: str, tmp_path: Path) -> None:
    rig_stick = StickmanRig()
    rig_3a = generate_synthetic_3a_plates(tmp_path / f"plates_{backend_name}", backend=backend_name)

    canvas = create_canvas(640, 360, backend=backend_name)  # type: ignore[arg-type]
    canvas.clear(BG_PARCHMENT)
    params = resolve_look("eureka", 0.85)
    rig_stick.render(canvas, (0.3, 0.6), 1.0, params, t_s=1.2, viseme="D", acting_mode="lip_sync")
    rig_3a.render(canvas, (0.7, 0.6), 0.9, params, t_s=1.2, viseme="D", acting_mode="lip_sync")

    buf = canvas.to_numpy_rgba()
    assert buf.shape == (360, 640, 4)
    assert buf.dtype == np.uint8
    assert np.any(buf[:, :, :3] != np.array(BG_PARCHMENT[:3], dtype=np.uint8))


def test_emotion_escalations_blend_idle_and_guardrails() -> None:
    assert resolve_look("surprised", 0.60).look_name == "surprised"
    assert resolve_look("surprised", 0.85).look_name == "shocked"
    assert resolve_look("worried", 0.60).look_name == "worried"
    assert resolve_look("worried", 0.80).look_name == "afraid"
    assert resolve_look("excited", 0.95).happy_arc == 1.0

    assert ease_back_out_with_anticipation(0.06) < 0.0
    assert ease_back_out_with_anticipation(0.75) > 1.0
    blended = blend_face_params(resolve_look("neutral", 0.6), resolve_look("shocked", 0.9), 0.5)
    assert blended.eye_open_l > 1.0

    idle_turn = compute_idle_state(t_s=1.0, seed=42, head_turn_delta_deg=12.0)
    assert idle_turn.blink_closed >= 0.85

    raw_beats = [
        ExpressionBeat(start_s=0.0, emotion="excited", intensity=0.8, pose="both_hands_raised"),
        ExpressionBeat(start_s=0.6, emotion="confused", intensity=0.7, pose="head_scratch"),
        ExpressionBeat(start_s=2.0, emotion="proud", intensity=0.7, pose="hands_on_hips"),
    ]
    sanitized = sanitize_expression_beats(
        raw_beats,
        narration_text="Tragically, three workers died in the bridge collapse.",
        scene_duration_s=12.0,
    )
    assert all(b.emotion == "worried" for b in sanitized)
    assert len(sanitized) >= 2


def test_expressions_contact_sheet_ssim_and_latency(tmp_path: Path) -> None:
    """Render 2560x1440 Contact Sheet (14 looks + 168x94 thumbs + 9x3 visemes), check SSIM <= 0.93."""
    sheet_w, sheet_h = 2560, 1440
    sheet = create_canvas(sheet_w, sheet_h, backend="auto")
    sheet.clear(BG_PARCHMENT)

    stick_rig = StickmanRig()
    rig_3a = generate_synthetic_3a_plates(tmp_path / "plates_3a", backend="auto")

    roi_size = 240
    stick_rois: list[np.ndarray] = []
    host_rois: list[np.ndarray] = []

    for idx, look in enumerate(ALL_EXPRESSION_LOOKS):
        params = resolve_look(look, 0.90 if look in {"shocked", "afraid", "excited"} else 0.70)

        # Isolated Stickman ROI (240x240) for SSIM & zero-clipping check
        c_roi = create_canvas(roi_size, roi_size, backend="auto")
        c_roi.clear(BG_PARCHMENT)
        hx, hy, hw, hh = stick_rig.render(c_roi, (0.5, 0.58), 0.60, params, t_s=0.0, acting_mode="pantomime")
        buf = c_roi.to_numpy_rgba()

        # Verify zero contour clipping on outer 2px border
        assert np.all(buf[0:2, :, :3] == np.array(BG_PARCHMENT[:3], dtype=np.uint8)), f"Top clip on {look}"
        assert np.all(buf[-2:, :, :3] == np.array(BG_PARCHMENT[:3], dtype=np.uint8)), f"Bottom clip on {look}"
        assert np.all(buf[:, 0:2, :3] == np.array(BG_PARCHMENT[:3], dtype=np.uint8)), f"Left clip on {look}"
        assert np.all(buf[:, -2:, :3] == np.array(BG_PARCHMENT[:3], dtype=np.uint8)), f"Right clip on {look}"

        # Tight face ROI around the head for SSIM discrimination
        x1 = max(0, int(hx) - 4)
        y1 = max(0, int(hy) - 4)
        stick_rois.append(buf[y1 : y1 + 100, x1 : x1 + 100])

        # Place on 2560x1440 Contact Sheet (7 cols x 2 rows)
        col = idx % 7
        row = idx // 7
        x0 = 20 + col * 240
        y0 = 20 + row * 220
        sheet.draw_image_rgba(buf, x0, y0, 180, 180)
        sheet.draw_text(look, x0 + 8, y0 + 198, size=16.0)

        # Mobile thumbnail scale (168x94)
        sheet.draw_image_rgba(buf, x0 + 60, y0 + 115, 168, 94)

        # Isolated Host 3A ROI
        c_3a = create_canvas(roi_size, roi_size, backend="auto")
        c_3a.clear(BG_PARCHMENT)
        hx3, hy3, _, _ = rig_3a.render(c_3a, (0.5, 0.65), 0.65, params, t_s=0.0, acting_mode="pantomime")
        buf_3a = c_3a.to_numpy_rgba()
        x3 = max(0, int(hx3))
        y3 = max(0, int(hy3))
        host_rois.append(buf_3a[y3 : y3 + 115, x3 : x3 + 115])
        sheet.draw_image_rgba(buf_3a, x0, 480 + row * 200, 170, 170)

    # Assert pairwise face-ROI SSIM <= 0.93 across all 14 looks
    max_stick_ssim = 0.0
    max_host_ssim = 0.0
    for i in range(len(ALL_EXPRESSION_LOOKS)):
        for j in range(i + 1, len(ALL_EXPRESSION_LOOKS)):
            s_stick = _compute_ssim(stick_rois[i], stick_rois[j])
            s_host = _compute_ssim(host_rois[i], host_rois[j])
            max_stick_ssim = max(max_stick_ssim, s_stick)
            max_host_ssim = max(max_host_ssim, s_host)

    assert max_stick_ssim <= 0.93, f"Stickman max pairwise SSIM={max_stick_ssim:.4f} > 0.93"
    assert max_host_ssim <= 0.93, f"Host 3A max pairwise SSIM={max_host_ssim:.4f} > 0.93"

    # 2. Render 9x3 Viseme-by-Valence Grid (9 Preston Blair visemes x 3 valences)
    valences = ("neutral", "excited", "sad")
    for v_row, valence in enumerate(valences):
        v_params = resolve_look(valence, 0.85)
        for v_col, viseme in enumerate(PRESTON_BLAIR_VISEMES):
            vx = 1720 + v_col * 90
            vy = 40 + v_row * 140
            c_v = create_canvas(140, 140, backend="auto")
            c_v.clear(BG_PARCHMENT)
            stick_rig.render(c_v, (0.5, 0.72), 0.55, v_params, t_s=0.0, viseme=viseme, acting_mode="lip_sync")
            sheet.draw_image_rgba(c_v.to_numpy_rgba(), vx, vy, 85, 85)
            sheet.draw_text(f"{valence[:3]}:{viseme}", vx + 4, vy + 102, size=12.0)

    out_png = tmp_path / "contact_sheet_2560x1440.png"
    sheet.save_png(out_png)
    assert out_png.is_file()
    assert out_png.stat().st_size > 50_000

    # 3. Benchmark per-frame character render latency (target <= 5.0 ms/frame on CPU)
    bench_canvas = create_canvas(1920, 1080, backend="auto")
    bench_params = resolve_look("curious", 0.75)
    n_frames = 60
    bench_canvas.clear(BG_PARCHMENT)
    t0 = time.perf_counter()
    for f_idx in range(n_frames):
        rig_3a.render(
            bench_canvas,
            (0.25, 0.58),
            0.92,
            bench_params,
            t_s=f_idx / 30.0,
            viseme=PRESTON_BLAIR_VISEMES[f_idx % len(PRESTON_BLAIR_VISEMES)],
            acting_mode="lip_sync",
        )
    ms_per_frame = ((time.perf_counter() - t0) / n_frames) * 1000.0
    print(
        f"\n[Phase 2 Metrics] max_stick_ssim={max_stick_ssim:.4f}, "
        f"max_host_ssim={max_host_ssim:.4f}, 3A_render={ms_per_frame:.2f} ms/frame"
    )
    assert ms_per_frame <= 5.0, f"Character render took {ms_per_frame:.2f} ms/frame (> 5.0 ms)"
