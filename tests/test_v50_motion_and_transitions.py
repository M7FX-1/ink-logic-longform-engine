"""Automated regression gates for v5.0 Motion, 2.5D Parallax, Cinema Transitions & Synced SFX."""

from __future__ import annotations

import subprocess
import wave
from pathlib import Path

import cv2
import numpy as np

from engine.audio.mixer import master_audio_mix
from engine.audio.sfx_synth import build_transition_sfx_events
from engine.audio.visemes import WordTiming
from engine.effects.registry import EffectRegistry
from engine.pipeline.render_chunk import (
    _prescale_bg_if_oversized,
    _render_scene_frame,
    compute_parallax_layer_transform,
)
from engine.audio.qc import measure_ebur128
from engine.render.backend import create_canvas
from engine.scene.primitives import CameraState, ParallaxStack, build_warm_paper_texture
from engine.transitions.effects import (
    build_watercolor_brush_field,
    foreground_wipe,
    page_curl,
    watercolor_brush_wipe,
    whip_pan,
    zoom_through,
)


def test_25d_parallax_depth_divergence() -> None:
    """Foreground layer displacement > midground > background under identical camera pan,
    and behind_foreground callout pixels are occluded by opaque foreground alpha."""
    w, h = 640, 360
    cam = CameraState(zoom=1.08, pan_x_px=60.0, pan_y_px=20.0)

    dx_bg, dy_bg, _, _ = compute_parallax_layer_transform(cam, 0.25, "none", 1.0, float(w), float(h), is_bg=True)
    dx_mid, dy_mid, _, _ = compute_parallax_layer_transform(cam, 0.65, "none", 1.0, float(w), float(h), is_bg=False)
    dx_fg, dy_fg, _, _ = compute_parallax_layer_transform(cam, 1.20, "none", 1.0, float(w), float(h), is_bg=False)

    assert abs(dx_fg) > abs(dx_mid) > abs(dx_bg), f"Expected |fg|>|mid|>|bg|, got {dx_fg}, {dx_mid}, {dx_bg}"
    assert abs(dy_fg) > abs(dy_mid) > abs(dy_bg), f"Expected |fg|>|mid|>|bg|, got {dy_fg}, {dy_mid}, {dy_bg}"

    # Full render test: Foreground Text Sandwich occlusion
    # Background: solid warm parchment; Foreground: opaque bright green vertical pillar over the callout zone
    bg_rgba = np.full((h, w, 4), (244, 239, 230, 255), dtype=np.uint8)
    fg_rgba = np.zeros((h, w, 4), dtype=np.uint8)
    # Place an opaque crimson-free green band over the lower-left callout region (x=120..220, y=0..h)
    fg_rgba[:, 120:220, :] = (40, 180, 60, 255)

    scene = {
        "scene_id": "test_sandwich",
        "duration_s": 4.0,
        "layout_archetype": "full_bleed_diagram",
        "camera_preset": "slow_zoom_in",
        "callout_z_order": "behind_foreground",
        "burn_in_callout": {"enabled": True, "text": "SANDWICH TEST CALLOUT"},
        "parallax_layers": [
            {"layer_id": "bg", "role": "bg", "image_ref": "mem://bg", "depth_z": 0.2, "motion_preset": "none"},
            {"layer_id": "fg", "role": "fg", "image_ref": "mem://fg", "depth_z": 1.15, "motion_preset": "none"},
        ],
        "characters": [],
        "props": [],
        "effects": [],
    }
    rgba_cache = {"mem://bg": bg_rgba, "mem://fg": fg_rgba}
    canvas = create_canvas(w, h, backend="skia")
    paper_tex = build_warm_paper_texture(w, h, seed=11)
    registry = EffectRegistry().discover()
    parallax = ParallaxStack(overscan_scale=1.12)

    # Render with behind_foreground
    _render_scene_frame(canvas, scene, 0.0, 4.0, 11, paper_tex, registry, parallax, rgba_cache, host_3a_rig=None)
    behind_img = canvas.to_numpy_rgba().copy()

    # Render with above_all for contrast
    scene_above = dict(scene, callout_z_order="above_all")
    _render_scene_frame(canvas, scene_above, 0.0, 4.0, 11, paper_tex, registry, parallax, rgba_cache, host_3a_rig=None)
    above_img = canvas.to_numpy_rgba().copy()

    # In the callout vertical band (y=120..200 at 360p -> ry = min(814, 360-260)=100..166) inside the green pillar (x=140..200):
    # behind_foreground MUST show the opaque green foreground pillar (G > R + 60), whereas above_all shows the warm parchment callout card.
    patch_behind = behind_img[115:155, 140:200, :3].astype(np.float32)
    patch_above = above_img[115:155, 140:200, :3].astype(np.float32)
    assert float(np.mean(patch_behind[:, :, 1] - patch_behind[:, :, 0])) > 80.0, "Foreground cutout did not occlude callout"
    assert float(np.mean(np.abs(patch_behind - patch_above))) > 40.0, "behind_foreground and above_all rendered identically"


def test_page_curl_curved_reverse_fold() -> None:
    """At u=0.5, page_curl renders curved back-of-page pixels (non-linear fold x across y,
    distinguishable from a flat linear wipe) and cast shadow on frame_b."""
    w, h = 640, 360
    # Distinct solid colors so flat A (deep navy BGR), flat B (light sky BGR), and warm-parchment reverse curl are unmistakable
    frame_a = np.full((h, w, 3), (120, 40, 30), dtype=np.uint8)
    frame_b = np.full((h, w, 3), (220, 210, 195), dtype=np.uint8)

    mid = page_curl(frame_a, frame_b, 0.5)

    # Locate the exact fold seam (sharpest downward luminance drop from bright warm-parchment curl into cast shadow on frame_b)
    gray_mid = np.mean(mid.astype(np.float32), axis=2)
    fold_xs = []
    for y in (20, h // 2, h - 21):
        row_slice = gray_mid[y, w // 4 : (3 * w) // 4]
        seam_x = int(np.argmin(np.diff(row_slice)) + w // 4)
        fold_xs.append(seam_x)

    # Non-linear curve: midpoint x deviates from linear interpolation between top and bottom (due to cylindrical bow)
    lin_mid = 0.5 * (fold_xs[0] + fold_xs[2])
    bow_dev = abs(fold_xs[1] - lin_mid)
    assert fold_xs[0] != fold_xs[2], f"Expected slanted fold, got {fold_xs}"
    assert bow_dev >= 4.0, f"Expected curved non-linear fold bow >= 4px, got {bow_dev:.2f}px ({fold_xs})"

    # Verify warm-parchment reverse-of-page pixels exist to the left of the fold (brighter than dark frame_a)
    mid_y = h // 2
    fold_mid = fold_xs[1]
    curl_strip = mid[mid_y - 10 : mid_y + 10, max(0, fold_mid - 45) : max(1, fold_mid - 8)]
    luma_curl = float(np.mean(curl_strip))
    luma_a = float(np.mean(frame_a))
    assert luma_curl > luma_a + 65.0, f"Expected bright warm-parchment reverse fold, got curl={luma_curl:.1f} vs A={luma_a:.1f}"

    # Verify cast shadow on frame_b side (just right of fold is darker than far right of frame_b)
    shadow_strip = mid[mid_y - 10 : mid_y + 10, min(w - 20, fold_mid + 4) : min(w - 2, fold_mid + 18)]
    far_b_strip = mid[mid_y - 10 : mid_y + 10, w - 40 : w - 10]
    assert float(np.mean(shadow_strip)) < float(np.mean(far_b_strip)) - 15.0, "Missing cast shadow on frame_b"


def test_watercolor_brush_no_horizontal_banding() -> None:
    """Row-to-row derivative of build_watercolor_brush_field has zero periodic 9-band step spikes."""
    h, w = 540, 960
    field = build_watercolor_brush_field(h, w, seed=2026, direction="diagonal")
    row_means = np.mean(field, axis=1)
    dy = np.abs(np.diff(row_means))

    # Old 9-band code created massive step spikes (~0.08-0.25) every h/9 = 60 rows.
    # Continuous spline + fine bristles must have very small smooth row-to-row derivative everywhere.
    max_step = float(np.max(dy))
    assert max_step < 0.015, f"Detected horizontal band step spike in brush field: max |d(row_mean)/dy| = {max_step:.4f}"

    # Also verify watercolor_brush_wipe renders wet-pigment rim cleanly without crashing
    fa = np.full((180, 320, 3), (235, 240, 245), dtype=np.uint8)
    fb = np.full((180, 320, 3), (225, 235, 240), dtype=np.uint8)
    mid = watercolor_brush_wipe(fa, fb, 0.5, seed=2026)
    # Wet pigment rim (#3A2E25) darkens the advancing front below both light inputs
    assert float(np.min(mid)) < 200.0


def test_zoom_through_radial_blur() -> None:
    """Corner sharpness drops significantly more than center sharpness at u = 0.5."""
    w, h = 640, 360
    # Build a uniform high-frequency checkerboard across the entire frame so both center and corners start equally sharp
    yy, xx = np.mgrid[0:h, 0:w]
    checker = (((xx // 8) + (yy // 8)) % 2 * 200 + 25).astype(np.uint8)
    frame_a = np.stack([checker, checker, checker], axis=2)
    frame_b = frame_a.copy()

    mid = zoom_through(frame_a, frame_b, 0.5)
    gray = cv2.cvtColor(mid, cv2.COLOR_BGR2GRAY)

    # Measure sharpness via Laplacian variance in center box vs 4 corner boxes
    ch, cw = h // 4, w // 4
    center = gray[h // 2 - ch // 2 : h // 2 + ch // 2, w // 2 - cw // 2 : w // 2 + cw // 2]
    corners = [
        gray[0:ch, 0:cw],
        gray[0:ch, w - cw : w],
        gray[h - ch : h, 0:cw],
        gray[h - ch : h, w - cw : w],
    ]
    center_sharp = float(cv2.Laplacian(center, cv2.CV_64F).var())
    corner_sharp = float(np.mean([cv2.Laplacian(c, cv2.CV_64F).var() for c in corners]))

    assert center_sharp > corner_sharp * 2.0, (
        f"Expected radial blur to keep center much sharper than corners: center={center_sharp:.1f}, corners={corner_sharp:.1f}"
    )


def test_transition_sfx_audio_energy_and_loudness(tmp_path: Path) -> None:
    """Mixed master audio contains measurable SFX impulse energy at transition timestamps
    while passing -14.0 +- 1.0 LUFS and <= -1.0 dBTP."""
    sr = 24000
    dur_s = 12.0
    n = int(sr * dur_s)
    t = np.arange(n, dtype=np.float32) / float(sr)

    # Speech-like modulated narration with quiet gaps at t=4.0s and t=8.0s where transitions occur
    narration = np.zeros(n, dtype=np.float32)
    for seg_s, seg_e in ((0.4, 3.4), (4.6, 7.4), (8.6, 11.4)):
        i0, i1 = int(seg_s * sr), int(seg_e * sr)
        tt = t[i0:i1]
        env = 0.5 + 0.5 * np.sin(2.0 * np.pi * 3.5 * tt)
        narration[i0:i1] = 0.25 * env * (np.sin(2.0 * np.pi * 175.0 * tt) + 0.4 * np.sin(2.0 * np.pi * 350.0 * tt))

    voice_wav = tmp_path / "voice.wav"
    pcm = np.clip(narration * 32767.0, -32767, 32767).astype(np.int16)
    with wave.open(str(voice_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    scenes = [
        {"scene_id": "s1", "_start_s": 0.0, "_end_s": 4.0, "duration_s": 4.0, "entry_reveal": "ink_draw_reveal", "transition_out": {"type": "page_curl", "duration_ms": 450}},
        {"scene_id": "s2", "_start_s": 4.0, "_end_s": 8.0, "duration_s": 4.0, "entry_reveal": "none", "transition_out": {"type": "whip_pan", "duration_ms": 280}},
        {"scene_id": "s3", "_start_s": 8.0, "_end_s": 12.0, "duration_s": 4.0, "entry_reveal": "none", "transition_out": {"type": "hard_cut", "duration_ms": 0}},
    ]
    sfx_events = build_transition_sfx_events(scenes, tmp_path / "sfx", seed=2026)
    assert len(sfx_events) == 3

    words = [WordTiming(id="w0", word="hello", start_s=0.5, end_s=3.3)]
    out_with_sfx = tmp_path / "master_with_sfx.m4a"
    out_no_sfx = tmp_path / "master_no_sfx.m4a"
    master_audio_mix(voice_wav, out_with_sfx, words, duration_s=dur_s, sfx_events=sfx_events)
    master_audio_mix(voice_wav, out_no_sfx, words, duration_s=dur_s, sfx_events=())

    # 1. Verify EBU R128 loudness & true peak compliance
    lufs, tp = measure_ebur128(out_with_sfx)
    assert abs(lufs - (-14.0)) <= 1.0, f"Integrated loudness out of spec: {lufs:.2f} LUFS"
    assert tp <= -1.0, f"True peak out of spec: {tp:.2f} dBTP"

    # 2. Decode both tracks and verify measurable SFX impulse energy around transition timestamps (t=4.0s and t=8.0s)
    def _decode_mono(m4a_path: Path) -> np.ndarray:
        wav_p = m4a_path.with_suffix(".decoded.wav")
        subprocess.run(
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(m4a_path), "-ac", "1", "-ar", "48000", str(wav_p)],
            check=True,
            capture_output=True,
        )
        with wave.open(str(wav_p), "rb") as wf:
            return np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0

    sig_sfx = _decode_mono(out_with_sfx)
    sig_dry = _decode_mono(out_no_sfx)

    # Check transition window around t=3.75..4.35s (page_curl) and t=7.80..8.25s (whip_pan)
    for t0_s, t1_s in ((3.75, 4.35), (7.80, 8.25)):
        i0, i1 = int(t0_s * 48000), int(t1_s * 48000)
        rms_sfx = float(np.sqrt(np.mean(sig_sfx[i0:i1] ** 2)))
        rms_dry = float(np.sqrt(np.mean(sig_dry[i0:i1] ** 2)))
        assert rms_sfx > rms_dry + 0.005, f"Expected measurable SFX energy at {t0_s}-{t1_s}s: sfx={rms_sfx:.5f}, dry={rms_dry:.5f}"


def test_foreground_wipe_and_prescale_helpers() -> None:
    """Verify new foreground_wipe transition and oversized BG prescaling optimization."""
    fa = np.full((180, 320, 3), (40, 60, 120), dtype=np.uint8)
    fb = np.full((180, 320, 3), (200, 210, 220), dtype=np.uint8)
    mid = foreground_wipe(fa, fb, 0.5, direction="left", seed=7)
    assert mid.shape == fa.shape
    assert float(np.mean(np.abs(mid.astype(np.float32) - fa.astype(np.float32)))) > 20.0
    assert float(np.mean(np.abs(mid.astype(np.float32) - fb.astype(np.float32)))) > 20.0

    # Verify whip_pan spring settle finishes cleanly at frame_b
    wp_end = whip_pan(fa, fb, 1.0, direction="left")
    assert np.array_equal(wp_end, fb)

    # Verify oversized 4K texture is prescaled to <= ceil(1920*1.16) x ceil(1080*1.16)
    big = np.zeros((2160, 3840, 4), dtype=np.uint8)
    scaled = _prescale_bg_if_oversized(big, 1920, 1080)
    assert scaled.shape[1] <= 2228 and scaled.shape[0] <= 1253
