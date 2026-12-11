"""Headless CPU Transition Backends: concat -c copy, xfade, maskedmerge, OpenCV slices."""

from __future__ import annotations

import math
import subprocess
import tempfile
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from engine.render.pipe import FFmpegVideoPipe
from engine.transitions.rules import TransitionRule

_PAPER_BG_BGR = np.array([228, 240, 246], dtype=np.uint8)  # Warm parchment in BGR


def _probe_stream_info(video_path: Path) -> tuple[int, int, int, float]:
    """Return (width, height, nb_frames, duration_s) using ffprobe."""
    import json

    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_packets",
            "-show_entries",
            "stream=width,height,nb_read_packets,duration",
            "-of",
            "json",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    streams = json.loads(proc.stdout).get("streams", [])
    if not streams:
        raise RuntimeError(f"No video stream in {video_path}")
    s = streams[0]
    w = int(s["width"])
    h = int(s["height"])
    nb = int(s.get("nb_read_packets") or 0)
    dur = float(s.get("duration") or 0.0)
    return w, h, nb, dur


def concat_copy(segment_paths: Sequence[Path], output_path: Path) -> Path:
    """Lossless stream-copy concatenation via ffmpeg -f concat -c copy."""
    if not segment_paths:
        raise ValueError("concat_copy requires at least one segment")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if len(segment_paths) == 1:
        import shutil

        shutil.copy2(segment_paths[0], output_path)
        return output_path

    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as tf:
        list_path = Path(tf.name)
        for seg in segment_paths:
            escaped = str(Path(seg).resolve()).replace("'", "'\\''")
            tf.write(f"file '{escaped}'\n")
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(list_path),
                "-c",
                "copy",
                str(output_path),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=120,
        )
    finally:
        list_path.unlink(missing_ok=True)
    return output_path


def _read_tail_frames_bgr(video_path: Path, count: int) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start_idx = max(0, total - count)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_idx)
    frames: list[np.ndarray] = []
    while len(frames) < count:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    if not frames:
        raise RuntimeError(f"Could not read frames from {video_path}")
    while len(frames) < count:
        frames.append(frames[-1].copy())
    return frames[-count:]


def _read_head_frames_bgr(video_path: Path, count: int) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    frames: list[np.ndarray] = []
    while len(frames) < count:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    if not frames:
        raise RuntimeError(f"Could not read frames from {video_path}")
    while len(frames) < count:
        frames.append(frames[-1].copy())
    return frames[:count]


def render_xfade_slice(
    clip_a: Path,
    clip_b: Path,
    duration_ms: int,
    output_path: Path,
    fps: int = 30,
) -> Path:
    """Render an FFmpeg cross_dissolve slice from tail of clip_a to head of clip_b."""
    _, _, _, dur_a = _probe_stream_info(clip_a)
    n_frames = max(2, int(round((duration_ms / 1000.0) * fps)))
    dur_s = n_frames / float(fps)
    offset_a = max(0.0, dur_a - dur_s)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{offset_a:.4f}",
            "-t",
            f"{dur_s:.4f}",
            "-i",
            str(clip_a),
            "-t",
            f"{dur_s:.4f}",
            "-i",
            str(clip_b),
            "-filter_complex",
            (
                f"[0:v]setpts=PTS-STARTPTS[v0];[1:v]setpts=PTS-STARTPTS[v1];"
                f"[v0][v1]blend=all_expr='A*(1-min(1,T/{dur_s:.4f}))+B*(min(1,T/{dur_s:.4f}))',"
                f"format=yuv420p[v]"
            ),
            "-map",
            "[v]",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "20",
            "-g",
            str(fps * 2),
            "-keyint_min",
            str(fps * 2),
            "-sc_threshold",
            "0",
            "-video_track_timescale",
            "15360",
            "-an",
            str(output_path),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    return output_path


def render_ink_wipe_maskedmerge(
    clip_a: Path,
    clip_b: Path,
    duration_ms: int,
    output_path: Path,
    fps: int = 30,
) -> Path:
    """Render an organic ink-wipe transition using FFmpeg maskedmerge."""
    w, h, _, dur_a = _probe_stream_info(clip_a)
    n_frames = max(2, int(round((duration_ms / 1000.0) * fps)))
    dur_s = n_frames / float(fps)
    offset_a = max(0.0, dur_a - dur_s)

    # Build a deterministic organic feathered ink-wipe mask video in temp dir
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmpdir:
        mask_mp4 = Path(tmpdir) / "ink_mask.mp4"
        y_grid = np.linspace(0.0, math.pi * 6.0, h, dtype=np.float32)[:, None]
        wave = (np.sin(y_grid) * 0.06 + np.cos(y_grid * 2.3) * 0.03)
        x_norm = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
        with FFmpegVideoPipe(mask_mp4, width=w, height=h, fps=fps, crf=12, preset="ultrafast") as pipe:
            rgba = np.empty((h, w, 4), dtype=np.uint8)
            rgba[:, :, 3] = 255
            for i in range(n_frames):
                prog = (i + 1) / float(n_frames)
                edge = prog * 1.16 - 0.08 + wave
                alpha = np.clip((edge - x_norm) / 0.12 + 0.5, 0.0, 1.0)
                gray = np.round(alpha * 255.0).astype(np.uint8)
                rgba[:, :, 0] = gray
                rgba[:, :, 1] = gray
                rgba[:, :, 2] = gray
                pipe.write_frame(memoryview(rgba).cast("B"))

        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                f"{offset_a:.4f}",
                "-t",
                f"{dur_s:.4f}",
                "-i",
                str(clip_a),
                "-t",
                f"{dur_s:.4f}",
                "-i",
                str(clip_b),
                "-i",
                str(mask_mp4),
                "-filter_complex",
                "[0:v]setpts=PTS-STARTPTS[v0];[1:v]setpts=PTS-STARTPTS[v1];[2:v]setpts=PTS-STARTPTS[m];[v0][v1][m]maskedmerge,format=yuv420p[v]",
                "-map",
                "[v]",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "20",
                "-g",
                str(fps * 2),
                "-keyint_min",
                str(fps * 2),
                "-sc_threshold",
                "0",
                "-video_track_timescale",
                "15360",
                "-an",
                str(output_path),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
    return output_path


def render_opencv_slice(
    clip_a: Path,
    clip_b: Path,
    transition_type: str,
    duration_ms: int,
    output_path: Path,
    fps: int = 30,
) -> Path:
    """Render zoom_through, whip_pan, page_turn, or fade_to_paper via OpenCV/NumPy slice."""
    w, h, _, _ = _probe_stream_info(clip_a)
    n_frames = max(2, int(round((duration_ms / 1000.0) * fps)))
    frames_a = _read_tail_frames_bgr(clip_a, n_frames)
    frames_b = _read_head_frames_bgr(clip_b, n_frames)

    paper_bgr = np.broadcast_to(_PAPER_BG_BGR, (h, w, 3)).copy()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with FFmpegVideoPipe(output_path, width=w, height=h, fps=fps) as pipe:
        rgba = np.empty((h, w, 4), dtype=np.uint8)
        rgba[:, :, 3] = 255
        for i in range(n_frames):
            t = (i + 1) / float(n_frames)
            ease = t * t * (3.0 - 2.0 * t)
            fa = frames_a[i]
            fb = frames_b[i]

            if transition_type == "zoom_through":
                # Scale clip A up around center while blending in clip B
                z = 1.0 + 0.35 * ease
                mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), 0.0, z)
                zoomed_a = cv2.warpAffine(fa, mat, (w, h), borderMode=cv2.BORDER_REFLECT_101)
                comp = cv2.addWeighted(zoomed_a, 1.0 - ease, fb, ease, 0.0)
            elif transition_type == "whip_pan":
                shift = int(round(w * ease))
                comp = np.empty_like(fa)
                if shift < w:
                    comp[:, : w - shift] = fa[:, shift:]
                if shift > 0:
                    comp[:, w - shift :] = fb[:, :shift]
                comp = cv2.GaussianBlur(comp, (15, 1), 0)
            elif transition_type == "page_turn":
                fold_x = max(1, min(w - 1, int(round(w * (1.0 - ease)))))
                comp = fb.copy()
                comp[:, :fold_x] = fa[:, :fold_x]
                # Subtle ink crease shadow along page fold
                crease_w = min(24, w - fold_x)
                if crease_w > 0:
                    comp[:, fold_x : fold_x + crease_w] = (
                        comp[:, fold_x : fold_x + crease_w].astype(np.float32) * 0.78
                    ).astype(np.uint8)
            else:
                # fade_to_paper (default): A -> parchment paper -> B
                if t < 0.5:
                    p = t * 2.0
                    comp = cv2.addWeighted(fa, 1.0 - p, paper_bgr, p, 0.0)
                else:
                    p = (t - 0.5) * 2.0
                    comp = cv2.addWeighted(paper_bgr, 1.0 - p, fb, p, 0.0)

            rgba[:, :, :3] = comp[:, :, ::-1]  # BGR -> RGB
            pipe.write_frame(memoryview(rgba).cast("B"))
    return output_path


def _trim_video_segment(src: Path, dst: Path, start_s: float, duration_s: float, fps: int = 30) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{max(0.0, start_s):.4f}",
            "-t",
            f"{max(0.05, duration_s):.4f}",
            "-i",
            str(src),
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "20",
            "-g",
            str(fps * 2),
            "-keyint_min",
            str(fps * 2),
            "-sc_threshold",
            "0",
            "-video_track_timescale",
            "15360",
            "-pix_fmt",
            "yuv420p",
            "-an",
            str(dst),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    )
    return dst


def stitch_with_transitions(
    chunk_paths: Sequence[Path],
    boundary_rules: Sequence[TransitionRule],
    output_path: Path,
    fps: int = 30,
) -> Path:
    """Stitch ordered video chunks, rendering boundary transition slices where duration_ms > 0."""
    if not chunk_paths:
        raise ValueError("stitch_with_transitions requires at least one chunk")
    if len(chunk_paths) == 1:
        return concat_copy(chunk_paths, output_path)

    # Fast path: if all boundaries are hard cuts / 0ms, pure lossless concat -c copy
    if all(r.duration_ms <= 0 or r.backend in ("concat_copy", "skia_python") for r in boundary_rules):
        return concat_copy(chunk_paths, output_path)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        pieces: list[Path] = []
        durs = [_probe_stream_info(p)[3] for p in chunk_paths]

        for idx, chunk in enumerate(chunk_paths):
            trim_start = 0.0
            trim_end_cut = 0.0
            if idx > 0 and idx - 1 < len(boundary_rules):
                prev_rule = boundary_rules[idx - 1]
                if prev_rule.duration_ms > 0 and prev_rule.backend not in ("concat_copy", "skia_python"):
                    trim_start = prev_rule.duration_ms / 1000.0
            if idx < len(boundary_rules):
                next_rule = boundary_rules[idx]
                if next_rule.duration_ms > 0 and next_rule.backend not in ("concat_copy", "skia_python"):
                    trim_end_cut = next_rule.duration_ms / 1000.0

            body_dur = durs[idx] - trim_start - trim_end_cut
            if trim_start == 0.0 and trim_end_cut == 0.0:
                pieces.append(chunk)
            elif body_dur > 0.1:
                body_path = tmp / f"body_{idx:04d}.mp4"
                _trim_video_segment(chunk, body_path, trim_start, body_dur, fps=fps)
                pieces.append(body_path)

            if idx < len(chunk_paths) - 1 and idx < len(boundary_rules):
                rule = boundary_rules[idx]
                if rule.duration_ms > 0 and rule.backend not in ("concat_copy", "skia_python"):
                    slice_path = tmp / f"trans_{idx:04d}.mp4"
                    if rule.backend == "ffmpeg_xfade":
                        render_xfade_slice(chunk, chunk_paths[idx + 1], rule.duration_ms, slice_path, fps=fps)
                    elif rule.backend == "maskedmerge":
                        render_ink_wipe_maskedmerge(chunk, chunk_paths[idx + 1], rule.duration_ms, slice_path, fps=fps)
                    else:
                        render_opencv_slice(
                            chunk, chunk_paths[idx + 1], rule.transition_type, rule.duration_ms, slice_path, fps=fps
                        )
                    pieces.append(slice_path)

        return concat_copy(pieces, output_path)
