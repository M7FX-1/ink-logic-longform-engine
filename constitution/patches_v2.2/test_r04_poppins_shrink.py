#!/usr/bin/env python3
"""Live test for Owner Decision #2: Bundled OFL Poppins-Bold.ttf + R-04 auto-shrink + R-15 ASS burn-in."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageFont

PATCH_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = PATCH_DIR.parent.parent
sys.path.insert(0, str(PATCH_DIR))

from r04_captions_poppins import (  # noqa: E402
    SHORTS_CAPTION_RECT,
    build_shorts_ass,
    fit_shorts_caption,
    resolve_font_path,
)


def main() -> int:
    font_path = WORKSPACE_ROOT / "assets" / "fonts" / "Poppins-Bold.ttf"
    assert font_path.exists(), f"Missing bundled font: {font_path}"
    font_bytes = font_path.stat().st_size
    ft = ImageFont.truetype(str(font_path), size=68)
    fam, style = ft.getname()
    assert fam == "Poppins", f"Unexpected font family: {fam}"
    assert "Bold" in style, f"Unexpected font style: {style}"
    print(f"[PASS] Font verified: {font_path} ({font_bytes:,} bytes, family={fam!r}, style={style!r})")

    test_cases = [
        ("short_68px", "SQUARE WINDOWS", 68, 1),
        ("medium_60px", "WHY PLANES CRASHED", 60, 1),
        ("long_54px", "TINY CRACKS GREW FAST", 54, 1),
        ("extra_long_split", "METAL FATIGUE TORE THE ENTIRE FUSELAGE APART", None, None),
    ]

    print("\n--- Caption Auto-Shrink Measurements (Poppins-Bold.ttf, max_width_px=720) ---")
    cues_for_ass = []
    t_cursor = 0.0
    for label, text, expected_size, expected_chunks in test_cases:
        chunks = fit_shorts_caption(text, max_width_px=720, font_sizes=(68, 60, 54), font_path=str(font_path))
        assert chunks, f"Empty result for {label}"
        for ch in chunks:
            assert ch["width_px"] <= 720, f"{label}: width {ch['width_px']} > 720"
            x0, y0, x1, y1 = ch["rect_px"]
            assert x0 >= SHORTS_CAPTION_RECT[0] and x1 <= SHORTS_CAPTION_RECT[2], f"{label}: rect_px {ch['rect_px']} outside safe X"
            assert x1 < 888, f"{label}: overlaps YouTube right UI (x1={x1} >= 888)"
        if expected_chunks is not None:
            assert len(chunks) == expected_chunks, f"{label}: expected {expected_chunks} chunk(s), got {len(chunks)}: {chunks}"
        if expected_size is not None:
            assert chunks[0]["fontsize"] == expected_size, (
                f"{label}: expected fontsize {expected_size}px for {text!r}, got {chunks[0]['fontsize']}px (width={chunks[0]['width_px']}px)"
            )
        else:
            assert len(chunks) >= 2, f"{label}: expected split into >=2 chunks, got {chunks}"
        print(f"  [{label}] {text!r} -> {chunks}")
        if label != "extra_long_split":
            cues_for_ass.append({"start_s": t_cursor, "end_s": t_cursor + 0.33, "text": text})
            t_cursor += 0.33

    with tempfile.TemporaryDirectory(prefix="r04_poppins_") as tmpdir:
        tmp = Path(tmpdir)
        ass_path = build_shorts_ass(
            cues_for_ass,
            tmp / "test_poppins.ass",
            font_family="Poppins",
            font_path=str(font_path),
        )
        out_mp4 = tmp / "test_poppins_1s.mp4"
        width, height, fps, num_frames = 1080, 1920, 30, 30
        fonts_dir = str(WORKSPACE_ROOT / "assets" / "fonts")

        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
            "-an",
            "-vf", f"ass={ass_path}:fontsdir={fonts_dir}",
            "-c:v", "libx264", "-preset", "medium", "-crf", "19",
            "-maxrate", "12M", "-bufsize", "24M",
            "-profile:v", "high", "-bf", "2", "-g", "15", "-flags", "+cgop",
            "-pix_fmt", "yuv420p",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
            "-video_track_timescale", "30000", "-movflags", "+faststart",
            str(out_mp4),
        ]
        bg_frame = np.full((height, width, 3), (244, 240, 232), dtype=np.uint8)
        bg_bytes = bg_frame.tobytes()

        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        for _ in range(num_frames):
            proc.stdin.write(bg_bytes)
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        rc = proc.wait()
        assert rc == 0, f"FFmpeg R-15 ASS burn-in failed (rc={rc}): {stderr}"

        probe = subprocess.check_output(
            [
                "ffprobe", "-v", "error", "-select_streams", "v:0",
                "-show_entries", "stream=codec_name,width,height,r_frame_rate,nb_frames",
                "-of", "json", str(out_mp4),
            ],
            text=True,
        )
        stream = json.loads(probe)["streams"][0]
        assert stream["codec_name"] == "h264"
        assert int(stream["width"]) == 1080 and int(stream["height"]) == 1920
        assert int(stream["nb_frames"]) == 30
        mp4_size = out_mp4.stat().st_size

        frame_png = tmp / "frame_05s.png"
        subprocess.run(
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-ss", "0.5", "-i", str(out_mp4), "-vframes", "1", str(frame_png)],
            check=True,
        )
        arr = np.asarray(Image.open(frame_png).convert("RGB"), dtype=np.int16)
        diff = np.abs(arr - np.array([244, 240, 232], dtype=np.int16)).max(axis=-1)
        caption_mask = diff > 30
        total_changed = int(caption_mask.sum())
        assert total_changed > 2000, f"Expected visible burned caption pixels, found only {total_changed}"

        ys, xs = np.where(caption_mask)
        min_x, max_x, min_y, max_y = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
        right_ui_leak = int(caption_mask[:, 888:].sum())
        assert right_ui_leak == 0, f"Caption leaked into YouTube right UI (x >= 888): {right_ui_leak} px"

        print("\n--- Live R-15 ASS Burn-In Verification ---")
        print(f"  MP4: {mp4_size:,} bytes | {stream['codec_name']} {stream['width']}x{stream['height']} @ {stream['r_frame_rate']} ({stream['nb_frames']} frames)")
        print(f"  Burned caption pixels (t=0.5s): {total_changed:,} px | bbox=[{min_x}, {min_y}, {max_x}, {max_y}] | right_ui_leak(x>=888)={right_ui_leak} px")
        print("[PASS] R-04 Poppins auto-shrink + R-15 ASS burn-in verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
