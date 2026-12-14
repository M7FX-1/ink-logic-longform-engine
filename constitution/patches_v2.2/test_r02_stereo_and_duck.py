#!/usr/bin/env python3
"""Live test for Finding F-B: R-02 stereo channel-layout preservation + real-narration ducking (6.0-8.0 dB)."""
from __future__ import annotations

import json
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np

PATCH_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = PATCH_DIR.parent.parent
R02_SCRIPT = PATCH_DIR / "r02_ducking.sh"

REAL_CLIPS = [
    (
        "Gemini_TTS_041",
        WORKSPACE_ROOT / "artifacts/file_generation/ttl=63d/output/041_Airplane_Windows_1080p_60fps_GeminiTTS_1x.mp4",
    ),
    (
        "LongForm_L01",
        WORKSPACE_ROOT / "artifacts/file_generation/ttl=63d/output/L01_4_Mocked_Scientists_16x9_full.mp4",
    ),
]


def read_wav_f32(path: Path) -> tuple[int, np.ndarray]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        n = wf.getnframes()
        raw = wf.readframes(n)
    data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        data = data.reshape(-1, ch)
    return sr, data


def write_stereo_music_bed(path: Path, duration_s: float = 16.0, sr: int = 48000) -> None:
    """Generate a deterministic stereo chord + noise bed at -14 dBFS RMS with true L/R separation."""
    rng = np.random.default_rng(42)
    n = int(duration_s * sr)
    t = np.arange(n, dtype=np.float64) / sr
    left = (
        0.45 * np.sin(2 * np.pi * 220.0 * t)
        + 0.30 * np.sin(2 * np.pi * 329.63 * t + 0.4)
        + 0.25 * np.sin(2 * np.pi * 440.0 * t + 1.1)
        + 0.15 * rng.standard_normal(n)
    )
    right = (
        0.45 * np.sin(2 * np.pi * 220.0 * t + 0.9)
        + 0.30 * np.sin(2 * np.pi * 261.63 * t + 0.2)
        + 0.25 * np.sin(2 * np.pi * 523.25 * t + 1.7)
        + 0.15 * rng.standard_normal(n)
    )
    stereo = np.stack([left, right], axis=-1)
    rms = np.sqrt(np.mean(stereo**2))
    target_rms = 10.0 ** (-14.0 / 20.0)
    stereo = np.clip(stereo * (target_rms / rms), -0.98, 0.98)
    pcm = (stereo * 32767.0).round().astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def frame_rms_db(x: np.ndarray, frame_len: int) -> np.ndarray:
    n_frames = len(x) // frame_len
    trimmed = x[: n_frames * frame_len]
    if trimmed.ndim == 2:
        frames = trimmed.reshape(n_frames, frame_len, trimmed.shape[1])
        rms = np.sqrt(np.mean(frames**2, axis=(1, 2)) + 1e-12)
    else:
        frames = trimmed.reshape(n_frames, frame_len)
        rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-12)
    return 20.0 * np.log10(rms)


def main() -> int:
    assert R02_SCRIPT.exists(), f"Missing {R02_SCRIPT}"
    ff_ver = subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0]
    print(f"Environment: {ff_ver}")

    with tempfile.TemporaryDirectory(prefix="r02_test_") as tmpdir:
        tmp = Path(tmpdir)
        music_wav = tmp / "stereo_music_bed.wav"
        bed_ref_wav = tmp / "unducked_bed.wav"
        write_stereo_music_bed(music_wav, duration_s=16.0, sr=48000)

        subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-i", str(music_wav),
                "-af", "volume=-24dB,equalizer=f=2500:t=q:w=1.0:g=-3",
                "-t", "15", "-ar", "48000", "-c:a", "pcm_s16le", str(bed_ref_wav),
            ],
            check=True,
        )
        sr_ref, bed_ref = read_wav_f32(bed_ref_wav)
        unducked_lr_diff = bed_ref[:, 0] - bed_ref[:, 1]

        for label, mp4_path in REAL_CLIPS:
            assert mp4_path.exists(), f"Missing real narration MP4: {mp4_path}"
            vo_wav = tmp / f"{label}_15s_mono.wav"
            out_wav = tmp / f"{label}_mixed_out.wav"

            subprocess.run(
                [
                    "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                    "-ss", "5", "-t", "15", "-i", str(mp4_path),
                    "-vn", "-ac", "1", "-ar", "48000", "-c:a", "pcm_s16le",
                    str(vo_wav),
                ],
                check=True,
            )

            vo_probe = json.loads(
                subprocess.check_output(
                    ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=channels,sample_rate", "-of", "json", str(vo_wav)],
                    text=True,
                )
            )["streams"][0]
            assert int(vo_probe["channels"]) == 1, f"Expected mono VO input, got {vo_probe}"

            subprocess.run(["bash", str(R02_SCRIPT), str(music_wav), str(vo_wav), str(out_wav)], check=True)

            out_probe = json.loads(
                subprocess.check_output(
                    ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=channels,sample_rate,codec_name", "-of", "json", str(out_wav)],
                    text=True,
                )
            )["streams"][0]
            channels = int(out_probe["channels"])
            assert channels == 2, f"FAIL [{label}]: Expected stereo (channels == 2), got channels={channels}"

            sr_out, out_data = read_wav_f32(out_wav)
            sr_vo, vo_data = read_wav_f32(vo_wav)
            assert sr_out == 48000 and sr_vo == 48000 and sr_ref == 48000

            out_lr_diff = out_data[:, 0] - out_data[:, 1]
            lr_diff_rms_db = float(20.0 * np.log10(np.sqrt(np.mean(out_lr_diff**2)) + 1e-12))
            assert lr_diff_rms_db > -60.0, f"FAIL [{label}]: L-R difference too small ({lr_diff_rms_db:.2f} dBFS) — stereo collapsed!"

            n_min = min(len(out_lr_diff), len(vo_data), len(unducked_lr_diff))
            frame_len = int(0.05 * 48000)
            vo_db = frame_rms_db(vo_data[:n_min], frame_len)
            unducked_db = frame_rms_db(unducked_lr_diff[:n_min], frame_len)
            ducked_db = frame_rms_db(out_lr_diff[:n_min], frame_len)

            active_mask = vo_db > -32.0
            pause_mask = vo_db < -42.0
            assert active_mask.sum() > 20, f"Too few active speech frames in {label}"

            active_duck_db = float(np.mean(unducked_db[active_mask] - ducked_db[active_mask]))
            pause_duck_db = float(np.mean(unducked_db[pause_mask] - ducked_db[pause_mask])) if pause_mask.any() else 0.0

            assert 6.0 <= active_duck_db <= 8.0, (
                f"FAIL [{label}]: Active-speech duck depth {active_duck_db:.2f} dB outside [6.0, 8.0] dB"
            )

            print(
                f"[PASS] {label}: channels={channels} | L-R diff RMS={lr_diff_rms_db:.2f} dBFS | "
                f"active_duck={active_duck_db:.2f} dB (target [6.0, 8.0]) | pause_duck={pause_duck_db:.2f} dB | "
                f"active_frames={int(active_mask.sum())}/{len(vo_db)}"
            )

    print("\n[PASS] All R-02 stereo & real-narration ducking assertions passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
