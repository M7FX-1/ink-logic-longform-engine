"""Automated Audio QC Gates: ebur128 loudness/true-peak, sample rate, silencedetect, and speech modulation."""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class SpeechModulationMetrics:
    rms_std_db: float
    dynamic_range_db: float
    active_speech_ratio: float


@dataclass(frozen=True)
class AudioQCReport:
    passed: bool
    integrated_lufs: float
    true_peak_dbtp: float
    sample_rate_hz: int
    dead_air_gaps: list[tuple[float, float]]
    errors: list[str]
    rms_std_db: float = 0.0
    dynamic_range_db: float = 0.0
    active_speech_ratio: float = 0.0


def probe_sample_rate(audio_path: Path) -> int:
    """Return audio stream sample rate in Hz via ffprobe."""
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=sample_rate",
            "-of",
            "json",
            str(audio_path),
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    data = json.loads(proc.stdout)
    streams = data.get("streams", [])
    if not streams:
        raise RuntimeError(f"No audio stream found in {audio_path}")
    return int(streams[0]["sample_rate"])


def measure_ebur128(audio_path: Path) -> tuple[float, float]:
    """Measure integrated LUFS and true peak (dBTP) via FFmpeg ebur128=peak=true."""
    proc = subprocess.run(
        [
            "ffmpeg",
            "-nostats",
            "-i",
            str(audio_path),
            "-filter_complex",
            "ebur128=peak=true",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=180,
    )
    # Summary block appears at the end of stderr
    lufs_matches = re.findall(r"Integrated loudness:\s*\n\s*I:\s*([-+]?\d+(?:\.\d+)?)\s*LUFS", proc.stderr)
    tp_matches = re.findall(r"True peak:\s*\n\s*Peak:\s*(-inf|[-+]?\d+(?:\.\d+)?)\s*dBFS", proc.stderr)
    if not lufs_matches or not tp_matches:
        raise RuntimeError(f"Could not parse ebur128 summary from FFmpeg:\n{proc.stderr[-600:]}")
    tp_val = -120.0 if tp_matches[-1] == "-inf" else float(tp_matches[-1])
    return float(lufs_matches[-1]), tp_val


def detect_dead_air(
    audio_path: Path,
    noise_db: float = -50.0,
    min_duration_s: float = 2.5,
) -> list[tuple[float, float]]:
    """Detect unintended silence gaps > min_duration_s via FFmpeg silencedetect."""
    proc = subprocess.run(
        [
            "ffmpeg",
            "-nostats",
            "-i",
            str(audio_path),
            "-af",
            f"silencedetect=n={noise_db}dB:d={min_duration_s}",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=180,
    )
    starts = [float(x) for x in re.findall(r"silence_start:\s*([-+]?\d+(?:\.\d+)?)", proc.stderr)]
    ends = [float(x) for x in re.findall(r"silence_end:\s*([-+]?\d+(?:\.\d+)?)", proc.stderr)]
    gaps: list[tuple[float, float]] = []
    for idx, start_s in enumerate(starts):
        end_s = ends[idx] if idx < len(ends) else start_s + min_duration_s
        gaps.append((start_s, end_s))
    return gaps


def measure_speech_modulation(audio_path: Path) -> SpeechModulationMetrics:
    """Decode 16 kHz mono PCM via ffmpeg and compute 50 ms frame RMS modulation stats."""
    proc = subprocess.run(
        [
            "ffmpeg",
            "-nostats",
            "-loglevel",
            "error",
            "-i",
            str(audio_path),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "s16le",
            "-",
        ],
        capture_output=True,
        check=True,
        timeout=180,
    )
    samples = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    frame_len = 800  # 50 ms at 16 kHz
    n_frames = len(samples) // frame_len
    if n_frames == 0:
        return SpeechModulationMetrics(rms_std_db=0.0, dynamic_range_db=0.0, active_speech_ratio=0.0)
    frames = samples[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    frame_db = 20.0 * np.log10(np.maximum(rms, 1e-6))
    rms_std_db = float(np.std(frame_db))
    dynamic_range_db = float(np.percentile(frame_db, 95) - np.percentile(frame_db, 10))
    active_speech_ratio = float(np.mean(frame_db > -45.0))
    return SpeechModulationMetrics(
        rms_std_db=round(rms_std_db, 3),
        dynamic_range_db=round(dynamic_range_db, 3),
        active_speech_ratio=round(active_speech_ratio, 4),
    )


def run_audio_qc(
    audio_path: Path,
    target_lufs: float = -14.0,
    lufs_tolerance: float = 0.5,
    max_true_peak_dbtp: float = -1.0,
    expected_sample_rate_hz: int = 48000,
    max_silence_s: float = 2.5,
    min_rms_std_db: float = 2.5,
    min_dynamic_range_db: float = 8.0,
) -> AudioQCReport:
    """Run all Audio QC gates and return structured report."""
    errors: list[str] = []
    sr = probe_sample_rate(audio_path)
    lufs, tp = measure_ebur128(audio_path)
    gaps = detect_dead_air(audio_path, noise_db=-50.0, min_duration_s=max_silence_s)
    mod = measure_speech_modulation(audio_path)

    if sr != expected_sample_rate_hz:
        errors.append(f"ERR_LOUDNESS_OOB: sample_rate={sr}Hz != {expected_sample_rate_hz}Hz")
    if abs(lufs - target_lufs) > lufs_tolerance:
        errors.append(
            f"ERR_LOUDNESS_OOB: integrated={lufs:.2f} LUFS outside {target_lufs} ± {lufs_tolerance}"
        )
    if tp > max_true_peak_dbtp:
        errors.append(f"ERR_LOUDNESS_OOB: true_peak={tp:.2f} dBTP > {max_true_peak_dbtp} dBTP")
    if gaps:
        errors.append(f"ERR_DEAD_AIR: {len(gaps)} silence gap(s) > {max_silence_s}s detected: {gaps}")
    if mod.rms_std_db < min_rms_std_db or mod.dynamic_range_db < min_dynamic_range_db:
        errors.append(
            "ERR_SYNTHETIC_OR_SILENT_AUDIO: "
            f"rms_std_db={mod.rms_std_db:.2f} (<{min_rms_std_db}), "
            f"dynamic_range_db={mod.dynamic_range_db:.2f} (<{min_dynamic_range_db})"
        )

    return AudioQCReport(
        passed=len(errors) == 0,
        integrated_lufs=lufs,
        true_peak_dbtp=tp,
        sample_rate_hz=sr,
        dead_air_gaps=gaps,
        errors=errors,
        rms_std_db=mod.rms_std_db,
        dynamic_range_db=mod.dynamic_range_db,
        active_speech_ratio=mod.active_speech_ratio,
    )
