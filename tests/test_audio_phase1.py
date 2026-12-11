"""Phase 1 unit & integration tests: alignment, visemes, SRT, ducking, mastering, and QC."""

from __future__ import annotations

import math
import shutil
import time
import wave
from pathlib import Path

import numpy as np
import pytest

from engine.audio.align_fallback import parse_rhubarb_json, run_rhubarb_lipsync
from engine.audio.captions import build_srt_cues, emit_srt
from engine.audio.mixer import (
    SfxEvent,
    compute_ducking_envelope,
    master_audio_mix,
    schedule_sfx_events,
)
from engine.audio.qc import run_audio_qc
from engine.audio.tts_kokoro import extract_kokoro_timings_from_tokens
from engine.audio.visemes import (
    PRESTON_BLAIR_VISEMES,
    VisemeCue,
    WordTiming,
    apply_issue_392_pause_clamp,
    enforce_viseme_min_hold,
    ipa_symbol_to_viseme,
)
from engine.storage import LocalStorageBackend


def _write_synthetic_speech_wav(
    path: Path,
    duration_s: float = 12.0,
    sample_rate: int = 24000,
    freq_hz: float = 180.0,
) -> Path:
    """Generate a deterministic speech-like modulated tone (no silence gaps > 0.5s)."""
    n_samples = int(round(duration_s * sample_rate))
    t = np.linspace(0.0, duration_s, n_samples, endpoint=False, dtype=np.float32)
    envelope = 0.25 + 0.20 * np.sin(2.0 * np.pi * 3.5 * t)
    signal = envelope * (
        0.7 * np.sin(2.0 * np.pi * freq_hz * t)
        + 0.3 * np.sin(2.0 * np.pi * (freq_hz * 2.1) * t)
    )
    pcm = np.clip(signal * 32767.0, -32768.0, 32767.0).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return path


def _write_noise_wav(path: Path, duration_s: float = 4.0, sample_rate: int = 48000, amp: float = 0.1) -> Path:
    n_samples = int(round(duration_s * sample_rate))
    rng = np.random.default_rng(42)
    signal = rng.uniform(-amp, amp, size=n_samples).astype(np.float32)
    pcm = np.clip(signal * 32767.0, -32768.0, 32767.0).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return path


def test_storage_backend_local_roundtrip(tmp_path: Path) -> None:
    backend = LocalStorageBackend(tmp_path / "staging")
    src = tmp_path / "chunk.txt"
    src.write_text("chunk-data", encoding="utf-8")

    uri = backend.upload(src, "ep01/chunk_000.txt")
    assert uri == "local://ep01/chunk_000.txt"
    assert backend.exists("ep01/chunk_000.txt")

    dst = tmp_path / "downloaded.txt"
    backend.download("ep01/chunk_000.txt", dst)
    assert dst.read_text(encoding="utf-8") == "chunk-data"

    backend.delete("ep01/chunk_000.txt")
    assert not backend.exists("ep01/chunk_000.txt")


def test_ipa_visemes_and_issue_392_pause_clamp() -> None:
    assert ipa_symbol_to_viseme("m") == "A"
    assert ipa_symbol_to_viseme("f") == "G"
    assert ipa_symbol_to_viseme("l") == "H"
    assert ipa_symbol_to_viseme("w") == "F"
    assert ipa_symbol_to_viseme("ɑ") == "D"

    clamped = apply_issue_392_pause_clamp(
        frame_durations=[10, 6, 12, 8],
        is_pause=[False, True, True, False],
        max_pause_frames=8,
        speed=1.0,
    )
    assert clamped == [10, 6, 2, 8]
    assert clamped[1] + clamped[2] <= 8


def test_viseme_50ms_min_hold() -> None:
    cues = [
        VisemeCue(0.00, 0.02, "A"),
        VisemeCue(0.08, 0.20, "D"),
    ]
    norm = enforce_viseme_min_hold(cues, min_hold_s=0.050)
    assert all((c.end_s - c.start_s) >= 0.049 for c in norm if c.viseme != "X")


def test_kokoro_native_token_extraction() -> None:
    tokens = [
        {"text": "Hello", "phonemes": "həloʊ", "pred_dur": 16},
        {"text": ",", "phonemes": "", "pred_dur": 12, "is_pause": True},
        {"text": "", "phonemes": "", "pred_dur": 10, "is_pause": True},
        {"text": "world", "phonemes": "wɜrld", "pred_dur": 18},
    ]
    words, visemes, dur_s = extract_kokoro_timings_from_tokens(tokens, max_pause_frames=8, speed=1.0)
    assert [w.word for w in words] == ["Hello", "world"]
    assert math.isclose(dur_s, 1.05, rel_tol=1e-3)
    assert all(v.viseme in PRESTON_BLAIR_VISEMES for v in visemes)


def test_rhubarb_json_parser_and_optional_cli(tmp_path: Path) -> None:
    sample_payload = {
        "mouthCues": [
            {"start": 0.00, "end": 0.12, "value": "X"},
            {"start": 0.12, "end": 0.28, "value": "B"},
            {"start": 0.28, "end": 0.30, "value": "G"},
            {"start": 0.40, "end": 0.60, "value": "H"},
        ]
    }
    cues = parse_rhubarb_json(sample_payload)
    assert len(cues) == 4
    assert cues[2].viseme == "G"
    assert (cues[2].end_s - cues[2].start_s) >= 0.049

    if shutil.which("rhubarb"):
        wav = _write_synthetic_speech_wav(tmp_path / "rhubarb_test.wav", duration_s=1.5, sample_rate=16000)
        cli_cues = run_rhubarb_lipsync(wav)
        assert len(cli_cues) >= 1
        assert all(c.viseme in PRESTON_BLAIR_VISEMES for c in cli_cues)


def test_srt_emitter_cpl_and_lines(tmp_path: Path) -> None:
    words = [
        WordTiming(f"w_{i}", word, i * 0.35, (i + 1) * 0.35)
        for i, word in enumerate(
            "In September 1986, Cleveland tried to break a harmless world record with balloons.".split()
        )
    ]
    cues = build_srt_cues(words)
    assert len(cues) >= 2
    for _, _, text in cues:
        lines = text.splitlines()
        assert len(lines) <= 2
        assert all(len(line) <= 42 for line in lines)

    srt_path = emit_srt(words, tmp_path / "episode.srt")
    assert srt_path.is_file()
    content = srt_path.read_text(encoding="utf-8")
    assert "-->" in content


def test_numpy_ducking_phrase_merge_and_sfx_polyphony(tmp_path: Path) -> None:
    words = [
        WordTiming("w_1", "Hello", 2.0, 2.5),
        WordTiming("w_2", "world", 3.3, 3.8),
    ]
    sr = 1000
    env = compute_ducking_envelope(words, duration_s=7.0, sample_rate=sr, base_gain_db=-22.0, duck_gain_db=-30.0)
    base_lin = 10.0 ** (-22.0 / 20.0)
    duck_lin = 10.0 ** (-30.0 / 20.0)
    assert math.isclose(float(env[500]), base_lin, rel_tol=1e-3)
    assert math.isclose(float(env[2900]), duck_lin, rel_tol=1e-3)
    assert math.isclose(float(env[5500]), base_lin, rel_tol=1e-3)

    sfx_a = tmp_path / "click.wav"
    sfx_b = tmp_path / "whoosh.wav"
    sfx_c = tmp_path / "ping.wav"
    events = [
        SfxEvent(sfx_a, 1.00, -10.0),
        SfxEvent(sfx_a, 1.15, -10.0),
        SfxEvent(sfx_b, 1.10, -10.0),
        SfxEvent(sfx_c, 1.20, -10.0),
    ]
    scheduled = schedule_sfx_events(events)
    assert len(scheduled) == 2
    assert scheduled[0].gain_db == -10.0
    assert scheduled[1].gain_db == -13.0


def test_end_to_end_mastering_and_audio_qc(tmp_path: Path) -> None:
    duration_s = 12.0
    voice_wav = _write_synthetic_speech_wav(tmp_path / "voice.wav", duration_s=duration_s, sample_rate=24000)
    room_tone_wav = _write_noise_wav(tmp_path / "room_tone.wav", duration_s=3.0, amp=0.05)
    music_wav = _write_synthetic_speech_wav(tmp_path / "music.wav", duration_s=4.0, sample_rate=48000, freq_hz=261.6)
    sfx_wav = _write_synthetic_speech_wav(tmp_path / "sfx.wav", duration_s=0.2, sample_rate=48000, freq_hz=880.0)

    words = [WordTiming(f"w_{i}", "word", i * 0.5, i * 0.5 + 0.4) for i in range(int(duration_s * 2))]
    out_m4a = tmp_path / "master.m4a"

    master_audio_mix(
        voice_wav=voice_wav,
        output_m4a=out_m4a,
        word_timings=words,
        duration_s=duration_s,
        room_tone_wav=room_tone_wav,
        music_wav=music_wav,
        sfx_events=[SfxEvent(sfx_wav, 1.0, -10.0), SfxEvent(sfx_wav, 5.0, -10.0)],
    )
    assert out_m4a.is_file()

    qc = run_audio_qc(out_m4a)
    assert qc.passed, f"Audio QC failed: {qc.errors}"
    assert -14.5 <= qc.integrated_lufs <= -13.5
    assert qc.true_peak_dbtp <= -1.0
    assert qc.sample_rate_hz == 48000
    assert qc.dead_air_gaps == []


def test_10min_audio_mastering_cpu_budget(tmp_path: Path) -> None:
    """Benchmark 10-minute (600s) NumPy ducking + 2-pass loudnorm + QC < 75s CPU budget."""
    duration_s = 600.0
    voice_wav = _write_synthetic_speech_wav(tmp_path / "voice_10m.wav", duration_s=duration_s, sample_rate=24000)
    music_wav = _write_synthetic_speech_wav(tmp_path / "music_loop.wav", duration_s=5.0, sample_rate=48000, freq_hz=220.0)
    words = [WordTiming(f"w_{i}", "word", i * 0.5, i * 0.5 + 0.4) for i in range(1200)]
    out_m4a = tmp_path / "master_10m.m4a"

    t0 = time.perf_counter()
    master_audio_mix(
        voice_wav=voice_wav,
        output_m4a=out_m4a,
        word_timings=words,
        duration_s=duration_s,
        music_wav=music_wav,
    )
    qc = run_audio_qc(out_m4a)
    elapsed_s = time.perf_counter() - t0

    assert qc.passed, f"10-min Audio QC failed: {qc.errors}"
    assert elapsed_s < 75.0, f"10-min mastering + QC took {elapsed_s:.2f}s (budget < 75s)"
