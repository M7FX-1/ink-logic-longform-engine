"""Deterministic NumPy music ducking, polyphony-safe SFX bus, and 2-pass EBU R128 mastering."""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from engine.audio.visemes import WordTiming

TARGET_SAMPLE_RATE = 48000
TARGET_CHANNELS = 2
TARGET_LUFS = -14.0
TARGET_TP_DB = -2.0
TARGET_LRA = 11.0


@dataclass(frozen=True)
class SfxEvent:
    asset_path: Path
    time_s: float
    gain_db: float = -10.0


@dataclass(frozen=True)
class MasteringMetrics:
    output_path: Path
    measured_i: float
    measured_tp: float
    measured_lra: float
    measured_thresh: float
    target_offset: float


def compute_ducking_envelope(
    word_timings: Iterable[WordTiming],
    duration_s: float,
    sample_rate: int = TARGET_SAMPLE_RATE,
    base_gain_db: float = -22.0,
    duck_gain_db: float = -30.0,
    lookahead_s: float = 0.200,
    hold_s: float = 0.400,
    phrase_merge_gap_s: float = 1.200,
    release_s: float = 0.800,
) -> np.ndarray:
    """Compute smooth linear-amplitude music ducking envelope from word timestamps.

    Parameters match Section 9.3:
      - 200 ms lookahead
      - 400 ms hold
      - 1.2 s phrase merge (eliminates inter-sentence pumping)
      - 800 ms release
    """
    n_samples = max(1, int(round(duration_s * sample_rate)))
    base_lin = float(10.0 ** (base_gain_db / 20.0))
    duck_lin = float(10.0 ** (duck_gain_db / 20.0))

    words = sorted((w for w in word_timings if w.end_s > w.start_s), key=lambda w: w.start_s)
    if not words:
        return np.full(n_samples, base_lin, dtype=np.float32)

    # Merge adjacent words/sentences separated by <= phrase_merge_gap_s
    merged_spans: list[tuple[float, float]] = []
    cur_start, cur_end = words[0].start_s, words[0].end_s
    for w in words[1:]:
        if w.start_s - cur_end <= phrase_merge_gap_s:
            cur_end = max(cur_end, w.end_s)
        else:
            merged_spans.append((cur_start, cur_end))
            cur_start, cur_end = w.start_s, w.end_s
    merged_spans.append((cur_start, cur_end))

    gain_db_env = np.full(n_samples, base_gain_db, dtype=np.float32)
    attack_samples = max(1, int(round(lookahead_s * sample_rate)))
    release_samples = max(1, int(round(release_s * sample_rate)))

    for span_start, span_end in merged_spans:
        duck_start_s = max(0.0, span_start - lookahead_s)
        hold_end_s = min(duration_s, span_end + hold_s)
        rel_end_s = min(duration_s, hold_end_s + release_s)

        i_duck_start = int(round(duck_start_s * sample_rate))
        i_speech_start = min(n_samples, i_duck_start + attack_samples)
        i_hold_end = min(n_samples, int(round(hold_end_s * sample_rate)))
        i_rel_end = min(n_samples, int(round(rel_end_s * sample_rate)))

        # Smooth cosine attack (lookahead)
        if i_speech_start > i_duck_start:
            t = np.linspace(0.0, np.pi, i_speech_start - i_duck_start, dtype=np.float32)
            ramp = 0.5 * (1.0 - np.cos(t))
            attack_curve = base_gain_db + (duck_gain_db - base_gain_db) * ramp
            gain_db_env[i_duck_start:i_speech_start] = np.minimum(
                gain_db_env[i_duck_start:i_speech_start], attack_curve
            )

        # Hold region
        if i_hold_end > i_speech_start:
            gain_db_env[i_speech_start:i_hold_end] = np.minimum(
                gain_db_env[i_speech_start:i_hold_end], duck_gain_db
            )

        # Smooth cosine release
        if i_rel_end > i_hold_end:
            t = np.linspace(0.0, np.pi, i_rel_end - i_hold_end, dtype=np.float32)
            ramp = 0.5 * (1.0 - np.cos(t))
            rel_curve = duck_gain_db + (base_gain_db - duck_gain_db) * ramp
            # Only apply where not already ducked lower by next span
            gain_db_env[i_hold_end:i_rel_end] = np.minimum(
                gain_db_env[i_hold_end:i_rel_end], rel_curve
            )

    return np.power(10.0, gain_db_env / 20.0).astype(np.float32)


def schedule_sfx_events(
    events: Iterable[SfxEvent],
    cooldown_s: float = 0.350,
    max_polyphony: int = 2,
    event_window_s: float = 0.500,
    polyphony_trim_db: float = -3.0,
) -> list[SfxEvent]:
    """Enforce 350 ms cooldown and max 2 concurrent SFX (-3 dB trim on 2nd concurrent)."""
    ordered = sorted(events, key=lambda e: e.time_s)
    accepted: list[SfxEvent] = []
    last_time_by_asset: dict[str, float] = {}

    for ev in ordered:
        key = str(ev.asset_path)
        prev_t = last_time_by_asset.get(key)
        if prev_t is not None and (ev.time_s - prev_t) < cooldown_s:
            continue

        concurrent = sum(1 for a in accepted if abs(ev.time_s - a.time_s) < event_window_s)
        if concurrent >= max_polyphony:
            continue

        gain = ev.gain_db + (polyphony_trim_db if concurrent == 1 else 0.0)
        accepted.append(SfxEvent(asset_path=ev.asset_path, time_s=ev.time_s, gain_db=gain))
        last_time_by_asset[key] = ev.time_s

    return accepted


def apply_envelope_to_wav(
    input_wav: Path,
    output_wav: Path,
    envelope: np.ndarray,
    target_duration_s: float,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> Path:
    """Resample/loop or trim music WAV to 48kHz stereo and apply NumPy ducking envelope."""
    with tempfile.TemporaryDirectory() as tmpdir:
        pcm_48k = Path(tmpdir) / "music_48k.wav"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-stream_loop",
                "-1",
                "-i",
                str(input_wav),
                "-t",
                f"{target_duration_s:.3f}",
                "-ar",
                str(sample_rate),
                "-ac",
                str(TARGET_CHANNELS),
                "-c:a",
                "pcm_s16le",
                str(pcm_48k),
            ],
            capture_output=True,
            check=True,
            timeout=120,
        )

        with wave.open(str(pcm_48k), "rb") as wf:
            frames = wf.readframes(wf.getnframes())
            samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
            samples = samples.reshape(-1, TARGET_CHANNELS)

        n = min(len(samples), len(envelope))
        samples[:n] *= envelope[:n, np.newaxis]
        if len(samples) > n:
            samples[n:] *= envelope[-1]

        pcm_out = np.clip(samples * 32767.0, -32768.0, 32767.0).astype(np.int16)
        output_wav.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(output_wav), "wb") as wf_out:
            wf_out.setnchannels(TARGET_CHANNELS)
            wf_out.setsampwidth(2)
            wf_out.setframerate(sample_rate)
            wf_out.writeframes(pcm_out.tobytes())

    return output_wav


def _parse_loudnorm_json(stderr_text: str) -> dict[str, float]:
    matches = re.findall(r"\{[^{}]*\"input_i\"[^{}]*\}", stderr_text, re.S)
    if not matches:
        raise RuntimeError(f"Failed to parse FFmpeg loudnorm JSON from stderr:\n{stderr_text[-600:]}")
    raw = json.loads(matches[-1])
    return {
        "input_i": float(raw["input_i"]),
        "input_tp": float(raw["input_tp"]),
        "input_lra": float(raw["input_lra"]),
        "input_thresh": float(raw["input_thresh"]),
        "target_offset": float(raw["target_offset"]),
    }


def master_audio_mix(
    voice_wav: Path,
    output_m4a: Path,
    word_timings: Iterable[WordTiming],
    duration_s: float,
    room_tone_wav: Path | None = None,
    room_tone_db: float = -40.0,
    music_wav: Path | None = None,
    music_base_db: float = -22.0,
    music_duck_db: float = -30.0,
    sfx_events: Iterable[SfxEvent] = (),
) -> MasteringMetrics:
    """Mix voice + room tone + ducked music + polyphony-safe SFX, then 2-pass loudnorm -> AAC 192k."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        premix_wav = tmp / "premix.wav"

        inputs: list[str] = ["-i", str(voice_wav)]
        filter_parts: list[str] = ["[0:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo[vo]"]
        mix_labels: list[str] = ["[vo]"]
        idx = 1

        if room_tone_wav is not None:
            inputs.extend(["-stream_loop", "-1", "-i", str(room_tone_wav)])
            filter_parts.append(
                f"[{idx}:a]atrim=0:{duration_s:.3f},aresample=48000,"
                f"aformat=sample_fmts=fltp:channel_layouts=stereo,volume={room_tone_db}dB[rt]"
            )
            mix_labels.append("[rt]")
            idx += 1

        if music_wav is not None:
            ducked_music = tmp / "ducked_music.wav"
            env = compute_ducking_envelope(
                word_timings=word_timings,
                duration_s=duration_s,
                base_gain_db=music_base_db,
                duck_gain_db=music_duck_db,
            )
            apply_envelope_to_wav(music_wav, ducked_music, env, target_duration_s=duration_s)
            inputs.extend(["-i", str(ducked_music)])
            filter_parts.append(
                f"[{idx}:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo[mus]"
            )
            mix_labels.append("[mus]")
            idx += 1

        safe_sfx = schedule_sfx_events(sfx_events)
        if safe_sfx:
            sfx_labels: list[str] = []
            for s_i, ev in enumerate(safe_sfx):
                delay_ms = max(0, int(round(ev.time_s * 1000)))
                inputs.extend(["-i", str(ev.asset_path)])
                lbl = f"[sfx{s_i}]"
                filter_parts.append(
                    f"[{idx}:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
                    f"volume={ev.gain_db}dB,adelay={delay_ms}|{delay_ms}{lbl}"
                )
                sfx_labels.append(lbl)
                idx += 1
            filter_parts.append(
                f"{''.join(sfx_labels)}amix=inputs={len(sfx_labels)}:normalize=0,"
                f"alimiter=limit=-1.5dB[sfxbus]"
            )
            mix_labels.append("[sfxbus]")

        if len(mix_labels) == 1:
            filter_parts.append("[vo]atrim=0:{:.3f}[mix]".format(duration_s))
        else:
            filter_parts.append(
                f"{''.join(mix_labels)}amix=inputs={len(mix_labels)}:duration=first:normalize=0[mix]"
            )

        subprocess.run(
            [
                "ffmpeg",
                "-y",
                *inputs,
                "-filter_complex",
                ";".join(filter_parts),
                "-map",
                "[mix]",
                "-t",
                f"{duration_s:.3f}",
                "-ar",
                str(TARGET_SAMPLE_RATE),
                "-ac",
                str(TARGET_CHANNELS),
                "-c:a",
                "pcm_s16le",
                str(premix_wav),
            ],
            capture_output=True,
            check=True,
            timeout=300,
        )

        # Pass 1: Measure EBU R128 loudness stats
        pass1 = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(premix_wav),
                "-af",
                f"loudnorm=I={TARGET_LUFS}:TP={TARGET_TP_DB}:LRA={TARGET_LRA}:print_format=json",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=180,
        )
        stats = _parse_loudnorm_json(pass1.stderr)

        # Pass 2: Linear loudnorm + explicit -ar 48000 -> AAC 192k
        output_m4a.parent.mkdir(parents=True, exist_ok=True)
        loudnorm_pass2 = (
            f"loudnorm=I={TARGET_LUFS}:TP={TARGET_TP_DB}:LRA={TARGET_LRA}:linear=true:"
            f"measured_I={stats['input_i']}:measured_TP={stats['input_tp']}:"
            f"measured_LRA={stats['input_lra']}:measured_thresh={stats['input_thresh']}:"
            f"offset={stats['target_offset']}"
        )
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(premix_wav),
                "-af",
                loudnorm_pass2,
                "-ar",
                str(TARGET_SAMPLE_RATE),
                "-ac",
                str(TARGET_CHANNELS),
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                str(output_m4a),
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=180,
        )

    return MasteringMetrics(
        output_path=output_m4a,
        measured_i=stats["input_i"],
        measured_tp=stats["input_tp"],
        measured_lra=stats["input_lra"],
        measured_thresh=stats["input_thresh"],
        target_offset=stats["target_offset"],
    )
