"""Stage 1: Validate Spec & Policy Firewall, Master Audio + SRT, Slice Content-Addressed Chunks."""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
import re
import wave
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from engine.audio.align_fallback import align_external_wav
from engine.audio.captions import emit_srt
from engine.audio.mixer import master_audio_mix
from engine.audio.sfx_synth import build_transition_sfx_events
from engine.audio.qc import measure_speech_modulation
from engine.audio.tts_kokoro import synthesize_with_kokoro
from engine.audio.visemes import VisemeCue, WordTiming
from engine.effects.governor import (
    EffectEvent,
    VarietyHistory,
    apply_four_tier_degradation,
    select_and_govern_effects,
)
from engine.effects.registry import EffectRegistry
from engine.policy.firewall import run_policy_firewall
from engine.storage import GoogleDriveStorageBackend, StorageBackend, build_storage_backend
from engine.transitions.rules import compute_audio_sfx_placements, resolve_transition
from engine.validate_spec import validate_job_spec_file

ENGINE_VERSION = "5.4.0"
FINAL_SCENE_TRAILING_HOLD_S = 0.5
STAGE1_MAX_SCENE_DURATION_S = 7.50
STAGE1_SAFE_SCENE_TARGET_S = 7.40


def compute_chunk_hash(
    chunk_scenes: Sequence[dict[str, Any]],
    asset_hashes: dict[str, str],
    engine_version: str = ENGINE_VERSION,
) -> str:
    """Compute deterministic SHA-256 content address for a chunk."""
    payload = {
        "engine_version": engine_version,
        "scenes": chunk_scenes,
        "asset_hashes": dict(sorted(asset_hashes.items())),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _synthesize_deterministic_narration_wav(
    word_timings: Sequence[WordTiming],
    duration_s: float,
    output_wav: Path,
    sample_rate: int = 24000,
) -> Path:
    """Synthesize deterministic speech-cadence test narration WAV (unit tests only)."""
    n_samples = max(1, int(round(duration_s * sample_rate)))
    t = np.arange(n_samples, dtype=np.float32) / float(sample_rate)
    sig = 0.05 * np.sin(2.0 * np.pi * 155.0 * t) + 0.025 * np.sin(2.0 * np.pi * 310.0 * t)
    for wt in word_timings:
        i0 = max(0, min(n_samples, int(round(wt.start_s * sample_rate))))
        i1 = max(i0, min(n_samples, int(round(wt.end_s * sample_rate))))
        if i1 > i0:
            env = np.hanning(i1 - i0).astype(np.float32)
            sig[i0:i1] += 0.35 * env * np.sin(2.0 * np.pi * 210.0 * t[i0:i1])

    pcm = np.clip(sig * 22000.0, -32767, 32767).astype(np.int16)
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(output_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return output_wav


def _stretch_scene_effects(sc: dict[str, Any], old_dur_s: float, new_dur_s: float) -> None:
    updated_effects = []
    for eff in sc.get("effects", []):
        eff_copy = dict(eff)
        es = float(eff_copy.get("start_s", 0.0))
        ed = float(eff_copy.get("duration_s", old_dur_s))
        if es <= 0.05 and ed >= old_dur_s - 0.15:
            eff_copy["duration_s"] = new_dur_s
        else:
            eff_copy["duration_s"] = min(ed, max(0.2, new_dur_s - es))
        updated_effects.append(eff_copy)
    sc["effects"] = updated_effects


def _norm_token(word: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", word.lower())


def align_script_words_to_whisper_timings(
    script_words: Sequence[str],
    whisper_timings: Sequence[WordTiming],
) -> list[WordTiming]:
    """Map authoritative job-spec script words onto Whisper word timestamps via SequenceMatcher.

    Eliminates raw Whisper mishearings (e.g. 'pedo tube', 'Not by not') while preserving
    accurate per-word timing spans for SRT captions and scene boundary slicing.
    """
    if not script_words:
        return list(whisper_timings)
    if not whisper_timings:
        return [
            WordTiming(id=f"w_{i}", word=w, start_s=round(i * 0.35, 4), end_s=round((i + 0.9) * 0.35, 4))
            for i, w in enumerate(script_words)
        ]

    norm_script = [_norm_token(w) for w in script_words]
    norm_whisper = [_norm_token(wt.word) for wt in whisper_timings]

    matcher = difflib.SequenceMatcher(None, norm_script, norm_whisper, autojunk=False)
    mapped: list[tuple[float, float] | None] = [None] * len(script_words)

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for offset in range(i2 - i1):
                wt = whisper_timings[j1 + offset]
                mapped[i1 + offset] = (float(wt.start_s), max(float(wt.start_s) + 0.02, float(wt.end_s)))
        elif tag == "replace":
            n_s = i2 - i1
            t0 = float(whisper_timings[j1].start_s)
            t1 = max(t0 + 0.04 * n_s, float(whisper_timings[j2 - 1].end_s))
            step = (t1 - t0) / float(n_s)
            for k in range(n_s):
                s_k = t0 + k * step
                e_k = max(s_k + 0.02, t0 + (k + 0.95) * step)
                mapped[i1 + k] = (s_k, e_k)
        # 'insert' (extra Whisper words) are dropped; 'delete' (skipped script words) interpolated below.

    total_end = max(float(whisper_timings[-1].end_s), 0.1)
    idx = 0
    n_total = len(script_words)
    while idx < n_total:
        if mapped[idx] is not None:
            idx += 1
            continue
        run_start = idx
        while idx < n_total and mapped[idx] is None:
            idx += 1
        run_end = idx
        run_len = run_end - run_start
        t_prev = mapped[run_start - 1][1] if run_start > 0 and mapped[run_start - 1] is not None else 0.0
        t_next = mapped[run_end][0] if run_end < n_total and mapped[run_end] is not None else total_end
        if t_next <= t_prev + 0.02 * run_len:
            t_next = t_prev + 0.08 * run_len
        step = (t_next - t_prev) / float(run_len)
        for k in range(run_len):
            s_k = t_prev + k * step
            e_k = max(s_k + 0.02, t_prev + (k + 0.9) * step)
            mapped[run_start + k] = (s_k, e_k)

    out: list[WordTiming] = []
    last_start = 0.0
    for i, word in enumerate(script_words):
        s_val, e_val = mapped[i] if mapped[i] is not None else (last_start, last_start + 0.1)
        s_val = max(last_start, s_val)
        e_val = max(s_val + 0.02, e_val)
        out.append(WordTiming(id=f"w_{i}", word=word, start_s=round(s_val, 4), end_s=round(e_val, 4)))
        last_start = s_val
    return out


def rebalance_scene_boundaries(
    boundaries: list[float],
    scenes: Sequence[dict[str, Any]],
    *,
    safe_max_s: float = STAGE1_SAFE_SCENE_TARGET_S,
    min_scene_s: float = 1.2,
    chapter_min_s: float = 1.8,
    chapter_target_max_s: float = 2.15,
) -> list[float]:
    """Clamp chapter cards safely and rebalance aligned boundaries so no scene breaches safe_max_s.

    Prevents chapter-card clamping from dumping excess duration into the following scene
    beyond safe_max_s (7.40s) and cascades/borrows headroom across neighboring scenes when needed.
    """
    b = [float(x) for x in boundaries]
    n = len(scenes)
    if n <= 1 or len(b) != n + 1:
        return b

    # 1. Enforce tight 1.8-2.15 s duration on editorial chapter cards WITHOUT pushing next scene > safe_max_s
    for idx, sc in enumerate(scenes[:-1]):
        if sc.get("layout_archetype") == "chapter_card_editorial":
            cur_d = b[idx + 1] - b[idx]
            target_d = max(chapter_min_s, min(chapter_target_max_s, cur_d))
            max_next = b[idx + 2] - 0.8
            desired_b = min(max_next, b[idx] + target_d)
            min_b_for_next = b[idx + 2] - safe_max_s
            if desired_b < min_b_for_next:
                # First try cascading excess forward into scene idx+2 if it has headroom
                if idx + 2 < n:
                    next2_dur = b[idx + 3] - b[idx + 2]
                    headroom = max(0.0, safe_max_s - next2_dur)
                    shift = min(min_b_for_next - desired_b, headroom)
                    if shift > 0.0:
                        # Shift b[idx+2] left (giving idx+2 more time, shrinking idx+1)
                        # Wait: moving b[idx+2] left shrinks idx+1 (b[idx+2]-b[idx+1]) and grows idx+2 (b[idx+3]-b[idx+2])
                        b[idx + 2] = round(b[idx + 2] - shift, 4)
                        min_b_for_next = b[idx + 2] - safe_max_s
                # Cap chapter-card reduction so next scene stays <= safe_max_s (never lengthen chapter card)
                safe_b = min(b[idx + 1], max(desired_b, min_b_for_next))
                b[idx + 1] = round(safe_b, 4)
            else:
                b[idx + 1] = round(desired_b, 4)

    # 2. Target trailing editorial end-card (scenes[-1]) at 1.8-2.4s while keeping preceding scenes in [1.2s, 7.45s]
    if n >= 2 and scenes[-1].get("layout_archetype") == "chapter_card_editorial":
        end_idx = n - 1
        target_end_d = min(2.4, max(1.8, float(scenes[-1].get("duration_s", 2.4))))
        desired_b = b[end_idx + 1] - target_end_d
        prev_dur = desired_b - b[end_idx - 1]
        if 1.2 <= prev_dur <= 7.45:
            b[end_idx] = round(desired_b, 4)
        elif prev_dur > 7.45 and n >= 3:
            overflow = prev_dur - 7.35
            prev2_dur = b[end_idx - 1] - b[end_idx - 2]
            headroom = max(0.0, 7.35 - prev2_dur)
            shift_prev2 = min(overflow, headroom)
            b[end_idx - 1] = round(b[end_idx - 1] + shift_prev2, 4)
            b[end_idx] = round(min(desired_b, b[end_idx - 1] + safe_max_s), 4)
        elif prev_dur > 7.45:
            b[end_idx] = round(min(desired_b, b[end_idx - 1] + safe_max_s), 4)
        elif prev_dur < 1.2:
            b[end_idx] = round(max(b[end_idx - 1] + 1.2, desired_b), 4)

    # 3. General post-alignment rebalancing pass: absorb any scene > safe_max_s into adjacent headroom
    for _pass in range(4):
        changed = False
        for i in range(n):
            dur_i = b[i + 1] - b[i]
            if dur_i <= safe_max_s + 1e-6:
                continue
            excess = dur_i - safe_max_s
            # Try spilling excess to the next scene (i + 1) by moving b[i + 1] left
            if i + 1 < n and excess > 1e-6:
                nxt_cap = safe_max_s
                nxt_dur = b[i + 2] - b[i + 1]
                headroom_r = max(0.0, nxt_cap - nxt_dur)
                give_r = min(excess, headroom_r)
                if give_r > 1e-6:
                    b[i + 1] = round(b[i + 1] - give_r, 4)
                    excess -= give_r
                    changed = True
            # Try spilling remaining excess to the previous scene (i - 1) by moving b[i] right
            if i - 1 >= 0 and excess > 1e-6:
                prev_cap = safe_max_s
                prev_dur = b[i] - b[i - 1]
                headroom_l = max(0.0, prev_cap - prev_dur)
                give_l = min(excess, headroom_l)
                if give_l > 1e-6:
                    b[i] = round(b[i] + give_l, 4)
                    excess -= give_l
                    changed = True
        if not changed:
            break

    return b


def validate_stage1_scene_durations(
    scenes: Sequence[dict[str, Any]],
    max_duration_s: float = STAGE1_MAX_SCENE_DURATION_S,
) -> None:
    """Fail-fast Stage 1 guard: raise RuntimeError if any scene exceeds max_duration_s (7.50s)."""
    offenders: list[str] = []
    for idx, sc in enumerate(scenes):
        dur = float(sc.get("duration_s", 0.0))
        if dur > max_duration_s + 1e-6:
            sid = str(sc.get("scene_id") or f"scene_{idx}")
            offenders.append(f"{sid}={dur:.2f}s")
    if offenders:
        raise RuntimeError(
            f"ERR_SCENE_DURATION_EXCEEDED: Stage 1 scene duration(s) exceed {max_duration_s:.2f}s ceiling: "
            + ", ".join(offenders)
        )


def _align_gemini_charon_wav_to_scenes(
    wav_path: Path,
    scenes: list[dict[str, Any]],
    audio_dir: Path,
) -> tuple[list[WordTiming], list[VisemeCue]]:
    """Run faster-whisper + Rhubarb v1.14.0 on Gemini Charon WAV and map timings onto scenes."""
    import soundfile as sf  # type: ignore[import-not-found]

    info = sf.info(str(wav_path))
    total_wav_dur = float(info.duration)
    if total_wav_dur <= 0.1:
        raise RuntimeError("ERR_TTS_FAILED: Gemini Charon WAV duration is <= 0.1s")

    transcript_text = "\n".join(str((sc.get("narration") or {}).get("text") or "").strip() for sc in scenes).strip()
    transcript_path = audio_dir / "transcript.txt"
    transcript_path.write_text(transcript_text, encoding="utf-8")

    try:
        aligned = align_external_wav(wav_path=wav_path, transcript_path=transcript_path)
    except Exception as exc:
        raise RuntimeError(f"ERR_TTS_FAILED: faster-whisper/Rhubarb alignment failed: {exc}") from exc

    raw_whisper_words = aligned.word_timings
    all_visemes = aligned.visemes
    if not raw_whisper_words:
        raise RuntimeError("ERR_TTS_FAILED: faster-whisper extracted zero spoken words from Charon WAV")

    script_tokens = [
        tok
        for sc in scenes
        for tok in str((sc.get("narration") or {}).get("text") or "").split()
    ]
    all_words = align_script_words_to_whisper_timings(script_tokens, raw_whisper_words)

    # Partition aligned words sequentially across scenes by each scene's script word ratio
    script_counts = [max(1, len(str((sc.get("narration") or {}).get("text") or "").split())) for sc in scenes]
    total_script_words = sum(script_counts)
    n_aligned = len(all_words)

    boundaries: list[float] = [0.0]
    word_cursor = 0
    for idx in range(len(scenes) - 1):
        take = max(1, int(round(n_aligned * (script_counts[idx] / float(total_script_words)))))
        next_cursor = min(n_aligned - (len(scenes) - 1 - idx), word_cursor + take)
        w_end = all_words[next_cursor - 1].end_s
        w_next = all_words[next_cursor].start_s
        b_time = max(boundaries[-1] + 0.5, min(total_wav_dur - 0.5, 0.5 * (w_end + w_next)))
        boundaries.append(round(b_time, 4))
        word_cursor = next_cursor
    boundaries.append(round(total_wav_dur, 4))

    boundaries = rebalance_scene_boundaries(boundaries, scenes)

    for idx, sc in enumerate(scenes):
        s0, s1 = boundaries[idx], boundaries[idx + 1]
        old_dur = float(sc.get("duration_s", 1.0))
        new_dur = round(max(0.5, s1 - s0), 4)
        sc["duration_s"] = new_dur

        sc_words = [
            {
                "id": wt.id,
                "word": wt.word,
                "start_s": round(max(0.0, wt.start_s - s0), 4),
                "end_s": round(min(new_dur, max(0.02, wt.end_s - s0)), 4),
            }
            for wt in all_words
            if s0 - 0.02 <= wt.start_s < s1 - 0.01
        ]
        sc_visemes = [
            {
                "start_s": round(max(0.0, v.start_s - s0), 4),
                "end_s": round(min(new_dur, v.end_s - s0), 4),
                "viseme": v.viseme,
            }
            for v in all_visemes
            if v.end_s > s0 and v.start_s < s1
        ]
        narration = dict(sc.get("narration") or {})
        narration["word_timings"] = sc_words
        narration["visemes"] = sc_visemes
        sc["narration"] = narration
        _stretch_scene_effects(sc, old_dur, new_dur)

    return all_words, all_visemes


def _synthesize_scenes_with_kokoro(
    scenes: list[dict[str, Any]],
    audio_dir: Path,
    voice_id: str,
    speed: float,
    max_pause_frames: int,
    scene_pad_s: float = 0.25,
) -> Path:
    """Synthesize every scene's English narration with Kokoro-82M and align durations/timings."""
    import soundfile as sf  # type: ignore[import-not-found]

    scene_wavs_dir = audio_dir / "kokoro_scenes"
    scene_wavs_dir.mkdir(parents=True, exist_ok=True)

    concat_chunks: list[np.ndarray] = []
    target_sr: int | None = None

    for idx, sc in enumerate(scenes):
        narration = dict(sc.get("narration") or {})
        text = str(narration.get("text") or "").strip()
        if not text:
            raise RuntimeError(f"ERR_TTS_FAILED: Scene {sc.get('scene_id', idx)} has empty narration text")

        scene_wav = scene_wavs_dir / f"scene_{idx:03d}.wav"
        try:
            res = synthesize_with_kokoro(
                text=text,
                output_wav=scene_wav,
                voice_id=voice_id,
                speed=speed,
                max_pause_frames=max_pause_frames,
            )
        except Exception as exc:
            if "ERR_TTS_FAILED" in str(exc):
                raise
            raise RuntimeError(f"ERR_TTS_FAILED: Kokoro synthesis failed on scene {sc.get('scene_id', idx)}: {exc}") from exc

        data, sr = sf.read(str(scene_wav), dtype="float32")
        if data.ndim > 1:
            data = np.mean(data, axis=1)
        if target_sr is None:
            target_sr = int(sr)
        elif int(sr) != target_sr:
            raise RuntimeError(f"ERR_TTS_FAILED: Mismatched Kokoro sample rate {sr} != {target_sr}")

        pad_samples = int(round(scene_pad_s * target_sr))
        if pad_samples > 0:
            data = np.concatenate([data, np.zeros(pad_samples, dtype=np.float32)])
        concat_chunks.append(data)

        old_dur_s = float(sc.get("duration_s", 1.0))
        new_dur_s = round(len(data) / float(target_sr), 4)
        sc["duration_s"] = new_dur_s

        narration["word_timings"] = [
            {"id": wt.id, "word": wt.word, "start_s": wt.start_s, "end_s": wt.end_s}
            for wt in res.word_timings
        ]
        narration["visemes"] = [
            {"start_s": round(v.start_s, 4), "end_s": round(v.end_s, 4), "viseme": v.viseme}
            for v in res.visemes
        ]
        sc["narration"] = narration
        _stretch_scene_effects(sc, old_dur_s, new_dur_s)

    if not concat_chunks or target_sr is None:
        raise RuntimeError("ERR_TTS_FAILED: No scenes synthesized")

    full_audio = np.concatenate(concat_chunks)
    out_wav = audio_dir / "narration_kokoro.wav"
    sf.write(str(out_wav), full_audio, target_sr)
    return out_wav


def _collect_word_timings(scenes: Sequence[dict[str, Any]]) -> list[WordTiming]:
    timings: list[WordTiming] = []
    cursor_s = 0.0
    for scene in scenes:
        dur_s = float(scene["duration_s"])
        narration = scene.get("narration", {})
        raw_words = narration.get("word_timings", [])
        if raw_words:
            for idx, w in enumerate(raw_words):
                timings.append(
                    WordTiming(
                        id=str(w.get("id", f"w_{idx}")),
                        word=str(w["word"]),
                        start_s=cursor_s + float(w["start_s"]),
                        end_s=cursor_s + float(w["end_s"]),
                    )
                )
        else:
            words = str(narration.get("text", "")).split()
            if words:
                step = dur_s / len(words)
                for idx, token in enumerate(words):
                    timings.append(
                        WordTiming(
                            id=f"w_{len(timings)}",
                            word=token,
                            start_s=cursor_s + idx * step,
                            end_s=cursor_s + (idx + 0.85) * step,
                        )
                    )
        cursor_s += dur_s
    return timings


def run_plan_and_audio(
    spec_path: Path,
    work_dir: Path,
    storage: StorageBackend | None = None,
    chunk_duration_s: float = 60.0,
    narration_wav: Path | None = None,
    plugins_dir: Path | None = None,
    engine_version: str = ENGINE_VERSION,
    allow_synthetic_test_audio: bool = False,
) -> dict[str, Any]:
    """Execute Stage 1 (plan_and_audio) and write plan_manifest.json + chunks_matrix.json."""
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    spec = validate_job_spec_file(spec_path)
    firewall_report = run_policy_firewall(spec, raise_on_fail=True)

    registry = (EffectRegistry(plugins_dir) if plugins_dir else EffectRegistry()).discover()
    history = VarietyHistory.load_from_storage(storage, work_dir)

    all_scenes: list[dict[str, Any]] = []
    for ch in spec.get("chapters", []):
        for sc in ch.get("scenes", []):
            all_scenes.append(dict(sc))

    audio_dir = work_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    voice_cfg = spec.get("voice", {})
    voice_engine = str(voice_cfg.get("engine", "gemini_charon"))
    tts_mode = "external_wav"

    if narration_wav is None:
        if allow_synthetic_test_audio:
            tts_mode = "synthetic_test"
        elif voice_engine in ("gemini_charon", "gemini_tts_charon", "external_wav"):
            tts_mode = voice_engine
            src_url = str(voice_cfg.get("audio_source_url") or "").strip()
            if not src_url:
                raise RuntimeError(
                    f"ERR_TTS_FAILED: voice.audio_source_url is required when voice.engine='{voice_engine}'"
                )
            local_raw = audio_dir / "narration_source_raw"
            local_wav = audio_dir / "narration_charon.wav"
            if src_url.startswith("drive://"):
                file_id = src_url.split("drive://", 1)[1].strip()
                if storage is None or not hasattr(storage, "download_by_id"):
                    raise RuntimeError("ERR_TTS_FAILED: Drive storage backend required to fetch audio_source_url")
                storage.download_by_id(file_id, local_raw)
                import subprocess
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                        "-i", str(local_raw), "-ac", "1", "-ar", "24000", "-c:a", "pcm_s16le", str(local_wav),
                    ],
                    check=True,
                    timeout=120,
                )
                narration_wav = local_wav
            elif Path(src_url).is_file():
                narration_wav = Path(src_url)
            else:
                raise RuntimeError(f"ERR_TTS_FAILED: voice.audio_source_url not found: {src_url}")
            _align_gemini_charon_wav_to_scenes(narration_wav, all_scenes, audio_dir)
        elif voice_engine == "kokoro_82m":
            tts_mode = "kokoro_82m"
            narration_wav = _synthesize_scenes_with_kokoro(
                scenes=all_scenes,
                audio_dir=audio_dir,
                voice_id=str(voice_cfg.get("voice_id", "am_michael")),
                speed=float(voice_cfg.get("speed", 1.0)),
                max_pause_frames=int(voice_cfg.get("pred_dur_pause_clamp_frames", 8)),
            )
        else:
            raise RuntimeError(f"ERR_TTS_FAILED: Unsupported voice.engine '{voice_engine}'")

    audio_duration_s = round(sum(float(sc["duration_s"]) for sc in all_scenes), 4)
    if all_scenes and not allow_synthetic_test_audio:
        last_sc = all_scenes[-1]
        old_last_dur = float(last_sc["duration_s"])
        new_last_dur = round(old_last_dur + FINAL_SCENE_TRAILING_HOLD_S, 4)
        last_sc["duration_s"] = new_last_dur
        _stretch_scene_effects(last_sc, old_last_dur, new_last_dur)

    if not allow_synthetic_test_audio:
        validate_stage1_scene_durations(all_scenes)

    # Govern effects & apply 4-tier CPU degradation per scene
    max_tier_used = 0
    cursor_s = 0.0
    governed_scenes: list[dict[str, Any]] = []
    for idx, sc in enumerate(all_scenes):
        dur_s = float(sc["duration_s"])
        req_events = [
            EffectEvent(
                effect_id=str(e["effect_id"]),
                start_s=float(e["start_s"]),
                duration_s=float(e["duration_s"]),
                intensity=e.get("intensity", "medium"),
                params=dict(e.get("params", {})),
            )
            for e in sc.get("effects", [])
        ]
        governed = select_and_govern_effects(
            req_events,
            scene_duration_s=dur_s,
            registry=registry,
            history=history,
            scene_index=idx,
            episode_time_offset_s=cursor_s,
        )
        degraded, tier = apply_four_tier_degradation(governed, registry, dur_s)
        max_tier_used = max(max_tier_used, tier)

        sc_copy = dict(sc)
        sc_copy["effects"] = [
            {
                "effect_id": ev.effect_id,
                "start_s": ev.start_s,
                "duration_s": ev.duration_s,
                "intensity": ev.intensity,
                "params": ev.params,
            }
            for ev in degraded
        ]
        sc_copy["_start_s"] = round(cursor_s, 4)
        sc_copy["_end_s"] = round(cursor_s + dur_s, 4)
        governed_scenes.append(sc_copy)
        cursor_s += dur_s

    total_duration_s = round(cursor_s, 4)
    word_timings = _collect_word_timings(governed_scenes)
    sfx_placements = compute_audio_sfx_placements(governed_scenes)

    if narration_wav is None:
        narration_wav = _synthesize_deterministic_narration_wav(
            word_timings=word_timings,
            duration_s=total_duration_s,
            output_wav=audio_dir / "narration_synth.wav",
        )
    sfx_events = build_transition_sfx_events(
        governed_scenes=governed_scenes,
        sfx_dir=audio_dir / "sfx",
        seed=int(spec.get("episode_meta", {}).get("seed", 2026)),
    )
    master_m4a = audio_dir / "master.m4a"
    mastering = master_audio_mix(
        voice_wav=narration_wav,
        output_m4a=master_m4a,
        word_timings=word_timings,
        duration_s=audio_duration_s,
        sfx_events=sfx_events,
    )
    speech_mod = measure_speech_modulation(master_m4a)
    if not allow_synthetic_test_audio and (
        speech_mod.rms_std_db < 2.5 or speech_mod.dynamic_range_db < 8.0
    ):
        raise RuntimeError(
            "ERR_SYNTHETIC_OR_SILENT_AUDIO: "
            f"rms_std_db={speech_mod.rms_std_db:.2f}, dynamic_range_db={speech_mod.dynamic_range_db:.2f}"
        )

    srt_path = audio_dir / "episode.srt"
    emit_srt(word_timings, srt_path)

    assets = spec.get("assets", {})
    asset_hashes = {
        k: hashlib.sha256(str(v).encode("utf-8")).hexdigest()[:12]
        for k, v in assets.items()
    }

    chunks: list[dict[str, Any]] = []
    cur_scenes: list[dict[str, Any]] = []
    cur_dur = 0.0
    for sc in governed_scenes:
        sc_dur = float(sc["duration_s"])
        if cur_scenes and (cur_dur + sc_dur > chunk_duration_s):
            c_idx = len(chunks)
            c_hash = compute_chunk_hash(cur_scenes, asset_hashes, engine_version)
            last_t = cur_scenes[-1].get("transition_out", {})
            rule = resolve_transition(
                str(last_t.get("situation_tag", "same_topic_continuation")),
                override_type=last_t.get("type"),
                override_duration_ms=last_t.get("duration_ms"),
            )
            chunks.append(
                {
                    "chunk_index": c_idx,
                    "chunk_hash": c_hash,
                    "remote_key": f"chunks/{spec['job_id']}/chunk_{c_idx:04d}_{c_hash}.mp4",
                    "start_s": cur_scenes[0]["_start_s"],
                    "end_s": cur_scenes[-1]["_end_s"],
                    "duration_s": round(cur_dur, 4),
                    "scenes": cur_scenes,
                    "boundary_transition_out": asdict(rule),
                }
            )
            cur_scenes = []
            cur_dur = 0.0
        cur_scenes.append(sc)
        cur_dur += sc_dur

    if cur_scenes:
        c_idx = len(chunks)
        c_hash = compute_chunk_hash(cur_scenes, asset_hashes, engine_version)
        last_t = cur_scenes[-1].get("transition_out", {})
        rule = resolve_transition(
            str(last_t.get("situation_tag", "ending_callback_cta")),
            override_type=last_t.get("type"),
            override_duration_ms=last_t.get("duration_ms"),
        )
        chunks.append(
            {
                "chunk_index": c_idx,
                "chunk_hash": c_hash,
                "remote_key": f"chunks/{spec['job_id']}/chunk_{c_idx:04d}_{c_hash}.mp4",
                "start_s": cur_scenes[0]["_start_s"],
                "end_s": cur_scenes[-1]["_end_s"],
                "duration_s": round(cur_dur, 4),
                "scenes": cur_scenes,
                "boundary_transition_out": asdict(rule),
            }
        )

    if storage is not None:
        storage.upload(master_m4a, f"jobs/{spec['job_id']}/master.m4a")
        storage.upload(srt_path, f"jobs/{spec['job_id']}/episode.srt")

    words_per_sec = round(len(word_timings) / max(0.1, total_duration_s), 3)
    spec_version = (
        spec.get("spec_version")
        or spec.get("episode_meta", {}).get("spec_version")
        or os.environ.get("SPEC_VERSION")
    )
    spec_file_id = (
        spec.get("spec_file_id")
        or spec.get("episode_meta", {}).get("spec_file_id")
        or os.environ.get("SPEC_FILE_ID")
        or os.environ.get("JOB_SPEC_DRIVE_ID")
    )
    manifest = {
        "engine_version": engine_version,
        "job_id": spec["job_id"],
        "episode_meta": spec["episode_meta"],
        "assets": assets,
        "delivery": spec["delivery"],
        "total_duration_s": total_duration_s,
        "master_audio_path": str(master_m4a),
        "srt_path": str(srt_path),
        "mastering_metrics": {
            "measured_i": mastering.measured_i,
            "measured_tp": mastering.measured_tp,
        },
        "speech_metrics": {
            "tts_engine": tts_mode,
            "total_words": len(word_timings),
            "words_per_sec": words_per_sec,
            "rms_std_db": speech_mod.rms_std_db,
            "dynamic_range_db": speech_mod.dynamic_range_db,
            "active_speech_ratio": speech_mod.active_speech_ratio,
        },
        "policy_firewall": asdict(firewall_report),
        "degradation_tier_used": max_tier_used,
        "sfx_placements": [asdict(p) for p in sfx_placements],
        "chunks": chunks,
    }
    if spec_version:
        manifest["spec_version"] = str(spec_version)
    if spec_file_id:
        manifest["spec_file_id"] = str(spec_file_id)
    if isinstance(spec.get("episode_tags"), list):
        manifest["episode_tags"] = spec["episode_tags"]

    manifest_path = work_dir / "plan_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if storage is not None:
        history.save_to_storage(storage, work_dir)
        storage.upload(manifest_path, f"jobs/{spec['job_id']}/plan_manifest.json")

    matrix_path = work_dir / "chunks_matrix.json"
    matrix_path.write_text(
        json.dumps([c["chunk_index"] for c in chunks]),
        encoding="utf-8",
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 1: Plan, Policy Gate, Audio Mastering & Chunk Slicing")
    parser.add_argument("spec_path", type=Path, nargs="?", default=None)
    parser.add_argument("--job-spec-drive-id", type=str, default=None)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--storage-dir", type=Path, default=None)
    parser.add_argument("--drive-folder-id", type=str, default=None)
    parser.add_argument("--chunk-duration-s", type=float, default=60.0)
    parser.add_argument("--allow-synthetic-test-audio", action="store_true", default=False)
    args = parser.parse_args(argv)

    storage = (
        build_storage_backend(storage_dir=args.storage_dir, drive_folder_id=args.drive_folder_id)
        if (args.storage_dir or args.drive_folder_id)
        else None
    )
    spec_path = args.spec_path
    if args.job_spec_drive_id:
        os.environ.setdefault("SPEC_FILE_ID", str(args.job_spec_drive_id))
        if not isinstance(storage, GoogleDriveStorageBackend):
            storage = GoogleDriveStorageBackend(folder_id=args.drive_folder_id or "1oAmzebAFnokyPJGFq5aAkrT_oPkjwMOa")
        spec_path = Path(args.work_dir) / "job_spec.json"
        storage.download_by_id(args.job_spec_drive_id, spec_path)
    if spec_path is None:
        raise ValueError("Either spec_path or --job-spec-drive-id must be provided")

    manifest = run_plan_and_audio(
        spec_path=spec_path,
        work_dir=args.work_dir,
        storage=storage,
        chunk_duration_s=args.chunk_duration_s,
        allow_synthetic_test_audio=args.allow_synthetic_test_audio,
    )
    print(json.dumps({"job_id": manifest["job_id"], "chunks": len(manifest["chunks"])}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
