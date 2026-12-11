"""Stage 1: Validate Spec & Policy Firewall, Master Audio + SRT, Slice Content-Addressed Chunks."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import wave
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from engine.audio.captions import emit_srt
from engine.audio.mixer import master_audio_mix
from engine.audio.visemes import WordTiming
from engine.effects.governor import (
    EffectEvent,
    VarietyHistory,
    apply_four_tier_degradation,
    select_and_govern_effects,
)
from engine.effects.registry import EffectRegistry
from engine.policy.firewall import run_policy_firewall
from engine.storage import GoogleDriveStorageBackend, LocalStorageBackend, StorageBackend, build_storage_backend
from engine.transitions.rules import compute_audio_sfx_placements, resolve_transition
from engine.validate_spec import validate_job_spec_file

ENGINE_VERSION = "4.0.0"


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
    """Synthesize deterministic speech-cadence test narration WAV when external audio is absent."""
    n_samples = max(1, int(round(duration_s * sample_rate)))
    t = np.arange(n_samples, dtype=np.float32) / float(sample_rate)
    # Continuous subtle carrier + syllable bursts aligned to word_timings (zero >2.5s dead air)
    sig = 0.08 * np.sin(2.0 * np.pi * 155.0 * t) + 0.04 * np.sin(2.0 * np.pi * 310.0 * t)
    for wt in word_timings:
        i0 = max(0, min(n_samples, int(round(wt.start_s * sample_rate))))
        i1 = max(i0, min(n_samples, int(round(wt.end_s * sample_rate))))
        if i1 > i0:
            env = np.hanning(i1 - i0).astype(np.float32)
            sig[i0:i1] += 0.28 * env * np.sin(2.0 * np.pi * 210.0 * t[i0:i1])

    pcm = np.clip(sig * 22000.0, -32767, 32767).astype(np.int16)
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(output_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return output_wav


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

    # Master audio + emit UTF-8 .srt
    audio_dir = work_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    if narration_wav is None:
        narration_wav = _synthesize_deterministic_narration_wav(
            word_timings=word_timings,
            duration_s=total_duration_s,
            output_wav=audio_dir / "narration_synth.wav",
        )
    master_m4a = audio_dir / "master.m4a"
    mastering = master_audio_mix(
        voice_wav=narration_wav,
        output_m4a=master_m4a,
        word_timings=word_timings,
        duration_s=total_duration_s,
    )
    srt_path = audio_dir / "episode.srt"
    emit_srt(word_timings, srt_path)

    # Asset hashes for content-addressed chunk keys
    assets = spec.get("assets", {})
    asset_hashes = {
        k: hashlib.sha256(str(v).encode("utf-8")).hexdigest()[:12]
        for k, v in assets.items()
    }

    # Slice timeline into chunk manifests (<= chunk_duration_s per chunk, aligned to scene boundaries)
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

    manifest = {
        "engine_version": engine_version,
        "job_id": spec["job_id"],
        "episode_meta": spec["episode_meta"],
        "delivery": spec["delivery"],
        "total_duration_s": total_duration_s,
        "master_audio_path": str(master_m4a),
        "srt_path": str(srt_path),
        "mastering_metrics": {
            "measured_i": mastering.measured_i,
            "measured_tp": mastering.measured_tp,
        },
        "policy_firewall": asdict(firewall_report),
        "degradation_tier_used": max_tier_used,
        "sfx_placements": [asdict(p) for p in sfx_placements],
        "chunks": chunks,
    }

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
    args = parser.parse_args(argv)

    storage = (
        build_storage_backend(storage_dir=args.storage_dir, drive_folder_id=args.drive_folder_id)
        if (args.storage_dir or args.drive_folder_id)
        else None
    )
    spec_path = args.spec_path
    if args.job_spec_drive_id:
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
    )
    print(json.dumps({"job_id": manifest["job_id"], "chunks": len(manifest["chunks"])}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
