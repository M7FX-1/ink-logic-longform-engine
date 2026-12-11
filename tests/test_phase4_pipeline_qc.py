"""Phase 4 Tests: 13-Rule Transitions, Policy Firewall, Chunked Matrix Resume & 5-Gate QC."""

from __future__ import annotations

import copy
import json
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest

from engine.pipeline.plan_and_audio import run_plan_and_audio
from engine.pipeline.render_chunk import render_chunk_from_manifest
from engine.pipeline.stitch_and_deliver import run_stitch_and_deliver
from engine.policy.firewall import PolicyFirewallError, run_policy_firewall
from engine.qc.gates import compute_kiv_routing, run_full_qc_gates
from engine.render.backend import create_canvas
from engine.render.pipe import FFmpegVideoPipe
from engine.storage import LocalStorageBackend
from engine.transitions.compositor import (
    _probe_stream_info,
    concat_copy,
    render_ink_wipe_maskedmerge,
    render_opencv_slice,
    render_xfade_slice,
)
from engine.transitions.rules import (
    TRANSITION_RULES,
    compute_audio_sfx_placements,
    resolve_transition,
)


def _build_valid_30s_spec(pillar: str = "R3_historical_blunders") -> dict:
    """Build a schema-valid 30-second (6 x 5s) spec with 6 distinct layout archetypes."""
    layouts = [
        "host_3a_editorial_inset",
        "full_bleed_diagram",
        "split_screen_comparison",
        "map_route_canvas",
        "timeline_scroll",
        "chapter_card_editorial",
    ]
    situations = [
        ("hook_cold_open_beat", "hard_cut", 0),
        ("hook_to_body_interrupt", "ink_wipe", 367),
        ("time_jump_major", "cross_dissolve", 533),
        ("drill_down_reveal", "zoom_through", 433),
        ("chapter_break", "page_turn", 533),
        ("ending_callback_cta", "fade_to_paper", 500),
    ]
    scenes = []
    for idx in range(6):
        stag, ttype, tdur = situations[idx]
        scenes.append(
            {
                "scene_id": f"s0{idx + 1}_scene",
                "layout_archetype": layouts[idx],
                "duration_s": 5.0,
                "narration": {
                    "text": f"In historical episode beat {idx + 1}, engineers tested a bold mechanism.",
                    "word_timings": [
                        {"id": f"w_{idx}_1", "word": "In", "start_s": 0.1, "end_s": 0.5},
                        {"id": f"w_{idx}_2", "word": "episode", "start_s": 0.6, "end_s": 1.4},
                        {"id": f"w_{idx}_3", "word": "beat", "start_s": 1.5, "end_s": 2.4},
                        {"id": f"w_{idx}_4", "word": "engineers", "start_s": 2.5, "end_s": 3.5},
                        {"id": f"w_{idx}_5", "word": "tested", "start_s": 3.6, "end_s": 4.7},
                    ],
                },
                "characters": [
                    {
                        "actor_id": "host_3a",
                        "rig_type": "layered_anchor_3a",
                        "acting_mode": "lip_sync",
                        "anchor_xy": [0.22, 0.58],
                        "scale": 0.9,
                        "expression_beats": [
                            {"start_s": 0.0, "emotion": "curious", "intensity": 0.65, "pose": "open_palm_explain"}
                        ],
                    }
                ],
                "props": [],
                "effects": [
                    {
                        "effect_id": "fx_cam_ken_burns_drift",
                        "start_s": 0.0,
                        "duration_s": 5.0,
                        "intensity": "subtle",
                        "params": {"zoom_start": 1.0, "zoom_end": 1.04},
                    }
                ],
                "burn_in_callout": {
                    "enabled": True,
                    "style": "editorial_ink_underline",
                    "text": f"BEAT {idx + 1}",
                },
                "transition_out": {
                    "situation_tag": stag,
                    "type": ttype,
                    "duration_ms": tdur,
                },
            }
        )

    return {
        "schema_version": "1.0.0",
        "job_id": "PHASE4-SMOKE-30S",
        "episode_meta": {
            "title": "Phase 4 30-Second Deterministic Smoke Episode",
            "pillar": pillar,
            "seed": 20261211,
            "target_resolution": [1920, 1080],
            "fps": 30,
            "audio_loudness_lufs": -14.0,
            "subtitles_mode": "soft_srt_plus_hook_callouts",
        },
        "voice": {
            "engine": "gemini_charon",
            "voice_id": "am_michael",
            "speed": 1.0,
            "pred_dur_pause_clamp_frames": 8,
            "audio_source_url": None,
        },
        "audio_bed": {
            "room_tone_asset_id": "room_tone_paper_studio_01.wav",
            "room_tone_db": -40.0,
            "music_tracks": [
                {
                    "asset_id": "yt_lib_curious_strings_04.wav",
                    "license_verified": "youtube_audio_library",
                    "start_s": 0.0,
                    "end_s": 30.0,
                    "base_gain_db": -22.0,
                    "duck_gain_db": -30.0,
                }
            ],
        },
        "variety_constraints": {
            "recent_episode_hooks": ["fx_ink_wipe_feathered"],
            "banned_opening_effect": "fx_ink_wipe_feathered",
            "min_distinct_layouts": 6,
            "max_static_hold_s": 2.5,
            "r1_medical_advice_firewall": pillar.startswith("R1_"),
        },
        "assets": {
            "paper_bg": "builtin://textures/warm_parchment_1080p.png",
        },
        "chapters": [
            {"chapter_id": "ch01", "title": "Act I", "scenes": scenes[:2]},
            {"chapter_id": "ch02", "title": "Act II", "scenes": scenes[2:4]},
            {"chapter_id": "ch03", "title": "Act III", "scenes": scenes[4:6]},
        ],
        "delivery": {
            "drive_folder_id": "example_private_drive_folder_id",
            "n8n_callback_url": None,
        },
    }


def _make_tiny_clip(path: Path, color: tuple[int, int, int, int], frames: int = 30, w: int = 640, h: int = 360) -> Path:
    canvas = create_canvas(w, h, backend="skia")
    with FFmpegVideoPipe(path, width=w, height=h, fps=30) as pipe:
        for i in range(frames):
            canvas.clear(color)
            canvas.draw_circle(120.0 + i * 8.0, 180.0, 40.0, fill=(28, 26, 24, 255))
            pipe.write_frame(canvas.to_raw_rgba_bytes())
    return path


# ---------------------------------------------------------------------------
# 1. 13-Rule Transition Engine & Backends
# ---------------------------------------------------------------------------


def test_13_transition_rules_and_jl_sfx_offsets() -> None:
    assert len(TRANSITION_RULES) == 13
    expected_tags = [
        "hook_cold_open_beat",
        "hook_to_body_interrupt",
        "chapter_break",
        "midpoint_reframe",
        "time_jump_major",
        "drill_down_reveal",
        "spatial_or_contrast_pivot",
        "subtopic_shift",
        "conceptual_analogy",
        "breather_entry",
        "clause_reframe_or_pose",
        "same_topic_continuation",
        "ending_callback_cta",
    ]
    for idx, tag in enumerate(expected_tags, start=1):
        rule = resolve_transition(tag)
        assert rule.priority == idx
        assert rule.situation_tag == tag

    spec = _build_valid_30s_spec()
    all_scenes = [s for ch in spec["chapters"] for s in ch["scenes"]]
    placements = compute_audio_sfx_placements(all_scenes)
    assert len(placements) == 6
    # Scene 2 has hook_to_body_interrupt -> J-Cut -133 ms
    assert placements[1].cut_mode == "j_cut"
    assert placements[1].audio_entry_s == pytest.approx(10.0 - 0.133, abs=0.002)
    assert placements[1].sfx_asset_id == "brush_whoosh_01.wav"


def test_transition_backends_render_valid_slices(tmp_path: Path) -> None:
    clip_a = _make_tiny_clip(tmp_path / "a.mp4", (246, 240, 228, 255), frames=30)
    clip_b = _make_tiny_clip(tmp_path / "b.mp4", (214, 156, 66, 255), frames=30)

    c_out = concat_copy([clip_a, clip_b], tmp_path / "concat.mp4")
    assert _probe_stream_info(c_out)[2] == 60

    xf_out = render_xfade_slice(clip_a, clip_b, 400, tmp_path / "xfade.mp4")
    assert xf_out.stat().st_size > 1000

    iw_out = render_ink_wipe_maskedmerge(clip_a, clip_b, 367, tmp_path / "ink_wipe.mp4")
    assert iw_out.stat().st_size > 1000

    for ttype in ("zoom_through", "whip_pan", "page_turn", "fade_to_paper"):
        ocv_out = render_opencv_slice(clip_a, clip_b, ttype, 333, tmp_path / f"{ttype}.mp4")
        _, _, pkts, _ = _probe_stream_info(ocv_out)
        assert pkts == 10


# ---------------------------------------------------------------------------
# 2. Pre-Render Policy Firewall (ERR_POLICY_FIREWALL)
# ---------------------------------------------------------------------------


def test_policy_firewall_pass_and_rejections() -> None:
    spec = _build_valid_30s_spec()
    rep = run_policy_firewall(spec)
    assert rep.passed is True
    assert rep.distinct_layouts == 6

    # < 6 distinct layouts
    bad_layouts = copy.deepcopy(spec)
    bad_layouts["chapters"][0]["scenes"][1]["layout_archetype"] = "map_route_canvas"
    with pytest.raises(PolicyFirewallError) as exc_info:
        run_policy_firewall(bad_layouts)
    assert exc_info.value.error_code == "ERR_POLICY_FIREWALL"

    # Back-to-back repeat
    bad_repeat = copy.deepcopy(spec)
    bad_repeat["chapters"][0]["scenes"][1]["layout_archetype"] = "host_3a_editorial_inset"
    with pytest.raises(PolicyFirewallError):
        run_policy_firewall(bad_repeat)

    # Static hold > 2.5s
    bad_hold = copy.deepcopy(spec)
    bad_hold["chapters"][0]["scenes"][0]["effects"] = []
    with pytest.raises(PolicyFirewallError):
        run_policy_firewall(bad_hold)

    # R1 Medical-Advice Firewall: prescriptive phrasing
    bad_r1_text = copy.deepcopy(spec)
    bad_r1_text["episode_meta"]["pillar"] = "R1_body_brain"
    bad_r1_text["chapters"][0]["scenes"][0]["narration"]["text"] = (
        "You should take this supplement daily because this cures your fatigue."
    )
    with pytest.raises(PolicyFirewallError) as r1_exc:
        run_policy_firewall(bad_r1_text)
    assert "R1 Medical-Advice Firewall" in str(r1_exc.value)

    # R1 Medical-Advice Firewall: medical attire on Host 3A
    bad_r1_attire = copy.deepcopy(spec)
    bad_r1_attire["episode_meta"]["pillar"] = "R1_body_brain"
    bad_r1_attire["chapters"][0]["scenes"][0]["characters"][0]["expression_beats"][0]["pose"] = "white_coat_point"
    with pytest.raises(PolicyFirewallError):
        run_policy_firewall(bad_r1_attire)

    # AI-generated music rejected
    bad_music = copy.deepcopy(spec)
    bad_music["audio_bed"]["music_tracks"][0]["asset_id"] = "suno_ai_generated_bg.wav"
    with pytest.raises(PolicyFirewallError):
        run_policy_firewall(bad_music)


# ---------------------------------------------------------------------------
# 3. End-to-End 30s Deterministic Smoke Test + Chunk Resume / Cache-Hit Test
# ---------------------------------------------------------------------------


def test_30s_smoke_determinism_chunk_resume_and_qc(tmp_path: Path) -> None:
    spec = _build_valid_30s_spec()
    spec_path = tmp_path / "smoke_30s.json"
    spec_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")

    storage = LocalStorageBackend(tmp_path / "storage")

    # Determinism check: plan twice -> identical SHA-256 chunk hashes
    m1 = run_plan_and_audio(
        spec_path, tmp_path / "work1", storage=storage, chunk_duration_s=10.0, allow_synthetic_test_audio=True
    )
    m2 = run_plan_and_audio(
        spec_path, tmp_path / "work2", storage=storage, chunk_duration_s=10.0, allow_synthetic_test_audio=True
    )
    assert len(m1["chunks"]) == 3
    assert [c["chunk_hash"] for c in m1["chunks"]] == [c["chunk_hash"] for c in m2["chunks"]]

    # Render all 3 chunks
    for ch in m1["chunks"]:
        res = render_chunk_from_manifest(m1, ch["chunk_index"], tmp_path / "work1", storage)
        assert res["cache_hit"] is False
        assert res["frames_rendered"] == 300

    # Stitch & run full 5-gate QC
    report1 = run_stitch_and_deliver(m1, tmp_path / "work1", storage, chunks_cache_hit=0)
    assert report1["status"] == "SUCCESS"
    assert report1["kiv_routing_recommendation"] == "PROCEED"
    assert all(v == "PASS" for v in report1["qc_checks"].values())
    assert Path(tmp_path / "work1" / "output" / "PHASE4-SMOKE-30S.mp4").is_file()
    assert Path(tmp_path / "work1" / "audio" / "episode.srt").is_file()

    # Chunk Resume & Cache-Hit Test: delete chunk 1, re-run all 3 chunks
    storage.delete(m1["chunks"][1]["remote_key"])
    cache_hits = 0
    for ch in m1["chunks"]:
        res = render_chunk_from_manifest(m1, ch["chunk_index"], tmp_path / "work_resume", storage)
        if ch["chunk_index"] in (0, 2):
            assert res["cache_hit"] is True
            assert res["frames_rendered"] == 0
            cache_hits += 1
        else:
            assert res["cache_hit"] is False
            assert res["frames_rendered"] == 300
    assert cache_hits == 2

    report2 = run_stitch_and_deliver(m1, tmp_path / "work_resume", storage, chunks_cache_hit=cache_hits)
    assert report2["status"] == "SUCCESS"
    assert report2["metrics"]["chunks_cache_hit"] == 2
    assert all(v == "PASS" for v in report2["qc_checks"].values())


# ---------------------------------------------------------------------------
# 4. Negative QC Gate Tests (ERR_DEAD_AIR, ERR_FREEZE_OR_BLACK, ERR_SAFE_ZONE_CLIP)
# ---------------------------------------------------------------------------


def test_negative_qc_gates_detect_dead_air_black_and_blank_hook(tmp_path: Path) -> None:
    # Create a 4-second video with black frames + blank 0.10s hook + silent audio
    vid = tmp_path / "black.mp4"
    canvas = create_canvas(640, 360, backend="skia")
    with FFmpegVideoPipe(vid, width=640, height=360, fps=30) as pipe:
        for _ in range(120):
            canvas.clear((0, 0, 0, 255))
            pipe.write_frame(canvas.to_raw_rgba_bytes())

    # 4-second silent WAV
    wav_p = tmp_path / "silent.wav"
    with wave.open(str(wav_p), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(48000)
        wf.writeframes(np.zeros(48000 * 4, dtype=np.int16).tobytes())

    muxed = tmp_path / "bad_muxed.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(vid),
            "-i",
            str(wav_p),
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-ar",
            "48000",
            "-shortest",
            str(muxed),
        ],
        check=True,
    )

    qc = run_full_qc_gates(muxed, sample_times_s=(1.0, 2.5))
    assert qc.passed is False
    assert "ERR_DEAD_AIR" in qc.error_codes
    assert "ERR_FREEZE_OR_BLACK" in qc.error_codes
    assert "ERR_SAFE_ZONE_CLIP" in qc.error_codes
    assert compute_kiv_routing(qc, policy_passed=True) == "REPAIR_OR_REJECT"


def test_tts_hard_fail_and_flat_tone_qc_rejection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    spec = _build_valid_30s_spec()
    spec_path = tmp_path / "tts_fail.json"
    spec_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")

    def _fail_kokoro(*_args, **_kwargs):
        raise RuntimeError("ERR_TTS_FAILED: simulated missing Kokoro weights")

    with pytest.raises(RuntimeError, match="ERR_TTS_FAILED"):
        run_plan_and_audio(spec_path, tmp_path / "work_fail_charon", allow_synthetic_test_audio=False)

    spec["voice"]["engine"] = "kokoro_82m"
    spec_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    monkeypatch.setattr("engine.pipeline.plan_and_audio.synthesize_with_kokoro", _fail_kokoro)
    with pytest.raises(RuntimeError, match="ERR_TTS_FAILED"):
        run_plan_and_audio(spec_path, tmp_path / "work_fail", allow_synthetic_test_audio=False)

    # Flat 440 Hz sine-tone audio normalized near -14 LUFS must still fail ERR_SYNTHETIC_OR_SILENT_AUDIO
    vid = tmp_path / "motion.mp4"
    _make_tiny_clip(vid, (246, 240, 228, 255), frames=90)
    tone_wav = tmp_path / "flat_tone.wav"
    t = np.arange(48000 * 3, dtype=np.float32) / 48000.0
    pcm = (0.28 * np.sin(2.0 * np.pi * 440.0 * t) * 32767.0).astype(np.int16)
    with wave.open(str(tone_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(48000)
        wf.writeframes(pcm.tobytes())

    muxed = tmp_path / "flat_tone_muxed.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(vid), "-i", str(tone_wav),
            "-c:v", "copy", "-c:a", "aac", "-ar", "48000", "-shortest", str(muxed),
        ],
        check=True,
    )
    qc = run_full_qc_gates(muxed, sample_times_s=(0.5, 1.5, 2.5))
    assert qc.passed is False
    assert qc.speech_modulation == "FAIL"
    assert "ERR_SYNTHETIC_OR_SILENT_AUDIO" in qc.error_codes
