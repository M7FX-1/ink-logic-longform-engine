"""v5.3.3 Regression Tests: Transition Duration Preservation, Tail Freeze-Padding & Trailing Hold."""

from __future__ import annotations

import json
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest

from engine.pipeline.plan_and_audio import ENGINE_VERSION, run_plan_and_audio
from engine.pipeline.stitch_and_deliver import _mux_video_and_audio, _probe_media_duration_s
from engine.qc.gates import probe_video_integrity
from engine.render.backend import create_canvas
from engine.render.pipe import FFmpegVideoPipe
from engine.transitions.compositor import _probe_stream_info, stitch_with_transitions
from engine.transitions.rules import TransitionRule
from tests.test_phase4_pipeline_qc import _build_valid_30s_spec


def _make_test_clip(path: Path, color: tuple[int, int, int, int], frames: int = 60, w: int = 320, h: int = 180) -> Path:
    canvas = create_canvas(w, h, backend="skia")
    with FFmpegVideoPipe(path, width=w, height=h, fps=30) as pipe:
        for i in range(frames):
            canvas.clear(color)
            canvas.draw_circle(60.0 + i * 3.0, 90.0, 24.0, fill=(28, 26, 24, 255))
            pipe.write_frame(canvas.to_raw_rgba_bytes())
    return path


def _make_aac_audio(path: Path, duration_s: float, sample_rate: int = 48000) -> Path:
    wav_path = path.with_suffix(".wav")
    n_samples = int(round(duration_s * sample_rate))
    t = np.arange(n_samples, dtype=np.float32) / float(sample_rate)
    # Modulated signal so audio stream is non-silent throughout
    env = 0.25 + 0.20 * np.sin(2.0 * np.pi * 2.0 * t)
    sig = env * np.sin(2.0 * np.pi * 220.0 * t)
    pcm = np.clip(sig * 32767.0, -32768.0, 32767.0).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(wav_path),
            "-ar",
            str(sample_rate),
            "-ac",
            "2",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    wav_path.unlink(missing_ok=True)
    return path


def test_engine_version_is_533() -> None:
    assert ENGINE_VERSION == "5.3.5"


@pytest.mark.parametrize(
    "backend,transition_type",
    [
        ("ffmpeg_xfade", "cross_dissolve"),
        ("maskedmerge", "ink_wipe"),
        ("opencv_slice", "fade_to_paper"),
    ],
)
def test_stitch_with_transitions_preserves_total_duration(
    tmp_path: Path, backend: str, transition_type: str
) -> None:
    """Chunk transitions must not net-drop duration_ms at chunk boundaries."""
    c0 = _make_test_clip(tmp_path / "c0.mp4", (240, 232, 220, 255), frames=60)  # 2.0s
    c1 = _make_test_clip(tmp_path / "c1.mp4", (220, 235, 240, 255), frames=60)  # 2.0s
    c2 = _make_test_clip(tmp_path / "c2.mp4", (235, 225, 235, 255), frames=60)  # 2.0s

    d0 = _probe_stream_info(c0)[3]
    d1 = _probe_stream_info(c1)[3]
    d2 = _probe_stream_info(c2)[3]
    expected_total = d0 + d1 + d2

    rule = TransitionRule(
        priority=5,
        situation_tag="time_jump_major",
        transition_type=transition_type,
        backend=backend,  # type: ignore[arg-type]
        duration_ms=400,
        cut_mode="soft",
        audio_offset_ms=0,
        word_anticipation_ms=0,
        sfx_asset_default=None,
        sfx_offset_ms=0,
        sfx_gain_db_rel_vo=-14.0,
    )
    rules = [rule, rule]

    stitched = tmp_path / f"stitched_{backend}.mp4"
    stitch_with_transitions([c0, c1, c2], rules, stitched, fps=30)
    _, _, nb_frames, stitched_dur = _probe_stream_info(stitched)

    # Without the v5.3.3 fix, 2x 400ms transitions would drop 0.80s (5.20s instead of 6.00s).
    assert abs(stitched_dur - expected_total) <= 0.07, (
        f"Expected ~{expected_total:.3f}s, got {stitched_dur:.3f}s (frames={nb_frames})"
    )


def test_mux_video_and_audio_freeze_pads_when_video_shorter_than_audio_plus_04(tmp_path: Path) -> None:
    """When video_dur < audio_dur + 0.4 (e.g. 0.31s shorter), tpad clones final frame instead of -shortest."""
    vid = _make_test_clip(tmp_path / "short_video.mp4", (246, 240, 228, 255), frames=60)  # 2.00s
    aud = _make_aac_audio(tmp_path / "longer_audio.m4a", duration_s=2.31)  # 0.31s longer than video

    audio_in_dur = _probe_media_duration_s(aud, "a:0")
    out_mp4 = tmp_path / "muxed_padded.mp4"
    _mux_video_and_audio(vid, aud, out_mp4, fps=30)

    v_dur, a_dur, pkts, tb = probe_video_integrity(out_mp4, expected_fps=30)
    assert tb == "1/15360"
    # Audio must NOT be truncated
    assert a_dur >= audio_in_dur - 0.05
    # Video must be freeze-padded to at least audio_dur + 0.4 (within 1 frame tolerance)
    assert v_dur >= audio_in_dur + 0.35
    assert abs(pkts - int(round(v_dur * 30))) <= 1


def test_mux_video_and_audio_stream_copies_when_video_has_sufficient_tail(tmp_path: Path) -> None:
    """When video_dur >= audio_dur + 0.4, stream-copy preserves both without truncation."""
    vid = _make_test_clip(tmp_path / "long_video.mp4", (246, 240, 228, 255), frames=90)  # 3.00s
    aud = _make_aac_audio(tmp_path / "shorter_audio.m4a", duration_s=2.40)  # video is +0.60s longer

    audio_in_dur = _probe_media_duration_s(aud, "a:0")
    out_mp4 = tmp_path / "muxed_copy.mp4"
    _mux_video_and_audio(vid, aud, out_mp4, fps=30)

    v_dur, a_dur, _, tb = probe_video_integrity(out_mp4, expected_fps=30)
    assert tb == "1/15360"
    assert a_dur >= audio_in_dur - 0.05
    assert v_dur >= 2.95


def test_plan_and_audio_adds_trailing_hold_beyond_master_m4a(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real TTS/aligned runs must add >= 0.5s trailing hold on the final scene beyond master.m4a end."""
    from engine.audio.visemes import VisemeCue, WordTiming

    # Create a 6.0s speech-modulated WAV
    sr = 24000
    dur = 6.0
    t = np.arange(int(dur * sr), dtype=np.float32) / float(sr)
    mod_env = 0.02 + 0.45 * np.maximum(0.0, np.sin(2.0 * np.pi * 1.5 * t))
    sig = mod_env * np.sin(2.0 * np.pi * 200.0 * t)
    pcm = np.clip(sig * 32767.0, -32768.0, 32767.0).astype(np.int16)
    wav_path = tmp_path / "charon_6s.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    def _fake_align(wav_p: Path, scenes: list[dict], audio_dir: Path):
        for sc in scenes:
            sc["duration_s"] = 1.0
        return (
            [WordTiming(id="w_0", word="Hello", start_s=0.1, end_s=5.8)],
            [VisemeCue(start_s=0.1, end_s=5.8, viseme="A")],
        )

    monkeypatch.setattr("engine.pipeline.plan_and_audio._align_gemini_charon_wav_to_scenes", _fake_align)

    spec = _build_valid_30s_spec()
    spec["job_id"] = "TEST-TRAILING-HOLD"
    spec["voice"]["audio_source_url"] = str(wav_path)
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")

    manifest = run_plan_and_audio(spec_path, tmp_path / "work", allow_synthetic_test_audio=False)
    master_m4a = Path(manifest["master_audio_path"])
    master_dur = _probe_media_duration_s(master_m4a, "a:0")
    last_scene_end = float(manifest["chunks"][-1]["scenes"][-1]["_end_s"])
    assert last_scene_end >= master_dur + 0.45, (
        f"Expected final scene end ({last_scene_end:.3f}s) >= master.m4a ({master_dur:.3f}s) + 0.5s"
    )
