"""Universal Fallback Path: faster-whisper (small, int8) + Rhubarb Lip Sync v1.14.0."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from engine.audio.visemes import (
    PRESTON_BLAIR_VISEMES,
    VisemeCue,
    WordTiming,
    enforce_viseme_min_hold,
)


@dataclass(frozen=True)
class FallbackAlignmentResult:
    word_timings: list[WordTiming]
    visemes: list[VisemeCue]


def find_rhubarb_binary(explicit_path: Path | None = None) -> Path:
    """Locate the Rhubarb Lip Sync v1.14.0 binary."""
    if explicit_path and explicit_path.is_file():
        return explicit_path
    found = shutil.which("rhubarb")
    if found:
        return Path(found)
    raise FileNotFoundError("rhubarb binary not found in PATH")


def parse_rhubarb_json(payload: dict[str, Any], min_hold_s: float = 0.050) -> list[VisemeCue]:
    """Parse Rhubarb --extendedShapes GHX -f json output into normalized VisemeCues."""
    mouth_cues = payload.get("mouthCues", [])
    raw: list[VisemeCue] = []
    for cue in mouth_cues:
        shape = str(cue.get("value", "X")).upper()
        if shape not in PRESTON_BLAIR_VISEMES:
            shape = "X"
        start_s = float(cue["start"])
        end_s = float(cue["end"])
        if end_s > start_s:
            raw.append(VisemeCue(start_s=start_s, end_s=end_s, viseme=shape))
    return enforce_viseme_min_hold(raw, min_hold_s=min_hold_s)


def run_rhubarb_lipsync(
    wav_path: Path,
    dialog_file: Path | None = None,
    rhubarb_bin: Path | None = None,
    min_hold_s: float = 0.050,
) -> list[VisemeCue]:
    """Run headless Rhubarb Lip Sync v1.14.0 with --extendedShapes GHX -f json."""
    binary = find_rhubarb_binary(rhubarb_bin)
    cmd = [
        str(binary),
        "--extendedShapes",
        "GHX",
        "-f",
        "json",
        "--machineReadable",
    ]
    if dialog_file is not None:
        cmd.extend(["--dialogFile", str(dialog_file)])
    cmd.append(str(wav_path))

    proc = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=300)
    payload = json.loads(proc.stdout)
    return parse_rhubarb_json(payload, min_hold_s=min_hold_s)


def _load_audio_16k_mono_f32(wav_path: Path):
    """Decode any audio file to 16 kHz mono float32 numpy array without PyAV."""
    import tempfile
    import numpy as np
    import soundfile as sf  # type: ignore[import-not-found]

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
        tmp_path = Path(tmp.name)
        subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(wav_path), "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
                str(tmp_path),
            ],
            check=True,
            timeout=120,
        )
        audio, _sr = sf.read(str(tmp_path), dtype="float32")
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1).astype(np.float32)
    return audio.astype(np.float32, copy=False)


def extract_words_faster_whisper(
    wav_path: Path,
    model_size: str = "small",
    compute_type: str = "int8",
    batch_size: int = 8,
    language: str = "en",
) -> list[WordTiming]:
    """Run faster-whisper CPU int8 forced word-level timestamp extraction."""
    from faster_whisper import BatchedInferencePipeline, WhisperModel  # type: ignore[import-not-found]

    audio_16k = _load_audio_16k_mono_f32(Path(wav_path))
    model = WhisperModel(model_size, device="cpu", compute_type=compute_type)
    batched = BatchedInferencePipeline(model=model)
    segments, _ = batched.transcribe(
        audio_16k,
        batch_size=batch_size,
        language=language,
        word_timestamps=True,
    )

    timings: list[WordTiming] = []
    idx = 1
    for seg in segments:
        for w in getattr(seg, "words", []) or []:
            word_text = str(getattr(w, "word", "")).strip()
            if not word_text:
                continue
            start_s = float(getattr(w, "start", 0.0))
            end_s = max(start_s + 0.02, float(getattr(w, "end", start_s + 0.05)))
            timings.append(
                WordTiming(
                    id=f"w_{idx:04d}",
                    word=word_text,
                    start_s=round(start_s, 4),
                    end_s=round(end_s, 4),
                )
            )
            idx += 1
    return timings


def align_external_wav(
    wav_path: Path,
    transcript_path: Path | None = None,
    rhubarb_bin: Path | None = None,
) -> FallbackAlignmentResult:
    """Full universal fallback: faster-whisper words + Rhubarb v1.14.0 visemes."""
    words = extract_words_faster_whisper(wav_path)
    visemes = run_rhubarb_lipsync(
        wav_path=wav_path,
        dialog_file=transcript_path,
        rhubarb_bin=rhubarb_bin,
    )
    return FallbackAlignmentResult(word_timings=words, visemes=visemes)
