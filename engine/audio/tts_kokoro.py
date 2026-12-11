"""Primary Voice & Alignment Path: Kokoro-82M + misaki pred_dur & IPA visemes."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from engine.audio.visemes import (
    KOKORO_FRAME_S,
    VisemeCue,
    WordTiming,
    apply_issue_392_pause_clamp,
    enforce_viseme_min_hold,
    ipa_symbol_to_viseme,
)


@dataclass(frozen=True)
class KokoroAlignmentResult:
    audio_path: Path | None
    word_timings: list[WordTiming]
    visemes: list[VisemeCue]
    duration_s: float


def is_kokoro_available() -> bool:
    """Return True if kokoro and misaki can be imported."""
    try:
        import kokoro  # type: ignore[import-not-found]  # noqa: F401
        import misaki  # type: ignore[import-not-found]  # noqa: F401
        return True
    except ImportError:
        return False


def espeak_ng_phonemize_isolated(text: str, voice: str = "en-us") -> str:
    """Subprocess-isolated espeak-ng fallback (keeps GPLv3 strictly out-of-process)."""
    binary = shutil.which("espeak-ng")
    if not binary:
        raise RuntimeError("espeak-ng binary not found in PATH")
    proc = subprocess.run(
        [binary, "-q", "--ipa=3", "-v", voice, text],
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    return proc.stdout.strip()


def extract_kokoro_timings_from_tokens(
    tokens: Sequence[dict[str, Any]],
    pred_dur_frames: Sequence[int] | None = None,
    max_pause_frames: int = 8,
    speed: float = 1.0,
    min_viseme_hold_s: float = 0.050,
) -> tuple[list[WordTiming], list[VisemeCue], float]:
    """Extract clamped word timestamps and Preston Blair visemes from misaki/Kokoro tokens."""
    if not tokens:
        return [], [], 0.0

    raw_frames: list[int] = []
    pause_flags: list[bool] = []
    for idx, tok in enumerate(tokens):
        text = str(tok.get("text", "")).strip()
        phonemes = str(tok.get("phonemes", "")).strip()
        is_p = bool(tok.get("is_pause", False)) or (not text and not phonemes) or text in {",", ".", ";", ":", "—", "-"}
        pause_flags.append(is_p)

        if pred_dur_frames is not None and idx < len(pred_dur_frames):
            raw_frames.append(max(0, int(pred_dur_frames[idx])))
        elif "pred_dur" in tok:
            raw_frames.append(max(0, int(tok["pred_dur"])))
        elif "start_ts" in tok and "end_ts" in tok and tok["start_ts"] is not None and tok["end_ts"] is not None:
            dur_s = max(0.0, float(tok["end_ts"]) - float(tok["start_ts"]))
            raw_frames.append(max(1 if not is_p else 0, int(round(dur_s / KOKORO_FRAME_S))))
        else:
            raw_frames.append(max(1, len(phonemes) * 2) if not is_p else 4)

    clamped_frames = apply_issue_392_pause_clamp(
        raw_frames,
        pause_flags,
        max_pause_frames=max_pause_frames,
        speed=speed,
    )

    word_timings: list[WordTiming] = []
    raw_visemes: list[VisemeCue] = []
    cursor_s = 0.0
    word_idx = 1

    for tok, frames, is_p in zip(tokens, clamped_frames, pause_flags):
        dur_s = frames * KOKORO_FRAME_S
        start_s = cursor_s
        end_s = cursor_s + dur_s
        cursor_s = end_s

        text = str(tok.get("text", "")).strip()
        phonemes = str(tok.get("phonemes", "")).strip()

        if is_p or not text:
            if dur_s > 0:
                raw_visemes.append(VisemeCue(start_s, end_s, "X"))
            continue

        word_timings.append(
            WordTiming(
                id=f"w_{word_idx:04d}",
                word=text,
                start_s=round(start_s, 4),
                end_s=round(end_s, 4),
            )
        )
        word_idx += 1

        ipa_chars = [ch for ch in phonemes if ch not in {" ", "ˈ", "ˌ", "ː", "ˑ"}]
        if not ipa_chars:
            raw_visemes.append(VisemeCue(start_s, end_s, "C"))
        else:
            step = dur_s / len(ipa_chars) if dur_s > 0 else 0.0
            for p_idx, ch in enumerate(ipa_chars):
                p_start = start_s + p_idx * step
                p_end = start_s + (p_idx + 1) * step
                if p_end > p_start:
                    raw_visemes.append(VisemeCue(p_start, p_end, ipa_symbol_to_viseme(ch)))

    visemes = enforce_viseme_min_hold(raw_visemes, min_hold_s=min_viseme_hold_s)
    return word_timings, visemes, round(cursor_s, 4)


def synthesize_with_kokoro(
    text: str,
    output_wav: Path,
    voice_id: str = "am_michael",
    speed: float = 1.0,
    max_pause_frames: int = 8,
) -> KokoroAlignmentResult:
    """Synthesize speech with Kokoro-82M + misaki and extract native timings."""
    if not is_kokoro_available():
        raise RuntimeError(
            "kokoro / misaki not installed in this environment; use align_fallback for external WAVs."
        )

    import numpy as np
    import soundfile as sf  # type: ignore[import-not-found]
    from kokoro import KPipeline  # type: ignore[import-not-found]

    pipeline = KPipeline(lang_code="a")
    audio_chunks: list[Any] = []
    tokens: list[dict[str, Any]] = []

    for result in pipeline(text, voice=voice_id, speed=speed):
        if getattr(result, "audio", None) is not None:
            audio_chunks.append(result.audio)
        for tok in getattr(result, "tokens", []) or []:
            tokens.append(
                {
                    "text": getattr(tok, "text", ""),
                    "phonemes": getattr(tok, "phonemes", ""),
                    "start_ts": getattr(tok, "start_ts", None),
                    "end_ts": getattr(tok, "end_ts", None),
                }
            )

    if not audio_chunks:
        raise RuntimeError("Kokoro-82M produced empty audio output")

    full_audio = np.concatenate(audio_chunks)
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_wav), full_audio, 24000)

    word_timings, visemes, duration_s = extract_kokoro_timings_from_tokens(
        tokens,
        max_pause_frames=max_pause_frames,
        speed=speed,
    )
    return KokoroAlignmentResult(
        audio_path=output_wav,
        word_timings=word_timings,
        visemes=visemes,
        duration_s=duration_s,
    )
