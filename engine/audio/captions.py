"""Clean UTF-8 .srt soft subtitle emitter (<= 42 CPL, <= 2 lines per cue)."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from engine.audio.visemes import WordTiming

MAX_CHARS_PER_LINE = 42
MAX_LINES_PER_CUE = 2
MAX_CUE_DURATION_S = 5.0
MIN_CUE_DURATION_S = 0.8


def format_srt_timestamp(seconds: float) -> str:
    """Format seconds as HH:MM:SS,mmm for UTF-8 SubRip (.srt)."""
    total_ms = max(0, int(round(seconds * 1000)))
    ms = total_ms % 1000
    total_s = total_ms // 1000
    sec = total_s % 60
    total_m = total_s // 60
    minute = total_m % 60
    hour = total_m // 60
    return f"{hour:02d}:{minute:02d}:{sec:02d},{ms:03d}"


def _wrap_lines(words: list[str], max_cpl: int = MAX_CHARS_PER_LINE) -> list[str]:
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = word if not current else f"{current} {word}"
        if len(candidate) <= max_cpl:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = word[:max_cpl]
    if current:
        lines.append(current)
    return lines


def build_srt_cues(
    word_timings: Iterable[WordTiming],
    max_cpl: int = MAX_CHARS_PER_LINE,
    max_lines: int = MAX_LINES_PER_CUE,
) -> list[tuple[float, float, str]]:
    """Group word timings into <= 42 CPL, <= 2-line subtitle cues."""
    words = [w for w in word_timings if w.word.strip()]
    if not words:
        return []

    cues: list[tuple[float, float, str]] = []
    bucket: list[WordTiming] = []

    def flush_bucket() -> None:
        if not bucket:
            return
        lines = _wrap_lines([w.word.strip() for w in bucket], max_cpl=max_cpl)
        start_s = bucket[0].start_s
        end_s = max(bucket[-1].end_s, start_s + MIN_CUE_DURATION_S)
        cues.append((start_s, end_s, "\n".join(lines[:max_lines])))
        bucket.clear()

    for wt in words:
        candidate_words = [w.word.strip() for w in bucket] + [wt.word.strip()]
        wrapped = _wrap_lines(candidate_words, max_cpl=max_cpl)
        span_s = wt.end_s - (bucket[0].start_s if bucket else wt.start_s)
        gap_s = (wt.start_s - bucket[-1].end_s) if bucket else 0.0

        if bucket and (len(wrapped) > max_lines or span_s > MAX_CUE_DURATION_S or gap_s > 1.2):
            flush_bucket()

        bucket.append(wt)
        if wt.word.strip().endswith((".", "?", "!")) and len(bucket) >= 3:
            flush_bucket()

    flush_bucket()

    cleaned: list[tuple[float, float, str]] = []
    for idx, (start_s, end_s, text) in enumerate(cues):
        if idx + 1 < len(cues) and end_s > cues[idx + 1][0]:
            end_s = max(start_s + 0.2, cues[idx + 1][0] - 0.02)
        cleaned.append((start_s, end_s, text))
    return cleaned


def emit_srt(word_timings: Iterable[WordTiming], output_path: Path) -> Path:
    """Write a clean UTF-8 .srt file and return its path."""
    cues = build_srt_cues(word_timings)
    blocks: list[str] = []
    for idx, (start_s, end_s, text) in enumerate(cues, start=1):
        blocks.append(
            f"{idx}\n{format_srt_timestamp(start_s)} --> {format_srt_timestamp(end_s)}\n{text}"
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n\n".join(blocks) + ("\n" if blocks else ""), encoding="utf-8")
    return output_path
