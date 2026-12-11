"""IPA-to-Preston Blair viseme mapping, Issue #392 pause clamp, and min-hold normalization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

PRESTON_BLAIR_VISEMES = ("A", "B", "C", "D", "E", "F", "G", "H", "X")

IPA_TO_VISEME: dict[str, str] = {
    "p": "A", "b": "A", "m": "A",
    "t": "B", "d": "B", "s": "B", "z": "B", "n": "B", "k": "B", "ɡ": "B", "g": "B",
    "ŋ": "B", "θ": "B", "ð": "B", "ʃ": "B", "ʒ": "B", "ʧ": "B", "ʤ": "B", "j": "B",
    "i": "B", "ɪ": "B", "iː": "B",
    "ɛ": "C", "e": "C", "eɪ": "C", "ə": "C", "ɜ": "C", "ɜː": "C", "ʌ": "C", "ɹ": "C", "r": "C", "h": "C",
    "ɑ": "D", "ɑː": "D", "æ": "D", "a": "D", "aɪ": "D", "aʊ": "D",
    "ɔ": "E", "ɔː": "E", "o": "E", "oʊ": "E", "əʊ": "E", "ɔɪ": "E",
    "w": "F", "u": "F", "uː": "F", "ʊ": "F",
    "f": "G", "v": "G",
    "l": "H", "ɫ": "H",
}

DEFAULT_MIN_VISEME_HOLD_S = 0.050
KOKORO_FRAME_S = 0.025


@dataclass(frozen=True)
class WordTiming:
    id: str
    word: str
    start_s: float
    end_s: float


@dataclass(frozen=True)
class VisemeCue:
    start_s: float
    end_s: float
    viseme: str

    def __post_init__(self) -> None:
        if self.viseme not in PRESTON_BLAIR_VISEMES:
            raise ValueError(f"Invalid Preston Blair viseme: {self.viseme}")


def ipa_symbol_to_viseme(symbol: str) -> str:
    """Map a single IPA phoneme or token to a Preston Blair viseme (A-H, X)."""
    cleaned = symbol.strip().strip("ˈˌːˑ")
    if not cleaned:
        return "X"
    if cleaned in IPA_TO_VISEME:
        return IPA_TO_VISEME[cleaned]
    for length in (2, 1):
        prefix = cleaned[:length]
        if prefix in IPA_TO_VISEME:
            return IPA_TO_VISEME[prefix]
    return "C" if cleaned.isalpha() else "X"


def apply_issue_392_pause_clamp(
    frame_durations: list[int],
    is_pause: list[bool],
    max_pause_frames: int = 8,
    speed: float = 1.0,
) -> list[int]:
    """Clamp Kokoro pred_dur pause frames so prev + space <= max_pause_frames (Issue #392)."""
    if len(frame_durations) != len(is_pause):
        raise ValueError("frame_durations and is_pause must have identical length")

    effective_max = max(1, int(round(max_pause_frames / max(speed, 0.25))))
    clamped = list(frame_durations)
    pause_run = 0
    for idx, (dur, pause_flag) in enumerate(zip(clamped, is_pause)):
        if pause_flag:
            allowed = max(0, effective_max - pause_run)
            new_dur = min(max(0, dur), allowed)
            clamped[idx] = new_dur
            pause_run += new_dur
        else:
            pause_run = 0
    return clamped


def enforce_viseme_min_hold(
    cues: Iterable[VisemeCue],
    min_hold_s: float = DEFAULT_MIN_VISEME_HOLD_S,
) -> list[VisemeCue]:
    """Merge adjacent identical visemes and enforce >= 50 ms hold on active visemes."""
    raw = sorted((c for c in cues if c.end_s > c.start_s), key=lambda c: c.start_s)
    if not raw:
        return []

    merged: list[VisemeCue] = [raw[0]]
    for cue in raw[1:]:
        prev = merged[-1]
        if cue.viseme == prev.viseme and cue.start_s <= prev.end_s + 1e-4:
            merged[-1] = VisemeCue(prev.start_s, max(prev.end_s, cue.end_s), prev.viseme)
        else:
            merged.append(cue)

    normalized: list[VisemeCue] = []
    for idx, cue in enumerate(merged):
        dur = cue.end_s - cue.start_s
        if cue.viseme != "X" and dur < min_hold_s:
            next_start = merged[idx + 1].start_s if idx + 1 < len(merged) else cue.start_s + min_hold_s
            extended_end = min(cue.start_s + min_hold_s, next_start)
            if extended_end - cue.start_s >= min_hold_s - 1e-4:
                normalized.append(VisemeCue(cue.start_s, extended_end, cue.viseme))
            elif normalized and normalized[-1].viseme != "X":
                prev = normalized[-1]
                normalized[-1] = VisemeCue(prev.start_s, max(prev.end_s, cue.end_s), prev.viseme)
            else:
                normalized.append(VisemeCue(cue.start_s, cue.start_s + min_hold_s, cue.viseme))
        else:
            normalized.append(cue)

    return normalized
