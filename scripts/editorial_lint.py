#!/usr/bin/env python3
"""Editorial Lint Gate for M7FX-1/ink-logic-longform-engine Phase 3.

Enforces:
1. len(title) <= 55 characters.
2. Rolling 8-video opener cap:
   - "Why", "How", "The" each <= 2 occurrences in the rolling 8-video window.
   - Zero consecutive videos sharing the same first word.
3. R1 YMYL medical/remedy regex blocklist on title + description/script text.
4. ffprobe duration <= 55.0s for all 9:16 Shorts.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

MAX_TITLE_LEN = 55
ROLLING_WINDOW = 8
CAPPED_OPENERS = ("why", "how", "the")
MAX_CAPPED_OPENER_COUNT = 2
MAX_SHORT_DURATION_SECONDS = 55.0

# R1 YMYL medical/remedy regex blocklist
R1_YMYL_PATTERNS: List[re.Pattern[str]] = [
    re.compile(r"\b(miracle\s+cure|cure[sd]?|curing)\b", re.IGNORECASE),
    re.compile(r"\b(home\s+remedy|home\s+remedies|herbal\s+remedy|remedy|remedies)\b", re.IGNORECASE),
    re.compile(r"\b(diagnos(?:e|es|ed|ing|is)|self[-\s]?diagnos(?:e|is))\b", re.IGNORECASE),
    re.compile(r"\b(dosage|dose[sd]?|prescrib(?:e|ed|ing)|prescription)\b", re.IGNORECASE),
    re.compile(r"\b(treat(?:s|ed|ing|ment)\s+(?:for|your|the|a|an|cancer|diabetes|pain|infection|disease))\b", re.IGNORECASE),
    re.compile(r"\b(prevent[s]?\s+(?:cancer|diabetes|disease|alzheimer'?s?|heart\s+disease|stroke))\b", re.IGNORECASE),
    re.compile(r"\b(medical\s+advice|doctors?\s+hate|detox(?:ing|ify)?|weight\s+loss\s+pills?)\b", re.IGNORECASE),
    re.compile(r"\b(lower[s]?\s+(?:blood\s+pressure|cholesterol|blood\s+sugar))\b", re.IGNORECASE),
    re.compile(r"\b(heal[s]?\s+(?:your|gut|body|cancer|disease|infection))\b", re.IGNORECASE),
]


@dataclass
class LintResult:
    passed: bool
    title_checks: Dict[str, object] = field(default_factory=dict)
    opener_checks: Dict[str, object] = field(default_factory=dict)
    ymyl_matches: List[Dict[str, str]] = field(default_factory=list)
    shorts_checks: List[Dict[str, object]] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)


def first_word(title: str) -> str:
    """Return lowercase first alphanumeric word of a title."""
    cleaned = re.sub(r'^[\s"\'\(\[\u201c\u2018]+', "", title.strip())
    match = re.match(r"([a-zA-Z0-9]+)", cleaned)
    return match.group(1).lower() if match else ""


def check_title_length(title: str, max_len: int = MAX_TITLE_LEN) -> Tuple[bool, Dict[str, object]]:
    length = len(title)
    passed = length <= max_len
    return passed, {"title": title, "length": length, "max_length": max_len, "passed": passed}


def check_rolling_openers(
    current_title: str,
    recent_titles: List[str],
    window_size: int = ROLLING_WINDOW,
) -> Tuple[bool, Dict[str, object], List[str]]:
    """Check rolling 8-video window opener distribution and consecutive duplicates."""
    errors: List[str] = []
    # Combine chronological recent titles + current title, take last `window_size`
    window_titles = (list(recent_titles) + [current_title])[-window_size:]
    openers = [first_word(t) for t in window_titles if t.strip()]
    counts = Counter(openers)

    capped_counts = {w: counts.get(w, 0) for w in CAPPED_OPENERS}
    for word, cnt in capped_counts.items():
        if cnt > MAX_CAPPED_OPENER_COUNT:
            errors.append(
                f"Opener '{word.capitalize()}' appears {cnt}/{len(window_titles)} times "
                f"(max {MAX_CAPPED_OPENER_COUNT}/{window_size})."
            )

    consecutive_dups: List[Dict[str, object]] = []
    for idx in range(len(openers) - 1):
        if openers[idx] and openers[idx] == openers[idx + 1]:
            consecutive_dups.append({
                "opener": openers[idx],
                "index_from": idx,
                "index_to": idx + 1,
                "title_from": window_titles[idx],
                "title_to": window_titles[idx + 1],
            })
            errors.append(
                f"Consecutive titles share opener '{openers[idx]}': "
                f"{window_titles[idx]!r} -> {window_titles[idx + 1]!r}"
            )

    info = {
        "window_size": window_size,
        "evaluated_count": len(window_titles),
        "openers": openers,
        "capped_counts": capped_counts,
        "consecutive_duplicates": consecutive_dups,
        "passed": len(errors) == 0,
    }
    return len(errors) == 0, info, errors


def check_ymyl_blocklist(text: str) -> List[Dict[str, str]]:
    """Scan text against R1 YMYL medical/remedy regex blocklist."""
    matches: List[Dict[str, str]] = []
    for pattern in R1_YMYL_PATTERNS:
        for m in pattern.finditer(text):
            matches.append({
                "match": m.group(0),
                "pattern": pattern.pattern,
            })
    return matches


def probe_video_duration(video_path: Path) -> float:
    """Return video duration in seconds via ffprobe."""
    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {video_path}: {proc.stderr.strip()}")
    val = proc.stdout.strip()
    if not val:
        raise RuntimeError(f"ffprobe returned empty duration for {video_path}")
    return float(val)


def load_recent_titles(json_path: Optional[Path], inline_titles: Optional[List[str]]) -> List[str]:
    titles: List[str] = []
    if json_path:
        raw = json.loads(json_path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            for item in raw:
                if isinstance(item, str):
                    titles.append(item)
                elif isinstance(item, dict) and "title" in item:
                    titles.append(str(item["title"]))
    if inline_titles:
        titles.extend(inline_titles)
    return titles


def run_editorial_lint(
    title: str,
    recent_titles: Optional[List[str]] = None,
    description_text: str = "",
    short_paths: Optional[List[Path]] = None,
    max_title_len: int = MAX_TITLE_LEN,
    max_short_seconds: float = MAX_SHORT_DURATION_SECONDS,
) -> LintResult:
    result = LintResult(passed=True)

    # 1. Title length
    title_ok, title_info = check_title_length(title, max_len=max_title_len)
    result.title_checks = title_info
    if not title_ok:
        result.errors.append(
            f"Title length {len(title)} exceeds max {max_title_len}: {title!r}"
        )

    # 2. Rolling 8-video opener cap
    _, opener_info, opener_errors = check_rolling_openers(
        current_title=title,
        recent_titles=recent_titles or [],
        window_size=ROLLING_WINDOW,
    )
    result.opener_checks = opener_info
    result.errors.extend(opener_errors)

    # 3. R1 YMYL medical/remedy regex blocklist
    combined_text = f"{title}\n{description_text}".strip()
    ymyl_hits = check_ymyl_blocklist(combined_text)
    result.ymyl_matches = ymyl_hits
    if ymyl_hits:
        matched_terms = sorted({h["match"] for h in ymyl_hits})
        result.errors.append(f"R1 YMYL medical/remedy blocklist hit(s): {matched_terms}")

    # 4. ffprobe duration check for 9:16 Shorts
    for short_path in short_paths or []:
        if not short_path.exists():
            err = f"Short video file not found: {short_path}"
            result.shorts_checks.append({"path": str(short_path), "passed": False, "error": err})
            result.errors.append(err)
            continue
        try:
            dur = probe_video_duration(short_path)
            passed = dur <= max_short_seconds
            entry = {
                "path": str(short_path),
                "duration_seconds": round(dur, 3),
                "max_seconds": max_short_seconds,
                "passed": passed,
            }
            result.shorts_checks.append(entry)
            if not passed:
                result.errors.append(
                    f"Short {short_path.name} duration {dur:.2f}s exceeds {max_short_seconds:.1f}s"
                )
        except Exception as exc:
            err = str(exc)
            result.shorts_checks.append({"path": str(short_path), "passed": False, "error": err})
            result.errors.append(err)

    result.passed = len(result.errors) == 0
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Editorial Lint Gate for title, openers, YMYL, and Shorts.")
    parser.add_argument("--title", required=True, help="Episode video title.")
    parser.add_argument(
        "--recent-titles-json",
        type=Path,
        default=None,
        help="Path to JSON array of recent video titles (oldest to newest).",
    )
    parser.add_argument(
        "--recent-title",
        action="append",
        dest="recent_titles",
        default=None,
        help="Inline recent title (repeatable, oldest to newest).",
    )
    parser.add_argument("--description", default="", help="Inline description/script text.")
    parser.add_argument(
        "--description-file",
        type=Path,
        default=None,
        help="Path to description/script file for R1 YMYL check.",
    )
    parser.add_argument(
        "--short",
        action="append",
        type=Path,
        dest="shorts",
        default=None,
        help="Path to 9:16 Short MP4 file (repeatable).",
    )
    parser.add_argument("--max-title-len", type=int, default=MAX_TITLE_LEN)
    parser.add_argument("--max-short-seconds", type=float, default=MAX_SHORT_DURATION_SECONDS)
    parser.add_argument("--json-report", type=Path, default=None)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    desc_text = args.description
    if args.description_file and args.description_file.exists():
        desc_text = f"{desc_text}\n{args.description_file.read_text(encoding='utf-8')}".strip()

    recent = load_recent_titles(args.recent_titles_json, args.recent_titles)
    result = run_editorial_lint(
        title=args.title,
        recent_titles=recent,
        description_text=desc_text,
        short_paths=args.shorts,
        max_title_len=args.max_title_len,
        max_short_seconds=args.max_short_seconds,
    )
    payload = json.dumps(asdict(result), indent=2)
    if args.json_report:
        args.json_report.write_text(payload, encoding="utf-8")
    print(payload)
    return 0 if result.passed else 1


if __name__ == "__main__":
    sys.exit(main())
