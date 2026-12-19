#!/usr/bin/env python3
"""QA Gate 9: Pronunciation lexicon, SRT boundary stutter, and thumbnail validator.

Checks:
1. Unguided faster-whisper (small.en, int8) transcription (or --mock-transcript
   for deterministic unit testing) verified against every term in
   config/pronunciation_lexicon.json plus capitalized proper nouns from the
   title/SRT using rapidfuzz + Double Metaphone. Hard fail if similarity < 85.
2. SRT boundary stutter detection: catches duplicated boundary words across
   adjacent cues (e.g., "Wall." at end of cue 7 -> "Wall." at start of cue 8).
3. Thumbnail checks: exists, exact 1280x720 dimensions, size < 2 MB, and
   thumbnail text (from --thumb-text or pytesseract OCR) has:
   - word_count <= 3
   - shared_content_tokens(title, thumb_text) == 0
   - token_jaccard(title, thumb_text) < 0.50
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from metaphone import doublemetaphone
from PIL import Image
from rapidfuzz import fuzz

try:
    from faster_whisper import WhisperModel  # type: ignore
except ImportError:  # pragma: no cover
    WhisperModel = None  # type: ignore

try:
    import pytesseract  # type: ignore
except ImportError:  # pragma: no cover
    pytesseract = None  # type: ignore


THUMB_WIDTH = 1280
THUMB_HEIGHT = 720
THUMB_MAX_BYTES = 2 * 1024 * 1024  # 2 MB
MAX_THUMB_WORDS = 3
DEFAULT_SIMILARITY_THRESHOLD = 85.0
MAX_TOKEN_JACCARD = 0.50

STOPWORDS: Set[str] = {
    "a", "an", "the", "and", "or", "but", "if", "then", "else", "when", "at",
    "by", "for", "from", "in", "into", "of", "on", "to", "with", "as", "is",
    "are", "was", "were", "be", "been", "being", "it", "its", "this", "that",
    "these", "those", "he", "him", "his", "she", "her", "they", "them", "their",
    "we", "us", "our", "you", "your", "i", "me", "my", "no", "not", "so", "up",
    "out", "over", "under", "about", "after", "before", "how", "why", "what",
    "who", "where", "which", "did", "do", "does", "had", "has", "have", "can",
    "could", "will", "would", "just", "than", "very", "more", "most", "own",
}


@dataclass
class SrtCue:
    index: int
    start: str
    end: str
    text: str


@dataclass
class GateResult:
    passed: bool
    transcript_source: str = ""
    lexicon_failures: List[Dict[str, object]] = field(default_factory=list)
    lexicon_checked: List[Dict[str, object]] = field(default_factory=list)
    stutter_failures: List[Dict[str, object]] = field(default_factory=list)
    thumbnail_failures: List[str] = field(default_factory=list)
    thumbnail_metrics: Dict[str, object] = field(default_factory=dict)


def normalize_text(text: str) -> str:
    """Lowercase and collapse punctuation/whitespace to single spaces."""
    cleaned = text.replace("&", " and ")
    cleaned = re.sub(r"[^a-zA-Z0-9\s]+", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip().lower()


def tokenize(text: str) -> List[str]:
    norm = normalize_text(text)
    return norm.split() if norm else []


def content_tokens(text: str) -> Set[str]:
    return {tok for tok in tokenize(text) if tok not in STOPWORDS and len(tok) > 1}


def double_metaphone_string(text: str) -> str:
    """Concatenate primary Double Metaphone codes for each token."""
    codes: List[str] = []
    for tok in tokenize(text):
        primary, secondary = doublemetaphone(tok)
        codes.append(primary or secondary or tok)
    return " ".join(codes)


def best_term_similarity(term: str, aliases: List[str], transcript: str) -> Tuple[float, str]:
    """Compute best similarity (0-100) between a lexicon term (or its aliases) and transcript.

    Combines rapidfuzz ratio/partial_ratio with Double Metaphone phonetic ratio
    over sliding word windows.
    """
    transcript_tokens = tokenize(transcript)
    if not transcript_tokens:
        return 0.0, ""

    candidates = [term] + [a for a in aliases if a and a != term]
    best_score = 0.0
    best_span = ""

    for cand in candidates:
        cand_norm = normalize_text(cand)
        cand_tokens = cand_norm.split()
        if not cand_tokens:
            continue
        cand_dm = double_metaphone_string(cand_norm)
        cand_compact = cand_norm.replace(" ", "")

        win_sizes = sorted({max(1, len(cand_tokens) - 1), len(cand_tokens), len(cand_tokens) + 1})
        for w in win_sizes:
            if w > len(transcript_tokens):
                continue
            for i in range(len(transcript_tokens) - w + 1):
                span_tokens = transcript_tokens[i : i + w]
                span = " ".join(span_tokens)
                span_dm = double_metaphone_string(span)
                span_compact = span.replace(" ", "")

                lex_ratio = max(
                    fuzz.ratio(cand_norm, span),
                    fuzz.ratio(cand_compact, span_compact),
                )
                phon_ratio = fuzz.ratio(cand_dm, span_dm) if (cand_dm and span_dm) else 0.0

                # Exact phonetic match boosts minor spelling variances (e.g., Maskelyne/Maskelin).
                if phon_ratio == 100.0 and lex_ratio >= 65.0:
                    score = max(lex_ratio, 90.0)
                else:
                    score = 0.6 * lex_ratio + 0.4 * phon_ratio

                if score > best_score:
                    best_score = score
                    best_span = span

    return round(best_score, 2), best_span


def load_lexicon(lexicon_path: Path) -> Dict[str, Dict[str, object]]:
    """Load pronunciation_lexicon.json into {term: metadata} dict."""
    raw = json.loads(lexicon_path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "entries" in raw and isinstance(raw["entries"], dict):
        entries = raw["entries"]
    elif isinstance(raw, dict):
        entries = {
            k: v for k, v in raw.items()
            if k not in {"version", "description", "similarity_threshold"}
        }
    else:
        raise ValueError(f"Unsupported lexicon JSON format in {lexicon_path}")

    normalized: Dict[str, Dict[str, object]] = {}
    for term, val in entries.items():
        if isinstance(val, str):
            normalized[term] = {"phonetic": val, "aliases": [term, val]}
        elif isinstance(val, dict):
            aliases = list(val.get("aliases", []))
            phonetic = str(val.get("phonetic", ""))
            if phonetic and phonetic not in aliases:
                aliases.append(phonetic)
            normalized[term] = {
                "phonetic": phonetic,
                "episode": val.get("episode", ""),
                "aliases": aliases,
            }
    return normalized


def extract_proper_nouns(text: str, known_terms: Set[str], is_title: bool = False) -> List[str]:
    """Extract capitalized proper nouns / acronyms not already covered by the lexicon.

    When `is_title=True`, YouTube Title Case capitalizes almost every word, so we
    only extract all-caps acronyms (2-6 chars) to avoid false positives on entire
    Title Case headlines. For prose (e.g., SRT text), we extract mid-sentence
    capitalized words/phrases and acronyms.
    """
    if not text:
        return []
    known_lower = {normalize_text(t) for t in known_terms}
    found: List[str] = []
    seen: Set[str] = set()

    if is_title:
        candidates = re.findall(r"\b[A-Z]{2,6}\b", text)
    else:
        clean = re.sub(r"<[^>]+>", " ", text)
        candidates = []
        for sent in re.split(r"[.!?]+", clean):
            words = sent.strip().split()
            if len(words) <= 1:
                continue
            mid = " ".join(words[1:])
            candidates.extend(
                re.findall(r"\b(?:[A-Z][a-zA-Z0-9]+(?:\s+[A-Z][a-zA-Z0-9]+)*|[A-Z]{2,6})\b", mid)
            )

    for m in candidates:
        norm = normalize_text(m)
        if not norm or norm in STOPWORDS or norm in known_lower or norm in seen:
            continue
        if len(norm) <= 1:
            continue
        seen.add(norm)
        found.append(m)
    return found


def transcribe_audio_whisper(audio_path: Path) -> str:
    """Run unguided faster-whisper (small.en, int8) transcription."""
    if WhisperModel is None:
        raise RuntimeError("faster-whisper is not installed in this environment.")
    model = WhisperModel("small.en", device="cpu", compute_type="int8")
    segments, _ = model.transcribe(str(audio_path), beam_size=5, vad_filter=True)
    return " ".join(seg.text.strip() for seg in segments if seg.text.strip())


def parse_srt(srt_path: Path) -> List[SrtCue]:
    """Parse an SRT file into ordered SrtCue objects."""
    content = srt_path.read_text(encoding="utf-8-sig")
    blocks = re.split(r"\r?\n\r?\n+", content.strip())
    cues: List[SrtCue] = []
    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if len(lines) < 2:
            continue
        # Handle cue index + timestamp line
        if re.match(r"^\d+$", lines[0]) and "-->" in lines[1]:
            idx = int(lines[0])
            ts = lines[1]
            text = " ".join(lines[2:])
        elif "-->" in lines[0]:
            idx = len(cues) + 1
            ts = lines[0]
            text = " ".join(lines[1:])
        else:
            continue
        parts = [p.strip() for p in ts.split("-->")]
        start = parts[0] if len(parts) > 0 else ""
        end = parts[1] if len(parts) > 1 else ""
        cues.append(SrtCue(index=idx, start=start, end=end, text=text))
    return cues


def detect_srt_stutters(cues: List[SrtCue]) -> List[Dict[str, object]]:
    """Detect duplicated boundary words across adjacent SRT cues (e.g., 'Wall. ' -> 'Wall.')."""
    stutters: List[Dict[str, object]] = []
    for prev_cue, next_cue in zip(cues, cues[1:]):
        prev_clean = re.sub(r"<[^>]+>", "", prev_cue.text)
        next_clean = re.sub(r"<[^>]+>", "", next_cue.text)
        prev_tokens = tokenize(prev_clean)
        next_tokens = tokenize(next_clean)
        if not prev_tokens or not next_tokens:
            continue
        if prev_tokens[-1] == next_tokens[0]:
            stutters.append({
                "word": prev_tokens[-1],
                "cue_from": prev_cue.index,
                "cue_to": next_cue.index,
                "prev_tail": prev_cue.text[-40:],
                "next_head": next_cue.text[:40],
            })
    return stutters


def ocr_thumbnail_text(thumb_path: Path) -> str:
    """Attempt OCR on thumbnail image using pytesseract."""
    if pytesseract is None:
        return ""
    try:
        with Image.open(thumb_path) as img:
            return pytesseract.image_to_string(img).strip()
    except Exception:
        return ""


def check_thumbnail(
    thumb_path: Path,
    title: str,
    thumb_text: Optional[str] = None,
) -> Tuple[List[str], Dict[str, object]]:
    """Validate thumbnail file specs and title/thumbnail text independence."""
    failures: List[str] = []
    metrics: Dict[str, object] = {}

    if not thumb_path.exists():
        failures.append(f"Thumbnail file does not exist: {thumb_path}")
        return failures, metrics

    file_size = thumb_path.stat().st_size
    metrics["size_bytes"] = file_size
    if file_size >= THUMB_MAX_BYTES:
        failures.append(
            f"Thumbnail exceeds 2 MB limit: {file_size} bytes (max {THUMB_MAX_BYTES - 1})"
        )

    try:
        with Image.open(thumb_path) as img:
            width, height = img.size
            metrics["width"] = width
            metrics["height"] = height
            if (width, height) != (THUMB_WIDTH, THUMB_HEIGHT):
                failures.append(
                    f"Thumbnail dimensions must be {THUMB_WIDTH}x{THUMB_HEIGHT}, got {width}x{height}"
                )
    except Exception as exc:
        failures.append(f"Failed to open thumbnail image: {exc}")
        return failures, metrics

    resolved_text = thumb_text if thumb_text is not None else ocr_thumbnail_text(thumb_path)
    resolved_text = resolved_text.strip()
    metrics["thumbnail_text"] = resolved_text

    words = resolved_text.split() if resolved_text else []
    word_count = len(words)
    metrics["word_count"] = word_count
    if word_count > MAX_THUMB_WORDS:
        failures.append(
            f"Thumbnail text exceeds {MAX_THUMB_WORDS} words: {word_count} ({resolved_text!r})"
        )

    title_ct = content_tokens(title)
    thumb_ct = content_tokens(resolved_text)
    shared = sorted(title_ct & thumb_ct)
    union = title_ct | thumb_ct
    jaccard = round(len(shared) / len(union), 4) if union else 0.0

    metrics["title_content_tokens"] = sorted(title_ct)
    metrics["thumb_content_tokens"] = sorted(thumb_ct)
    metrics["shared_content_tokens"] = shared
    metrics["token_jaccard"] = jaccard

    if len(shared) >= 1:
        failures.append(
            f"Thumbnail shares content token(s) with title: {shared}"
        )
    if jaccard >= MAX_TOKEN_JACCARD:
        failures.append(
            f"Title/thumbnail token Jaccard {jaccard:.2f} >= {MAX_TOKEN_JACCARD:.2f}"
        )

    return failures, metrics


def run_qa_gate_9(
    lexicon_path: Path,
    title: str,
    thumb_path: Path,
    audio_path: Optional[Path] = None,
    srt_path: Optional[Path] = None,
    thumb_text: Optional[str] = None,
    mock_transcript: Optional[str] = None,
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
) -> GateResult:
    """Execute all QA Gate 9 checks and return structured GateResult."""
    result = GateResult(passed=True)

    # 1. Transcript acquisition
    if mock_transcript is not None:
        mock_path = Path(mock_transcript)
        if mock_path.exists() and mock_path.is_file():
            transcript = mock_path.read_text(encoding="utf-8")
            result.transcript_source = f"mock_file:{mock_path}"
        else:
            transcript = mock_transcript
            result.transcript_source = "mock_inline"
    elif audio_path is not None:
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        transcript = transcribe_audio_whisper(audio_path)
        result.transcript_source = f"faster_whisper:{audio_path}"
    else:
        raise ValueError("Either --audio or --mock-transcript must be provided.")

    # 2. Parse SRT early so we can check boundary stutters and extract mid-sentence proper nouns
    srt_cues: List[SrtCue] = []
    srt_text = ""
    if srt_path is not None:
        if not srt_path.exists():
            result.stutter_failures.append({"error": f"SRT file not found: {srt_path}"})
        else:
            srt_cues = parse_srt(srt_path)
            result.stutter_failures = detect_srt_stutters(srt_cues)
            srt_text = " ".join(c.text for c in srt_cues)

    # 3. Lexicon + proper noun pronunciation check
    lexicon = load_lexicon(lexicon_path)
    for term, meta in lexicon.items():
        aliases = list(meta.get("aliases", [])) if isinstance(meta, dict) else []
        score, matched_span = best_term_similarity(term, aliases, transcript)
        entry = {
            "term": term,
            "source": "lexicon",
            "similarity": score,
            "matched_span": matched_span,
            "threshold": similarity_threshold,
            "passed": score >= similarity_threshold,
        }
        result.lexicon_checked.append(entry)
        if score < similarity_threshold:
            result.lexicon_failures.append(entry)

    proper_nouns = extract_proper_nouns(title, set(lexicon.keys()), is_title=True)
    if srt_text:
        for pn in extract_proper_nouns(srt_text, set(lexicon.keys()) | set(proper_nouns), is_title=False):
            if pn not in proper_nouns:
                proper_nouns.append(pn)

    for noun in proper_nouns:
        score, matched_span = best_term_similarity(noun, [], transcript)
        entry = {
            "term": noun,
            "source": "proper_noun",
            "similarity": score,
            "matched_span": matched_span,
            "threshold": similarity_threshold,
            "passed": score >= similarity_threshold,
        }
        result.lexicon_checked.append(entry)
        if score < similarity_threshold:
            result.lexicon_failures.append(entry)

    # 4. Thumbnail check
    thumb_failures, thumb_metrics = check_thumbnail(thumb_path, title, thumb_text=thumb_text)
    result.thumbnail_failures = thumb_failures
    result.thumbnail_metrics = thumb_metrics

    result.passed = (
        not result.lexicon_failures
        and not result.stutter_failures
        and not result.thumbnail_failures
    )
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="QA Gate 9: Pronunciation lexicon, SRT stutter, and thumbnail validator."
    )
    parser.add_argument("--audio", type=Path, help="Path to audio/video file for faster-whisper.")
    parser.add_argument("--srt", type=Path, help="Path to SRT subtitle file.")
    parser.add_argument(
        "--lexicon",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "config" / "pronunciation_lexicon.json",
        help="Path to pronunciation_lexicon.json.",
    )
    parser.add_argument("--title", required=True, help="Episode video title.")
    parser.add_argument("--thumb", type=Path, required=True, help="Path to thumbnail image.")
    parser.add_argument(
        "--thumb-text",
        dest="thumb_text",
        default=None,
        help="Explicit thumbnail text overlay (skips OCR if provided).",
    )
    parser.add_argument(
        "--mock-transcript",
        dest="mock_transcript",
        default=None,
        help="Mock transcript string or text file path for deterministic testing.",
    )
    parser.add_argument(
        "--min-similarity",
        type=float,
        default=DEFAULT_SIMILARITY_THRESHOLD,
        help="Minimum rapidfuzz + Double Metaphone similarity threshold (default: 85.0).",
    )
    parser.add_argument("--json-report", type=Path, default=None, help="Write JSON report to path.")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    result = run_qa_gate_9(
        lexicon_path=args.lexicon,
        title=args.title,
        thumb_path=args.thumb,
        audio_path=args.audio,
        srt_path=args.srt,
        thumb_text=args.thumb_text,
        mock_transcript=args.mock_transcript,
        similarity_threshold=args.min_similarity,
    )
    payload = json.dumps(asdict(result), indent=2)
    if args.json_report:
        args.json_report.write_text(payload, encoding="utf-8")
    print(payload)
    return 0 if result.passed else 1


if __name__ == "__main__":
    sys.exit(main())
