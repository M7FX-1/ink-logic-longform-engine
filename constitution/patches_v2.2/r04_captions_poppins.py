#!/usr/bin/env python3
"""R-04 (v2.2 Patch): Bundled OFL Poppins-Bold Shorts kinetic ASS builder & Long-Form SRT validator.

Owner Decision #2:
- Uses repo-bundled OFL font `./assets/fonts/Poppins-Bold.ttf` (font family `Poppins`).
- Reads `font_sizes` ([68, 60, 54]) and `max_width_px` (720) from `constitution_config.json`
  with safe defaults if the config file is not yet present.
- Fits Shorts kinetic ASS captions strictly inside [120, 1320, 860, 1460] (left of x >= 888 UI).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from PIL import ImageFont

SHORTS_CAPTION_RECT = (120, 1320, 860, 1460)  # Strictly left of right UI x >= 888
DEFAULT_FONT_FAMILY = "Poppins"
DEFAULT_MAX_WIDTH_PX = 720
DEFAULT_FONT_SIZES = (68, 60, 54)
DEFAULT_OUTLINE_PX = 7

DEFAULT_FONT_CANDIDATES = (
    "./assets/fonts/Poppins-Bold.ttf",
    "./assets/fonts/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
)

DEFAULT_CONFIG_CANDIDATES = (
    "./constitution/constitution_config.json",
    "./constitution_config.json",
)


def load_caption_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load Shorts caption font/width settings from constitution_config.json with safe defaults."""
    cfg = {
        "font_family": DEFAULT_FONT_FAMILY,
        "font_path": "./assets/fonts/Poppins-Bold.ttf",
        "font_sizes": list(DEFAULT_FONT_SIZES),
        "max_width_px": DEFAULT_MAX_WIDTH_PX,
        "outline_px": DEFAULT_OUTLINE_PX,
    }
    candidates = [Path(config_path)] if config_path else [Path(p) for p in DEFAULT_CONFIG_CANDIDATES]
    for path in candidates:
        if path.exists():
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            cap_sec = (
                raw.get("captions", {}).get("shorts")
                or raw.get("shorts_captions")
                or raw.get("captions")
                or {}
            )
            if isinstance(cap_sec, dict):
                if "font_family" in cap_sec:
                    cfg["font_family"] = str(cap_sec["font_family"])
                if "font_path" in cap_sec:
                    cfg["font_path"] = str(cap_sec["font_path"])
                if "font_sizes" in cap_sec and cap_sec["font_sizes"]:
                    cfg["font_sizes"] = [int(x) for x in cap_sec["font_sizes"]]
                elif "font_sizes_px" in cap_sec and cap_sec["font_sizes_px"]:
                    cfg["font_sizes"] = [int(x) for x in cap_sec["font_sizes_px"]]
                if "max_width_px" in cap_sec:
                    cfg["max_width_px"] = int(cap_sec["max_width_px"])
                if "outline_px" in cap_sec:
                    cfg["outline_px"] = int(cap_sec["outline_px"])
            break
    return cfg


def resolve_font_path(font_path: str | None = None) -> Path | None:
    candidates = ([font_path] if font_path else []) + list(DEFAULT_FONT_CANDIDATES)
    for cand in candidates:
        if cand:
            p = Path(cand)
            if p.exists():
                return p
    return None


def _load_font(size_px: int, font_path: str | None = None) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    resolved = resolve_font_path(font_path)
    if resolved is not None:
        return ImageFont.truetype(str(resolved), size=size_px)
    return ImageFont.load_default()


def _measure_px(
    text: str,
    size_px: int,
    font_path: str | None = None,
    outline_px: int = DEFAULT_OUTLINE_PX,
) -> tuple[int, int]:
    font = _load_font(size_px, font_path)
    bbox = font.getbbox(text)
    w = int(bbox[2] - bbox[0]) + 2 * outline_px
    h = int(bbox[3] - bbox[1]) + 2 * outline_px
    return w, h


def fit_shorts_caption(
    text: str,
    max_width_px: int | None = None,
    font_sizes: tuple[int, ...] | list[int] | None = None,
    font_path: str | None = None,
    config_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Shrink Fontsize (68 -> 60 -> 54 px) or split cue until width <= max_width_px inside [120,1320,860,1460]."""
    cfg = load_caption_config(config_path)
    eff_max_w = int(max_width_px if max_width_px is not None else cfg["max_width_px"])
    eff_sizes = tuple(int(s) for s in (font_sizes if font_sizes is not None else cfg["font_sizes"]))
    eff_font_path = font_path if font_path is not None else cfg["font_path"]
    outline_px = int(cfg["outline_px"])

    clean = " ".join(text.strip().upper().split())
    if not clean:
        return []

    def _fit_chunk(chunk: str) -> list[dict[str, Any]]:
        for sz in eff_sizes:
            w, h = _measure_px(chunk, sz, font_path=eff_font_path, outline_px=outline_px)
            if w <= eff_max_w:
                cx = (SHORTS_CAPTION_RECT[0] + SHORTS_CAPTION_RECT[2]) // 2  # 490
                x0 = max(SHORTS_CAPTION_RECT[0], cx - w // 2)
                x1 = min(SHORTS_CAPTION_RECT[2], x0 + w)
                y1 = 1440  # PlayResY 1920 - MarginV 480
                y0 = max(SHORTS_CAPTION_RECT[1], y1 - h)
                return [{"text": chunk, "fontsize": sz, "width_px": w, "height_px": h, "rect_px": [x0, y0, x1, y1]}]
        words = chunk.split()
        if len(words) <= 1:
            sz = eff_sizes[-1]
            w, h = _measure_px(chunk, sz, font_path=eff_font_path, outline_px=outline_px)
            return [
                {
                    "text": chunk,
                    "fontsize": sz,
                    "width_px": min(w, eff_max_w),
                    "height_px": h,
                    "rect_px": [120, 1340, 860, 1440],
                }
            ]
        mid = len(words) // 2
        return _fit_chunk(" ".join(words[:mid])) + _fit_chunk(" ".join(words[mid:]))

    return _fit_chunk(clean)


def _fmt_ass_time(sec: float) -> str:
    cs = max(0, int(round(sec * 100)))
    h, rem = divmod(cs, 360000)
    m, rem = divmod(rem, 6000)
    s, c = divmod(rem, 100)
    return f"{h}:{m:02d}:{s:02d}.{c:02d}"


def build_shorts_ass(
    cues: list[dict[str, Any]],
    out_ass_path: str | Path,
    font_family: str | None = None,
    font_path: str | None = None,
    config_path: str | Path | None = None,
    chunk_start_s: float = 0.0,
    chunk_end_s: float | None = None,
) -> Path:
    """Build a Shorts 1080x1920 ASS file using Poppins with per-cue auto-shrunk font sizes.

    When rendering multi-chunk Shorts, pass `chunk_start_s = chunk.start_frame / fps` and
    `chunk_end_s = chunk.end_frame / fps` to slice, clamp, and shift timestamps to chunk-local PTS=0.0s.
    """
    cfg = load_caption_config(config_path)
    fam = font_family or cfg["font_family"]
    base_size = int(cfg["font_sizes"][0])
    outline_px = int(cfg["outline_px"])

    header = [
        "[Script Info]",
        "ScriptType: v4.00+",
        "PlayResX: 1080",
        "PlayResY: 1920",
        "WrapStyle: 2",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
        "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: ShortsInk,{fam},{base_size},&H00FFFFFF,&H000000FF,&H00000000,&H26000000,"
        f"-1,0,0,0,100,100,0,0,1,{outline_px},4,2,120,220,480,1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]

    events: list[str] = []
    for cue in cues:
        start_s = float(cue["start_s"])
        end_s = float(cue["end_s"])
        if end_s <= chunk_start_s:
            continue
        if chunk_end_s is not None and start_s >= chunk_end_s:
            continue
        fitted = fit_shorts_caption(
            cue["text"],
            font_path=font_path,
            config_path=config_path,
        )
        if not fitted:
            continue
        seg_dur = (end_s - start_s) / len(fitted)
        for idx, chunk in enumerate(fitted):
            t0 = start_s + idx * seg_dur
            t1 = start_s + (idx + 1) * seg_dur
            if t1 <= chunk_start_s or (chunk_end_s is not None and t0 >= chunk_end_s):
                continue
            clamped_t0 = max(t0, chunk_start_s)
            clamped_t1 = min(t1, chunk_end_s) if chunk_end_s is not None else t1
            local_t0 = clamped_t0 - chunk_start_s
            local_t1 = clamped_t1 - chunk_start_s
            if local_t1 <= local_t0:
                continue
            sz = int(chunk["fontsize"])
            prefix = f"{{\\fs{sz}}}" if sz != base_size else ""
            events.append(
                f"Dialogue: 0,{_fmt_ass_time(local_t0)},{_fmt_ass_time(local_t1)},ShortsInk,,0,0,0,,{prefix}{chunk['text']}"
            )

    out_path = Path(out_ass_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(header + events) + "\n", encoding="utf-8")
    return out_path


def parse_ts(ts: str) -> float:
    h, m, s_ms = ts.split(":")
    s, ms = s_ms.split(",")
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def validate_srt(srt_path: str) -> list[str]:
    errors = []
    with open(srt_path, encoding="utf-8") as fh:
        blocks = fh.read().strip().split("\n\n")
    for idx, blk in enumerate(blocks, 1):
        lines = blk.splitlines()
        if len(lines) < 3:
            continue
        t_start, t_end = [parse_ts(x.strip()) for x in lines[1].split("-->")]
        dur = t_end - t_start
        text_lines = lines[2:]
        chars = sum(len(line) for line in text_lines)
        cps = chars / max(dur, 1e-3)
        if len(text_lines) > 2:
            errors.append(f"Cue {idx}: {len(text_lines)} lines (max 2)")
        if any(len(line) > 42 for line in text_lines):
            errors.append(f"Cue {idx}: line exceeds 42 chars")
        if cps > 20.0:
            errors.append(f"Cue {idx}: {cps:.1f} CPS exceeds 20 CPS")
        if dur < 0.833 or dur > 7.0:
            errors.append(f"Cue {idx}: duration {dur:.2f}s outside [0.833, 7.0]s")
    return errors


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: r04_captions_poppins.py <file.srt>")
        sys.exit(2)
    errs = validate_srt(sys.argv[1])
    print("PASS" if not errs else "\n".join(errs))
    sys.exit(0 if not errs else 1)
