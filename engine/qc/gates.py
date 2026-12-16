"""Automated 6-Gate Runtime QC Suite (Section 12 + Speech Modulation) + KIV Tri-State Routing."""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Sequence

import cv2
import numpy as np

from engine.audio.qc import (
    detect_dead_air,
    measure_ebur128,
    measure_speech_modulation,
    probe_sample_rate,
)
from engine.policy.r12_physics import validate_qa08_maritime_motion as validate_qa08_maritime_motion

KIVVerdict = Literal["PROCEED", "KIV", "REPAIR_OR_REJECT"]


@dataclass(frozen=True)
class FullQCReport:
    passed: bool
    av_sync: str
    loudness: str
    dead_air: str
    freeze_or_black: str
    safe_zone: str
    speech_modulation: str
    video_duration_s: float
    audio_duration_s: float
    packet_count: int
    time_base: str
    integrated_lufs: float
    true_peak_dbtp: float
    sample_rate_hz: int
    rms_std_db: float
    dynamic_range_db: float
    active_speech_ratio: float
    dead_air_gaps: list[tuple[float, float]]
    black_spans: list[tuple[float, float]]
    freeze_spans: list[tuple[float, float]]
    error_codes: list[str]
    details: list[str]


def probe_video_integrity(video_path: Path, expected_fps: int = 30) -> tuple[float, float, int, str]:
    """Return (video_duration_s, audio_duration_s, packet_count, time_base) via ffprobe."""
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_packets",
            "-show_entries",
            "stream=codec_type,nb_read_packets,duration,time_base",
            "-of",
            "json",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    streams = json.loads(proc.stdout).get("streams", [])
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if v_stream is None:
        raise RuntimeError(f"No video stream in {video_path}")
    v_dur = float(v_stream.get("duration") or 0.0)
    a_dur = float(a_stream.get("duration") or v_dur) if a_stream else v_dur
    pkts = int(v_stream.get("nb_read_packets") or 0)
    tb = str(v_stream.get("time_base") or "")
    return v_dur, a_dur, pkts, tb


def detect_black_and_freeze_frames(
    video_path: Path,
    max_black_s: float = 0.3,
    max_freeze_s: float = 2.8,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Run FFmpeg blackdetect and freezedetect=n=0.001:d=2.8."""
    proc = subprocess.run(
        [
            "ffmpeg",
            "-nostats",
            "-i",
            str(video_path),
            "-vf",
            f"blackdetect=d={max_black_s}:pix_th=0.10,freezedetect=n=0.001:d={max_freeze_s}",
            "-an",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=180,
    )
    stderr = proc.stderr
    black_spans: list[tuple[float, float]] = []
    for m in re.finditer(r"black_start:([\d.]+)\s+black_end:([\d.]+)", stderr):
        black_spans.append((float(m.group(1)), float(m.group(2))))

    freeze_starts = [float(x) for x in re.findall(r"lavfi\.freezedetect\.freeze_start:\s*([\d.]+)", stderr)]
    freeze_ends = [float(x) for x in re.findall(r"lavfi\.freezedetect\.freeze_end:\s*([\d.]+)", stderr)]
    freeze_spans: list[tuple[float, float]] = []
    for idx, s in enumerate(freeze_starts):
        e = freeze_ends[idx] if idx < len(freeze_ends) else s + max_freeze_s
        freeze_spans.append((s, e))
    return black_spans, freeze_spans


def sample_safe_zone_frames(
    video_path: Path,
    sample_times_s: Sequence[float],
    margin_lr_px: int = 96,
    margin_bottom_px: int = 108,
    check_unsafe_ink_in_margins: bool = False,
) -> list[str]:
    """Sample 0.10 s hook frame + per-scene frames; verify non-blank & safe-zone margin integrity."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return [f"ERR_SAFE_ZONE_CLIP: could not open {video_path}"]
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    errors: list[str] = []

    times = [0.10, *sample_times_s]
    for t_s in times:
        f_idx = min(max(0, total_frames - 1), max(0, int(round(t_s * fps))))
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            errors.append(f"ERR_SAFE_ZONE_CLIP: failed to read frame at {t_s:.2f}s")
            continue
        if float(np.std(frame)) < 1.5:
            errors.append(f"ERR_SAFE_ZONE_CLIP: blank/flat frame at {t_s:.2f}s (std={np.std(frame):.2f})")

        if check_unsafe_ink_in_margins:
            h, w = frame.shape[:2]
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            left_dark = int(np.sum(gray[:, :margin_lr_px] < 70))
            right_dark = int(np.sum(gray[:, w - margin_lr_px :] < 70))
            bottom_dark = int(np.sum(gray[h - margin_bottom_px :, :] < 70))
            if left_dark > 200 or right_dark > 200 or bottom_dark > 400:
                errors.append(
                    f"ERR_SAFE_ZONE_CLIP: dark overlay pixels detected in safe margin at {t_s:.2f}s "
                    f"(L={left_dark}, R={right_dark}, B={bottom_dark})"
                )

    cap.release()
    return errors


def _gap_covered_by_breather(
    gap: tuple[float, float],
    allowed_windows: Sequence[tuple[float, float]],
) -> bool:
    gs, ge = gap
    for ws, we in allowed_windows:
        if gs >= ws - 0.25 and ge <= we + 0.25:
            return True
    return False


def run_full_qc_gates(
    video_path: Path,
    sample_times_s: Sequence[float] = (0.5,),
    allowed_breather_windows: Sequence[tuple[float, float]] = (),
    expected_fps: int = 30,
    target_lufs: float = -14.0,
    lufs_tolerance: float = 0.5,
    max_true_peak_dbtp: float = -1.0,
    expected_sample_rate_hz: int = 48000,
    check_unsafe_ink_in_margins: bool = False,
    min_rms_std_db: float = 2.5,
    min_dynamic_range_db: float = 8.0,
) -> FullQCReport:
    """Execute all runtime QC gates (Section 12 + speech modulation check)."""
    error_codes: list[str] = []
    details: list[str] = []

    # Gate 1: Frame & Duration Integrity (ERR_AV_DESYNC)
    v_dur, a_dur, pkts, tb = probe_video_integrity(video_path, expected_fps=expected_fps)
    expected_pkts = int(round(v_dur * expected_fps))
    av_ok = True
    if v_dur < a_dur - 0.15 or v_dur > a_dur + 1.0:
        av_ok = False
        details.append(
            f"ERR_AV_DESYNC: video_dur({v_dur:.3f}s) vs audio_dur({a_dur:.3f}s) out of [-0.15s, +1.00s] tolerance"
        )
    if abs(pkts - expected_pkts) > 1:
        av_ok = False
        details.append(f"ERR_AV_DESYNC: packet_count={pkts} != expected={expected_pkts}")
    if tb != "1/15360":
        av_ok = False
        details.append(f"ERR_AV_DESYNC: time_base='{tb}' != '1/15360'")
    if not av_ok:
        error_codes.append("ERR_AV_DESYNC")

    # Gate 2: Loudness & True Peak (ERR_LOUDNESS_OOB)
    sr = probe_sample_rate(video_path)
    lufs, tp = measure_ebur128(video_path)
    loud_ok = True
    if sr != expected_sample_rate_hz:
        loud_ok = False
        details.append(f"ERR_LOUDNESS_OOB: sample_rate={sr}Hz != {expected_sample_rate_hz}Hz")
    if abs(lufs - target_lufs) > lufs_tolerance:
        loud_ok = False
        details.append(f"ERR_LOUDNESS_OOB: integrated={lufs:.2f} LUFS outside {target_lufs}±{lufs_tolerance}")
    if tp > max_true_peak_dbtp:
        loud_ok = False
        details.append(f"ERR_LOUDNESS_OOB: true_peak={tp:.2f} dBTP > {max_true_peak_dbtp}")
    if not loud_ok:
        error_codes.append("ERR_LOUDNESS_OOB")

    # Gate 3: Dead-Air Silence Check (ERR_DEAD_AIR)
    raw_gaps = detect_dead_air(video_path, noise_db=-50.0, min_duration_s=2.5)
    unintended_gaps = [g for g in raw_gaps if not _gap_covered_by_breather(g, allowed_breather_windows)]
    dead_ok = len(unintended_gaps) == 0
    if not dead_ok:
        error_codes.append("ERR_DEAD_AIR")
        details.append(f"ERR_DEAD_AIR: unintended silence gap(s) > 2.5s: {unintended_gaps}")

    # Gate 4: Black-Frame & Freeze-Frame (ERR_FREEZE_OR_BLACK)
    black_spans, freeze_spans = detect_black_and_freeze_frames(video_path, max_black_s=0.3, max_freeze_s=2.8)
    fb_ok = len(black_spans) == 0 and len(freeze_spans) == 0
    if not fb_ok:
        error_codes.append("ERR_FREEZE_OR_BLACK")
        if black_spans:
            details.append(f"ERR_FREEZE_OR_BLACK: black spans > 0.3s: {black_spans}")
        if freeze_spans:
            details.append(f"ERR_FREEZE_OR_BLACK: freeze spans > 2.8s: {freeze_spans}")

    # Gate 5: Visual Frame Sampling & Caption Overflow (ERR_SAFE_ZONE_CLIP)
    sz_errors = sample_safe_zone_frames(
        video_path,
        sample_times_s=sample_times_s,
        check_unsafe_ink_in_margins=check_unsafe_ink_in_margins,
    )
    sz_ok = len(sz_errors) == 0
    if not sz_ok:
        error_codes.append("ERR_SAFE_ZONE_CLIP")
        details.extend(sz_errors)

    # Gate 6: Speech Modulation Check (ERR_SYNTHETIC_OR_SILENT_AUDIO)
    mod = measure_speech_modulation(video_path)
    mod_ok = mod.rms_std_db >= min_rms_std_db and mod.dynamic_range_db >= min_dynamic_range_db
    if not mod_ok:
        error_codes.append("ERR_SYNTHETIC_OR_SILENT_AUDIO")
        details.append(
            "ERR_SYNTHETIC_OR_SILENT_AUDIO: "
            f"rms_std_db={mod.rms_std_db:.2f} (<{min_rms_std_db}), "
            f"dynamic_range_db={mod.dynamic_range_db:.2f} (<{min_dynamic_range_db})"
        )

    return FullQCReport(
        passed=len(error_codes) == 0,
        av_sync="PASS" if av_ok else "FAIL",
        loudness="PASS" if loud_ok else "FAIL",
        dead_air="PASS" if dead_ok else "FAIL",
        freeze_or_black="PASS" if fb_ok else "FAIL",
        safe_zone="PASS" if sz_ok else "FAIL",
        speech_modulation="PASS" if mod_ok else "FAIL",
        video_duration_s=round(v_dur, 4),
        audio_duration_s=round(a_dur, 4),
        packet_count=pkts,
        time_base=tb,
        integrated_lufs=round(lufs, 2),
        true_peak_dbtp=round(tp, 2),
        sample_rate_hz=sr,
        rms_std_db=mod.rms_std_db,
        dynamic_range_db=mod.dynamic_range_db,
        active_speech_ratio=mod.active_speech_ratio,
        dead_air_gaps=unintended_gaps,
        black_spans=black_spans,
        freeze_spans=freeze_spans,
        error_codes=error_codes,
        details=details,
    )


def compute_kiv_routing(
    qc_report: FullQCReport,
    policy_passed: bool = True,
    hold_for_review: bool = False,
) -> KIVVerdict:
    """Route episode to PROCEED, KIV, or REPAIR_OR_REJECT based on QC & Policy gates."""
    if not policy_passed or not qc_report.passed:
        return "REPAIR_OR_REJECT"
    if hold_for_review:
        return "KIV"
    return "PROCEED"


@dataclass(frozen=True)
class PostRenderQualityGateReport:
    passed: bool
    max_scene_duration_s: float
    max_static_hold_s: float
    file_size_mb: float
    avg_bitrate_mbps: float
    callout_3a_overlap_count: int
    transition_mix: dict[str, int]
    hard_cut_pct: float
    violations: list[str]


DEFAULT_FORBIDDEN_SRT_PHRASES: tuple[str, ...] = (
    "pedo tube",
    "not by not",
    "name not stuck",
    "made flight",
)


def check_srt_quality(
    srt_path: Path,
    required_terms: Sequence[str] = (),
    forbidden_phrases: Sequence[str] = DEFAULT_FORBIDDEN_SRT_PHRASES,
) -> list[str]:
    """Verify SRT contains required spec terms and zero raw Whisper mishearings."""
    if not srt_path.is_file():
        return [f"srt_missing: {srt_path}"]
    raw = srt_path.read_text(encoding="utf-8", errors="replace")
    # Strip SRT sequence numbers and timestamp lines, then normalize whitespace so multi-line phrases match
    lines = [
        ln.strip()
        for ln in raw.splitlines()
        if ln.strip() and not ln.strip().isdigit() and "-->" not in ln
    ]
    normalized = re.sub(r"\s+", " ", " ".join(lines)).lower()
    violations: list[str] = []
    for phrase in forbidden_phrases:
        p_norm = re.sub(r"\s+", " ", phrase.strip()).lower()
        if p_norm and p_norm in normalized:
            violations.append(f"srt_forbidden_mishearing: found '{phrase}' in {srt_path.name}")
    for term in required_terms:
        t_norm = re.sub(r"\s+", " ", term.strip()).lower()
        if t_norm and t_norm not in normalized:
            violations.append(f"srt_missing_required_term: '{term}' not found in {srt_path.name}")
    return violations


def evaluate_post_render_quality(
    video_path: Path,
    manifest: dict[str, object],
    video_duration_s: float,
    max_hold_ceiling_s: float = 7.5,
    max_avg_bitrate_mbps: float = 5.5,
    srt_path: Path | None = None,
) -> PostRenderQualityGateReport:
    """Post-Render Quality Gate checking static hold <= 7.5s, bitrate <= 5.5 Mbps, transition mix, and 0 callout/3A overlaps."""
    from engine.pipeline.render_chunk import compute_callout_layout, resolve_host_3a_placement

    scenes: list[dict[str, object]] = []
    for ch in manifest.get("chunks", []):  # type: ignore[union-attr]
        scenes.extend(ch.get("scenes", []))

    meta = manifest.get("episode_meta", {})  # type: ignore[assignment]
    res = meta.get("target_resolution", [1920, 1080]) if isinstance(meta, dict) else [1920, 1080]
    w, h = float(res[0]), float(res[1])

    max_scene_dur = 0.0
    overlong_scenes: list[str] = []
    transition_mix: dict[str, int] = {}
    overlap_count = 0

    for idx, sc in enumerate(scenes):
        dur = float(sc.get("duration_s", 0.0))  # type: ignore[arg-type]
        max_scene_dur = max(max_scene_dur, dur)
        if dur > max_hold_ceiling_s:
            sid = str(sc.get("scene_id") or f"scene_{idx}")
            overlong_scenes.append(sid)

        if str(sc.get("entry_reveal", "none")) == "ink_draw_reveal":
            transition_mix["ink_draw_reveal"] = transition_mix.get("ink_draw_reveal", 0) + 1

        t_out = sc.get("transition_out", {})
        if isinstance(t_out, dict):
            t_type = str(t_out.get("type", "hard_cut"))
            transition_mix[t_type] = transition_mix.get(t_type, 0) + 1

        callout = sc.get("burn_in_callout") or {}
        if isinstance(callout, dict) and callout.get("enabled", False) and str(sc.get("layout_archetype", "")) != "chapter_card_editorial":
            host_3a_bbox: tuple[float, float, float, float] | None = None
            for ch in sc.get("characters", []):  # type: ignore[union-attr]
                if isinstance(ch, dict) and (ch.get("rig_type") == "layered_anchor_3a" or ch.get("actor_id") == "host_3a"):
                    placed = resolve_host_3a_placement(ch, w, h)
                    if placed is not None:
                        host_3a_bbox = placed[2]
                    break
            if host_3a_bbox is not None:
                label = str(callout.get("text") or sc.get("scene_id", ""))[:48]
                est_text_w = float(len(label)) * 36.0 * 0.56
                rx, ry, rw, rh = compute_callout_layout(est_text_w, w, h, host_3a_bbox)
                hx1, hy1, hx2, hy2 = host_3a_bbox
                if rx < hx2 and (rx + rw) > hx1 and ry < hy2 and (ry + rh) > hy1:
                    overlap_count += 1

    total_cuts = max(1, sum(v for k, v in transition_mix.items() if k != "ink_draw_reveal"))
    hard_cuts = transition_mix.get("hard_cut", 0) + transition_mix.get("match_cut", 0) + transition_mix.get("none", 0)
    hard_cut_pct = round(100.0 * hard_cuts / total_cuts, 1)

    size_bytes = Path(video_path).stat().st_size
    file_size_mb = round(size_bytes / (1024.0 * 1024.0), 3)
    avg_bitrate_mbps = round((size_bytes * 8.0) / max(0.1, float(video_duration_s)) / 1_000_000.0, 3)

    policy_hold = float((manifest.get("policy_firewall") or {}).get("max_static_hold_s", 0.0))  # type: ignore[union-attr]
    effective_hold = max(policy_hold, 0.0)

    violations: list[str] = []
    if max_scene_dur > max_hold_ceiling_s:
        scenes_suffix = f" (scenes: {', '.join(overlong_scenes)})" if overlong_scenes else ""
        violations.append(
            f"max_scene_duration_s={max_scene_dur:.2f}s > {max_hold_ceiling_s:.2f}s{scenes_suffix}"
        )
    if avg_bitrate_mbps > max_avg_bitrate_mbps:
        violations.append(f"avg_bitrate_mbps={avg_bitrate_mbps:.3f} > {max_avg_bitrate_mbps:.2f} Mbps")
    if overlap_count > 0:
        violations.append(f"callout_3a_overlap_count={overlap_count} > 0")

    if srt_path is not None and Path(srt_path).is_file():
        spec_narration = " ".join(
            str((sc.get("narration") or {}).get("text") or "")  # type: ignore[union-attr]
            for sc in scenes
        ).lower()
        req_terms: list[str] = []
        for candidate in ("pitot tube", "knot by knot"):
            if candidate in spec_narration:
                req_terms.append(candidate)
        violations.extend(check_srt_quality(Path(srt_path), required_terms=req_terms))

    return PostRenderQualityGateReport(
        passed=len(violations) == 0,
        max_scene_duration_s=round(max_scene_dur, 3),
        max_static_hold_s=round(effective_hold, 3),
        file_size_mb=file_size_mb,
        avg_bitrate_mbps=avg_bitrate_mbps,
        callout_3a_overlap_count=overlap_count,
        transition_mix=transition_mix,
        hard_cut_pct=hard_cut_pct,
        violations=violations,
    )
