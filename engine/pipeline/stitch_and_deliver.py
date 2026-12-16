"""Stage 3: Stitch Chunks, Mux Audio, Run 6-Gate QC, Deliver & Emit render_report.json."""

from __future__ import annotations

import argparse
import json
import cv2
import numpy as np
import os
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any

from engine.pipeline.render_chunk import (
    GROUNDED_STATIC_ALLOWED_PRESETS,
    layer_in_scene_movers,
    resolve_layer_facing_motion,
    resolve_layer_motion_preset,
)
from engine.qc.gates import (
    compute_kiv_routing,
    evaluate_post_render_quality,
    run_full_qc_gates,
    validate_qa08_maritime_motion,
)
from engine.storage import GoogleDriveStorageBackend, StorageBackend, build_storage_backend
from engine.transitions.compositor import stitch_with_transitions
from engine.transitions.rules import TransitionRule


_PROFILE_STAGE_KEYS: tuple[str, ...] = (
    "asset_hydrate_s",
    "skia_draw_s",
    "frame_convert_copy_s",
    "ink_reveal_s",
    "transitions_s",
    "pipe_write_s",
    "ffmpeg_finalize_s",
    "upload_s",
)


def _aggregate_chunk_profiling(chunk_profiles: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-chunk wall-clock profiling dicts into totals, % shares, and ms/frame."""
    per_chunk: list[dict[str, Any]] = []
    stage_totals: dict[str, float] = {k: 0.0 for k in _PROFILE_STAGE_KEYS}
    total_chunk_s = 0.0
    total_frames = 0

    for entry in sorted(chunk_profiles, key=lambda item: int(item.get("chunk_index", 0))):
        t = entry.get("timing") or {}
        frames = int(t.get("frames_rendered", entry.get("frames_rendered", 0)) or 0)
        chunk_total = float(t.get("total_chunk_s", 0.0) or 0.0)
        row: dict[str, Any] = {
            "chunk_index": int(entry.get("chunk_index", 0)),
            "cache_hit": bool(entry.get("cache_hit", False)),
            "frames_rendered": frames,
            "total_chunk_s": round(chunk_total, 4),
        }
        for k in _PROFILE_STAGE_KEYS:
            val = float(t.get(k, 0.0) or 0.0)
            row[k] = round(val, 4)
            stage_totals[k] += val
        per_chunk.append(row)
        total_chunk_s += chunk_total
        total_frames += frames

    accounted_s = sum(stage_totals.values())
    unaccounted_s = max(0.0, total_chunk_s - accounted_s)

    totals_s: dict[str, Any] = {k: round(stage_totals[k], 4) for k in _PROFILE_STAGE_KEYS}
    totals_s["unaccounted_s"] = round(unaccounted_s, 4)
    totals_s["total_chunk_s"] = round(total_chunk_s, 4)
    totals_s["frames_rendered"] = total_frames

    pct_of_total: dict[str, float] = {}
    ms_per_frame: dict[str, float] = {}
    for k in (*_PROFILE_STAGE_KEYS, "unaccounted_s"):
        sec = stage_totals[k] if k in stage_totals else unaccounted_s
        pct_of_total[k] = round((sec / total_chunk_s) * 100.0, 2) if total_chunk_s > 0.0 else 0.0
        ms_per_frame[k] = round((sec * 1000.0) / total_frames, 3) if total_frames > 0 else 0.0
    ms_per_frame["total_chunk_s"] = (
        round((total_chunk_s * 1000.0) / total_frames, 3) if total_frames > 0 else 0.0
    )

    return {
        "chunks_profiled": len(per_chunk),
        "totals_s": totals_s,
        "pct_of_total_chunk_wall": pct_of_total,
        "ms_per_frame": ms_per_frame,
        "per_chunk": per_chunk,
    }


def _collect_resolved_layer_presets(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Inspect manifest scenes/layers and emit resolved motion preset metadata and GROUNDED_STATIC QA flags."""
    scenes: list[dict[str, Any]] = []
    for ch in manifest.get("chunks", []) or []:
        if isinstance(ch, dict):
            scenes.extend(sc for sc in (ch.get("scenes") or []) if isinstance(sc, dict))
    if not scenes:
        for ch in manifest.get("chapters", []) or []:
            if isinstance(ch, dict):
                scenes.extend(sc for sc in (ch.get("scenes") or []) if isinstance(sc, dict))
    if not scenes:
        scenes.extend(sc for sc in (manifest.get("scenes") or []) if isinstance(sc, dict))

    resolved: list[dict[str, Any]] = []
    for scene in scenes:
        scene_id = str(scene.get("scene_id") or "scene")
        raw_layers = [
            ly
            for ly in [*(scene.get("parallax_layers") or []), *(scene.get("layers") or [])]
            if isinstance(ly, dict)
        ]
        for l_idx, layer in enumerate(raw_layers):
            layer_id = str(
                layer.get("id")
                or layer.get("layer_id")
                or layer.get("role")
                or layer.get("depth_plane")
                or f"layer_{l_idx}"
            )
            agif = layer.get("animated_gif") if isinstance(layer.get("animated_gif"), dict) else None
            asset_ref = str(layer.get("image_ref") or layer.get("asset_ref") or (agif.get("gif_ref") if agif else "") or "")
            requested_preset = str(layer.get("motion_preset") or "none").strip().lower() or "none"
            resolved_preset = resolve_layer_motion_preset(scene, layer)
            physics_class = str(layer.get("physics_class") or "UNSPECIFIED").strip().upper() or "UNSPECIFIED"
            facing_dir = str(layer.get("facing_dir") or "none").strip().lower() or "none"
            travel_dir = str(layer.get("travel_dir") or "none").strip().lower() or "none"
            flippable = bool(layer.get("flippable", True))
            reverse_motion = bool(layer.get("reverse_motion", False))
            in_movers = layer_in_scene_movers(scene, layer)
            cel_seq = layer.get("cel_sequence")
            limited_animation_cel = bool(isinstance(cel_seq, dict) and cel_seq.get("frames_refs"))
            animated_gif_active = bool(agif and agif.get("gif_ref"))
            _dir_sign, auto_mirrored = resolve_layer_facing_motion(
                resolved_preset,
                facing_dir=facing_dir,
                travel_dir=travel_dir,
                flippable=flippable,
                reverse_motion=reverse_motion,
            )

            qa_violation: str | None = None
            if physics_class == "GROUNDED_STATIC" and (
                requested_preset not in GROUNDED_STATIC_ALLOWED_PRESETS
                or resolved_preset not in GROUNDED_STATIC_ALLOWED_PRESETS
            ):
                qa_violation = (
                    f"GROUNDED_STATIC layer '{layer_id}' in scene '{scene_id}' has non-static "
                    f"motion_preset '{requested_preset}' (resolved='{resolved_preset}')"
                )

            resolved.append(
                {
                    "scene_id": scene_id,
                    "layer_id": layer_id,
                    "asset_ref": asset_ref,
                    "requested_motion_preset": requested_preset,
                    "resolved_motion_preset": resolved_preset,
                    "physics_class": physics_class,
                    "facing_dir": facing_dir,
                    "travel_dir": travel_dir,
                    "in_movers": in_movers,
                    "limited_animation_cel": limited_animation_cel,
                    "animated_gif": animated_gif_active,
                    "auto_mirrored": auto_mirrored,
                    "qa_violation": qa_violation,
                }
            )
        sc_gif = scene.get("animated_gif") if isinstance(scene.get("animated_gif"), dict) else None
        if sc_gif and sc_gif.get("gif_ref"):
            resolved.append(
                {
                    "scene_id": scene_id,
                    "layer_id": "scene_animated_gif",
                    "asset_ref": str(sc_gif["gif_ref"]),
                    "requested_motion_preset": "none",
                    "resolved_motion_preset": "none",
                    "physics_class": "UNSPECIFIED",
                    "facing_dir": "none",
                    "travel_dir": "none",
                    "in_movers": True,
                    "limited_animation_cel": False,
                    "animated_gif": True,
                    "loop_mode": str(sc_gif.get("loop_mode") or "ping_pong"),
                    "blend_mode": str(sc_gif.get("blend_mode") or "normal"),
                    "auto_mirrored": False,
                    "qa_violation": None,
                }
            )
    return resolved


def _probe_media_duration_s(media_path: Path, stream_selector: str) -> float:
    """Probe stream (falling back to format) duration in seconds via ffprobe."""
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            stream_selector,
            "-show_entries",
            "stream=duration:format=duration",
            "-of",
            "json",
            str(media_path),
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    payload = json.loads(proc.stdout)
    streams = payload.get("streams") or []
    if streams and streams[0].get("duration") not in (None, "N/A", ""):
        return float(streams[0]["duration"])
    fmt = payload.get("format") or {}
    if fmt.get("duration") not in (None, "N/A", ""):
        return float(fmt["duration"])
    raise RuntimeError(f"Could not probe duration for {media_path} ({stream_selector})")


def _mux_video_and_audio(video_path: Path, audio_path: Path, output_mp4: Path, fps: int = 30) -> Path:
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    video_dur = _probe_media_duration_s(video_path, "v:0")
    audio_dur = _probe_media_duration_s(audio_path, "a:0")
    min_video_dur = audio_dur + 0.4

    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-i",
        str(audio_path),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
    ]
    if video_dur < min_video_dur:
        pad_dur = max(0.05, min_video_dur - video_dur)
        cmd.extend(
            [
                "-vf",
                f"tpad=stop_mode=clone:stop_duration={pad_dur:.4f}",
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "22",
                "-maxrate",
                "5000k",
                "-bufsize",
                "10000k",
                "-g",
                str(fps * 2),
                "-keyint_min",
                str(fps * 2),
                "-sc_threshold",
                "0",
                "-video_track_timescale",
                "15360",
                "-pix_fmt",
                "yuv420p",
            ]
        )
    else:
        cmd.extend(["-c:v", "copy"])

    cmd.extend(
        [
            "-c:a",
            "copy",
            "-movflags",
            "+faststart",
            str(output_mp4),
        ]
    )
    subprocess.run(
        cmd,
        check=True,
        capture_output=True,
        text=True,
        timeout=300,
    )
    return output_mp4


def _select_proof_timestamps(manifest: dict[str, Any], video_duration_s: float) -> list[tuple[str, float]]:
    """Select 6 representative proof frame timestamps across the episode."""
    all_scenes: list[dict[str, Any]] = []
    for ch in manifest.get("chunks", []):
        all_scenes.extend(ch.get("scenes", []))

    def _mid(sc: dict[str, Any]) -> float:
        return max(0.2, min(max(0.5, video_duration_s - 0.5), float(sc.get("_start_s", 0.0)) + float(sc.get("duration_s", 4.0)) * 0.5))

    hook_t = 1.0
    chapter_t = None
    ship_t = None
    cockpit_t = None
    plane_t = None
    ending_t = max(0.5, video_duration_s - 3.5)

    for sc in all_scenes:
        sid = str(sc.get("scene_id", ""))
        arch = str(sc.get("layout_archetype", ""))
        props = [str(p.get("prop_id", "")) for p in sc.get("props", [])]
        if chapter_t is None and arch == "chapter_card_editorial":
            chapter_t = _mid(sc)
        if ship_t is None and ("ship" in sid or "deck" in sid or "galleon" in sid or "wood_plank" in sid):
            ship_t = _mid(sc)
        if cockpit_t is None and ("cockpit" in sid or "dial" in sid or "1952" in sid):
            cockpit_t = _mid(sc)
        if plane_t is None and "vintage_plane" in props and float(sc.get("_start_s", 0.0)) > 60.0:
            plane_t = _mid(sc)

    parallax_sandwich_t = None
    parallax_fallback_t = None
    page_curl_mid_t = None
    brush_wipe_mid_t = None

    for idx_sc, sc in enumerate(all_scenes):
        pl = sc.get("parallax_layers") or []
        callout = sc.get("burn_in_callout") or {}
        z_order = str(sc.get("callout_z_order") or callout.get("callout_z_order") or "")
        if pl and parallax_fallback_t is None:
            parallax_fallback_t = _mid(sc)
        if pl and callout.get("enabled") and z_order == "behind_foreground" and parallax_sandwich_t is None:
            parallax_sandwich_t = _mid(sc)
        if idx_sc < len(all_scenes) - 1:
            t_out = sc.get("transition_out") or {}
            t_type = str(t_out.get("type", ""))
            dur_ms = int(t_out.get("duration_ms", 0))
            if dur_ms > 0:
                cut_t = max(0.2, min(max(0.5, video_duration_s - 0.5), float(sc.get("_end_s", float(sc.get("_start_s", 0.0)) + float(sc.get("duration_s", 4.0))))))
                if page_curl_mid_t is None and t_type in ("page_curl", "page_turn"):
                    page_curl_mid_t = cut_t
                if brush_wipe_mid_t is None and t_type in ("watercolor_brush_wipe", "ink_wipe"):
                    brush_wipe_mid_t = cut_t

    if all_scenes:
        ending_t = _mid(all_scenes[-1])

    proofs = [
        ("proof_01_hook_3a.png", hook_t),
        ("proof_02_chapter_card.png", chapter_t if chapter_t is not None else min(video_duration_s * 0.1, 26.0)),
        ("proof_03_sailing_ship.png", ship_t if ship_t is not None else min(video_duration_s * 0.15, 34.0)),
        ("proof_04_cockpit.png", cockpit_t if cockpit_t is not None else min(video_duration_s * 0.05, 8.5)),
        ("proof_05_open_sky_plane.png", plane_t if plane_t is not None else min(video_duration_s * 0.72, 215.0)),
        ("proof_06_ending.png", ending_t),
        ("proof_07_parallax_sandwich.png", parallax_sandwich_t if parallax_sandwich_t is not None else (parallax_fallback_t if parallax_fallback_t is not None else min(video_duration_s * 0.02, 2.0))),
        ("proof_08_page_curl_mid.png", page_curl_mid_t if page_curl_mid_t is not None else min(video_duration_s * 0.12, 30.0)),
        ("proof_09_brush_wipe_mid.png", brush_wipe_mid_t if brush_wipe_mid_t is not None else min(video_duration_s * 0.16, 40.0)),
    ]
    # proof_10_jet_mid.png: mid-scene on s01b_hook_jet (or first fly_across scene)
    jet_mid_t = None
    for sc in all_scenes:
        sid = str(sc.get("scene_id", ""))
        has_fly = any(str(ly.get("motion_preset", "")) == "fly_across" for ly in (sc.get("parallax_layers") or []))
        if sid == "s01b_hook_jet" or (jet_mid_t is None and has_fly):
            jet_mid_t = _mid(sc)
            if sid == "s01b_hook_jet":
                break
    proofs.append(("proof_10_jet_mid.png", jet_mid_t if jet_mid_t is not None else min(video_duration_s * 0.03, 5.0)))
    return proofs


def _extract_and_upload_proof_frames(
    final_mp4: Path,
    manifest: dict[str, Any],
    video_duration_s: float,
    out_dir: Path,
    storage: StorageBackend,
    job_id: str,
) -> list[dict[str, Any]]:
    proofs_dir = out_dir / "proof_frames"
    proofs_dir.mkdir(parents=True, exist_ok=True)
    uploaded: list[dict[str, Any]] = []
    for fname, ts_s in _select_proof_timestamps(manifest, video_duration_s):
        out_png = proofs_dir / fname
        try:
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-ss",
                    f"{max(0.0, ts_s - 1.5):.3f}",
                    "-i",
                    str(final_mp4),
                    "-ss",
                    f"{min(1.5, ts_s):.3f}",
                    "-frames:v",
                    "1",
                    str(out_png),
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=30,
            )
            if out_png.is_file():
                key = f"deliverables/{job_id}/{fname}"
                uri = storage.upload(out_png, key)
                uploaded.append({"filename": fname, "timestamp_s": round(ts_s, 2), "drive_id": uri})
        except Exception:
            continue

    # proof_11_cel_sequence_strip.png: 2x2 contact sheet showing 4 frames of an active cel_sequence scene
    try:
        all_scenes_flat: list[dict[str, Any]] = []
        for ch in manifest.get("chunks", []):
            all_scenes_flat.extend(ch.get("scenes", []))
        cel_sc = next(
            (
                sc for sc in all_scenes_flat
                if any(isinstance(ly.get("cel_sequence"), dict) and ly["cel_sequence"].get("frames_refs") for ly in (sc.get("parallax_layers") or []))
            ),
            None,
        )
        if cel_sc is not None:
            sc_start = float(cel_sc.get("_start_s", 0.0))
            sc_dur = max(0.8, float(cel_sc.get("duration_s", 3.0)))
            sample_ts = [
                min(max(0.1, video_duration_s - 0.2), sc_start + sc_dur * frac)
                for frac in (0.12, 0.36, 0.62, 0.86)
            ]
            tiles = []
            for idx_t, ts_val in enumerate(sample_ts):
                tile_p = proofs_dir / f"_cel_tile_{idx_t}.png"
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                        "-ss", f"{max(0.0, ts_val - 1.0):.3f}",
                        "-i", str(final_mp4),
                        "-ss", f"{min(1.0, ts_val):.3f}",
                        "-frames:v", "1",
                        str(tile_p),
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                if tile_p.is_file():
                    img = cv2.imread(str(tile_p))
                    if img is not None:
                        img_r = cv2.resize(img, (960, 540), interpolation=cv2.INTER_AREA)
                        cv2.putText(
                            img_r,
                            f"Cel {idx_t + 1} @ {ts_val:.2f}s",
                            (22, 42),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1.0,
                            (25, 25, 25),
                            4,
                            cv2.LINE_AA,
                        )
                        cv2.putText(
                            img_r,
                            f"Cel {idx_t + 1} @ {ts_val:.2f}s",
                            (22, 42),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1.0,
                            (247, 243, 234),
                            2,
                            cv2.LINE_AA,
                        )
                        tiles.append(img_r)
            if len(tiles) == 4:
                top_row = np.hstack([tiles[0], tiles[1]])
                bot_row = np.hstack([tiles[2], tiles[3]])
                sheet = np.vstack([top_row, bot_row])
                sheet[538:542, :] = (230, 239, 244)
                sheet[:, 958:962] = (230, 239, 244)
                strip_png = proofs_dir / "proof_11_cel_sequence_strip.png"
                cv2.imwrite(str(strip_png), sheet)
                if strip_png.is_file():
                    key = f"deliverables/{job_id}/proof_11_cel_sequence_strip.png"
                    uri = storage.upload(strip_png, key)
                    uploaded.append(
                        {
                            "filename": "proof_11_cel_sequence_strip.png",
                            "timestamp_s": round(sample_ts[0], 2),
                            "drive_id": uri,
                        }
                    )
    except Exception:
        pass

    # proof_12_animated_gif_strip.png: 2x2 contact sheet showing 4 frames of an active animated_gif scene
    try:
        all_scenes_gif: list[dict[str, Any]] = []
        for ch in manifest.get("chunks", []):
            all_scenes_gif.extend(ch.get("scenes", []))
        gif_sc = next(
            (
                sc for sc in all_scenes_gif
                if (isinstance(sc.get("animated_gif"), dict) and sc["animated_gif"].get("gif_ref"))
                or any(
                    isinstance(ly.get("animated_gif"), dict) and ly["animated_gif"].get("gif_ref")
                    for ly in (sc.get("parallax_layers") or [])
                )
            ),
            None,
        )
        if gif_sc is not None:
            sc_start = float(gif_sc.get("_start_s", 0.0))
            sc_dur = max(0.8, float(gif_sc.get("duration_s", 3.0)))
            sample_ts = [
                min(max(0.1, video_duration_s - 0.2), sc_start + sc_dur * frac)
                for frac in (0.12, 0.36, 0.62, 0.86)
            ]
            tiles = []
            for idx_t, ts_val in enumerate(sample_ts):
                tile_p = proofs_dir / f"_gif_tile_{idx_t}.png"
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                        "-ss", f"{max(0.0, ts_val - 1.0):.3f}",
                        "-i", str(final_mp4),
                        "-ss", f"{min(1.0, ts_val):.3f}",
                        "-frames:v", "1",
                        str(tile_p),
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                if tile_p.is_file():
                    img = cv2.imread(str(tile_p))
                    if img is not None:
                        img_r = cv2.resize(img, (960, 540), interpolation=cv2.INTER_AREA)
                        cv2.putText(
                            img_r,
                            f"GIF {idx_t + 1} @ {ts_val:.2f}s",
                            (22, 42),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1.0,
                            (25, 25, 25),
                            4,
                            cv2.LINE_AA,
                        )
                        cv2.putText(
                            img_r,
                            f"GIF {idx_t + 1} @ {ts_val:.2f}s",
                            (22, 42),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1.0,
                            (247, 243, 234),
                            2,
                            cv2.LINE_AA,
                        )
                        tiles.append(img_r)
            if len(tiles) == 4:
                top_row = np.hstack([tiles[0], tiles[1]])
                bot_row = np.hstack([tiles[2], tiles[3]])
                sheet = np.vstack([top_row, bot_row])
                sheet[538:542, :] = (230, 239, 244)
                sheet[:, 958:962] = (230, 239, 244)
                strip_png = proofs_dir / "proof_12_animated_gif_strip.png"
                cv2.imwrite(str(strip_png), sheet)
                if strip_png.is_file():
                    key = f"deliverables/{job_id}/proof_12_animated_gif_strip.png"
                    uri = storage.upload(strip_png, key)
                    uploaded.append(
                        {
                            "filename": "proof_12_animated_gif_strip.png",
                            "timestamp_s": round(sample_ts[0], 2),
                            "drive_id": uri,
                        }
                    )
    except Exception:
        pass
    return uploaded


def _post_n8n_callback_if_configured(report: dict[str, Any], callback_url: str | None) -> bool:
    url = os.environ.get("N8N_CALLBACK_URL") or callback_url
    if not url:
        return False
    req = urllib.request.Request(
        url,
        data=json.dumps(report).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        return 200 <= resp.status < 300


def run_stitch_and_deliver(
    manifest: dict[str, Any],
    work_dir: Path,
    storage: StorageBackend,
    chunks_cache_hit: int = 0,
    wall_clock_start: float | None = None,
    cleanup_chunks: bool | None = None,
) -> dict[str, Any]:
    """Download chunks, stitch transitions, mux AAC, run QC gates, and emit render_report.json."""
    t0 = wall_clock_start if wall_clock_start is not None else time.monotonic()
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    # Disk-free pre-check (Section 15.1)
    usage = shutil.disk_usage(work_dir)
    free_gb = usage.free / (1024.0 ** 3)

    chunks = sorted(manifest["chunks"], key=lambda c: c["chunk_index"])
    dl_dir = work_dir / "stitch_tmp"
    dl_dir.mkdir(parents=True, exist_ok=True)

    chunk_paths: list[Path] = []
    chunk_profiles: list[dict[str, Any]] = []
    boundary_rules: list[TransitionRule] = []
    sample_times: list[float] = []

    for ch in chunks:
        local_p = dl_dir / f"chunk_{ch['chunk_index']:04d}.mp4"
        storage.download(str(ch["remote_key"]), local_p)
        chunk_paths.append(local_p)
        profile_key = f"{ch['remote_key']}.profile.json"
        if storage.exists(profile_key):
            profile_p = dl_dir / f"chunk_{ch['chunk_index']:04d}.profile.json"
            try:
                storage.download(profile_key, profile_p)
                chunk_profiles.append(json.loads(profile_p.read_text(encoding="utf-8")))
            except Exception:
                pass
            finally:
                profile_p.unlink(missing_ok=True)
        for sc in ch["scenes"]:
            sample_times.append(float(sc["_start_s"]) + float(sc["duration_s"]) * 0.5)
        b = ch.get("boundary_transition_out", {})
        if b:
            boundary_rules.append(
                TransitionRule(
                    priority=int(b.get("priority", 12)),
                    situation_tag=str(b.get("situation_tag", "same_topic_continuation")),
                    transition_type=str(b.get("transition_type", "hard_cut")),
                    backend=b.get("backend", "concat_copy"),
                    duration_ms=int(b.get("duration_ms", 0)),
                    cut_mode=b.get("cut_mode", "hard"),
                    audio_offset_ms=int(b.get("audio_offset_ms", 0)),
                    word_anticipation_ms=int(b.get("word_anticipation_ms", 0)),
                    sfx_asset_default=b.get("sfx_asset_default"),
                    sfx_offset_ms=int(b.get("sfx_offset_ms", 0)),
                    sfx_gain_db_rel_vo=float(b.get("sfx_gain_db_rel_vo", -14.0)),
                )
            )

    fps = int(manifest["episode_meta"]["fps"])
    stitched_video = dl_dir / "stitched_video.mp4"
    stitch_with_transitions(
        chunk_paths=chunk_paths,
        boundary_rules=boundary_rules[:-1],  # N-1 boundaries between N chunks
        output_path=stitched_video,
        fps=fps,
    )

    # Delete downloaded intermediate chunks immediately to minimize SSD pressure
    for p in chunk_paths:
        p.unlink(missing_ok=True)

    job_id = manifest["job_id"]
    master_m4a = Path(manifest["master_audio_path"])
    if not master_m4a.is_file():
        master_m4a = dl_dir / "master.m4a"
        storage.download(f"jobs/{job_id}/master.m4a", master_m4a)
    srt_path = Path(manifest["srt_path"])
    if not srt_path.is_file():
        srt_path = dl_dir / "episode.srt"
        storage.download(f"jobs/{job_id}/episode.srt", srt_path)
    out_dir = work_dir / "output"
    final_mp4 = out_dir / f"{manifest['job_id']}.mp4"
    _mux_video_and_audio(stitched_video, master_m4a, final_mp4, fps=fps)
    stitched_video.unlink(missing_ok=True)

    qc_report = run_full_qc_gates(
        final_mp4,
        sample_times_s=sample_times or (0.5,),
        expected_fps=fps,
        target_lufs=float(manifest["episode_meta"]["audio_loudness_lufs"]),
    )
    post_gate = evaluate_post_render_quality(
        final_mp4,
        manifest=manifest,
        video_duration_s=qc_report.video_duration_s,
        srt_path=srt_path,
    )
    resolved_layer_presets = _collect_resolved_layer_presets(manifest)
    grounded_static_violations = [
        str(item["qa_violation"]) for item in resolved_layer_presets if item.get("qa_violation")
    ]
    qa08_violations = validate_qa08_maritime_motion(manifest, resolved_layer_presets)
    post_gate_violations = [*post_gate.violations, *grounded_static_violations, *qa08_violations]
    post_gate_passed = bool(post_gate.passed and not grounded_static_violations and not qa08_violations)

    enforce_post_gate = bool(float(manifest.get("total_duration_s", 0.0)) >= 60.0)
    policy_ok = bool(manifest.get("policy_firewall", {}).get("passed", True))
    effective_ok = (
        policy_ok
        and (post_gate_passed or not enforce_post_gate)
        and not grounded_static_violations
        and not qa08_violations
    )
    kiv_verdict = compute_kiv_routing(qc_report, policy_passed=effective_ok)

    video_key = f"deliverables/{job_id}/{final_mp4.name}"
    srt_key = f"deliverables/{job_id}/{srt_path.name}"
    video_uri = storage.upload(final_mp4, video_key)
    srt_uri = storage.upload(srt_path, srt_key)
    proof_frames = _extract_and_upload_proof_frames(
        final_mp4, manifest, qc_report.video_duration_s, out_dir, storage, job_id
    )
    video_url = (
        storage.get_web_view_link(video_key)
        if hasattr(storage, "get_web_view_link")
        else None
    ) or video_uri

    should_cleanup = isinstance(storage, GoogleDriveStorageBackend) if cleanup_chunks is None else cleanup_chunks
    if should_cleanup and qc_report.passed and policy_ok:
        storage.cleanup_temp_chunks(job_id)

    wall_clock_s = round(time.monotonic() - t0, 2)
    file_size_mb = round(final_mp4.stat().st_size / (1024.0 * 1024.0), 3)
    speech_metrics = manifest.get("speech_metrics", {})

    spec_version = (
        manifest.get("spec_version")
        or manifest.get("episode_meta", {}).get("spec_version")
        or os.environ.get("SPEC_VERSION")
    )
    spec_file_id = (
        manifest.get("spec_file_id")
        or manifest.get("episode_meta", {}).get("spec_file_id")
        or os.environ.get("SPEC_FILE_ID")
        or os.environ.get("JOB_SPEC_DRIVE_ID")
    )
    report = {
        "job_id": job_id,
        "engine_version": manifest.get("engine_version"),
        "status": "SUCCESS" if qc_report.passed and effective_ok else "FAILED",
        "kiv_routing_recommendation": kiv_verdict,
        "error_code": qc_report.error_codes[0] if qc_report.error_codes else None,
        "outputs": {
            "video_drive_id": video_uri,
            "video_url": video_url,
            "srt_drive_id": srt_uri,
            "file_size_mb": file_size_mb,
            "duration_s": qc_report.video_duration_s,
            "proof_frames": proof_frames,
        },
        "metrics": {
            "wall_clock_s": wall_clock_s,
            "disk_free_gb": round(free_gb, 2),
            "chunks_total": len(chunks),
            "chunks_cache_hit": chunks_cache_hit,
            "degradation_tier_used": manifest.get("degradation_tier_used", 0),
            "integrated_lufs": qc_report.integrated_lufs,
            "true_peak_dbtp": qc_report.true_peak_dbtp,
            "words_per_sec": speech_metrics.get("words_per_sec", 0.0),
            "speech_rms_std_db": qc_report.rms_std_db,
            "speech_dynamic_range_db": qc_report.dynamic_range_db,
            "active_speech_ratio": qc_report.active_speech_ratio,
            "distinct_layouts": manifest.get("policy_firewall", {}).get("distinct_layouts", 0),
            "max_static_hold_s": post_gate.max_static_hold_s,
            "max_scene_duration_s": post_gate.max_scene_duration_s,
            "avg_bitrate_mbps": post_gate.avg_bitrate_mbps,
            "callout_3a_overlap_count": post_gate.callout_3a_overlap_count,
            "hard_cut_pct": post_gate.hard_cut_pct,
            "transition_mix": post_gate.transition_mix,
            "resolved_layer_presets": resolved_layer_presets,
            "profiling": _aggregate_chunk_profiling(chunk_profiles),
        },
        "post_render_quality_gate": {
            "passed": post_gate_passed,
            "max_scene_duration_s": post_gate.max_scene_duration_s,
            "file_size_mb": post_gate.file_size_mb,
            "avg_bitrate_mbps": post_gate.avg_bitrate_mbps,
            "callout_3a_overlap_count": post_gate.callout_3a_overlap_count,
            "hard_cut_pct": post_gate.hard_cut_pct,
            "transition_mix": post_gate.transition_mix,
            "resolved_layer_presets": resolved_layer_presets,
            "violations": post_gate_violations,
        },
        "qc_checks": {
            "av_sync": qc_report.av_sync,
            "loudness": qc_report.loudness,
            "dead_air": qc_report.dead_air,
            "freeze_or_black": qc_report.freeze_or_black,
            "safe_zone": qc_report.safe_zone,
            "speech_modulation": qc_report.speech_modulation,
            "r1_medical_firewall": "PASS"
            if manifest.get("policy_firewall", {}).get("r1_medical_firewall_pass", True)
            else "FAIL",
            "qa08_maritime_motion": "PASS" if not qa08_violations else "FAIL",
        },
        "qc_details": qc_report.details,
    }
    if spec_version:
        report["spec_version"] = str(spec_version)
    if spec_file_id:
        report["spec_file_id"] = str(spec_file_id)

    report_path = out_dir / "render_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    storage.upload(report_path, f"deliverables/{job_id}/render_report.json")
    _post_n8n_callback_if_configured(report, manifest.get("delivery", {}).get("n8n_callback_url"))
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 3: Stitch, Mux, QC & Deliver")
    parser.add_argument("manifest_path", type=Path, nargs="?", default=None)
    parser.add_argument("--manifest-remote-key", type=str, default=None)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--storage-dir", type=Path, default=None)
    parser.add_argument("--drive-folder-id", type=str, default=None)
    args = parser.parse_args(argv)

    storage = build_storage_backend(storage_dir=args.storage_dir, drive_folder_id=args.drive_folder_id)
    manifest_path = args.manifest_path
    if args.manifest_remote_key:
        manifest_path = Path(args.work_dir) / "plan_manifest.json"
        storage.download(args.manifest_remote_key, manifest_path)
    if manifest_path is None:
        raise ValueError("Either manifest_path or --manifest-remote-key must be provided")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    report = run_stitch_and_deliver(manifest, args.work_dir, storage)
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "SUCCESS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
