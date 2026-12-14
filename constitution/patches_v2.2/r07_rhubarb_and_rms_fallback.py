#!/usr/bin/env python3
"""R-07 (v2.2 Patch — Owner Decision #3): Long-Form CI Rhubarb Install + RMS Mouth-Flap Fallback.

Provides:
1. `GITHUB_ACTIONS_RHUBARB_YAML`: Exact GitHub Actions YAML snippet for Long-Form-only Rhubarb v1.14.0
   installation + 2-second WAV smoke-test verification.
2. `generate_mouth_cues(wav_path, out_json_path)`: Uses `rhubarb` CLI when installed on `PATH`,
   and automatically falls back to deterministic RMS-envelope mouth-flap visemes (`X`/`A`/`C`/`D`)
   when `rhubarb` is absent so a missing binary NEVER fails a video.
3. `postprocess_rhubarb`: Preserves R-07 audio-visual lead (-40 ms) and minimum hold clamping.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
from typing import Any

import numpy as np

GITHUB_ACTIONS_RHUBARB_YAML = """\
      - name: Install & Verify Rhubarb Lip Sync v1.14.0 (Long-Form Only)
        if: ${{ inputs.profile == 'longform_16x9' || matrix.profile == 'longform_16x9' }}
        shell: bash
        run: |
          set -euo pipefail
          RHUBARB_VER="1.14.0"
          RHUBARB_ZIP="Rhubarb-Lip-Sync-${RHUBARB_VER}-Linux.zip"
          curl -fsSL -o "/tmp/${RHUBARB_ZIP}" \\
            "https://github.com/DanielSWolf/rhubarb-lip-sync/releases/download/v${RHUBARB_VER}/${RHUBARB_ZIP}"
          unzip -qo "/tmp/${RHUBARB_ZIP}" -d /tmp/rhubarb_install
          sudo install -m 0755 "/tmp/rhubarb_install/Rhubarb-Lip-Sync-${RHUBARB_VER}-Linux/rhubarb" /usr/local/bin/rhubarb
          sudo cp -r "/tmp/rhubarb_install/Rhubarb-Lip-Sync-${RHUBARB_VER}-Linux/res" /usr/local/bin/res
          rhubarb --version

          # 2-second WAV smoke-test verification (ensures pocketSphinx resources load cleanly)
          ffmpeg -hide_banner -loglevel error -y -f lavfi -i "sine=frequency=440:duration=2" \\
            -ac 1 -ar 16000 -c:a pcm_s16le /tmp/rhubarb_smoke_2s.wav
          rhubarb -r pocketSphinx -f json --threads 2 \\
            -o /tmp/rhubarb_smoke_2s.json /tmp/rhubarb_smoke_2s.wav
          python3 -c '
          import json
          data = json.load(open("/tmp/rhubarb_smoke_2s.json", encoding="utf-8"))
          assert data.get("mouthCues"), "Rhubarb smoke test produced empty mouthCues"
          print(f"Rhubarb 2s WAV check PASS: {len(data[\"mouthCues\"])} cues")
          '
"""


def postprocess_rhubarb(
    raw_json_path: str | Path,
    fps: int = 30,
    lead_ms: float = 40.0,
) -> list[dict[str, Any]]:
    """Apply audio-visual lead (-40 ms) and clamp sub-minimum viseme holds (<2f@30fps / <4f@60fps)."""
    with open(raw_json_path, "r", encoding="utf-8") as fh:
        cues = json.load(fh)["mouthCues"]

    min_hold_sec = (2.0 / 30.0) if fps == 30 else (4.0 / 60.0)
    lead_sec = lead_ms / 1000.0
    cleaned: list[dict[str, Any]] = []

    for cue in cues:
        start = max(0.0, float(cue["start"]) - lead_sec)
        end = max(start, float(cue["end"]) - lead_sec)
        if end <= start:
            continue
        if (end - start) < min_hold_sec and cleaned:
            cleaned[-1]["end"] = round(end, 4)
            continue
        if cleaned and cleaned[-1]["value"] == cue["value"]:
            cleaned[-1]["end"] = round(end, 4)
            continue
        cleaned.append({"start": round(start, 4), "end": round(end, 4), "value": str(cue["value"])})
    return cleaned


def _rms_envelope_mouth_cues(
    wav_path: Path,
    fps: int = 30,
    hop_s: float = 0.04,
) -> tuple[float, list[dict[str, Any]]]:
    """Deterministic RMS-envelope mouth-flap fallback producing visemes in {'X', 'A', 'C', 'D'}."""
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sw != 2:
        raise ValueError(f"Expected 16-bit PCM WAV, got sample width {sw} bytes")

    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        samples = samples.reshape(-1, ch).mean(axis=1)

    duration_s = n_frames / float(sr)
    hop_samples = max(1, int(round(hop_s * sr)))
    n_hops = max(1, int(np.ceil(len(samples) / hop_samples)))

    raw_cues: list[dict[str, Any]] = []
    for i in range(n_hops):
        s0 = i * hop_samples
        s1 = min(len(samples), (i + 1) * hop_samples)
        seg = samples[s0:s1]
        rms = float(np.sqrt(np.mean(seg**2) + 1e-12)) if len(seg) else 1e-6
        db = 20.0 * np.log10(rms)
        if db < -38.0:
            viseme = "X"
        elif db < -26.0:
            viseme = "A"
        elif db < -18.0:
            viseme = "C"
        else:
            viseme = "D"

        t0 = round(s0 / float(sr), 4)
        t1 = round(min(duration_s, s1 / float(sr)), 4)
        if raw_cues and raw_cues[-1]["value"] == viseme:
            raw_cues[-1]["end"] = t1
        else:
            raw_cues.append({"start": t0, "end": t1, "value": viseme})

    min_hold = (2.0 / 30.0) if fps == 30 else (4.0 / 60.0)
    merged: list[dict[str, Any]] = []
    for cue in raw_cues:
        if (cue["end"] - cue["start"]) < min_hold and merged:
            merged[-1]["end"] = cue["end"]
        elif merged and merged[-1]["value"] == cue["value"]:
            merged[-1]["end"] = cue["end"]
        else:
            merged.append(dict(cue))

    return round(duration_s, 4), merged


def generate_mouth_cues(
    wav_path: str | Path,
    out_json_path: str | Path,
    dialog_txt: str | Path | None = None,
    fps: int = 30,
    lead_ms: float = 40.0,
    force_rms_fallback: bool = False,
) -> dict[str, Any]:
    """Generate Rhubarb-compatible mouthCues JSON using `rhubarb` if on PATH, else RMS fallback."""
    wav_p = Path(wav_path)
    out_p = Path(out_json_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    rhubarb_bin = None if force_rms_fallback else shutil.which("rhubarb")
    if rhubarb_bin:
        cmd = [rhubarb_bin, "-r", "pocketSphinx", "--extendedShapes", "GHX", "-f", "json", "--threads", "4"]
        if dialog_txt and Path(dialog_txt).exists():
            cmd.extend(["-d", str(dialog_txt)])
        cmd.extend(["-o", str(out_p), str(wav_p)])
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0 and out_p.exists():
            payload = json.loads(out_p.read_text(encoding="utf-8"))
            payload.setdefault("metadata", {})["engine"] = "rhubarb"
            payload["mouthCues"] = postprocess_rhubarb(out_p, fps=fps, lead_ms=lead_ms)
            out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            return payload

    duration_s, cues = _rms_envelope_mouth_cues(wav_p, fps=fps)
    raw_payload = {
        "metadata": {
            "soundFile": str(wav_p),
            "duration": duration_s,
            "engine": "rms_fallback",
            "visemeSet": ["X", "A", "C", "D"],
        },
        "mouthCues": cues,
    }
    out_p.write_text(json.dumps(raw_payload, indent=2), encoding="utf-8")
    post_cues = postprocess_rhubarb(out_p, fps=fps, lead_ms=lead_ms)
    if post_cues:
        post_cues[-1]["end"] = duration_s
    raw_payload["mouthCues"] = post_cues
    out_p.write_text(json.dumps(raw_payload, indent=2), encoding="utf-8")
    return raw_payload


def main() -> int:
    parser = argparse.ArgumentParser(description="R-07 Rhubarb CLI wrapper with RMS mouth-flap fallback.")
    parser.add_argument("--wav", required=True, help="Input WAV file path")
    parser.add_argument("--out", required=True, help="Output mouthCues JSON path")
    parser.add_argument("--dialog", default=None, help="Optional transcript .txt for Rhubarb")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--lead-ms", type=float, default=40.0)
    args = parser.parse_args()

    generate_mouth_cues(args.wav, args.out, dialog_txt=args.dialog, fps=args.fps, lead_ms=args.lead_ms)
    print(f"OK: wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
