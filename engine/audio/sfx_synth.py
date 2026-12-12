"""Procedural Tactile Transition SFX Synthesizer (Pure NumPy, zero external dependencies)."""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from engine.audio.mixer import SfxEvent

SFX_SAMPLE_RATE = 48000

# Default gain relative to narration (-20 dB to -18 dB per v5.0 broadcast spec)
TRANSITION_SFX_GAIN_DB: dict[str, float] = {
    "page_curl": -18.5,
    "page_turn": -18.5,
    "whip_pan": -18.5,
    "foreground_wipe": -18.0,
    "ink_draw_reveal": -19.5,
    "zoom_through": -19.0,
    "watercolor_brush_wipe": -19.0,
    "ink_wipe": -19.0,
    "parchment_dip": -20.0,
    "fade_to_paper": -20.0,
}


def _fft_bandpass(x: np.ndarray, sr: int, low_hz: float, high_hz: float) -> np.ndarray:
    """Zero-phase FFT band-pass filter in pure NumPy."""
    n = len(x)
    freqs = np.fft.rfftfreq(n, d=1.0 / float(sr))
    spec = np.fft.rfft(x)
    # Smooth raised-cosine roll-offs at band edges
    mask = np.ones_like(freqs, dtype=np.float32)
    lo_edge = max(20.0, low_hz)
    hi_edge = min(sr * 0.48, high_hz)
    if lo_edge > 20.0:
        lo_w = max(20.0, lo_edge * 0.35)
        lo_t = np.clip((freqs - (lo_edge - lo_w)) / (2.0 * lo_w), 0.0, 1.0)
        mask *= 0.5 * (1.0 - np.cos(np.pi * lo_t))
    if hi_edge < sr * 0.48:
        hi_w = max(50.0, hi_edge * 0.25)
        hi_t = np.clip(((hi_edge + hi_w) - freqs) / (2.0 * hi_w), 0.0, 1.0)
        mask *= 0.5 * (1.0 - np.cos(np.pi * hi_t))
    return np.fft.irfft(spec * mask, n=n).astype(np.float32)


def _normalize_rms(sig: np.ndarray, target_rms: float = 0.22, peak_cap: float = 0.88) -> np.ndarray:
    """Normalize synthesized SFX to consistent RMS (~ -13 dBFS) with clean peak headroom."""
    rms = float(np.sqrt(np.mean(sig * sig))) + 1e-9
    out = sig * (target_rms / rms)
    peak = float(np.max(np.abs(out))) + 1e-9
    if peak > peak_cap:
        out = out * (peak_cap / peak)
    # 8ms fade-in/out to guarantee zero clicks
    fade_n = min(len(out) // 6, int(0.008 * SFX_SAMPLE_RATE))
    if fade_n > 1:
        ramp = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
        out[:fade_n] *= ramp
        out[-fade_n:] *= ramp[::-1]
    return out.astype(np.float32)


def _write_mono_wav(path: Path, samples: np.ndarray, sr: int = SFX_SAMPLE_RATE) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(samples * 32767.0, -32768.0, 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def synthesize_tactile_sfx(kind: str, output_wav: Path, seed: int = 2026) -> Path:
    """Synthesize a clean, organic tactile SFX clip for the given transition kind."""
    rng = np.random.default_rng(seed + abs(hash(kind)) % 10000)
    sr = SFX_SAMPLE_RATE
    k = kind.lower().strip()

    if k in ("page_curl", "page_turn"):
        # Crisp soft paper page turn: 2-stage paper crinkle + warm low paper settle thump
        dur_s = 0.40
        n = int(round(dur_s * sr))
        t = np.arange(n, dtype=np.float32) / float(sr)
        noise = rng.standard_normal(n).astype(np.float32)
        crisp = _fft_bandpass(noise, sr, 950.0, 5200.0)
        body = _fft_bandpass(noise, sr, 240.0, 1100.0)
        env1 = np.exp(-((t - 0.11) / 0.065) ** 2)
        env2 = 0.72 * np.exp(-((t - 0.24) / 0.075) ** 2)
        thump = 0.28 * np.sin(2.0 * np.pi * (135.0 - 45.0 * t) * t) * np.exp(-((t - 0.27) / 0.045) ** 2)
        sig = crisp * (env1 + 0.85 * env2) + body * (0.55 * env1 + 0.65 * env2) + thump
        return _write_mono_wav(output_wav, _normalize_rms(sig))

    if k in ("whip_pan", "foreground_wipe"):
        # Soft directional air whoosh peaking at center with rapid rise and airy tail
        dur_s = 0.28
        n = int(round(dur_s * sr))
        t = np.arange(n, dtype=np.float32) / float(sr)
        u = t / dur_s
        noise = rng.standard_normal(n).astype(np.float32)
        low_air = _fft_bandpass(noise, sr, 180.0, 720.0)
        mid_air = _fft_bandpass(noise, sr, 650.0, 2600.0)
        env = np.sin(np.pi * u) ** 1.6
        mid_env = np.exp(-((u - 0.46) / 0.18) ** 2)
        sig = low_air * env * 0.85 + mid_air * mid_env * 0.75
        return _write_mono_wav(output_wav, _normalize_rms(sig))

    if k == "ink_draw_reveal":
        # Subtle fountain-pen scratch on textured parchment (3-4 gentle nib strokes)
        dur_s = 0.56
        n = int(round(dur_s * sr))
        t = np.arange(n, dtype=np.float32) / float(sr)
        noise = rng.standard_normal(n).astype(np.float32)
        nib = _fft_bandpass(noise, sr, 1800.0, 6200.0)
        paper_drag = _fft_bandpass(noise, sr, 500.0, 1600.0)
        strokes = (
            np.exp(-((t - 0.09) / 0.045) ** 2)
            + 0.85 * np.exp(-((t - 0.21) / 0.055) ** 2)
            + 0.95 * np.exp(-((t - 0.35) / 0.050) ** 2)
            + 0.65 * np.exp(-((t - 0.46) / 0.045) ** 2)
        )
        sig = (nib * 0.78 + paper_drag * 0.32) * strokes
        return _write_mono_wav(output_wav, _normalize_rms(sig))

    if k == "zoom_through":
        # Gentle low-pass air swell peaking at midpoint
        dur_s = 0.38
        n = int(round(dur_s * sr))
        t = np.arange(n, dtype=np.float32) / float(sr)
        u = t / dur_s
        noise = rng.standard_normal(n).astype(np.float32)
        low_swell = _fft_bandpass(noise, sr, 110.0, 540.0)
        warm_tone = 0.22 * np.sin(2.0 * np.pi * (95.0 + 70.0 * np.sin(np.pi * u)) * t)
        env = np.sin(np.pi * u) ** 1.8
        sig = (low_swell * 0.90 + warm_tone) * env
        return _write_mono_wav(output_wav, _normalize_rms(sig))

    if k in ("watercolor_brush_wipe", "ink_wipe"):
        # Soft wet brush sweep across textured paper
        dur_s = 0.36
        n = int(round(dur_s * sr))
        t = np.arange(n, dtype=np.float32) / float(sr)
        u = t / dur_s
        noise = rng.standard_normal(n).astype(np.float32)
        bristle = _fft_bandpass(noise, sr, 420.0, 2100.0)
        sheen = _fft_bandpass(noise, sr, 2100.0, 4400.0)
        env = (np.sin(np.pi * u) ** 1.35) * (0.85 + 0.15 * np.sin(2.0 * np.pi * 6.5 * t))
        sig = (bristle * 0.85 + sheen * 0.30) * env
        return _write_mono_wav(output_wav, _normalize_rms(sig))

    # parchment_dip / fade_to_paper fallback: ultra-soft paper rustle
    dur_s = 0.34
    n = int(round(dur_s * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    u = t / dur_s
    noise = rng.standard_normal(n).astype(np.float32)
    rustle = _fft_bandpass(noise, sr, 350.0, 2200.0)
    sig = rustle * (np.sin(np.pi * u) ** 1.7)
    return _write_mono_wav(output_wav, _normalize_rms(sig))


def build_transition_sfx_events(
    governed_scenes: Sequence[dict[str, Any]],
    sfx_dir: Path,
    seed: int = 2026,
) -> list[SfxEvent]:
    """Synthesize procedural tactile SFX WAVs and schedule them at exact transition/reveal timestamps."""
    sfx_dir = Path(sfx_dir)
    sfx_dir.mkdir(parents=True, exist_ok=True)
    cached_wavs: dict[str, Path] = {}
    events: list[SfxEvent] = []

    def _get_wav(kind: str) -> Path:
        canonical = kind
        if kind in ("page_turn", "page_curl"):
            canonical = "page_curl"
        elif kind in ("whip_pan", "foreground_wipe"):
            canonical = "whip_pan"
        elif kind in ("watercolor_brush_wipe", "ink_wipe"):
            canonical = "watercolor_brush_wipe"
        elif kind in ("parchment_dip", "fade_to_paper"):
            canonical = "parchment_dip"
        if canonical not in cached_wavs:
            cached_wavs[canonical] = synthesize_tactile_sfx(canonical, sfx_dir / f"sfx_{canonical}.wav", seed=seed)
        return cached_wavs[canonical]

    n_scenes = len(governed_scenes)
    for idx, sc in enumerate(governed_scenes):
        start_s = float(sc.get("_start_s", 0.0))
        end_s = float(sc.get("_end_s", start_s + float(sc.get("duration_s", 0.0))))

        # Entry reveal fountain-pen scratch
        if str(sc.get("entry_reveal", "none")) == "ink_draw_reveal":
            wav_p = _get_wav("ink_draw_reveal")
            events.append(
                SfxEvent(
                    asset_path=wav_p,
                    time_s=round(max(0.0, start_s + 0.04), 4),
                    gain_db=TRANSITION_SFX_GAIN_DB["ink_draw_reveal"],
                )
            )

        # Outgoing transition SFX (skip after final scene)
        if idx < n_scenes - 1:
            t_out = sc.get("transition_out") or {}
            t_type = str(t_out.get("type", "hard_cut"))
            dur_ms = int(t_out.get("duration_ms", 0))
            if dur_ms > 0 and t_type in TRANSITION_SFX_GAIN_DB:
                wav_p = _get_wav(t_type)
                # Center tactile SFX on the visual transition midpoint (cut boundary)
                sfx_t = max(0.0, end_s - (dur_ms / 1000.0) * 0.45)
                events.append(
                    SfxEvent(
                        asset_path=wav_p,
                        time_s=round(sfx_t, 4),
                        gain_db=TRANSITION_SFX_GAIN_DB[t_type],
                    )
                )

    return events
