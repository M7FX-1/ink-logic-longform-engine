"""Pre-Render Monetization & Policy Firewall (Section 11.2, December 2026 YouTube Policy)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from engine.policy.r12_physics import validate_r12_and_limited_animation

ALLOWED_MUSIC_LICENSES = frozenset({"youtube_audio_library", "cc0"})

_AI_MUSIC_MARKERS = re.compile(
    r"(?:^|[_\-\s])(ai_gen|ai_generated|ai_music|suno|udio|mubert|boomy)(?:$|[_\-\s\.])",
    re.IGNORECASE,
)

_R1_PRESCRIPTIVE_MEDICAL_RE = re.compile(
    r"\b("
    r"you\s+should\s+(?:take|stop\s+taking|use|start\s+taking)|"
    r"you\s+must\s+(?:take|consult|avoid)|"
    r"this\s+(?:cures|heals|treats|prevents)\s+(?:your|you)|"
    r"cures\s+your|"
    r"doctor\s+recommends\s+you|"
    r"take\s+this\s+(?:medication|pill|supplement|dose)|"
    r"prescribe\s+you|"
    r"diagnose\s+your"
    r")\b",
    re.IGNORECASE,
)

_MEDICAL_ATTIRE_RE = re.compile(
    r"(white_coat|lab_coat|doctor_coat|stethoscope|surgical_scrubs|medical_attire|scrubs)",
    re.IGNORECASE,
)


class PolicyFirewallError(Exception):
    """Raised when a job spec violates December 2026 YouTube monetization guardrails."""

    def __init__(self, violations: list[str]) -> None:
        self.error_code = "ERR_POLICY_FIREWALL"
        self.status_code = 422
        self.violations = violations
        super().__init__(f"{self.error_code} ({self.status_code}): " + "; ".join(violations))


@dataclass(frozen=True)
class PolicyFirewallReport:
    passed: bool
    distinct_layouts: int
    max_static_hold_s: float
    r1_medical_firewall_pass: bool
    music_license_pass: bool
    violations: list[str]
    r12_physics_pass: bool = True
    resolved_layer_presets: list[dict[str, Any]] = field(default_factory=list)


def _flatten_scenes(spec: dict[str, Any]) -> list[dict[str, Any]]:
    scenes: list[dict[str, Any]] = []
    for ch in spec.get("chapters", []):
        scenes.extend(ch.get("scenes", []))
    return scenes


def _estimate_scene_max_static_hold_s(scene: dict[str, Any]) -> float:
    """Return max uncovered static gap in seconds for a scene (0.0 if continuous motion)."""
    dur = float(scene.get("duration_s", 0.0))
    if dur <= 0.0:
        return 0.0

    # Collect active motion intervals from effects & props
    intervals: list[tuple[float, float]] = []
    for eff in scene.get("effects", []):
        s = max(0.0, float(eff.get("start_s", 0.0)))
        e = min(dur, s + float(eff.get("duration_s", 0.0)))
        if e > s:
            intervals.append((s, e))

    # Props with motion primitives animate across the scene
    for prop in scene.get("props", []):
        if prop.get("motion"):
            intervals.append((0.0, dur))

    # Animated GIF scenes or layers provide continuous frame animation across the scene
    has_scene_gif = isinstance(scene.get("animated_gif"), dict) and bool(scene["animated_gif"].get("gif_ref"))
    has_layer_gif = any(
        isinstance(ly, dict) and isinstance(ly.get("animated_gif"), dict) and bool(ly["animated_gif"].get("gif_ref"))
        for ly in (scene.get("parallax_layers") or [])
    )
    if has_scene_gif or has_layer_gif or str(scene.get("asset_tier") or "").strip().lower() == "hero_animated_gif":
        intervals.append((0.0, dur))

    if not intervals:
        return dur

    intervals.sort()
    merged: list[tuple[float, float]] = [intervals[0]]
    for s, e in intervals[1:]:
        if s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))

    max_gap = merged[0][0]
    for idx in range(1, len(merged)):
        max_gap = max(max_gap, merged[idx][0] - merged[idx - 1][1])
    max_gap = max(max_gap, dur - merged[-1][1])
    return round(max_gap, 4)


def run_policy_firewall(
    spec: dict[str, Any],
    raise_on_fail: bool = True,
) -> PolicyFirewallReport:
    """Enforce Section 11.2 pre-render monetization, safety, and R-12 physics guardrails."""
    violations: list[str] = []
    scenes = _flatten_scenes(spec)
    vc = spec.get("variety_constraints", {})

    # 1. Layout Diversity Floor (>= 6 distinct layouts) + zero back-to-back repeats
    min_layouts = max(6, int(vc.get("min_distinct_layouts", 6)))
    layouts = [str(s.get("layout_archetype", "")) for s in scenes]
    distinct_layouts = len(set(l for l in layouts if l))
    if distinct_layouts < min_layouts:
        violations.append(
            f"Layout diversity floor failed: {distinct_layouts} distinct layout_archetype(s) < {min_layouts} required"
        )
    for idx in range(1, len(layouts)):
        if layouts[idx] and layouts[idx] == layouts[idx - 1]:
            violations.append(
                f"Back-to-back repeated layout_archetype '{layouts[idx]}' at scene index {idx - 1}->{idx}"
            )

    # 2. Visual Motion Floor: zero pixel-identical holds > 2.5 s
    max_allowed_hold = min(2.5, float(vc.get("max_static_hold_s", 2.5)))
    observed_max_hold = 0.0
    for scene in scenes:
        hold = _estimate_scene_max_static_hold_s(scene)
        observed_max_hold = max(observed_max_hold, hold)
        if hold > max_allowed_hold:
            violations.append(
                f"Static hold > {max_allowed_hold}s in scene '{scene.get('scene_id')}': {hold:.2f}s"
            )

    # 3. Pillar R1 Medical-Advice Firewall
    pillar = str(spec.get("episode_meta", {}).get("pillar", ""))
    r1_enabled = pillar.startswith("R1_") or bool(vc.get("r1_medical_advice_firewall", False))
    r1_ok = True
    if r1_enabled:
        for scene in scenes:
            sid = str(scene.get("scene_id", ""))
            narration_text = str(scene.get("narration", {}).get("text", ""))
            callout_text = str((scene.get("burn_in_callout") or {}).get("text", ""))
            for text_src in (narration_text, callout_text):
                m = _R1_PRESCRIPTIVE_MEDICAL_RE.search(text_src)
                if m:
                    r1_ok = False
                    violations.append(
                        f"R1 Medical-Advice Firewall rejected prescriptive phrasing '{m.group(0)}' in scene '{sid}'"
                    )
            for char in scene.get("characters", []):
                if char.get("rig_type") == "layered_anchor_3a" or char.get("actor_id") == "host_3a":
                    for beat in char.get("expression_beats", []):
                        pose = str(beat.get("pose", ""))
                        if _MEDICAL_ATTIRE_RE.search(pose):
                            r1_ok = False
                            violations.append(
                                f"R1 Medical-Advice Firewall forbade medical attire/pose '{pose}' on Host 3A in '{sid}'"
                            )
        for asset_key, asset_val in spec.get("assets", {}).items():
            if "3a" in asset_key.lower() and _MEDICAL_ATTIRE_RE.search(str(asset_val)):
                r1_ok = False
                violations.append(
                    f"R1 Medical-Advice Firewall forbade medical attire asset '{asset_key}' on Host 3A"
                )

    # 4. Music License Firewall: reject AI-generated music, allow only youtube_audio_library / cc0
    music_ok = True
    audio_bed = spec.get("audio_bed", {})
    for track in audio_bed.get("music_tracks", []):
        lic = str(track.get("license_verified", ""))
        aid = str(track.get("asset_id", ""))
        if lic not in ALLOWED_MUSIC_LICENSES:
            music_ok = False
            violations.append(
                f"Music license '{lic}' on '{aid}' rejected; only {sorted(ALLOWED_MUSIC_LICENSES)} allowed"
            )
        if _AI_MUSIC_MARKERS.search(aid):
            music_ok = False
            violations.append(
                f"AI-generated music asset '{aid}' rejected (triggers mandatory GenAI disclosure)"
            )

    # 5. R-12 Physics & Default-Static Limited Animation Gate
    r12_report = validate_r12_and_limited_animation(spec)
    if not r12_report.passed:
        violations.extend(r12_report.violations)

    report = PolicyFirewallReport(
        passed=len(violations) == 0,
        distinct_layouts=distinct_layouts,
        max_static_hold_s=observed_max_hold,
        r1_medical_firewall_pass=r1_ok,
        music_license_pass=music_ok,
        violations=violations,
        r12_physics_pass=r12_report.passed,
        resolved_layer_presets=r12_report.resolved_layer_presets,
    )
    if raise_on_fail and not report.passed:
        raise PolicyFirewallError(violations)
    return report
