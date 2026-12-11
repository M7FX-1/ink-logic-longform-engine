"""12-emotion (+2 escalations = 14 looks) parametric expression engine, idle life & guardrails."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, replace
from typing import Sequence

CORE_EMOTIONS = (
    "neutral",
    "curious",
    "thinking",
    "eureka",
    "excited",
    "proud",
    "surprised",
    "confused",
    "worried",
    "sad",
    "angry",
    "sarcastic",
)

ALL_EXPRESSION_LOOKS = CORE_EMOTIONS + ("shocked", "afraid")

DISASTER_KEYWORDS = (
    "died",
    "death",
    "killed",
    "fatal",
    "tragic",
    "tragedy",
    "disaster",
    "catastrophe",
    "collapse",
    "collapsed",
    "burned",
    "drowned",
)


@dataclass(frozen=True)
class FaceRigParams:
    look_name: str
    # Eyes
    eye_open_l: float
    eye_open_r: float
    pupil_scale: float
    gaze_x: float
    gaze_y: float
    flat_top_lid: float  # 0..1
    droop_outer_lid: float  # 0..1
    happy_arc: float  # 0..1 (^ ^ eyes at excited >= 0.9)
    # Brows (thickest facial feature: 5.5-6.5 px at base scale)
    brow_l_y: float
    brow_r_y: float
    brow_l_tilt_deg: float
    brow_r_tilt_deg: float
    brow_l_arch: float
    brow_r_arch: float
    brow_stroke_px: float
    # Closed mouth & lip-sync modulation
    mouth_curve: float  # -10..+10
    mouth_open: float  # 0..2.2
    mouth_width: float  # 0.5..1.4
    mouth_skew: float  # -1..+1
    mouth_wavy: float  # 0..1
    corner_y_mod: float
    # Head & Body
    head_tilt_deg: float
    head_dx: float
    head_dy: float
    pose: str
    accent: str  # "", "question", "starburst", "shock_lines", "sweat_drop"


LOOK_PRESETS: dict[str, FaceRigParams] = {
    "neutral": FaceRigParams(
        look_name="neutral",
        eye_open_l=1.0, eye_open_r=1.0, pupil_scale=1.0, gaze_x=0.0, gaze_y=0.0,
        flat_top_lid=0.0, droop_outer_lid=0.0, happy_arc=0.0,
        brow_l_y=-28.0, brow_r_y=-28.0, brow_l_tilt_deg=0.0, brow_r_tilt_deg=0.0,
        brow_l_arch=2.0, brow_r_arch=2.0, brow_stroke_px=6.0,
        mouth_curve=1.5, mouth_open=0.0, mouth_width=0.95, mouth_skew=0.0, mouth_wavy=0.0,
        corner_y_mod=0.0, head_tilt_deg=0.0, head_dx=0.0, head_dy=0.0,
        pose="relaxed", accent="",
    ),
    "curious": FaceRigParams(
        look_name="curious",
        eye_open_l=1.08, eye_open_r=1.08, pupil_scale=1.05, gaze_x=0.22, gaze_y=-0.05,
        flat_top_lid=0.0, droop_outer_lid=0.0, happy_arc=0.0,
        brow_l_y=-35.0, brow_r_y=-28.0, brow_l_tilt_deg=14.0, brow_r_tilt_deg=0.0,
        brow_l_arch=7.0, brow_r_arch=2.0, brow_stroke_px=6.0,
        mouth_curve=2.0, mouth_open=0.0, mouth_width=0.80, mouth_skew=0.35, mouth_wavy=0.0,
        corner_y_mod=1.5, head_tilt_deg=8.0, head_dx=4.0, head_dy=-2.0,
        pose="open_palm_explain", accent="question",
    ),
    "thinking": FaceRigParams(
        look_name="thinking",
        eye_open_l=0.82, eye_open_r=0.82, pupil_scale=0.95, gaze_x=0.38, gaze_y=-0.35,
        flat_top_lid=0.2, droop_outer_lid=0.0, happy_arc=0.0,
        brow_l_y=-25.0, brow_r_y=-33.0, brow_l_tilt_deg=-8.0, brow_r_tilt_deg=6.0,
        brow_l_arch=-2.0, brow_r_arch=5.0, brow_stroke_px=6.0,
        mouth_curve=-1.0, mouth_open=0.0, mouth_width=0.65, mouth_skew=-0.45, mouth_wavy=0.0,
        corner_y_mod=-1.0, head_tilt_deg=-6.0, head_dx=-2.0, head_dy=-4.0,
        pose="chin_stroke", accent="",
    ),
    "eureka": FaceRigParams(
        look_name="eureka",
        eye_open_l=1.22, eye_open_r=1.22, pupil_scale=1.10, gaze_x=0.0, gaze_y=-0.10,
        flat_top_lid=0.0, droop_outer_lid=0.0, happy_arc=0.0,
        brow_l_y=-40.0, brow_r_y=-40.0, brow_l_tilt_deg=8.0, brow_r_tilt_deg=-8.0,
        brow_l_arch=10.0, brow_r_arch=10.0, brow_stroke_px=6.2,
        mouth_curve=8.0, mouth_open=0.45, mouth_width=1.10, mouth_skew=0.0, mouth_wavy=0.0,
        corner_y_mod=4.0, head_tilt_deg=0.0, head_dx=0.0, head_dy=-6.0,
        pose="index_up", accent="starburst",
    ),
    "excited": FaceRigParams(
        look_name="excited",
        eye_open_l=1.20, eye_open_r=1.20, pupil_scale=1.12, gaze_x=0.0, gaze_y=0.0,
        flat_top_lid=0.0, droop_outer_lid=0.0, happy_arc=0.0,
        brow_l_y=-38.0, brow_r_y=-38.0, brow_l_tilt_deg=6.0, brow_r_tilt_deg=-6.0,
        brow_l_arch=8.0, brow_r_arch=8.0, brow_stroke_px=6.2,
        mouth_curve=10.0, mouth_open=0.75, mouth_width=1.25, mouth_skew=0.0, mouth_wavy=0.0,
        corner_y_mod=5.0, head_tilt_deg=4.0, head_dx=0.0, head_dy=-4.0,
        pose="both_hands_raised", accent="",
    ),
    "proud": FaceRigParams(
        look_name="proud",
        eye_open_l=0.65, eye_open_r=0.65, pupil_scale=0.95, gaze_x=0.0, gaze_y=0.22,
        flat_top_lid=0.45, droop_outer_lid=0.0, happy_arc=0.0,
        brow_l_y=-34.0, brow_r_y=-27.0, brow_l_tilt_deg=10.0, brow_r_tilt_deg=-3.0,
        brow_l_arch=6.0, brow_r_arch=1.0, brow_stroke_px=6.0,
        mouth_curve=6.0, mouth_open=0.0, mouth_width=1.05, mouth_skew=0.55, mouth_wavy=0.0,
        corner_y_mod=3.0, head_tilt_deg=-5.0, head_dx=-3.0, head_dy=-4.0,
        pose="hands_on_hips", accent="",
    ),
    "surprised": FaceRigParams(
        look_name="surprised",
        eye_open_l=1.25, eye_open_r=1.25, pupil_scale=0.65, gaze_x=0.0, gaze_y=0.0,
        flat_top_lid=0.0, droop_outer_lid=0.0, happy_arc=0.0,
        brow_l_y=-42.0, brow_r_y=-42.0, brow_l_tilt_deg=5.0, brow_r_tilt_deg=-5.0,
        brow_l_arch=11.0, brow_r_arch=11.0, brow_stroke_px=6.0,
        mouth_curve=0.0, mouth_open=0.85, mouth_width=0.55, mouth_skew=0.0, mouth_wavy=0.0,
        corner_y_mod=0.0, head_tilt_deg=-3.0, head_dx=-3.0, head_dy=-2.0,
        pose="open_palms", accent="",
    ),
    "shocked": FaceRigParams(
        look_name="shocked",
        eye_open_l=1.40, eye_open_r=1.40, pupil_scale=0.50, gaze_x=0.0, gaze_y=0.0,
        flat_top_lid=0.0, droop_outer_lid=0.0, happy_arc=0.0,
        brow_l_y=-48.0, brow_r_y=-48.0, brow_l_tilt_deg=8.0, brow_r_tilt_deg=-8.0,
        brow_l_arch=14.0, brow_r_arch=14.0, brow_stroke_px=6.5,
        mouth_curve=-2.0, mouth_open=1.95, mouth_width=0.72, mouth_skew=0.0, mouth_wavy=0.0,
        corner_y_mod=-2.0, head_tilt_deg=-6.0, head_dx=-10.0, head_dy=-5.0,
        pose="hands_framing_face", accent="shock_lines",
    ),
    "confused": FaceRigParams(
        look_name="confused",
        eye_open_l=1.08, eye_open_r=0.76, pupil_scale=0.95, gaze_x=-0.20, gaze_y=0.10,
        flat_top_lid=0.1, droop_outer_lid=0.1, happy_arc=0.0,
        brow_l_y=-24.0, brow_r_y=-37.0, brow_l_tilt_deg=-15.0, brow_r_tilt_deg=16.0,
        brow_l_arch=-3.0, brow_r_arch=8.0, brow_stroke_px=6.2,
        mouth_curve=-2.0, mouth_open=0.0, mouth_width=0.90, mouth_skew=0.25, mouth_wavy=1.0,
        corner_y_mod=-1.5, head_tilt_deg=12.0, head_dx=3.0, head_dy=2.0,
        pose="head_scratch", accent="question",
    ),
    "worried": FaceRigParams(
        look_name="worried",
        eye_open_l=1.00, eye_open_r=1.00, pupil_scale=0.80, gaze_x=0.28, gaze_y=0.12,
        flat_top_lid=0.0, droop_outer_lid=0.25, happy_arc=0.0,
        brow_l_y=-32.0, brow_r_y=-32.0, brow_l_tilt_deg=18.0, brow_r_tilt_deg=-18.0,
        brow_l_arch=4.0, brow_r_arch=4.0, brow_stroke_px=5.8,
        mouth_curve=-6.0, mouth_open=0.0, mouth_width=0.85, mouth_skew=0.0, mouth_wavy=0.3,
        corner_y_mod=-3.5, head_tilt_deg=-4.0, head_dx=-2.0, head_dy=4.0,
        pose="hunched", accent="",
    ),
    "afraid": FaceRigParams(
        look_name="afraid",
        eye_open_l=1.32, eye_open_r=1.32, pupil_scale=0.52, gaze_x=-0.22, gaze_y=0.05,
        flat_top_lid=0.0, droop_outer_lid=0.0, happy_arc=0.0,
        brow_l_y=-40.0, brow_r_y=-40.0, brow_l_tilt_deg=24.0, brow_r_tilt_deg=-24.0,
        brow_l_arch=7.0, brow_r_arch=7.0, brow_stroke_px=6.2,
        mouth_curve=-7.0, mouth_open=0.90, mouth_width=1.05, mouth_skew=0.0, mouth_wavy=1.0,
        corner_y_mod=-5.0, head_tilt_deg=-7.0, head_dx=-5.0, head_dy=8.0,
        pose="defensive_hands", accent="sweat_drop",
    ),
    "sad": FaceRigParams(
        look_name="sad",
        eye_open_l=0.68, eye_open_r=0.68, pupil_scale=0.95, gaze_x=0.0, gaze_y=0.35,
        flat_top_lid=0.1, droop_outer_lid=0.70, happy_arc=0.0,
        brow_l_y=-30.0, brow_r_y=-30.0, brow_l_tilt_deg=14.0, brow_r_tilt_deg=-14.0,
        brow_l_arch=-2.0, brow_r_arch=-2.0, brow_stroke_px=5.6,
        mouth_curve=-8.0, mouth_open=0.0, mouth_width=0.85, mouth_skew=0.0, mouth_wavy=0.0,
        corner_y_mod=-5.0, head_tilt_deg=6.0, head_dx=0.0, head_dy=8.0,
        pose="slumped", accent="",
    ),
    "angry": FaceRigParams(
        look_name="angry",
        eye_open_l=0.72, eye_open_r=0.72, pupil_scale=0.85, gaze_x=0.10, gaze_y=0.0,
        flat_top_lid=0.65, droop_outer_lid=0.0, happy_arc=0.0,
        brow_l_y=-21.0, brow_r_y=-21.0, brow_l_tilt_deg=-22.0, brow_r_tilt_deg=22.0,
        brow_l_arch=-5.0, brow_r_arch=-5.0, brow_stroke_px=6.5,
        mouth_curve=-7.5, mouth_open=0.35, mouth_width=1.05, mouth_skew=0.0, mouth_wavy=0.0,
        corner_y_mod=-4.5, head_tilt_deg=-4.0, head_dx=5.0, head_dy=2.0,
        pose="clenched_fist", accent="",
    ),
    "sarcastic": FaceRigParams(
        look_name="sarcastic",
        eye_open_l=0.52, eye_open_r=0.52, pupil_scale=0.95, gaze_x=-0.38, gaze_y=-0.05,
        flat_top_lid=0.80, droop_outer_lid=0.0, happy_arc=0.0,
        brow_l_y=-24.0, brow_r_y=-34.0, brow_l_tilt_deg=-2.0, brow_r_tilt_deg=8.0,
        brow_l_arch=0.0, brow_r_arch=6.0, brow_stroke_px=6.0,
        mouth_curve=4.0, mouth_open=0.0, mouth_width=0.95, mouth_skew=0.75, mouth_wavy=0.0,
        corner_y_mod=2.5, head_tilt_deg=-4.0, head_dx=-2.0, head_dy=0.0,
        pose="slight_shrug", accent="",
    ),
}


def resolve_look(emotion: str, intensity: float = 0.7) -> FaceRigParams:
    """Resolve core emotion + continuous intensity (0.4-1.0) into one of 14 looks."""
    emo = emotion.strip().lower()
    if emo not in ALL_EXPRESSION_LOOKS:
        raise ValueError(f"Unknown emotion '{emotion}'. Valid: {ALL_EXPRESSION_LOOKS}")

    clamped = max(0.4, min(1.0, float(intensity)))
    if emo == "surprised" and clamped >= 0.80:
        emo = "shocked"
    elif emo == "worried" and clamped >= 0.80:
        emo = "afraid"

    base = LOOK_PRESETS[emo]
    if emo == "excited" and clamped >= 0.90:
        base = replace(base, happy_arc=1.0)
    return base


def ease_back_out_with_anticipation(u: float, overshoot_s: float = 1.4) -> float:
    """Analytic cubic-Bezier-like blend with 2-frame anticipation dip and ~9% overshoot."""
    t = max(0.0, min(1.0, float(u)))
    if t < 0.12:
        # 2-frame anticipation dip (-6% at t=0.06, back to 0 at t=0.12)
        phase = t / 0.12
        return -0.06 * math.sin(phase * math.pi)
    norm = (t - 0.12) / 0.88
    p = norm - 1.0
    return 1.0 + p * p * ((overshoot_s + 1.0) * p + overshoot_s)


def _lerp(a: float, b: float, w: float) -> float:
    return a + (b - a) * w


def blend_face_params(src: FaceRigParams, dst: FaceRigParams, u: float) -> FaceRigParams:
    """Interpolate two FaceRigParams with anticipation + overshoot."""
    w = ease_back_out_with_anticipation(u)
    return FaceRigParams(
        look_name=dst.look_name if u >= 0.5 else src.look_name,
        eye_open_l=max(0.1, _lerp(src.eye_open_l, dst.eye_open_l, w)),
        eye_open_r=max(0.1, _lerp(src.eye_open_r, dst.eye_open_r, w)),
        pupil_scale=max(0.3, _lerp(src.pupil_scale, dst.pupil_scale, w)),
        gaze_x=_lerp(src.gaze_x, dst.gaze_x, w),
        gaze_y=_lerp(src.gaze_y, dst.gaze_y, w),
        flat_top_lid=max(0.0, min(1.0, _lerp(src.flat_top_lid, dst.flat_top_lid, w))),
        droop_outer_lid=max(0.0, min(1.0, _lerp(src.droop_outer_lid, dst.droop_outer_lid, w))),
        happy_arc=max(0.0, min(1.0, _lerp(src.happy_arc, dst.happy_arc, w))),
        brow_l_y=_lerp(src.brow_l_y, dst.brow_l_y, w),
        brow_r_y=_lerp(src.brow_r_y, dst.brow_r_y, w),
        brow_l_tilt_deg=_lerp(src.brow_l_tilt_deg, dst.brow_l_tilt_deg, w),
        brow_r_tilt_deg=_lerp(src.brow_r_tilt_deg, dst.brow_r_tilt_deg, w),
        brow_l_arch=_lerp(src.brow_l_arch, dst.brow_l_arch, w),
        brow_r_arch=_lerp(src.brow_r_arch, dst.brow_r_arch, w),
        brow_stroke_px=_lerp(src.brow_stroke_px, dst.brow_stroke_px, w),
        mouth_curve=_lerp(src.mouth_curve, dst.mouth_curve, w),
        mouth_open=max(0.0, _lerp(src.mouth_open, dst.mouth_open, w)),
        mouth_width=max(0.3, _lerp(src.mouth_width, dst.mouth_width, w)),
        mouth_skew=_lerp(src.mouth_skew, dst.mouth_skew, w),
        mouth_wavy=max(0.0, min(1.0, _lerp(src.mouth_wavy, dst.mouth_wavy, w))),
        corner_y_mod=_lerp(src.corner_y_mod, dst.corner_y_mod, w),
        head_tilt_deg=_lerp(src.head_tilt_deg, dst.head_tilt_deg, w),
        head_dx=_lerp(src.head_dx, dst.head_dx, w),
        head_dy=_lerp(src.head_dy, dst.head_dy, w),
        pose=dst.pose if u >= 0.5 else src.pose,
        accent=dst.accent if u >= 0.5 else src.accent,
    )


@dataclass(frozen=True)
class IdleLifeState:
    blink_closed: float  # 0.0 open .. 1.0 closed
    breath_body_dy: float  # px
    breath_head_dy: float  # px (120 ms phase lag)
    saccade_dx: float
    saccade_dy: float


def _hash_float(seed: int, index: int) -> float:
    digest = hashlib.sha256(f"{seed}:{index}".encode("utf-8")).digest()
    val = int.from_bytes(digest[:4], "big")
    return val / 0xFFFFFFFF


def compute_idle_state(
    t_s: float,
    seed: int = 20261211,
    head_turn_delta_deg: float = 0.0,
) -> IdleLifeState:
    """Compute deterministically seeded blinks (3-5s), 0.24 Hz breathing, and micro-saccades."""
    # Stochastic blink schedule every 3.0-5.0s, 133ms blink duration
    blink_duration_s = 0.133
    cursor = 0.0
    blink_closed = 0.0
    idx = 0
    while cursor <= t_s + 5.0:
        interval = 3.0 + 2.0 * _hash_float(seed, idx)
        blink_start = cursor + interval
        if blink_start <= t_s <= blink_start + blink_duration_s:
            phase = (t_s - blink_start) / blink_duration_s
            blink_closed = math.sin(phase * math.pi)
            break
        cursor = blink_start
        idx += 1

    # Forced blink on head turns >= 10 deg
    if abs(head_turn_delta_deg) >= 10.0:
        blink_closed = max(blink_closed, 0.9)

    # 0.24 Hz breathing sine with 120 ms head phase lag
    omega = 2.0 * math.pi * 0.24
    breath_body_dy = 2.2 * math.sin(omega * t_s)
    breath_head_dy = 2.0 * math.sin(omega * max(0.0, t_s - 0.120))

    # Subtle pupil micro-saccades every ~1.8s
    sac_idx = int(t_s / 1.8)
    saccade_dx = (_hash_float(seed + 99, sac_idx * 2) - 0.5) * 0.08
    saccade_dy = (_hash_float(seed + 99, sac_idx * 2 + 1) - 0.5) * 0.06

    return IdleLifeState(
        blink_closed=blink_closed,
        breath_body_dy=breath_body_dy,
        breath_head_dy=breath_head_dy,
        saccade_dx=saccade_dx,
        saccade_dy=saccade_dy,
    )


@dataclass(frozen=True)
class ExpressionBeat:
    start_s: float
    emotion: str
    intensity: float = 0.70
    pose: str = "relaxed"
    is_sting: bool = False


def sanitize_expression_beats(
    beats: Sequence[ExpressionBeat],
    narration_text: str = "",
    scene_duration_s: float = 10.0,
    lead_anticipation_s: float = 0.120,
    min_hold_s: float = 1.2,
    sting_min_hold_s: float = 0.8,
    stale_break_s: float = 8.0,
) -> list[ExpressionBeat]:
    """Post-LLM expression guardrail pipeline (Section 6.5)."""
    if not beats:
        return [ExpressionBeat(start_s=0.0, emotion="neutral", intensity=0.65)]

    lower_text = narration_text.lower()
    has_disaster = any(kw in lower_text for kw in DISASTER_KEYWORDS)

    # 1. Enum validation + lexical mismatch check + -120 ms audio-visual lead
    validated: list[ExpressionBeat] = []
    for idx, b in enumerate(sorted(beats, key=lambda x: x.start_s)):
        emo = b.emotion.strip().lower()
        if emo not in ALL_EXPRESSION_LOOKS:
            raise ValueError(f"Invalid emotion in expression beat: {b.emotion}")
        if has_disaster and emo in {"excited", "proud"}:
            emo = "worried"
        shifted_start = 0.0 if idx == 0 else max(0.0, round(b.start_s - lead_anticipation_s, 3))
        validated.append(
            ExpressionBeat(
                start_s=shifted_start,
                emotion=emo,
                intensity=max(0.4, min(1.0, float(b.intensity))),
                pose=b.pose,
                is_sting=b.is_sting,
            )
        )

    # 2. Anti-flicker merging (< 1.2 s hold, or < 0.8 s for stings)
    merged: list[ExpressionBeat] = [validated[0]]
    for beat in validated[1:]:
        prev = merged[-1]
        floor = sting_min_hold_s if prev.is_sting else min_hold_s
        if (beat.start_s - prev.start_s) < floor:
            # Drop short flicker beat
            continue
        if beat.emotion == prev.emotion and beat.pose == prev.pose:
            continue
        merged.append(beat)

    # 3. Stale-face break (> 8.0 s continuous same emotion)
    final_beats: list[ExpressionBeat] = []
    for idx, beat in enumerate(merged):
        final_beats.append(beat)
        next_start = merged[idx + 1].start_s if idx + 1 < len(merged) else scene_duration_s
        span = next_start - beat.start_s
        if span > stale_break_s:
            t_insert = round(beat.start_s + stale_break_s * 0.5, 3)
            alt_pose = "slight_shrug" if beat.pose != "slight_shrug" else "open_palm_explain"
            final_beats.append(
                ExpressionBeat(
                    start_s=t_insert,
                    emotion=beat.emotion,
                    intensity=min(1.0, beat.intensity + 0.08),
                    pose=alt_pose,
                    is_sting=beat.is_sting,
                )
            )

    return sorted(final_beats, key=lambda x: x.start_s)
