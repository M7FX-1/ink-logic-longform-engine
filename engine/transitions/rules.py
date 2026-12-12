"""13-Priority Machine-Implementable Transition Decision Table (Section 8.2)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Sequence

CutMode = Literal["hard", "j_cut", "l_cut"]
TransitionBackend = Literal["concat_copy", "ffmpeg_xfade", "maskedmerge", "opencv_slice", "skia_python"]


@dataclass(frozen=True)
class TransitionRule:
    priority: int
    situation_tag: str
    transition_type: str
    backend: TransitionBackend
    duration_ms: int
    cut_mode: CutMode
    audio_offset_ms: int
    word_anticipation_ms: int
    sfx_asset_default: str | None
    sfx_offset_ms: int
    sfx_gain_db_rel_vo: float
    music_action: str = "continue"

    def duration_frames(self, fps: int = 30) -> int:
        if self.duration_ms <= 0:
            return 0
        return max(1, int(round((self.duration_ms / 1000.0) * fps)))


# Complete 13-priority lookup table from Section 8.2 of LONGFORM_ENGINE_PLAN.md
TRANSITION_RULES: dict[str, TransitionRule] = {
    "hook_cold_open_beat": TransitionRule(
        priority=1,
        situation_tag="hook_cold_open_beat",
        transition_type="hard_cut",
        backend="concat_copy",
        duration_ms=0,
        cut_mode="hard",
        audio_offset_ms=0,
        word_anticipation_ms=-50,
        sfx_asset_default="paper_click_dry_01.wav",
        sfx_offset_ms=0,
        sfx_gain_db_rel_vo=-10.0,
    ),
    "hook_to_body_interrupt": TransitionRule(
        priority=2,
        situation_tag="hook_to_body_interrupt",
        transition_type="ink_wipe",
        backend="maskedmerge",
        duration_ms=367,
        cut_mode="j_cut",
        audio_offset_ms=-133,
        word_anticipation_ms=0,
        sfx_asset_default="brush_whoosh_01.wav",
        sfx_offset_ms=0,
        sfx_gain_db_rel_vo=-11.0,
        music_action="act_1_enter",
    ),
    "chapter_break": TransitionRule(
        priority=3,
        situation_tag="chapter_break",
        transition_type="page_turn",
        backend="opencv_slice",
        duration_ms=533,
        cut_mode="j_cut",
        audio_offset_ms=-167,
        word_anticipation_ms=200,
        sfx_asset_default="paper_turn_foley_01.wav",
        sfx_offset_ms=0,
        sfx_gain_db_rel_vo=-12.0,
        music_action="crossfade_500ms",
    ),
    "midpoint_reframe": TransitionRule(
        priority=4,
        situation_tag="midpoint_reframe",
        transition_type="fade_to_paper",
        backend="opencv_slice",
        duration_ms=800,
        cut_mode="hard",
        audio_offset_ms=0,
        word_anticipation_ms=0,
        sfx_asset_default=None,
        sfx_offset_ms=0,
        sfx_gain_db_rel_vo=-14.0,
        music_action="lowpass_fadeout_400ms_act_2_enter",
    ),
    "time_jump_major": TransitionRule(
        priority=5,
        situation_tag="time_jump_major",
        transition_type="cross_dissolve",
        backend="ffmpeg_xfade",
        duration_ms=533,
        cut_mode="l_cut",
        audio_offset_ms=400,
        word_anticipation_ms=0,
        sfx_asset_default="soft_chime_swell_01.wav",
        sfx_offset_ms=0,
        sfx_gain_db_rel_vo=-14.0,
    ),
    "drill_down_reveal": TransitionRule(
        priority=6,
        situation_tag="drill_down_reveal",
        transition_type="zoom_through",
        backend="opencv_slice",
        duration_ms=433,
        cut_mode="j_cut",
        audio_offset_ms=-133,
        word_anticipation_ms=0,
        sfx_asset_default="tonal_whoosh_lowmid_01.wav",
        sfx_offset_ms=-133,
        sfx_gain_db_rel_vo=-11.0,
    ),
    "spatial_or_contrast_pivot": TransitionRule(
        priority=7,
        situation_tag="spatial_or_contrast_pivot",
        transition_type="whip_pan",
        backend="opencv_slice",
        duration_ms=233,
        cut_mode="j_cut",
        audio_offset_ms=-100,
        word_anticipation_ms=-100,
        sfx_asset_default="fast_air_whip_01.wav",
        sfx_offset_ms=-100,
        sfx_gain_db_rel_vo=-10.0,
    ),
    "subtopic_shift": TransitionRule(
        priority=8,
        situation_tag="subtopic_shift",
        transition_type="ink_wipe",
        backend="maskedmerge",
        duration_ms=400,
        cut_mode="j_cut",
        audio_offset_ms=-250,
        word_anticipation_ms=-250,
        sfx_asset_default="dry_ink_brush_sweep_01.wav",
        sfx_offset_ms=0,
        sfx_gain_db_rel_vo=-12.0,
    ),
    "conceptual_analogy": TransitionRule(
        priority=9,
        situation_tag="conceptual_analogy",
        transition_type="match_cut",
        backend="concat_copy",
        duration_ms=0,
        cut_mode="l_cut",
        audio_offset_ms=-350,
        word_anticipation_ms=0,
        sfx_asset_default="soft_resonant_ping_01.wav",
        sfx_offset_ms=0,
        sfx_gain_db_rel_vo=-13.0,
    ),
    "breather_entry": TransitionRule(
        priority=10,
        situation_tag="breather_entry",
        transition_type="cross_dissolve",
        backend="ffmpeg_xfade",
        duration_ms=600,
        cut_mode="l_cut",
        audio_offset_ms=300,
        word_anticipation_ms=0,
        sfx_asset_default=None,
        sfx_offset_ms=0,
        sfx_gain_db_rel_vo=-14.0,
        music_action="swell_plus_4db",
    ),
    "clause_reframe_or_pose": TransitionRule(
        priority=11,
        situation_tag="clause_reframe_or_pose",
        transition_type="none",
        backend="skia_python",
        duration_ms=0,
        cut_mode="hard",
        audio_offset_ms=0,
        word_anticipation_ms=-50,
        sfx_asset_default="pen_tick_01.wav",
        sfx_offset_ms=0,
        sfx_gain_db_rel_vo=-14.0,
    ),
    "same_topic_continuation": TransitionRule(
        priority=12,
        situation_tag="same_topic_continuation",
        transition_type="hard_cut",
        backend="concat_copy",
        duration_ms=0,
        cut_mode="j_cut",
        audio_offset_ms=-250,
        word_anticipation_ms=0,
        sfx_asset_default=None,
        sfx_offset_ms=0,
        sfx_gain_db_rel_vo=-14.0,
    ),
    "ending_callback_cta": TransitionRule(
        priority=13,
        situation_tag="ending_callback_cta",
        transition_type="fade_to_paper",
        backend="opencv_slice",
        duration_ms=500,
        cut_mode="l_cut",
        audio_offset_ms=500,
        word_anticipation_ms=0,
        sfx_asset_default=None,
        sfx_offset_ms=0,
        sfx_gain_db_rel_vo=-14.0,
        music_action="resolve_tonic_500ms_tail",
    ),
}

_BACKEND_FOR_TYPE: dict[str, TransitionBackend] = {
    "hard_cut": "concat_copy",
    "match_cut": "concat_copy",
    "none": "skia_python",
    "cross_dissolve": "ffmpeg_xfade",
    "ink_wipe": "maskedmerge",
    "watercolor_brush_wipe": "opencv_slice",
    "zoom_through": "opencv_slice",
    "whip_pan": "opencv_slice",
    "page_turn": "opencv_slice",
    "page_curl": "opencv_slice",
    "fade_to_paper": "opencv_slice",
    "parchment_dip": "opencv_slice",
    "foreground_wipe": "opencv_slice",
}


def resolve_transition(
    situation_tag: str,
    override_type: str | None = None,
    override_duration_ms: int | None = None,
) -> TransitionRule:
    """Resolve a transition_out specification against the 13-priority lookup table."""
    base = TRANSITION_RULES.get(situation_tag, TRANSITION_RULES["same_topic_continuation"])
    t_type = override_type if override_type is not None else base.transition_type
    backend = _BACKEND_FOR_TYPE.get(t_type, base.backend)
    dur_ms = int(override_duration_ms) if override_duration_ms is not None else base.duration_ms
    if t_type in ("hard_cut", "match_cut", "none") and override_duration_ms is None:
        dur_ms = 0
    return TransitionRule(
        priority=base.priority,
        situation_tag=base.situation_tag,
        transition_type=t_type,
        backend=backend,
        duration_ms=dur_ms,
        cut_mode=base.cut_mode,
        audio_offset_ms=base.audio_offset_ms,
        word_anticipation_ms=base.word_anticipation_ms,
        sfx_asset_default=base.sfx_asset_default,
        sfx_offset_ms=base.sfx_offset_ms,
        sfx_gain_db_rel_vo=base.sfx_gain_db_rel_vo,
        music_action=base.music_action,
    )


@dataclass(frozen=True)
class AudioSfxPlacement:
    scene_id: str
    situation_tag: str
    cut_time_s: float
    cut_mode: CutMode
    audio_entry_s: float
    sfx_asset_id: str | None
    sfx_time_s: float
    sfx_gain_db_rel_vo: float


def compute_audio_sfx_placements(
    scenes: Sequence[dict[str, Any]],
) -> list[AudioSfxPlacement]:
    """Compute J-cut / L-cut audio offsets and transient-aligned SFX timestamps per scene boundary."""
    placements: list[AudioSfxPlacement] = []
    cursor_s = 0.0
    for scene in scenes:
        dur_s = float(scene["duration_s"])
        cut_s = cursor_s + dur_s
        t_out = scene.get("transition_out", {})
        rule = resolve_transition(
            str(t_out.get("situation_tag", "same_topic_continuation")),
            override_type=t_out.get("type"),
            override_duration_ms=t_out.get("duration_ms"),
        )
        alignment = t_out.get("alignment", {})
        cut_mode: CutMode = alignment.get("mode", rule.cut_mode)  # type: ignore[assignment]
        audio_offset_ms = int(alignment.get("audio_offset_ms", rule.audio_offset_ms))
        audio_entry_s = max(0.0, cut_s + audio_offset_ms / 1000.0)

        sfx_cfg = t_out.get("sfx") or {}
        sfx_asset = sfx_cfg.get("asset_id", rule.sfx_asset_default)
        sfx_offset_ms = int(sfx_cfg.get("peak_offset_ms", rule.sfx_offset_ms))
        sfx_gain = float(sfx_cfg.get("gain_db_rel_vo", rule.sfx_gain_db_rel_vo))
        sfx_time_s = max(0.0, cut_s + sfx_offset_ms / 1000.0)

        placements.append(
            AudioSfxPlacement(
                scene_id=str(scene["scene_id"]),
                situation_tag=rule.situation_tag,
                cut_time_s=round(cut_s, 4),
                cut_mode=cut_mode,
                audio_entry_s=round(audio_entry_s, 4),
                sfx_asset_id=sfx_asset,
                sfx_time_s=round(sfx_time_s, 4),
                sfx_gain_db_rel_vo=sfx_gain,
            )
        )
        cursor_s = cut_s
    return placements
