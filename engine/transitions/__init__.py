"""13-Rule Transition Engine & Headless CPU Compositors."""

from engine.transitions.compositor import (
    concat_copy,
    render_ink_wipe_maskedmerge,
    render_opencv_slice,
    render_xfade_slice,
    stitch_with_transitions,
)
from engine.transitions.effects import (
    InkDrawRevealState,
    build_parchment_grain_bgr,
    build_watercolor_brush_field,
    ink_draw_reveal,
    page_curl,
    parchment_dip,
    watercolor_brush_wipe,
    whip_pan,
    zoom_through,
)
from engine.transitions.rules import (
    TRANSITION_RULES,
    AudioSfxPlacement,
    TransitionRule,
    compute_audio_sfx_placements,
    resolve_transition,
)

__all__ = [
    "TRANSITION_RULES",
    "TransitionRule",
    "AudioSfxPlacement",
    "resolve_transition",
    "compute_audio_sfx_placements",
    "concat_copy",
    "render_xfade_slice",
    "render_ink_wipe_maskedmerge",
    "render_opencv_slice",
    "stitch_with_transitions",
    "InkDrawRevealState",
    "build_parchment_grain_bgr",
    "build_watercolor_brush_field",
    "ink_draw_reveal",
    "watercolor_brush_wipe",
    "whip_pan",
    "zoom_through",
    "page_curl",
    "parchment_dip",
]
