"""13-Rule Transition Engine & Headless CPU Compositors."""

from engine.transitions.rules import (
    TRANSITION_RULES,
    AudioSfxPlacement,
    TransitionRule,
    compute_audio_sfx_placements,
    resolve_transition,
)
from engine.transitions.compositor import (
    concat_copy,
    render_ink_wipe_maskedmerge,
    render_opencv_slice,
    render_xfade_slice,
    stitch_with_transitions,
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
]
