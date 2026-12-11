from __future__ import annotations
from typing import Any
from engine.effects.registry import EffectPlugin, EffectRenderContext
from engine.scene.primitives import CRIMSON_INK

class HandCircleHighlightPlugin(EffectPlugin):
    def evaluate(self, u: float, dt: float, ctx: EffectRenderContext, params: dict[str, Any], seed: int) -> None:
        t = max(0.0, min(1.0, float(u)))
        cx = float(params.get("cx", ctx.canvas.width * 0.5))
        cy = float(params.get("cy", ctx.canvas.height * 0.5))
        rx = float(params.get("rx", 95.0))
        ry = float(params.get("ry", 48.0))
        d = f"M {cx - rx} {cy} C {cx - rx} {cy - ry} {cx + rx} {cy - ry} {cx + rx} {cy} C {cx + rx} {cy + ry} {cx - rx} {cy + ry} {cx - rx} {cy}"
        ctx.canvas.draw_svg_path(d, stroke=CRIMSON_INK, stroke_width=4.5, trim_end=t)
