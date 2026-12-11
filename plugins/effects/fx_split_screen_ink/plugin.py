from __future__ import annotations
from typing import Any
from engine.effects.registry import EffectPlugin, EffectRenderContext
from engine.scene.primitives import INK_DARK

class SplitScreenInkPlugin(EffectPlugin):
    def evaluate(self, u: float, dt: float, ctx: EffectRenderContext, params: dict[str, Any], seed: int) -> None:
        ratio = float(params.get("ratio", 0.5))
        ctx.camera.split_ratio = ratio
        x = ctx.canvas.width * ratio
        ctx.canvas.draw_line(x, 40.0, x, ctx.canvas.height - 40.0, stroke=INK_DARK, stroke_width=4.0)
