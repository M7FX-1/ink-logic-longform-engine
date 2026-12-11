from __future__ import annotations
from typing import Any
from engine.effects.registry import EffectPlugin, EffectRenderContext
from engine.scene.primitives import INK_DARK

class PaperPageTurnWipePlugin(EffectPlugin):
    def evaluate(self, u: float, dt: float, ctx: EffectRenderContext, params: dict[str, Any], seed: int) -> None:
        t = max(0.0, min(1.0, float(u)))
        fold_x = ctx.canvas.width * (1.0 - t)
        ctx.canvas.draw_rect(fold_x, 0.0, 36.0, float(ctx.canvas.height), fill=(216, 204, 182, 220))
        ctx.canvas.draw_line(fold_x, 0.0, fold_x, float(ctx.canvas.height), stroke=INK_DARK, stroke_width=2.5)
