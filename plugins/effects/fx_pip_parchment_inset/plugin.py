from __future__ import annotations
from typing import Any
from engine.effects.registry import EffectPlugin, EffectRenderContext
from engine.scene.primitives import INK_DARK, PAPER_BASE

class PipParchmentInsetPlugin(EffectPlugin):
    def evaluate(self, u: float, dt: float, ctx: EffectRenderContext, params: dict[str, Any], seed: int) -> None:
        t = max(0.0, min(1.0, float(u)))
        w = ctx.canvas.width * 0.28 * (0.85 + 0.15 * t)
        h = ctx.canvas.height * 0.28 * (0.85 + 0.15 * t)
        x = ctx.canvas.width - w - 64.0
        y = 64.0
        ctx.canvas.draw_rect(x, y, w, h, fill=PAPER_BASE, stroke=INK_DARK, stroke_width=3.0)
