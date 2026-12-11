from __future__ import annotations
from typing import Any
from engine.effects.registry import EffectPlugin, EffectRenderContext

class DepthDesaturateDimPlugin(EffectPlugin):
    def evaluate(self, u: float, dt: float, ctx: EffectRenderContext, params: dict[str, Any], seed: int) -> None:
        t = max(0.0, min(1.0, float(u)))
        ctx.canvas.draw_rect(0.0, 0.0, float(ctx.canvas.width), float(ctx.canvas.height), fill=(220, 214, 204, int(90 * t)))
