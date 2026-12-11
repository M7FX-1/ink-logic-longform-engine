from __future__ import annotations
from typing import Any
from engine.effects.registry import EffectPlugin, EffectRenderContext

class InkWipeFeatheredPlugin(EffectPlugin):
    def evaluate(self, u: float, dt: float, ctx: EffectRenderContext, params: dict[str, Any], seed: int) -> None:
        t = max(0.0, min(1.0, float(u)))
        w = ctx.canvas.width
        edge_x = w * t
        ctx.canvas.draw_rect(edge_x, 0.0, max(0.0, w - edge_x), float(ctx.canvas.height), fill=(246, 240, 228, int(180 * (1.0 - t))))
