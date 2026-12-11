from __future__ import annotations
from typing import Any
from engine.effects.registry import EffectPlugin, EffectRenderContext

class WatercolorBloomPlugin(EffectPlugin):
    def evaluate(self, u: float, dt: float, ctx: EffectRenderContext, params: dict[str, Any], seed: int) -> None:
        t = max(0.0, min(1.0, float(u)))
        cx = float(params.get("cx", ctx.canvas.width * 0.5))
        cy = float(params.get("cy", ctx.canvas.height * 0.5))
        r = 40.0 + 260.0 * t
        ctx.canvas.draw_circle(cx, cy, r, fill=(78, 132, 146, int(75 * (1.0 - 0.35 * t))))
