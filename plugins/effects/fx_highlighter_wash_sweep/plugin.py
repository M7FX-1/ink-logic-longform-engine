from __future__ import annotations
from typing import Any
from engine.effects.registry import EffectPlugin, EffectRenderContext
from engine.scene.primitives import HIGHLIGHT_GOLD

class HighlighterWashSweepPlugin(EffectPlugin):
    def evaluate(self, u: float, dt: float, ctx: EffectRenderContext, params: dict[str, Any], seed: int) -> None:
        t = max(0.0, min(1.0, float(u)))
        x = float(params.get("x", 240.0))
        y = float(params.get("y", 220.0))
        w = float(params.get("w", 420.0)) * t
        h = float(params.get("h", 44.0))
        ctx.canvas.draw_rect(x, y, max(4.0, w), h, fill=HIGHLIGHT_GOLD)
