from __future__ import annotations
from typing import Any
from engine.effects.registry import EffectPlugin, EffectRenderContext
from engine.scene.primitives import INK_DARK, render_ink_draw_reveal

class InkDrawSvgPlugin(EffectPlugin):
    def evaluate(self, u: float, dt: float, ctx: EffectRenderContext, params: dict[str, Any], seed: int) -> None:
        paths = params.get("svg_paths") or ["M 120 120 C 260 60 420 180 580 120"]
        ox, oy = params.get("origin", (0.0, 0.0))
        render_ink_draw_reveal(ctx.canvas, u, svg_paths=paths, origin=(float(ox), float(oy)), stroke=INK_DARK)
