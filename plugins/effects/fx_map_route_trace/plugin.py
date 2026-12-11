from __future__ import annotations
from typing import Any
from engine.effects.registry import EffectPlugin, EffectRenderContext
from engine.scene.primitives import render_map_route_trace

class MapRouteTracePlugin(EffectPlugin):
    def evaluate(self, u: float, dt: float, ctx: EffectRenderContext, params: dict[str, Any], seed: int) -> None:
        pts = params.get("route_points", [(360, 560), (680, 420), (1040, 480)])
        labels = params.get("labels", ["Origin", "Pivot", "Target"])
        render_map_route_trace(ctx.canvas, u, pts, labels)
