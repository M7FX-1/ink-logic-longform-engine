from __future__ import annotations
from typing import Any
from engine.effects.registry import EffectPlugin, EffectRenderContext
from engine.scene.primitives import render_scrolling_timeline

class TimelineScrollPanPlugin(EffectPlugin):
    def evaluate(self, u: float, dt: float, ctx: EffectRenderContext, params: dict[str, Any], seed: int) -> None:
        milestones = params.get("milestones", [("1958", "Concept"), ("1986", "Launch"), ("2026", "Scale")])
        render_scrolling_timeline(ctx.canvas, u, milestones, y_center=float(params.get("y_center", 540.0)))
