from __future__ import annotations
from typing import Any
from engine.effects.registry import EffectPlugin, EffectRenderContext
from engine.scene.primitives import render_editorial_counter

class EditorialCounterRollPlugin(EffectPlugin):
    def evaluate(self, u: float, dt: float, ctx: EffectRenderContext, params: dict[str, Any], seed: int) -> None:
        render_editorial_counter(
            ctx.canvas,
            u=u,
            from_val=float(params.get("from_val", 0)),
            to_val=float(params.get("to_val", 1986)),
            label=str(params.get("label", "YEAR")),
            x=float(params.get("x", 160.0)),
            y=float(params.get("y", 220.0)),
        )
