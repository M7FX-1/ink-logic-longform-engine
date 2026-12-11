from __future__ import annotations
from typing import Any
from engine.effects.registry import EffectPlugin, EffectRenderContext
from engine.scene.primitives import eval_punch_emphasis

class CamPunchEmphasisPlugin(EffectPlugin):
    def evaluate(self, u: float, dt: float, ctx: EffectRenderContext, params: dict[str, Any], seed: int) -> None:
        res = eval_punch_emphasis(u, dt, params, seed)
        ctx.camera.zoom = max(ctx.camera.zoom, res["zoom"])
