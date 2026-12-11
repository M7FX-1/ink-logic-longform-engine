from __future__ import annotations
from typing import Any
from engine.effects.registry import EffectPlugin, EffectRenderContext
from engine.scene.primitives import eval_ken_burns_drift

class CamKenBurnsDriftPlugin(EffectPlugin):
    def evaluate(self, u: float, dt: float, ctx: EffectRenderContext, params: dict[str, Any], seed: int) -> None:
        res = eval_ken_burns_drift(u, dt, params, seed)
        ctx.camera.zoom = res["zoom"]
        ctx.camera.pan_x_px += res["pan_x_px"]
        ctx.camera.pan_y_px += res["pan_y_px"]
