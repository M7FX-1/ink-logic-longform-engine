from __future__ import annotations
from typing import Any
from engine.effects.registry import EffectPlugin, EffectRenderContext
from engine.scene.primitives import eval_handheld_rumble

class HandheldRumblePlugin(EffectPlugin):
    def evaluate(self, u: float, dt: float, ctx: EffectRenderContext, params: dict[str, Any], seed: int) -> None:
        res = eval_handheld_rumble(u, dt, params, seed)
        ctx.camera.rumble_dx += res["rumble_dx"]
        ctx.camera.rumble_dy += res["rumble_dy"]
