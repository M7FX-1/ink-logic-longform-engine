from __future__ import annotations
from typing import Any
from engine.effects.registry import EffectPlugin, EffectRenderContext
from engine.scene.primitives import eval_spring_pop

class PropSpringPopPlugin(EffectPlugin):
    def evaluate(self, u: float, dt: float, ctx: EffectRenderContext, params: dict[str, Any], seed: int) -> None:
        tf = eval_spring_pop(u, dt, params, seed)
        ctx.scene_state["prop_spring_scale"] = tf.scale
