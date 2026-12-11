from __future__ import annotations
from typing import Any
from engine.effects.registry import EffectPlugin, EffectRenderContext
from engine.scene.primitives import eval_rack_focus

class RackFocusDepthPlugin(EffectPlugin):
    def evaluate(self, u: float, dt: float, ctx: EffectRenderContext, params: dict[str, Any], seed: int) -> None:
        res = eval_rack_focus(u, dt, params, seed)
        ctx.camera.focus_plane = res["focus_plane"]
        ctx.camera.desaturate_bg = res["desaturate_bg"]
