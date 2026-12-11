"""Phase 3 tests: 18 starter plugins, zero-core-touch 19th plugin, Variety Governor, 4-tier degradation & 3-tier ink-draw."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import jsonschema
import numpy as np
import pytest

from engine.effects.governor import (
    EffectEvent,
    VarietyHistory,
    apply_four_tier_degradation,
    select_and_govern_effects,
)
from engine.effects.registry import (
    DEFAULT_PLUGINS_DIR,
    EffectRenderContext,
    EffectRegistry,
    PluginRegistryError,
    generate_director_effects_schema,
)
from engine.render.backend import create_canvas
from engine.scene.primitives import (
    CameraState,
    ParallaxPlane,
    ParallaxStack,
    build_warm_paper_texture,
    eval_gear_rotation,
    eval_gravity_drop,
    eval_spline_path,
    eval_spring_pop,
    render_chapter_card,
    render_editorial_counter,
    render_ink_draw_reveal,
    render_map_route_trace,
    render_scrolling_timeline,
)


def test_all_18_starter_plugins_and_schema() -> None:
    reg = EffectRegistry().discover()
    ids = reg.list_ids()
    assert len(ids) == 18

    schema = generate_director_effects_schema(reg)
    assert len(schema["properties"]["effect_id"]["enum"]) == 18
    jsonschema.validate(
        {"effect_id": "fx_ink_draw_svg", "start_s": 0.5, "duration_s": 1.2},
        schema,
    )
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(
            {"effect_id": "fx_nonexistent_hallucination", "start_s": 0.0, "duration_s": 1.0},
            schema,
        )

    canvas = create_canvas(640, 360, backend="auto")
    canvas.clear((246, 240, 228, 255))
    ctx = EffectRenderContext(canvas=canvas, camera=CameraState())
    for eid in ids:
        executed = reg.execute_sandboxed(eid, u=0.5, dt=1.5, ctx=ctx, params={}, seed=2026)
        assert executed == eid
    assert ctx.fallback_events == []


def test_zero_core_touch_19th_plugin_extensibility(tmp_path: Path) -> None:
    pdir = tmp_path / "plugins" / "effects"
    shutil.copytree(DEFAULT_PLUGINS_DIR, pdir)

    # Drop a synthetic 19th plugin folder with ZERO core code edits
    p19 = pdir / "fx_synthetic_19th"
    p19.mkdir()
    (p19 / "manifest.json").write_text(
        json.dumps(
            {
                "id": "fx_synthetic_19th",
                "version": "1.0.0",
                "category": "typography",
                "stage": "overlay",
                "intent_tags": ["emphasis"],
                "duration_range": [0.5, 2.0],
                "intensity_levels": ["medium"],
                "render_cost_ms": 1.1,
                "cost_tier": "trivial",
                "is_signature": False,
                "cooldown_scenes": 0,
                "conflicts": [],
                "fallback": None,
                "params_schema": {"type": "object"},
                "entrypoint": "Synthetic19thPlugin",
            }
        ),
        encoding="utf-8",
    )
    (p19 / "plugin.py").write_text(
        """from engine.effects.registry import EffectPlugin, EffectRenderContext
class Synthetic19thPlugin(EffectPlugin):
    def evaluate(self, u, dt, ctx: EffectRenderContext, params, seed) -> None:
        ctx.canvas.draw_circle(320.0, 180.0, 24.0 * max(0.1, u), fill=(214, 152, 54, 220))
        ctx.scene_state["synthetic_19th_ran"] = True
""",
        encoding="utf-8",
    )

    reg = EffectRegistry(plugins_dir=pdir).discover()
    assert len(reg.list_ids()) == 19
    assert "fx_synthetic_19th" in reg.list_ids()

    schema = generate_director_effects_schema(reg)
    jsonschema.validate(
        {"effect_id": "fx_synthetic_19th", "start_s": 0.0, "duration_s": 1.0},
        schema,
    )

    canvas = create_canvas(640, 360, backend="auto")
    canvas.clear((246, 240, 228, 255))
    ctx = EffectRenderContext(canvas=canvas, camera=CameraState())
    ran = reg.execute_sandboxed("fx_synthetic_19th", u=0.8, dt=1.0, ctx=ctx)
    assert ran == "fx_synthetic_19th"
    assert ctx.scene_state.get("synthetic_19th_ran") is True


def test_runtime_sandbox_fallback_and_cycle_detection(tmp_path: Path) -> None:
    pdir = tmp_path / "plugins" / "effects"
    shutil.copytree(DEFAULT_PLUGINS_DIR, pdir)

    # 1. Crashing plugin that safely falls back to fx_ink_wipe_feathered
    crash_dir = pdir / "fx_crashing_mock"
    crash_dir.mkdir()
    (crash_dir / "manifest.json").write_text(
        json.dumps(
            {
                "id": "fx_crashing_mock",
                "version": "1.0.0",
                "category": "reveal",
                "stage": "overlay",
                "intent_tags": ["reveal"],
                "duration_range": [0.5, 2.0],
                "intensity_levels": ["medium"],
                "render_cost_ms": 5.0,
                "cost_tier": "low",
                "is_signature": False,
                "cooldown_scenes": 0,
                "conflicts": [],
                "fallback": "fx_ink_wipe_feathered",
                "params_schema": {"type": "object"},
                "entrypoint": "CrashingMockPlugin",
            }
        ),
        encoding="utf-8",
    )
    (crash_dir / "plugin.py").write_text(
        """from engine.effects.registry import EffectPlugin
class CrashingMockPlugin(EffectPlugin):
    def evaluate(self, u, dt, ctx, params, seed):
        raise RuntimeError("Simulated plugin crash")
""",
        encoding="utf-8",
    )

    reg = EffectRegistry(plugins_dir=pdir).discover()
    canvas = create_canvas(640, 360, backend="auto")
    ctx = EffectRenderContext(canvas=canvas, camera=CameraState())
    ran = reg.execute_sandboxed("fx_crashing_mock", u=0.5, dt=1.0, ctx=ctx)
    assert ran == "fx_ink_wipe_feathered"
    assert len(ctx.fallback_events) == 1
    assert ctx.fallback_events[0]["failed_effect"] == "fx_crashing_mock"

    # 2. Cyclic fallback graph must raise PluginRegistryError
    m_path = pdir / "fx_ink_wipe_feathered" / "manifest.json"
    m = json.loads(m_path.read_text(encoding="utf-8"))
    m["fallback"] = "fx_crashing_mock"
    m["render_cost_ms"] = 10.0
    m_path.write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(PluginRegistryError):
        EffectRegistry(plugins_dir=pdir).discover()


def test_variety_governor_and_four_tier_degradation(tmp_path: Path) -> None:
    reg = EffectRegistry().discover()
    hist_path = tmp_path / "variety_history.json"
    hist = VarietyHistory(
        recent_effect_ids=["fx_watercolor_bloom"],
        recent_categories=["typography", "typography"],
        last_signature_s=10.0,
    )

    requested = [
        EffectEvent("fx_watercolor_bloom", 0.0, 2.0),  # blocked by cooldown & signature window
        EffectEvent("fx_hand_circle_highlight", 0.1, 1.0),  # blocked by typography streak == 2
        EffectEvent("fx_rack_focus_depth", 0.2, 1.2),  # allowed
        EffectEvent("fx_sepia_age_wash", 0.3, 1.5),  # allowed
        EffectEvent("fx_editorial_counter_roll", 1.0, 1.5),  # allowed
    ]
    governed = select_and_govern_effects(
        requested,
        scene_duration_s=8.0,
        registry=reg,
        history=hist,
        scene_index=1,
        episode_time_offset_s=30.0,
    )
    ids = [e.effect_id for e in governed]
    assert "fx_watercolor_bloom" not in ids
    assert "fx_hand_circle_highlight" not in ids
    assert "fx_cam_ken_burns_drift" in ids  # mandatory <= 2.5s motion floor

    hist.save(hist_path)
    loaded_hist = VarietyHistory.load(hist_path)
    assert loaded_hist.recent_effect_ids

    # 4-tier degradation test
    heavy = [
        EffectEvent("fx_sepia_age_wash", 0.0, 4.0),
        EffectEvent("fx_rack_focus_depth", 0.0, 4.0),
        EffectEvent("fx_ink_draw_svg", 0.0, 4.0),
        EffectEvent("fx_cam_ken_burns_drift", 0.0, 4.0),
    ]
    degraded, tier = apply_four_tier_degradation(heavy, reg, scene_duration_s=4.0, budget_ms_per_frame=1.0)
    assert tier == 4
    assert any(e.effect_id == "fx_cam_ken_burns_drift" for e in degraded)


def test_primitives_physics_3tier_ink_draw_and_parallax() -> None:
    # Physics
    sp = eval_spring_pop(0.3, 1.0, {}, 1)
    assert sp.scale > 0.0
    gd = eval_gravity_drop(0.8, 1.0, {}, 1)
    assert gd.y_px <= 720.0
    fl = eval_spline_path(0.5, 2.0, {"orient_to_tangent": True}, 1)
    assert -180.0 <= fl.angle_deg <= 180.0
    gr = eval_gear_rotation(0.5, 2.0, {"rpm": 30.0}, 1)
    assert gr.angle_deg == pytest.approx(180.0)

    # 3-tier ink draw
    canvas = create_canvas(640, 360, backend="auto")
    canvas.clear((246, 240, 228, 255))
    t1 = render_ink_draw_reveal(canvas, 0.7, svg_paths=["M 20 20 L 200 120 Q 250 180 320 100"])
    assert t1 == 1

    raster = np.full((64, 64, 4), 255, dtype=np.uint8)
    raster[16:48, 16:48, :3] = 24
    t2 = render_ink_draw_reveal(canvas, 0.7, raster_rgba=raster, allow_vtracer=True)
    assert t2 == 2
    t3 = render_ink_draw_reveal(canvas, 0.7, raster_rgba=raster, allow_vtracer=False)
    assert t3 == 3

    # Editorial primitives + 6-plane parallax
    paper = build_warm_paper_texture(640, 360, seed=7)
    stack = ParallaxStack(overscan_scale=1.08)
    planes = [
        ParallaxPlane("bg_paper", lambda c, u: c.draw_image_rgba(paper, 0, 0)),
        ParallaxPlane("distant_wash", lambda c, u: c.draw_ellipse(320, 180, 180, 70, fill=(78, 132, 146, 60))),
        ParallaxPlane("midground_props", lambda c, u: render_map_route_trace(c, u, [(120, 200), (320, 140), (500, 190)])),
        ParallaxPlane("typography_overlay", lambda c, u: (
            render_editorial_counter(c, u, 1900, 1986, "CLEVELAND", 40, 90),
            render_scrolling_timeline(c, u, [("1986", "Balloonfest")], y_center=300),
            render_chapter_card(c, u, "Chapter 1", "The Premise"),
        )),
    ]
    stack.render(canvas, CameraState(zoom=1.02, pan_x_px=12.0), planes, u=0.6)
    buf = canvas.to_numpy_rgba()
    assert buf.shape == (360, 640, 4)
