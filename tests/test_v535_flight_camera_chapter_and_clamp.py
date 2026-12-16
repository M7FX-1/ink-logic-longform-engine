"""v5.3.5 Regression Tests: Chapter-Card Clamp & Fail-Fast, Aerodynamic Flight Presets, Theme-Adaptive Chapter Cards, and Documentary Camera Zoom/Focus."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from engine.pipeline.plan_and_audio import (
    ENGINE_VERSION,
    rebalance_scene_boundaries,
    validate_stage1_scene_durations,
)
from engine.pipeline.render_chunk import (
    DEFAULT_DOC_ZOOM_CAP,
    RESTRICTED_LAYOUT_ZOOM_CAP,
    _eval_cinematic_camera,
    _render_scene_frame,
    compute_parallax_layer_transform,
    resolve_camera_focus,
    resolve_camera_zoom_cap,
    resolve_layer_facing_motion,
)
from engine.policy.r12_physics import (
    DIRECTIONAL_PRESETS,
    R12_PHYSICS_ALLOWLIST,
    validate_r12_and_limited_animation,
)
from engine.qc.gates import evaluate_post_render_quality
from engine.render.backend import create_canvas
from engine.effects.registry import EffectRegistry
from engine.scene.primitives import (
    CameraState,
    ParallaxPlane,
    ParallaxStack,
    eval_ken_burns_drift,
    render_chapter_card,
    resolve_chapter_card_theme,
)
from engine.validate_spec import validate_job_spec


# ---------------------------------------------------------------------------
# Version Sync
# ---------------------------------------------------------------------------


def test_v535_engine_version_and_constitution_sync() -> None:
    """ENGINE_VERSION must be 5.3.5 and constitution files must stay in sync and <= 3000 words."""
    assert ENGINE_VERSION == "5.3.5"
    root = Path(__file__).resolve().parents[1]

    cfg = json.loads((root / "constitution" / "constitution_config.json").read_text(encoding="utf-8"))
    aerial_cfg = frozenset(cfg["physics"]["allowlist"]["AERIAL_FREE"])
    assert {"jet_cruise", "aircraft_glide"}.issubset(aerial_cfg)
    assert aerial_cfg == R12_PHYSICS_ALLOWLIST["AERIAL_FREE"]

    tl_schema = json.loads((root / "constitution" / "schemas" / "timeline.schema.json").read_text(encoding="utf-8"))
    tl_presets = set(
        tl_schema["properties"]["scenes"]["items"]["properties"]["layers"]["items"]["properties"]["motion_preset"]["enum"]
    )
    assert {"jet_cruise", "aircraft_glide"}.issubset(tl_presets)

    doc = (root / "constitution" / "EDITING_ANIMATION_CONSTITUTION.md").read_text(encoding="utf-8")
    assert "jet_cruise" in doc and "aircraft_glide" in doc
    assert len(doc.split()) <= int(cfg["constitution_doc"]["max_words"])


# ---------------------------------------------------------------------------
# Fix A: Chapter-Card Clamp Overflow + Stage 1 Fail-Fast + Scene ID in QC
# ---------------------------------------------------------------------------


def test_fix_a_chapter_card_clamp_never_overflows_next_scene_r4006_case() -> None:
    """Exact R4-006 S42->S43 regression: clamping S42 from 4.03s must never push S43 above 7.40s."""
    scenes = [
        {"scene_id": "S41", "layout_archetype": "full_bleed_diagram", "duration_s": 5.0},
        {"scene_id": "S42", "layout_archetype": "chapter_card_editorial", "duration_s": 2.0},
        {"scene_id": "S43", "layout_archetype": "full_bleed_diagram", "duration_s": 5.0},
        {"scene_id": "S44", "layout_archetype": "annotated_blueprint", "duration_s": 5.0},
    ]
    # Before clamping: S41=5.0s, S42=4.03s, S43=5.745s, S44=7.30s (almost no headroom in S44)
    # Old code clamped S42 -> 2.15s and dumped 1.88s into S43 -> 7.625s > 7.50s!
    boundaries = [0.0, 5.0, 9.03, 14.775, 22.075]
    rebalanced = rebalance_scene_boundaries(boundaries, scenes)

    assert rebalanced[0] == 0.0
    assert rebalanced[-1] == pytest.approx(boundaries[-1], abs=1e-4)
    durs = [rebalanced[i + 1] - rebalanced[i] for i in range(len(scenes))]
    for sc, d in zip(scenes, durs):
        assert d <= 7.40 + 1e-4, f"Scene {sc['scene_id']} overflowed: {d:.4f}s > 7.40s"
        assert d >= 1.2 - 1e-4, f"Scene {sc['scene_id']} collapsed: {d:.4f}s < 1.2s"
    # S43 specifically must stay <= 7.40s (never 7.625s)
    assert durs[2] <= 7.40 + 1e-4


def test_fix_a_chapter_card_clamp_cascades_into_next2_when_headroom_exists() -> None:
    """When scene idx+2 has headroom, chapter card can clamp tightly while keeping idx+1 <= 7.40s."""
    scenes = [
        {"scene_id": "S42", "layout_archetype": "chapter_card_editorial", "duration_s": 2.0},
        {"scene_id": "S43", "layout_archetype": "full_bleed_diagram", "duration_s": 5.0},
        {"scene_id": "S44", "layout_archetype": "annotated_blueprint", "duration_s": 3.5},
    ]
    boundaries = [0.0, 4.03, 9.775, 13.275]  # S42=4.03, S43=5.745, S44=3.50 (3.90s headroom)
    rebalanced = rebalance_scene_boundaries(boundaries, scenes)
    durs = [rebalanced[i + 1] - rebalanced[i] for i in range(len(scenes))]
    assert durs[0] == pytest.approx(2.15, abs=1e-3)
    assert all(d <= 7.40 + 1e-4 for d in durs)


def test_fix_a_stage1_fail_fast_raises_with_offending_scene_ids() -> None:
    """validate_stage1_scene_durations must fail fast in Stage 1 naming every offending scene_id."""
    scenes = [
        {"scene_id": "S42", "duration_s": 2.15},
        {"scene_id": "S43", "duration_s": 7.625},
        {"scene_id": "S58", "duration_s": 7.81},
    ]
    with pytest.raises(RuntimeError) as exc_info:
        validate_stage1_scene_durations(scenes)
    msg = str(exc_info.value)
    assert "ERR_SCENE_DURATION_EXCEEDED" in msg
    assert "S43=7.62s" in msg or "S43=7.63s" in msg
    assert "S58=7.81s" in msg

    # Passing case
    validate_stage1_scene_durations([{"scene_id": "S42", "duration_s": 2.15}, {"scene_id": "S43", "duration_s": 7.40}])


def test_fix_a_qc_gate_reports_offending_scene_ids(tmp_path: Path) -> None:
    """evaluate_post_render_quality must include offending scene_id(s) in max_scene_duration_s violation."""
    dummy_mp4 = tmp_path / "out.mp4"
    dummy_mp4.write_bytes(b"\x00" * 1024)
    manifest = {
        "episode_meta": {"target_resolution": [1920, 1080]},
        "policy_firewall": {"max_static_hold_s": 1.0},
        "chunks": [
            {
                "scenes": [
                    {"scene_id": "S42", "duration_s": 2.15, "transition_out": {"type": "hard_cut"}},
                    {"scene_id": "S43", "duration_s": 7.625, "transition_out": {"type": "hard_cut"}},
                ]
            }
        ],
    }
    report = evaluate_post_render_quality(
        manifest=manifest,
        video_path=dummy_mp4,
        video_duration_s=9.775,
        max_hold_ceiling_s=7.50,
    )
    assert report.passed is False
    assert any("max_scene_duration_s=7.62s > 7.50s" in v and "S43" in v for v in report.violations)


# ---------------------------------------------------------------------------
# Fix B: Dedicated Aerodynamic Flight Presets (No Ship-Bobbing on Planes)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("preset", ["jet_cruise", "aircraft_glide"])
def test_fix_b_aerodynamic_flight_presets_linear_smooth_and_no_ship_bobbing(preset: str) -> None:
    """jet_cruise and aircraft_glide must move linearly on_1s with facing_dir and ZERO ship-like heave/pitch."""
    assert preset in R12_PHYSICS_ALLOWLIST["AERIAL_FREE"]
    assert preset in DIRECTIONAL_PRESETS

    dt = 5.0
    cam_opposing = CameraState(zoom=1.05, pan_x_px=-120.0, pan_y_px=0.0)
    samples = [
        compute_parallax_layer_transform(
            cam_opposing,
            0.95,
            preset,
            i / 30.0,
            1920.0,
            1080.0,
            is_bg=False,
            seed=7,
            u=(i / 30.0) / dt,
            dt=dt,
            facing_dir="right",
            travel_dir="right",
        )
        for i in range(0, 151)
    ]

    # Smooth on_1s interpolation every frame (no stepped freeze)
    assert samples[0][0] != samples[1][0] and samples[1][0] != samples[2][0]

    # Net rightward travel aligned with facing_dir="right" despite opposing camera pan
    net_dx = samples[-1][0] - samples[0][0]
    assert net_dx >= 130.0, f"{preset} expected strong rightward travel >= 130px, got {net_dx:.2f}px"

    # Strict aerodynamic stability bounds: <= 1.5 px vertical micro-trim, <= 0.2 deg roll (0.0 for jet_cruise)
    max_abs_dy = max(abs(s[1]) for s in samples)
    max_abs_ang = max(abs(s[3]) for s in samples)
    assert max_abs_dy <= 1.5 + 1e-6, f"{preset} vertical oscillation too large: {max_abs_dy:.3f}px"
    if preset == "jet_cruise":
        assert max_abs_ang == pytest.approx(0.0, abs=1e-9), f"jet_cruise must have 0 deg roll, got {max_abs_ang}"
    else:
        assert max_abs_ang <= 0.2 + 1e-6, f"aircraft_glide roll exceeded 0.2 deg: {max_abs_ang:.3f}"


def test_fix_b_facing_mirror_and_float_air_refined() -> None:
    """jet_cruise/aircraft_glide mirror when facing opposes travel, and float_air has zero heavy ship rocking."""
    sign, mirror = resolve_layer_facing_motion("jet_cruise", facing_dir="left", travel_dir="right", flippable=True)
    assert sign == 1.0 and mirror is True
    sign2, mirror2 = resolve_layer_facing_motion("aircraft_glide", facing_dir="right", travel_dir="left", flippable=True)
    assert sign2 == -1.0 and mirror2 is True

    cam = CameraState(zoom=1.0, pan_x_px=0.0, pan_y_px=0.0)
    float_samples = [
        compute_parallax_layer_transform(cam, 0.9, "float_air", i / 30.0, 1920.0, 1080.0, seed=11, u=i / 150.0, dt=5.0)
        for i in range(151)
    ]
    assert float_samples[0] != float_samples[1] and float_samples[1] != float_samples[2]
    assert max(abs(s[1]) for s in float_samples) <= 5.0
    assert max(abs(s[3]) for s in float_samples) <= 0.4


def test_fix_b_r12_accepts_jet_cruise_and_aircraft_glide() -> None:
    """R-12 validator must pass AERIAL_FREE layers using jet_cruise and aircraft_glide."""
    spec = {
        "chapters": [
            {
                "chapter_id": "ch_01",
                "title": "Flight",
                "scenes": [
                    {
                        "scene_id": "S09",
                        "movers": ["jet_fg"],
                        "parallax_layers": [
                            {
                                "layer_id": "bg",
                                "role": "bg",
                                "image_ref": "builtin://bg.png",
                                "depth_z": 0.24,
                                "physics_class": "GROUNDED_STATIC",
                                "motion_preset": "none",
                            },
                            {
                                "layer_id": "jet_fg",
                                "role": "subject",
                                "image_ref": "builtin://sr71.png",
                                "depth_z": 0.95,
                                "physics_class": "AERIAL_FREE",
                                "motion_preset": "jet_cruise",
                                "facing_dir": "right",
                                "travel_dir": "right",
                            },
                        ],
                    }
                ],
            }
        ]
    }
    report = validate_r12_and_limited_animation(spec)
    assert report.passed is True, f"Unexpected R-12 violations: {report.violations}"


# ---------------------------------------------------------------------------
# Fix C: Theme-Adaptive & Custom-Art Chapter Cards
# ---------------------------------------------------------------------------


def test_fix_c_theme_resolution_auto_infers_from_pillar_and_honors_overrides() -> None:
    """resolve_chapter_card_theme must auto-infer from pillar and honor scene/episode overrides."""
    assert resolve_chapter_card_theme({}, {"pillar": "R2_hidden_engineering"}) == "engineering_blueprint"
    assert resolve_chapter_card_theme({}, {"pillar": "R1_body_brain_paradoxes"}) == "scientific_editorial"
    assert resolve_chapter_card_theme({}, {"pillar": "R3_historical_underdogs"}) == "historical_parchment"
    assert (
        resolve_chapter_card_theme(
            {"chapter_card_theme": "aerospace_classified"},
            {"pillar": "R2_hidden_engineering"},
        )
        == "aerospace_classified"
    )
    assert (
        resolve_chapter_card_theme({}, {"pillar": "R3_historical", "chapter_card_theme": "aerospace_classified"})
        == "aerospace_classified"
    )


def test_fix_c_render_chapter_card_themes_and_custom_art_compositing() -> None:
    """Each chapter card theme must render distinct visuals and cleanly composite custom chapter art."""
    w, h = 640, 360
    rendered: dict[str, np.ndarray] = {}
    for theme in ("historical_parchment", "engineering_blueprint", "aerospace_classified", "scientific_editorial"):
        c = create_canvas(w, h, backend="auto")
        c.clear((246, 240, 228, 255))
        render_chapter_card(c, 0.5, "CHAPTER 01", "BUILT TO LEAK", theme=theme)
        rendered[theme] = c.to_numpy_rgba().copy()

    # Themes must produce visually distinct pixels (e.g. blueprint & aerospace != parchment)
    assert float(np.mean(np.abs(rendered["engineering_blueprint"].astype(float) - rendered["historical_parchment"].astype(float)))) > 2.0
    assert float(np.mean(np.abs(rendered["aerospace_classified"].astype(float) - rendered["historical_parchment"].astype(float)))) > 40.0

    # Custom chapter art compositing: bright teal illustration must be clearly visible in outer frame
    custom_art = np.full((h, w, 4), (20, 180, 195, 255), dtype=np.uint8)
    c_art = create_canvas(w, h, backend="auto")
    c_art.clear((246, 240, 228, 255))
    render_chapter_card(c_art, 0.5, "CHAPTER 02", "FUEL THAT WON'T BURN", theme="engineering_blueprint", chapter_art_rgba=custom_art)
    art_frame = c_art.to_numpy_rgba()
    # Corner pixel (outside center typography panel) should reflect the teal custom art rather than parchment
    corner_rgb = art_frame[12, 12, :3]
    assert int(corner_rgb[2]) > int(corner_rgb[0]) + 40, f"Expected teal custom art in frame, got RGB={corner_rgb}"


# ---------------------------------------------------------------------------
# Fix D: Conservative Documentary Camera Zoom & Focus Bounds
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("preset", ["slow_zoom_in", "slow_zoom_out", "gentle_pan_left", "gentle_pan_right", "emphasis_punch_in"])
def test_fix_d_camera_zoom_caps_standard_and_restricted_layouts(preset: str) -> None:
    """Standard layouts cap <= 1.07x; diagrams/blueprints/split-screen/callout layouts cap <= 1.03x."""
    sc_std = {"camera_preset": preset, "layout_archetype": "host_3a_editorial"}
    sc_diag = {"camera_preset": preset, "layout_archetype": "annotated_blueprint"}
    sc_split = {"camera_preset": preset, "layout_archetype": "split_screen_comparison"}
    sc_callout = {
        "camera_preset": preset,
        "layout_archetype": "host_3a_editorial",
        "burn_in_callout": {"enabled": True, "text": "Mach 3.2"},
    }
    sc_override = {"camera_preset": preset, "layout_archetype": "annotated_blueprint", "zoom_max": 1.12}

    assert resolve_camera_zoom_cap(sc_std) == pytest.approx(DEFAULT_DOC_ZOOM_CAP)
    assert resolve_camera_zoom_cap(sc_diag) == pytest.approx(RESTRICTED_LAYOUT_ZOOM_CAP)
    assert resolve_camera_zoom_cap(sc_split) == pytest.approx(RESTRICTED_LAYOUT_ZOOM_CAP)
    assert resolve_camera_zoom_cap(sc_callout) == pytest.approx(RESTRICTED_LAYOUT_ZOOM_CAP)
    assert resolve_camera_zoom_cap(sc_override) == pytest.approx(1.12)

    for u in np.linspace(0.0, 1.0, 11):
        z_std, _, _ = _eval_cinematic_camera(float(u), 5.0, sc_std, 1, 1920.0, 1080.0)
        z_diag, _, _ = _eval_cinematic_camera(float(u), 5.0, sc_diag, 1, 1920.0, 1080.0)
        z_split, _, _ = _eval_cinematic_camera(float(u), 5.0, sc_split, 1, 1920.0, 1080.0)
        z_call, _, _ = _eval_cinematic_camera(float(u), 5.0, sc_callout, 1, 1920.0, 1080.0)
        assert z_std <= DEFAULT_DOC_ZOOM_CAP + 1e-6
        assert z_diag <= RESTRICTED_LAYOUT_ZOOM_CAP + 1e-6
        assert z_split <= RESTRICTED_LAYOUT_ZOOM_CAP + 1e-6
        assert z_call <= RESTRICTED_LAYOUT_ZOOM_CAP + 1e-6

    # Legacy eval_ken_burns_drift also caps zoom_end to 1.07 by default
    kb = eval_ken_burns_drift(1.0, 5.0, {"zoom_start": 1.0, "zoom_end": 1.25}, seed=1)
    assert kb["zoom"] <= DEFAULT_DOC_ZOOM_CAP + 1e-6


def test_fix_d_camera_focus_targets_declared_subject_with_zero_black_borders() -> None:
    """camera_focus: [fx, fy] must pivot zoom toward the focal point while keeping zero black borders."""
    assert resolve_camera_focus({}) == (0.5, 0.5)
    assert resolve_camera_focus({"camera_focus": [0.2, 0.8]}) == (0.2, 0.8)

    w, h = 640, 360
    # Create an asymmetric textured background with distinct quadrants
    bg = np.full((h, w, 4), (240, 232, 218, 255), dtype=np.uint8)
    bg[: h // 2, : w // 2, :] = (200, 60, 60, 255)  # top-left red
    bg[h // 2 :, w // 2 :, :] = (40, 80, 210, 255)  # bottom-right blue

    rgba_cache = {"mem://bg": bg}
    paper_tex = np.full((h, w, 4), (246, 240, 228, 255), dtype=np.uint8)
    registry = EffectRegistry()
    parallax = ParallaxStack(overscan_scale=1.12)

    def _render_with_focus(focus: list[float]) -> np.ndarray:
        scene = {
            "scene_id": "S_FOCUS",
            "layout_archetype": "host_3a_editorial",
            "duration_s": 5.0,
            "camera_preset": "slow_zoom_in",
            "camera_focus": focus,
            "parallax_layers": [
                {
                    "layer_id": "bg",
                    "role": "bg",
                    "image_ref": "mem://bg",
                    "depth_z": 0.24,
                    "physics_class": "GROUNDED_STATIC",
                    "motion_preset": "none",
                }
            ],
            "effects": [],
            "props": [],
            "characters": [],
        }
        c = create_canvas(w, h, backend="auto")
        _render_scene_frame(c, scene, 1.0, 5.0, 1, paper_tex, registry, parallax, rgba_cache=rgba_cache, host_3a_rig=None)
        return c.to_numpy_rgba().copy()

    fr_tl = _render_with_focus([0.15, 0.15])
    fr_br = _render_with_focus([0.85, 0.85])

    # Focusing on top-left vs bottom-right must produce clearly different framing
    assert float(np.mean(np.abs(fr_tl.astype(float) - fr_br.astype(float)))) > 8.0
    # Zero black/transparent borders on all 4 edges
    for fr in (fr_tl, fr_br):
        for edge in (fr[0, :, :3], fr[-1, :, :3], fr[:, 0, :3], fr[:, -1, :3]):
            assert int(edge.max()) > 50, "Border must not be black"

    # Also verify ParallaxStack.render honors camera.focus_x / focus_y directly
    stack = ParallaxStack(overscan_scale=1.12)
    c1, c2 = create_canvas(320, 180, backend="auto"), create_canvas(320, 180, backend="auto")
    plane = ParallaxPlane("bg_paper", lambda cv, _u: cv.draw_rect(100, 50, 120, 80, fill=(30, 140, 60, 255)))
    stack.render(c1, CameraState(zoom=1.07, focus_x=0.15, focus_y=0.15), [plane], u=1.0)
    stack.render(c2, CameraState(zoom=1.07, focus_x=0.85, focus_y=0.85), [plane], u=1.0)
    assert not np.array_equal(c1.to_numpy_rgba(), c2.to_numpy_rgba())


def test_v535_schema_accepts_new_fields_and_presets() -> None:
    """job_spec.schema.json must accept chapter_card_theme, chapter_art_ref, camera_focus, zoom_max, jet_cruise, aircraft_glide."""
    sample_path = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "sample_job_spec.json"
    spec = json.loads(sample_path.read_text(encoding="utf-8"))
    spec["episode_meta"]["chapter_card_theme"] = "engineering_blueprint"
    sc0 = spec["chapters"][0]["scenes"][0]
    sc0["chapter_card_theme"] = "aerospace_classified"
    sc0["chapter_art_ref"] = "drive://fake_chapter_art_id"
    sc0["camera_focus"] = [0.35, 0.45]
    sc0["zoom_max"] = 1.06
    sc0["parallax_layers"] = [
        {
            "layer_id": "jet_1",
            "role": "subject",
            "image_ref": "drive://fake_jet_id",
            "depth_z": 0.95,
            "physics_class": "AERIAL_FREE",
            "motion_preset": "jet_cruise",
            "facing_dir": "right",
            "travel_dir": "right",
        },
        {
            "layer_id": "glider_2",
            "role": "mid",
            "image_ref": "drive://fake_glider_id",
            "depth_z": 0.75,
            "physics_class": "AERIAL_FREE",
            "motion_preset": "aircraft_glide",
            "facing_dir": "left",
            "travel_dir": "left",
        },
    ]
    validate_job_spec(spec)
