"""Regression tests for R-12 Physics & Default-Static Limited Animation enforcement (Constitution v2.2.0)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from engine.effects.registry import EffectRegistry
from engine.pipeline.render_chunk import (
    _render_scene_frame,
    compute_parallax_layer_transform,
    resolve_layer_facing_motion,
    resolve_layer_motion_preset,
)
from engine.pipeline.stitch_and_deliver import _collect_resolved_layer_presets
from engine.policy.firewall import PolicyFirewallError, run_policy_firewall
from engine.policy.r12_physics import validate_r12_and_limited_animation
from engine.render.backend import create_canvas
from engine.scene.primitives import CameraState, ParallaxStack
from engine.validate_spec import SpecValidationError, validate_job_spec

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
SAMPLE_SPEC_PATH = FIXTURES_DIR / "sample_job_spec.json"

_FILLER_LAYOUTS = (
    "full_bleed_diagram",
    "split_screen_comparison",
    "counter_callout_focus",
    "timeline_scroll_editorial",
    "map_route_canvas",
    "chapter_card_editorial",
)


def _load_base_spec() -> dict[str, Any]:
    with SAMPLE_SPEC_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _make_filler_scenes(base_scene: dict[str, Any], count: int = 6) -> list[dict[str, Any]]:
    """Build valid filler scenes with distinct layouts and continuous motion for policy firewall checks."""
    fillers: list[dict[str, Any]] = []
    for idx in range(count):
        sc = copy.deepcopy(base_scene)
        sc["scene_id"] = f"s_filler_{idx + 1:02d}"
        sc["layout_archetype"] = _FILLER_LAYOUTS[idx % len(_FILLER_LAYOUTS)]
        sc["duration_s"] = 4.0
        sc["effects"] = [
            {
                "effect_id": "fx_cam_ken_burns_drift",
                "start_s": 0.0,
                "duration_s": 4.0,
                "intensity": "subtle",
                "params": {"zoom_start": 1.0, "zoom_end": 1.04},
            }
        ]
        fillers.append(sc)
    return fillers


def _build_spec_with_hero_scene(hero_scene: dict[str, Any]) -> dict[str, Any]:
    """Wrap a hero scene inside a schema-valid and policy-firewall-clean job spec."""
    spec = _load_base_spec()
    base_scene = spec["chapters"][0]["scenes"][0]
    merged_hero = copy.deepcopy(base_scene)
    merged_hero.update(hero_scene)
    if "effects" not in hero_scene:
        merged_hero["effects"] = [
            {
                "effect_id": "fx_cam_ken_burns_drift",
                "start_s": 0.0,
                "duration_s": float(merged_hero.get("duration_s", 4.2)),
                "intensity": "subtle",
                "params": {"zoom_start": 1.0, "zoom_end": 1.04},
            }
        ]
    fillers = _make_filler_scenes(base_scene, count=6)
    # Ensure zero back-to-back layout repeats between hero and first filler
    if fillers[0]["layout_archetype"] == merged_hero["layout_archetype"]:
        fillers.append(fillers.pop(0))
    spec["chapters"][0]["scenes"] = [merged_hero, *fillers]
    return spec


# ---------------------------------------------------------------------------
# Test 1: Clock Tower GROUNDED_STATIC & Default-Static movers
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("illegal_preset", ["float_air", "pendulum_sway"])
def test_clock_tower_grounded_static_rejects_illegal_motion(illegal_preset: str) -> None:
    hero_scene = {
        "scene_id": "s02_clock_tower_r4_005",
        "layout_archetype": "host_3a_editorial_inset",
        "duration_s": 5.0,
        "ground_depth_z": 0.50,
        "movers": ["clock_hands_cel"],
        "parallax_layers": [
            {
                "id": "clock_tower_plate",
                "asset_ref": "drive://assets/r4_005/clock_tower.png",
                "depth_z": 0.50,
                "physics_class": "GROUNDED_STATIC",
                "motion_preset": illegal_preset,
            },
            {
                "id": "clock_hands_cel",
                "depth_z": 0.52,
                "physics_class": "ROTARY_MECHANICAL",
                "motion_preset": "none",
                "cel_sequence": {
                    "frames_refs": [
                        "drive://assets/r4_005/clock_hands_f1.png",
                        "drive://assets/r4_005/clock_hands_f2.png",
                    ],
                    "cel_cadence": "on_3s",
                    "loop_mode": "loop",
                },
            },
        ],
    }
    spec = _build_spec_with_hero_scene(hero_scene)

    with pytest.raises(SpecValidationError) as spec_exc:
        validate_job_spec(spec)
    err_text = " ".join(e["message"] for e in spec_exc.value.errors)
    assert "ERR_R12_PHYSICS_VIOLATION" in err_text
    assert "ERR_R12_NON_MOVER_MOTION" in err_text

    with pytest.raises(PolicyFirewallError) as fw_exc:
        run_policy_firewall(spec, raise_on_fail=True)
    fw_text = " ".join(fw_exc.value.violations)
    assert "ERR_R12_PHYSICS_VIOLATION" in fw_text
    assert "ERR_R12_NON_MOVER_MOTION" in fw_text


def test_clock_tower_static_with_cel_hands_passes_cleanly() -> None:
    hero_scene = {
        "scene_id": "s02_clock_tower_r4_005_valid",
        "layout_archetype": "host_3a_editorial_inset",
        "duration_s": 5.0,
        "ground_depth_z": 0.50,
        "movers": ["clock_hands_cel"],
        "parallax_layers": [
            {
                "id": "clock_tower_plate",
                "asset_ref": "drive://assets/r4_005/clock_tower.png",
                "depth_z": 0.50,
                "physics_class": "GROUNDED_STATIC",
                "motion_preset": "none",
            },
            {
                "id": "clock_hands_cel",
                "depth_z": 0.52,
                "physics_class": "ROTARY_MECHANICAL",
                "motion_preset": "none",
                "cel_sequence": {
                    "frames_refs": [
                        "drive://assets/r4_005/clock_hands_f1.png",
                        "drive://assets/r4_005/clock_hands_f2.png",
                    ],
                    "cel_cadence": "on_3s",
                    "loop_mode": "loop",
                },
            },
        ],
    }
    spec = _build_spec_with_hero_scene(hero_scene)

    assert validate_job_spec(spec) == []
    fw_report = run_policy_firewall(spec, raise_on_fail=True)
    assert fw_report.passed is True
    assert fw_report.r12_physics_pass is True

    by_id = {row["layer_id"]: row for row in fw_report.resolved_layer_presets}
    assert by_id["clock_tower_plate"]["resolved_preset"] == "none"
    assert by_id["clock_tower_plate"]["limited_animation_mode"] == "default_static"
    assert by_id["clock_hands_cel"]["in_movers"] is True
    assert by_id["clock_hands_cel"]["limited_animation_mode"] == "cel_sequence"


# ---------------------------------------------------------------------------
# Test 2: Chapter Card Non-Blank Text with bg_image_ref
# ---------------------------------------------------------------------------
def test_chapter_card_renders_typography_over_bg_image(tmp_path: Path) -> None:
    w, h = 1280, 720
    # Create a real temporary warm-parchment PNG on disk and load it into rgba_cache
    bg_path = tmp_path / "chapter_bg_parchment.png"
    parchment_bgra = np.zeros((h, w, 4), dtype=np.uint8)
    # Warm parchment #F4EFE6 -> BGR = (230, 239, 244), alpha = 255
    parchment_bgra[:, :] = (230, 239, 244, 255)
    assert cv2.imwrite(str(bg_path), parchment_bgra)

    loaded_bgra = cv2.imread(str(bg_path), cv2.IMREAD_UNCHANGED)
    assert loaded_bgra is not None
    loaded_rgba = cv2.cvtColor(loaded_bgra, cv2.COLOR_BGRA2RGBA)

    paper_tex = loaded_rgba.copy()
    bg_ref = str(bg_path)
    scene = {
        "scene_id": "s_ch01_card",
        "layout_archetype": "chapter_card_editorial",
        "duration_s": 3.5,
        "bg_image_ref": bg_ref,
        "visual_data": {
            "chapter_num": "CHAPTER 1",
            "title": "The Invisible Wall",
        },
        "effects": [],
        "props": [],
        "characters": [],
    }

    canvas = create_canvas(w, h, backend="auto")
    _render_scene_frame(
        canvas=canvas,
        scene=scene,
        u=0.5,
        dt=3.5,
        seed=42,
        paper_tex=paper_tex,
        registry=EffectRegistry(),
        parallax=ParallaxStack(overscan_scale=1.10),
        rgba_cache={bg_ref: loaded_rgba},
        host_3a_rig=None,
    )
    frame_rgba = canvas.to_numpy_rgba()
    assert frame_rgba.shape == (h, w, 4)

    # Inspect the central title band (y in 32%..68%, x in 15%..85%)
    band = frame_rgba[int(h * 0.32) : int(h * 0.68), int(w * 0.15) : int(w * 0.85), :3]
    r = band[:, :, 0].astype(np.int16)
    g = band[:, :, 1].astype(np.int16)
    b = band[:, :, 2].astype(np.int16)

    # Dark ink typography pixels (low RGB luminance relative to parchment ~240)
    dark_ink_mask = (r < 95) & (g < 95) & (b < 95)
    # Crimson badge/rule pixels (red channel strongly exceeds green & blue)
    crimson_mask = (r > 130) & ((r - g) > 55) & ((r - b) > 55)

    assert int(dark_ink_mask.sum()) > 500, (
        f"Expected dark-ink chapter title pixels in central band, got {int(dark_ink_mask.sum())}"
    )
    assert int(crimson_mask.sum()) > 100, (
        f"Expected crimson chapter badge/rule pixels in central band, got {int(crimson_mask.sum())}"
    )


# ---------------------------------------------------------------------------
# Test 3: Ship facing_dir Direction & Mirroring
# ---------------------------------------------------------------------------
def test_ship_facing_dir_left_moves_right_to_left_without_sail_left() -> None:
    cam = CameraState(zoom=1.0, pan_x_px=0.0, pan_y_px=0.0)
    dx_start, _, _, _ = compute_parallax_layer_transform(
        cam,
        depth_z=0.75,
        motion_preset="sail_forward",
        t_s=0.0,
        canvas_w=1920.0,
        canvas_h=1080.0,
        u=0.0,
        dt=4.0,
        facing_dir="left",
    )
    dx_end, _, _, _ = compute_parallax_layer_transform(
        cam,
        depth_z=0.75,
        motion_preset="sail_forward",
        t_s=4.0,
        canvas_w=1920.0,
        canvas_h=1080.0,
        u=1.0,
        dt=4.0,
        facing_dir="left",
    )
    assert dx_end < dx_start, f"Expected right-to-left motion (dx_end < dx_start), got {dx_start} -> {dx_end}"

    dir_sign, mirror_x = resolve_layer_facing_motion("sail_forward", facing_dir="left")
    assert dir_sign == -1.0
    assert mirror_x is False

    spec = _build_spec_with_hero_scene(
        {
            "scene_id": "s_ship_left",
            "movers": ["ship_sprite"],
            "parallax_layers": [
                {
                    "id": "ship_sprite",
                    "asset_ref": "drive://assets/ship.png",
                    "depth_z": 0.75,
                    "physics_class": "FLUID_BUOYANT",
                    "motion_preset": "sail_forward",
                    "facing_dir": "left",
                }
            ],
        }
    )
    assert validate_job_spec(spec) == []
    report = validate_r12_and_limited_animation(spec)
    assert report.passed is True
    assert report.resolved_layer_presets[0]["effective_travel_dir"] == "left"
    assert report.resolved_layer_presets[0]["auto_mirrored"] is False


def test_ship_facing_left_travel_right_flippable_auto_mirrors() -> None:
    spec = _build_spec_with_hero_scene(
        {
            "scene_id": "s_ship_auto_mirror",
            "movers": ["ship_sprite"],
            "parallax_layers": [
                {
                    "id": "ship_sprite",
                    "asset_ref": "drive://assets/ship.png",
                    "depth_z": 0.75,
                    "physics_class": "FLUID_BUOYANT",
                    "motion_preset": "sail_forward",
                    "facing_dir": "left",
                    "travel_dir": "right",
                    "flippable": True,
                }
            ],
        }
    )
    assert validate_job_spec(spec) == []

    report = validate_r12_and_limited_animation(spec)
    assert report.passed is True
    layer_info = report.resolved_layer_presets[0]
    assert layer_info["auto_mirrored"] is True
    assert layer_info["effective_travel_dir"] == "right"

    dir_sign, mirror_sprite_x = resolve_layer_facing_motion(
        "sail_forward",
        facing_dir="left",
        travel_dir="right",
        flippable=True,
        reverse_motion=False,
    )
    assert dir_sign == 1.0
    assert mirror_sprite_x is True


def test_ship_facing_conflict_hard_fails_when_not_flippable() -> None:
    spec = _build_spec_with_hero_scene(
        {
            "scene_id": "s_ship_conflict",
            "movers": ["ship_sprite"],
            "parallax_layers": [
                {
                    "id": "ship_sprite",
                    "asset_ref": "drive://assets/ship.png",
                    "depth_z": 0.75,
                    "physics_class": "FLUID_BUOYANT",
                    "motion_preset": "sail_forward",
                    "facing_dir": "left",
                    "travel_dir": "right",
                    "flippable": False,
                    "reverse_motion": False,
                }
            ],
        }
    )
    with pytest.raises(SpecValidationError) as exc_info:
        validate_job_spec(spec)
    err_text = " ".join(e["message"] for e in exc_info.value.errors)
    assert "ERR_R12_FACING_CONFLICT" in err_text


# ---------------------------------------------------------------------------
# Test 4: single_plate Ladder vs camera_only
# ---------------------------------------------------------------------------
def test_single_plate_with_movers_fails_and_camera_only_passes() -> None:
    bad_spec = _build_spec_with_hero_scene(
        {
            "scene_id": "s_single_plate_bad",
            "bg_image_ref": "drive://assets/single_plate_bg.png",
            "movers": ["foreground_ship"],
        }
    )
    with pytest.raises(SpecValidationError) as exc_info:
        validate_job_spec(bad_spec)
    err_text = " ".join(e["message"] for e in exc_info.value.errors)
    assert "ERR_R12_SINGLE_PLATE_NEEDS_LAYERS" in err_text

    good_single_plate_spec = _build_spec_with_hero_scene(
        {
            "scene_id": "s_single_plate_cam_only",
            "bg_image_ref": "drive://assets/single_plate_bg.png",
            "camera_only": True,
            "movers": [],
        }
    )
    assert validate_job_spec(good_single_plate_spec) == []
    fw_report = run_policy_firewall(good_single_plate_spec, raise_on_fail=True)
    assert fw_report.passed is True

    # Also verify camera_only resolves all parallax layers to "none" in both validator and renderer
    cam_only_layered_spec = _build_spec_with_hero_scene(
        {
            "scene_id": "s_cam_only_layers",
            "camera_only": True,
            "movers": [],
            "parallax_layers": [
                {
                    "id": "sky_bg",
                    "asset_ref": "drive://assets/sky.png",
                    "depth_z": 0.2,
                    "physics_class": "GROUNDED_STATIC",
                    "motion_preset": "none",
                },
                {
                    "id": "building_mid",
                    "asset_ref": "drive://assets/building.png",
                    "depth_z": 0.5,
                    "physics_class": "GROUNDED_STATIC",
                    "motion_preset": "none",
                },
            ],
        }
    )
    assert validate_job_spec(cam_only_layered_spec) == []
    r12_report = validate_r12_and_limited_animation(cam_only_layered_spec)
    assert r12_report.passed is True
    assert all(row["resolved_preset"] == "none" for row in r12_report.resolved_layer_presets)
    assert all(row["limited_animation_mode"] == "camera_only" for row in r12_report.resolved_layer_presets)

    # Render-time guard forces "none" even if a layer requests a non-static preset under camera_only
    assert resolve_layer_motion_preset({"camera_only": True}, {"motion_preset": "float_air"}) == "none"


# ---------------------------------------------------------------------------
# Test 5: Horizon-Contact Lock
# ---------------------------------------------------------------------------
def test_horizon_contact_lock_rejects_drift_and_allows_tolerance() -> None:
    bad_spec = _build_spec_with_hero_scene(
        {
            "scene_id": "s_horizon_drift",
            "ground_depth_z": 0.50,
            "movers": [],
            "parallax_layers": [
                {
                    "id": "stone_arch",
                    "asset_ref": "drive://assets/arch.png",
                    "depth_z": 0.80,
                    "physics_class": "GROUNDED_STATIC",
                    "motion_preset": "none",
                }
            ],
        }
    )
    with pytest.raises(SpecValidationError) as exc_info:
        validate_job_spec(bad_spec)
    err_text = " ".join(e["message"] for e in exc_info.value.errors)
    assert "ERR_R12_HORIZON_CONTACT" in err_text

    good_spec = _build_spec_with_hero_scene(
        {
            "scene_id": "s_horizon_locked",
            "ground_depth_z": 0.50,
            "movers": [],
            "parallax_layers": [
                {
                    "id": "stone_arch",
                    "asset_ref": "drive://assets/arch.png",
                    "depth_z": 0.51,
                    "physics_class": "GROUNDED_STATIC",
                    "motion_preset": "none",
                }
            ],
        }
    )
    assert validate_job_spec(good_spec) == []
    assert validate_r12_and_limited_animation(good_spec).passed is True


# ---------------------------------------------------------------------------
# Test 6: QA Resolved-Presets Audit in stitch_and_deliver.py
# ---------------------------------------------------------------------------
def test_qa_collect_resolved_layer_presets_valid_and_invalid_scenes() -> None:
    manifest = {
        "chunks": [
            {
                "scenes": [
                    {
                        "scene_id": "s01_r4_005_valid",
                        "movers": ["ship_hull"],
                        "parallax_layers": [
                            {
                                "id": "clock_tower",
                                "image_ref": "drive://assets/clock_tower.png",
                                "physics_class": "GROUNDED_STATIC",
                                "motion_preset": "none",
                            },
                            {
                                "id": "ship_hull",
                                "image_ref": "drive://assets/ship_hull.png",
                                "physics_class": "FLUID_BUOYANT",
                                "motion_preset": "sail_forward",
                                "facing_dir": "left",
                            },
                        ],
                    },
                    {
                        "scene_id": "s02_r4_005_invalid",
                        "movers": ["clock_tower_bad"],
                        "parallax_layers": [
                            {
                                "id": "clock_tower_bad",
                                "image_ref": "drive://assets/clock_tower.png",
                                "physics_class": "GROUNDED_STATIC",
                                "motion_preset": "float_air",
                            }
                        ],
                    },
                ]
            }
        ]
    }

    resolved = _collect_resolved_layer_presets(manifest)
    assert len(resolved) == 3

    by_key = {(row["scene_id"], row["layer_id"]): row for row in resolved}

    valid_tower = by_key[("s01_r4_005_valid", "clock_tower")]
    assert valid_tower["requested_motion_preset"] == "none"
    assert valid_tower["resolved_motion_preset"] == "none"
    assert valid_tower["physics_class"] == "GROUNDED_STATIC"
    assert valid_tower["in_movers"] is False
    assert valid_tower["qa_violation"] is None

    valid_ship = by_key[("s01_r4_005_valid", "ship_hull")]
    assert valid_ship["requested_motion_preset"] == "sail_forward"
    assert valid_ship["resolved_motion_preset"] == "sail_forward"
    assert valid_ship["physics_class"] == "FLUID_BUOYANT"
    assert valid_ship["facing_dir"] == "left"
    assert valid_ship["in_movers"] is True
    assert valid_ship["auto_mirrored"] is False
    assert valid_ship["qa_violation"] is None

    invalid_tower = by_key[("s02_r4_005_invalid", "clock_tower_bad")]
    assert invalid_tower["requested_motion_preset"] == "float_air"
    assert invalid_tower["resolved_motion_preset"] == "none"
    assert invalid_tower["physics_class"] == "GROUNDED_STATIC"
    assert invalid_tower["qa_violation"] is not None
    assert "GROUNDED_STATIC" in invalid_tower["qa_violation"]
    assert "float_air" in invalid_tower["qa_violation"]
