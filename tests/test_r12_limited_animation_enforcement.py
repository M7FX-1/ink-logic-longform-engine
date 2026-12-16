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
    CEL_CADENCE_HOLDS,
    _eval_cinematic_camera,
    _render_scene_frame,
    compute_parallax_layer_transform,
    resolve_cel_sequence_frame,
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


# ---------------------------------------------------------------------------
# Test 7: S06 Chapter Card over v5 parallax_layers (asset_ref + image_ref, role="bg", no depth_plane)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("callout_z_order", ["above_all", "behind_foreground"])
def test_s06_chapter_card_v5_parallax_renders_ink_and_crimson(callout_z_order: str) -> None:
    w, h = 1280, 720
    parchment_rgba = np.full((h, w, 4), (244, 239, 230, 255), dtype=np.uint8)
    bg_ref = "drive://s06_chapter_bg_v5"
    scene = {
        "scene_id": "S06",
        "layout_archetype": "chapter_card_editorial",
        "duration_s": 2.15,
        "camera_preset": "slow_zoom_in",
        "callout_z_order": callout_z_order,
        "bg_image_ref": bg_ref,
        "movers": [],
        "visual_data": {
            "chapter_num": "CHAPTER 01",
            "title": "THE INVISIBLE WALL",
        },
        "parallax_layers": [
            {
                "layer_id": "S06_layer_0_bg",
                "asset_ref": bg_ref,
                "image_ref": bg_ref,
                "role": "bg",
                "depth_z": 0.24,
                "motion_preset": "none",
                "physics_class": "GROUNDED_STATIC",
            }
        ],
        "effects": [],
        "props": [],
        "characters": [],
    }

    canvas = create_canvas(w, h, backend="auto")
    _render_scene_frame(
        canvas=canvas,
        scene=scene,
        u=0.5,
        dt=2.15,
        seed=42,
        paper_tex=parchment_rgba.copy(),
        registry=EffectRegistry(),
        parallax=ParallaxStack(overscan_scale=1.12),
        rgba_cache={bg_ref: parchment_rgba},
        host_3a_rig=None,
    )
    frame_rgba = canvas.to_numpy_rgba()
    band = frame_rgba[int(h * 0.32) : int(h * 0.68), int(w * 0.15) : int(w * 0.85), :3]
    r = band[:, :, 0].astype(np.int16)
    g = band[:, :, 1].astype(np.int16)
    b = band[:, :, 2].astype(np.int16)

    dark_ink_px = int(((r < 95) & (g < 95) & (b < 95)).sum())
    crimson_px = int(((r > 130) & ((r - g) > 55) & ((r - b) > 55)).sum())

    assert dark_ink_px > 500, f"[{callout_z_order}] Expected dark ink typography pixels, got {dark_ink_px}"
    assert crimson_px > 100, f"[{callout_z_order}] Expected crimson chapter badge/rule pixels, got {crimson_px}"


# ---------------------------------------------------------------------------
# Test 8: S11 Ground-Lock (0.0px Relative Drift for GROUNDED_STATIC Tower While Ship Moves)
# ---------------------------------------------------------------------------
def test_s11_ground_lock_zero_relative_drift_while_ship_moves() -> None:
    w, h = 640, 360
    dt = 5.83

    # Background plate: warm parchment with a distinct pure-blue anchor square at (200, 180)
    bg_rgba = np.full((h, w, 4), (244, 239, 230, 255), dtype=np.uint8)
    bg_rgba[140:160, 190:210, :] = (20, 40, 230, 255)  # blue marker on ground

    # Grounded clock tower cutout: transparent except a pure-green marker at (320, 180)
    tower_rgba = np.zeros((h, w, 4), dtype=np.uint8)
    tower_rgba[190:210, 240:260, :] = (20, 220, 40, 255)  # green marker on tower (dx=50, dy=50 -> exact 58.0px at 1.16x)

    # Floating ship cutout: transparent except a pure-red marker at (440, 210)
    ship_rgba = np.zeros((h, w, 4), dtype=np.uint8)
    ship_rgba[200:220, 430:450, :] = (230, 30, 30, 255)  # red marker on ship

    scene = {
        "scene_id": "S11",
        "layout_archetype": "split_screen_comparison",
        "duration_s": dt,
        "camera_preset": "gentle_pan_right",
        "movers": ["S11_layer_2_ship"],
        "parallax_layers": [
            {
                "layer_id": "S11_layer_0_bg",
                "asset_ref": "mem://s11_bg",
                "image_ref": "mem://s11_bg",
                "role": "bg",
                "depth_z": 0.24,
                "motion_preset": "none",
                "physics_class": "GROUNDED_STATIC",
            },
            {
                "layer_id": "S11_layer_1_tower",
                "asset_ref": "mem://s11_tower",
                "image_ref": "mem://s11_tower",
                "role": "fg",
                "depth_z": 1.08,
                "motion_preset": "none",
                "physics_class": "GROUNDED_STATIC",
            },
            {
                "layer_id": "S11_layer_2_ship",
                "asset_ref": "mem://s11_ship",
                "image_ref": "mem://s11_ship",
                "role": "subject",
                "depth_z": 1.12,
                "motion_preset": "bob_sea",
                "physics_class": "FLUID_BUOYANT",
                "facing_dir": "left",
                "flippable": True,
            },
        ],
        "effects": [],
        "props": [],
        "characters": [],
    }
    rgba_cache = {
        "mem://s11_bg": bg_rgba,
        "mem://s11_tower": tower_rgba,
        "mem://s11_ship": ship_rgba,
    }
    paper_tex = np.full((h, w, 4), (244, 239, 230, 255), dtype=np.uint8)
    canvas = create_canvas(w, h, backend="auto")
    registry = EffectRegistry()
    parallax = ParallaxStack(overscan_scale=1.12)

    def _centroid(weight_map: np.ndarray) -> tuple[float, float]:
        w_pos = np.clip(weight_map.astype(np.float64), 0.0, None)
        total = float(w_pos.sum())
        assert total > 500.0, "Expected marker pixels in rendered frame"
        ys, xs = np.indices(w_pos.shape, dtype=np.float64)
        return float((xs * w_pos).sum() / total), float((ys * w_pos).sum() / total)

    rel_tower_offsets: list[tuple[float, float]] = []
    rel_ship_offsets: list[tuple[float, float]] = []

    for u in np.linspace(0.0, 1.0, 11):
        # Verify exact transform equivalence for ground_locked
        cam = CameraState()
        cam.zoom, cam.pan_x_px, cam.pan_y_px = _eval_cinematic_camera(float(u), dt, scene, 42, float(w), float(h))
        bg_tf = compute_parallax_layer_transform(cam, 0.24, "none", float(u) * dt, float(w), float(h), is_bg=True, u=float(u), dt=dt)
        tw_tf = compute_parallax_layer_transform(cam, 0.24, "none", float(u) * dt, float(w), float(h), is_bg=False, ground_locked=True, u=float(u), dt=dt)
        assert bg_tf == tw_tf, f"Ground-locked transform diverged at u={u}: bg={bg_tf}, tower={tw_tf}"

        _render_scene_frame(
            canvas, scene, float(u), dt, 42, paper_tex, registry, parallax, rgba_cache=rgba_cache, host_3a_rig=None
        )
        fr = canvas.to_numpy_rgba()
        r, g, b = fr[:, :, 0].astype(np.int16), fr[:, :, 1].astype(np.int16), fr[:, :, 2].astype(np.int16)
        bx, by = _centroid(np.maximum(0, b - np.maximum(r, g) - 40))
        gx, gy = _centroid(np.maximum(0, g - np.maximum(r, b) - 40))
        rx, ry = _centroid(np.maximum(0, r - np.maximum(g, b) - 40))
        rel_tower_offsets.append((gx - bx, gy - by))
        rel_ship_offsets.append((rx - bx, ry - by))

    tower_dx_drift = max(abs(x - rel_tower_offsets[0][0]) for x, _ in rel_tower_offsets)
    tower_dy_drift = max(abs(y - rel_tower_offsets[0][1]) for _, y in rel_tower_offsets)
    assert tower_dx_drift < 0.25 and tower_dy_drift < 0.25, (
        f"Tower drifted relative to bg: dx={tower_dx_drift:.3f}px, dy={tower_dy_drift:.3f}px"
    )

    # Ship MUST move independently relative to bg (parallax + bob_sea)
    ship_dx_span = max(x for x, _ in rel_ship_offsets) - min(x for x, _ in rel_ship_offsets)
    ship_dy_span = max(y for _, y in rel_ship_offsets) - min(y for _, y in rel_ship_offsets)
    assert ship_dx_span > 15.0, f"Expected ship to move horizontally relative to bg, got span={ship_dx_span:.2f}px"
    assert ship_dy_span > 3.0, f"Expected ship to heave vertically via bob_sea, got span={ship_dy_span:.2f}px"


# ---------------------------------------------------------------------------
# Test 9: Limited Animation Stepped Cadence for bob_sea (on_4s) & sail_forward (on_3s)
# ---------------------------------------------------------------------------
def test_limited_animation_stepped_cadence_bob_sea_and_sail_forward() -> None:
    cam = CameraState(zoom=1.0, pan_x_px=0.0, pan_y_px=0.0)
    dt = 5.25

    # bob_sea: v5.3.2 stepped on_2s (frames 0..1 identical, changes at frame 2; +-12px heave, +-2.4 deg pitch, +-8px surge)
    bob_frames = [
        compute_parallax_layer_transform(cam, 1.12, "bob_sea", f / 30.0, 1920.0, 1080.0, seed=7, u=(f / 30.0) / dt, dt=dt)
        for f in range(120)
    ]
    assert bob_frames[0] == bob_frames[1], "bob_sea must hold across on_2s (frames 0..1)"
    assert bob_frames[2] != bob_frames[1], "bob_sea must step on frame 2 (on_2s)"
    assert max(abs(x[1]) for x in bob_frames) <= 12.01
    assert max(abs(x[3]) for x in bob_frames) <= 2.41
    assert max(abs(x[0]) for x in bob_frames) <= 8.01

    # sail_forward: v5.3.2 ~36 px/s glide (5.25s -> 189px), stepped on_3s heave (+-9px)/pitch (+-1.9 deg), minimal zoom
    sail_frames = [
        compute_parallax_layer_transform(
            cam, 1.12, "sail_forward", f / 30.0, 1920.0, 1080.0, seed=7, u=(f / 30.0) / dt, dt=dt, facing_dir="left"
        )
        for f in range(int(round(dt * 30)) + 1)
    ]
    # Stepped on_3s for dy and angle_deg across frames 0, 1, 2; changes at frame 3
    assert sail_frames[0][1] == sail_frames[1][1] == sail_frames[2][1], "sail_forward heave must hold on_3s (frames 0..2)"
    assert sail_frames[0][3] == sail_frames[1][3] == sail_frames[2][3], "sail_forward pitch must hold on_3s (frames 0..2)"
    assert sail_frames[3][1] != sail_frames[2][1], "sail_forward heave must step at frame 3 (on_3s)"
    # Horizontal glide stays smooth and scales at 36 px/s (clamped [140, 340] px)
    expected_span = max(140.0, min(340.0, 36.0 * dt))
    assert abs(abs(sail_frames[-1][0] - sail_frames[0][0]) - expected_span) < 1e-6
    assert max(abs(x[1]) for x in sail_frames) <= 9.01
    assert max(abs(x[3]) for x in sail_frames) <= 1.91
    assert abs(sail_frames[0][2] - 1.00) < 1e-6
    assert abs(sail_frames[-1][2] - 1.015) < 1e-6

    # pendulum_sway, float_air, spin_dial also step on_3s
    for preset in ("pendulum_sway", "float_air", "spin_dial"):
        p_frames = [
            compute_parallax_layer_transform(cam, 1.0, preset, f / 30.0, 1920.0, 1080.0, seed=11, u=(f / 30.0) / dt, dt=dt)
            for f in range(6)
        ]
        assert p_frames[0] == p_frames[1] == p_frames[2], f"{preset} must hold on_3s across frames 0..2"
        assert p_frames[3] != p_frames[2], f"{preset} must step at frame 3 (on_3s)"


# ---------------------------------------------------------------------------
# Test 10: Limited Animation once_hold Cel Pacing over 6.0s Scene
# ---------------------------------------------------------------------------
def test_once_hold_cel_pacing_over_6s_scene() -> None:
    assert CEL_CADENCE_HOLDS["on_6s"] == 6
    assert CEL_CADENCE_HOLDS["on_8s"] == 8

    cel_seq = {
        "frames_refs": ["drive://c0", "drive://c1", "drive://c2", "drive://c3"],
        "cel_cadence": "on_4s",
        "loop_mode": "once_hold",
        "smear_on_snap": False,
    }
    dt_s = 6.0
    fps = 30
    total_f = int(round(dt_s * fps))
    timeline = [resolve_cel_sequence_frame(cel_seq, f, fps=fps, dt_s=dt_s)[0] for f in range(total_f)]

    # Must NOT finish all 4 cels in 0.4s (frame 12)
    assert timeline[12] == 0, f"Expected Pose 0 anticipation hold at t=0.4s (f=12), got Pose {timeline[12]}"
    # Must visit all 4 poses monotonically
    assert sorted(set(timeline)) == [0, 1, 2, 3]
    assert all(timeline[i] <= timeline[i + 1] for i in range(total_f - 1))

    # Final pose (Pose 3) lands around 55%-65% of the scene and holds to the end
    first_final_f = timeline.index(3)
    land_frac = first_final_f / float(total_f)
    assert 0.50 <= land_frac <= 0.68, f"Expected final hold to land around 55-65% of scene, got {land_frac:.2%}"
    assert all(p == 3 for p in timeline[first_final_f:])
