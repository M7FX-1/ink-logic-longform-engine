"""Blocking R-12 Physics & Default-Static Limited Animation Gate (Constitution v2.2.0)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

R12_PHYSICS_ALLOWLIST: dict[str, frozenset[str]] = {
    "GROUNDED_STATIC": frozenset({"none", "impact_micro_shake", "draw_on", "cel_overlay"}),
    "GROUNDED_LOCOMOTIVE": frozenset({"none", "ground_translate", "stride_sync", "suspension_jitter"}),
    "FLUID_BUOYANT": frozenset({"none", "bob_sea", "sail_forward", "wave_scroll", "wave_drift"}),
    "AERIAL_FREE": frozenset({"none", "fly_across", "float_air", "bank_tilt", "altitude_arc", "jet_cruise", "aircraft_glide"}),
    "PENDULUM_HUNG": frozenset({"none", "pendulum_sway"}),
    "ROTARY_MECHANICAL": frozenset({"none", "spin_dial"}),
}

GROUNDED_PHYSICS_CLASSES = frozenset({"GROUNDED_STATIC", "GROUNDED_LOCOMOTIVE"})
DIRECTIONAL_PRESETS = frozenset({"sail_forward", "fly_across", "ground_translate", "jet_cruise", "aircraft_glide"})
HORIZON_CONTACT_TOLERANCE = 0.02
_BG_PLANES = frozenset({"BG_SKY", "BG_FAR"})


@dataclass(frozen=True)
class R12ValidationReport:
    passed: bool
    violations: list[str]
    resolved_layer_presets: list[dict[str, Any]]


def _basename(ref: str) -> str:
    """Return the trailing path segment of a URI or file path."""
    cleaned = ref.strip().rstrip("/")
    if not cleaned:
        return ""
    if "/" in cleaned:
        return cleaned.rsplit("/", 1)[-1]
    return cleaned


def _layer_matches_movers(layer: dict[str, Any], movers_set: set[str]) -> bool:
    """Return True if a parallax layer matches any entry in a scene's movers list."""
    if not movers_set:
        return False

    candidates: set[str] = set()
    for key in ("id", "layer_id"):
        val = layer.get(key)
        if isinstance(val, str) and val.strip():
            candidates.add(val.strip())

    for key in ("asset_ref", "image_ref"):
        val = layer.get(key)
        if isinstance(val, str) and val.strip():
            s = val.strip()
            candidates.add(s)
            base = _basename(s)
            if base:
                candidates.add(base)

    if layer.get("cel_sequence"):
        candidates.add("cel_sequence")

    agif = layer.get("animated_gif")
    if isinstance(agif, dict) and agif.get("gif_ref"):
        candidates.add("animated_gif")
        gref = str(agif["gif_ref"]).strip()
        if gref:
            candidates.add(gref)
            gbase = _basename(gref)
            if gbase:
                candidates.add(gbase)

    return bool(candidates & movers_set)


def _resolve_physics_class(layer: dict[str, Any]) -> tuple[str | None, bool]:
    """Return (physics_class, is_explicit) for a parallax layer."""
    raw = layer.get("physics_class")
    if isinstance(raw, str) and raw.strip():
        return raw.strip().upper(), True

    is_bg = layer.get("is_bg") is True
    role = str(layer.get("role") or "").strip().lower()
    plane = str(layer.get("plane") or layer.get("depth_plane") or "").strip().upper()
    if is_bg or role == "bg" or plane in _BG_PLANES:
        return "GROUNDED_STATIC", False

    return None, False


def _iter_scenes(spec: dict[str, Any]) -> list[dict[str, Any]]:
    scenes: list[dict[str, Any]] = []
    chapters = spec.get("chapters")
    if isinstance(chapters, list):
        for ch in chapters:
            if isinstance(ch, dict) and isinstance(ch.get("scenes"), list):
                for sc in ch["scenes"]:
                    if isinstance(sc, dict):
                        scenes.append(sc)
    if not scenes and isinstance(spec.get("chunks"), list):
        for ch in spec["chunks"]:
            if isinstance(ch, dict) and isinstance(ch.get("scenes"), list):
                for sc in ch["scenes"]:
                    if isinstance(sc, dict):
                        scenes.append(sc)
    if not scenes and isinstance(spec.get("scenes"), list):
        for sc in spec["scenes"]:
            if isinstance(sc, dict):
                scenes.append(sc)
    return scenes


_WAVE_PRESETS = frozenset({"wave_scroll", "wave_drift"})
_SHIP_PRESETS = frozenset({"sail_forward", "bob_sea"})


def _extract_episode_tags(spec_or_manifest: dict[str, Any]) -> set[str]:
    tags: set[str] = set()
    for container in (spec_or_manifest, spec_or_manifest.get("episode_meta")):
        if isinstance(container, dict):
            raw = container.get("episode_tags")
            if isinstance(raw, list):
                for t in raw:
                    s = str(t).strip().lower()
                    if s:
                        tags.add(s)
    return tags


def _is_fg_waves_layer(row: dict[str, Any], raw_layer: dict[str, Any] | None = None) -> bool:
    lid = str(row.get("layer_id") or row.get("id") or "").strip().lower()
    preset = str(row.get("resolved_preset") or row.get("resolved_motion_preset") or "none").strip().lower()
    role = str((raw_layer or {}).get("role") or (raw_layer or {}).get("depth_plane") or "").strip().lower()
    return (
        ("wave" in lid)
        or (role == "fg_waves")
        or (preset in _WAVE_PRESETS)
        or (role in ("fg", "foreground") and preset != "none" and preset not in _SHIP_PRESETS)
    )


def validate_qa08_maritime_motion(
    spec_or_manifest: dict[str, Any],
    resolved_layer_presets: list[dict[str, Any]] | None = None,
) -> list[str]:
    """Blocking QA-08 gate: enforce active FLUID_BUOYANT motion and complete maritime_sandwich_3layer stacks.

    Triggers when spec/manifest contains any `maritime_sandwich_3layer` scene OR `episode_tags` includes
    `"maritime"`. Non-maritime specs return [] cleanly.
    """
    if not isinstance(spec_or_manifest, dict):
        return []

    scenes = _iter_scenes(spec_or_manifest)
    sandwich_scenes = [
        sc for sc in scenes if str(sc.get("asset_tier") or "").strip().lower() == "maritime_sandwich_3layer"
    ]
    tags = _extract_episode_tags(spec_or_manifest)
    is_maritime = bool(sandwich_scenes) or ("maritime" in tags)
    if not is_maritime:
        return []

    # Build resolved rows if not supplied
    if resolved_layer_presets is None:
        rows: list[dict[str, Any]] = []
        for sc in scenes:
            sid = str(sc.get("scene_id") or "<unknown>")
            camera_only = bool(sc.get("camera_only", False))
            has_movers = "movers" in sc and isinstance(sc.get("movers"), list)
            movers_set = {str(m).strip() for m in (sc.get("movers") or []) if isinstance(m, str) and m.strip()}
            for idx, ly in enumerate(sc.get("parallax_layers") or []):
                if not isinstance(ly, dict):
                    continue
                lid = str(ly.get("id") or ly.get("layer_id") or f"layer_{idx}")
                pclass, _ = _resolve_physics_class(ly)
                req = str(ly.get("motion_preset") or "none").strip().lower() or "none"
                in_mov = _layer_matches_movers(ly, movers_set) if has_movers else True
                res = "none" if (camera_only or (has_movers and not in_mov)) else req
                rows.append(
                    {
                        "scene_id": sid,
                        "layer_id": lid,
                        "physics_class": pclass,
                        "resolved_preset": res,
                    }
                )
    else:
        rows = list(resolved_layer_presets)

    violations: list[str] = []

    # 1. At least one active FLUID_BUOYANT layer with non-"none" preset across the maritime episode
    active_fluid = [
        r
        for r in rows
        if str(r.get("physics_class") or "").strip().upper() == "FLUID_BUOYANT"
        and str(r.get("resolved_preset") or r.get("resolved_motion_preset") or "none").strip().lower() != "none"
    ]
    if not active_fluid:
        violations.append(
            "ERR_QA08_MARITIME_NO_MOTION: maritime spec/manifest has 0 active FLUID_BUOYANT layers "
            "with a non-'none' resolved motion_preset"
        )

    # 2. Every maritime_sandwich_3layer scene must have BOTH a moving ship layer AND a moving fg_waves layer
    rows_by_scene: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        sid = str(r.get("scene_id") or "")
        rows_by_scene.setdefault(sid, []).append(r)

    for sc in sandwich_scenes:
        sid = str(sc.get("scene_id") or "<unknown>")
        sc_rows = rows_by_scene.get(sid, [])
        raw_layers = [ly for ly in (sc.get("parallax_layers") or []) if isinstance(ly, dict)]
        raw_by_id = {
            str(ly.get("id") or ly.get("layer_id") or f"layer_{i}"): ly
            for i, ly in enumerate(raw_layers)
        }

        moving_wave_ids: set[str] = set()
        moving_ship_ids: set[str] = set()
        for r in sc_rows:
            pclass = str(r.get("physics_class") or "").strip().upper()
            res = str(r.get("resolved_preset") or r.get("resolved_motion_preset") or "none").strip().lower()
            if pclass != "FLUID_BUOYANT" or res == "none":
                continue
            lid = str(r.get("layer_id") or "")
            raw_ly = raw_by_id.get(lid)
            if _is_fg_waves_layer(r, raw_ly):
                moving_wave_ids.add(lid)
            elif res in _SHIP_PRESETS or (lid and "wave" not in lid.lower()):
                moving_ship_ids.add(lid)

        if not moving_ship_ids or not moving_wave_ids:
            missing = []
            if not moving_ship_ids:
                missing.append("moving FLUID_BUOYANT ship layer")
            if not moving_wave_ids:
                missing.append("moving FLUID_BUOYANT fg_waves layer")
            violations.append(
                f"ERR_QA08_SANDWICH_INCOMPLETE: maritime_sandwich_3layer scene '{sid}' is missing "
                + " and ".join(missing)
            )

    return violations


def validate_r12_and_limited_animation(spec: dict[str, Any]) -> R12ValidationReport:
    """Enforce R-12 physics class allowlists, default-static movers, horizon contact, facing locks, and single_plate discipline."""
    violations: list[str] = []
    resolved_layer_presets: list[dict[str, Any]] = []

    if not isinstance(spec, dict):
        return R12ValidationReport(passed=True, violations=[], resolved_layer_presets=[])

    for scene in _iter_scenes(spec):
        scene_id = str(scene.get("scene_id") or "<unknown>")
        camera_only = bool(scene.get("camera_only", False))
        has_movers_field = "movers" in scene and scene.get("movers") is not None
        raw_movers = scene.get("movers") if isinstance(scene.get("movers"), list) else []
        movers_set = {str(m).strip() for m in raw_movers if isinstance(m, str) and m.strip()}

        raw_layers = scene.get("parallax_layers")
        parallax_layers = [ly for ly in raw_layers if isinstance(ly, dict)] if isinstance(raw_layers, list) else []
        scene_has_cel = bool(scene.get("cel_sequence")) or any(bool(ly.get("cel_sequence")) for ly in parallax_layers)
        scene_has_gif = bool(scene.get("animated_gif")) or any(bool(ly.get("animated_gif")) for ly in parallax_layers)
        is_single_plate = (len(parallax_layers) == 0) and (not scene_has_cel) and (not scene_has_gif)

        # single_plate Motion Discipline
        if is_single_plate and movers_set:
            violations.append(
                f"ERR_R12_SINGLE_PLATE_NEEDS_LAYERS: scene '{scene_id}' is a single_plate "
                f"(no parallax_layers or cel_sequence) but declares movers={sorted(movers_set)}; "
                "promote via the layered-asset / Limited Animation ladder or set camera_only: true"
            )

        if camera_only and movers_set:
            violations.append(
                f"ERR_R12_CAMERA_ONLY_VIOLATION: scene '{scene_id}' has camera_only=true "
                f"but declares non-empty movers={sorted(movers_set)}"
            )

        scene_ground_z = scene.get("ground_depth_z")

        for idx, layer in enumerate(parallax_layers):
            layer_id = str(layer.get("id") or layer.get("layer_id") or f"layer_{idx}")
            agif = layer.get("animated_gif") if isinstance(layer.get("animated_gif"), dict) else None
            asset_ref = str(
                layer.get("asset_ref")
                or layer.get("image_ref")
                or (agif.get("gif_ref") if agif else None)
                or ("cel_sequence" if layer.get("cel_sequence") else "")
            )
            physics_class, explicit_physics = _resolve_physics_class(layer)
            requested_preset = str(layer.get("motion_preset") or "none").strip().lower()
            has_cel = bool(layer.get("cel_sequence"))
            has_gif = bool(agif and agif.get("gif_ref"))
            in_movers = _layer_matches_movers(layer, movers_set) if has_movers_field else False

            facing_dir = str(layer.get("facing_dir") or "none").strip().lower()
            raw_travel_dir = layer.get("travel_dir")
            flippable = True if layer.get("flippable") is None else bool(layer.get("flippable"))
            reverse_motion = bool(layer.get("reverse_motion", False))

            resolved_preset = requested_preset
            auto_mirrored = False
            explicit_travel_dir = (
                str(raw_travel_dir).strip().lower()
                if isinstance(raw_travel_dir, str) and raw_travel_dir.strip()
                else "none"
            )
            if requested_preset in DIRECTIONAL_PRESETS:
                if explicit_travel_dir in {"left", "right", "toward", "away"}:
                    effective_travel_dir = explicit_travel_dir
                elif facing_dir == "left":
                    effective_travel_dir = "right" if reverse_motion else "left"
                elif facing_dir == "right":
                    effective_travel_dir = "left" if reverse_motion else "right"
                elif facing_dir in {"toward", "away"}:
                    if reverse_motion:
                        effective_travel_dir = "away" if facing_dir == "toward" else "toward"
                    else:
                        effective_travel_dir = facing_dir
                else:
                    effective_travel_dir = "left" if reverse_motion else "right"
            else:
                effective_travel_dir = explicit_travel_dir

            # 1. camera_only lock
            if camera_only:
                resolved_preset = "none"
                if requested_preset != "none" or has_cel:
                    violations.append(
                        f"ERR_R12_CAMERA_ONLY_VIOLATION: scene '{scene_id}' layer '{layer_id}' "
                        f"cannot animate when camera_only=true (got motion_preset='{requested_preset}', "
                        f"cel_sequence={has_cel})"
                    )
            # 2. Default-Static Motion (movers list)
            elif has_movers_field and not in_movers:
                resolved_preset = "none"
                if requested_preset != "none" or has_cel:
                    violations.append(
                        f"ERR_R12_NON_MOVER_MOTION: scene '{scene_id}' layer '{layer_id}' "
                        f"(asset='{asset_ref}') is not in movers={sorted(movers_set)} and must use "
                        f"motion_preset='none' with no active cel_sequence "
                        f"(got motion_preset='{requested_preset}', cel_sequence={has_cel})"
                    )

            # 3. R-12 physics_class allowlist
            if physics_class is not None:
                allowed = R12_PHYSICS_ALLOWLIST.get(physics_class)
                if allowed is None:
                    violations.append(
                        f"ERR_R12_PHYSICS_VIOLATION: scene '{scene_id}' layer '{layer_id}' "
                        f"has invalid physics_class='{physics_class}'"
                    )
                elif requested_preset not in allowed:
                    violations.append(
                        f"ERR_R12_PHYSICS_VIOLATION: scene '{scene_id}' layer '{layer_id}' "
                        f"has physics_class='{physics_class}' which disallows motion_preset='{requested_preset}' "
                        f"(allowed: {sorted(allowed)})"
                    )

            # 4. Horizon-Contact Lock
            layer_ground_z = layer.get("ground_depth_z")
            applicable_ground_z = (
                layer_ground_z
                if layer_ground_z is not None
                else (scene_ground_z if explicit_physics else None)
            )
            if physics_class in GROUNDED_PHYSICS_CLASSES and applicable_ground_z is not None:
                depth_z = layer.get("depth_z")
                if depth_z is None:
                    violations.append(
                        f"ERR_R12_HORIZON_CONTACT: scene '{scene_id}' layer '{layer_id}' "
                        f"({physics_class}) is missing depth_z for ground_depth_z={float(applicable_ground_z):.3f}"
                    )
                else:
                    delta_z = abs(float(depth_z) - float(applicable_ground_z))
                    if delta_z > HORIZON_CONTACT_TOLERANCE + 1e-9:
                        violations.append(
                            f"ERR_R12_HORIZON_CONTACT: scene '{scene_id}' layer '{layer_id}' "
                            f"({physics_class}) violates horizon-contact lock: "
                            f"|depth_z ({float(depth_z):.3f}) - ground_depth_z ({float(applicable_ground_z):.3f})| "
                            f"= {delta_z:.4f} > {HORIZON_CONTACT_TOLERANCE}"
                        )

            # 5. Facing-Direction Lock
            if requested_preset in DIRECTIONAL_PRESETS and explicit_travel_dir in {"left", "right"}:
                if (
                    facing_dir in {"left", "right"}
                    and facing_dir != explicit_travel_dir
                    and not reverse_motion
                ):
                    if flippable:
                        auto_mirrored = True
                    else:
                        violations.append(
                            f"ERR_R12_FACING_CONFLICT: scene '{scene_id}' layer '{layer_id}' "
                            f"has facing_dir='{facing_dir}' opposing travel_dir='{explicit_travel_dir}' "
                            f"for preset='{requested_preset}' with flippable=false and reverse_motion=false"
                        )

            # 6. Limited Animation mode audit label
            if camera_only:
                limited_mode = "camera_only"
            elif has_gif and (not has_movers_field or in_movers):
                limited_mode = "animated_gif"
            elif has_cel and (not has_movers_field or in_movers):
                limited_mode = "cel_sequence"
            elif has_movers_field:
                limited_mode = "mover_preset" if (in_movers and resolved_preset != "none") else "default_static"
            else:
                limited_mode = "legacy_preset" if resolved_preset != "none" else "default_static"

            resolved_layer_presets.append(
                {
                    "scene_id": scene_id,
                    "layer_id": layer_id,
                    "asset_ref": asset_ref,
                    "physics_class": physics_class,
                    "in_movers": in_movers,
                    "requested_preset": requested_preset,
                    "resolved_preset": resolved_preset,
                    "facing_dir": facing_dir,
                    "flippable": flippable,
                    "auto_mirrored": auto_mirrored,
                    "effective_travel_dir": effective_travel_dir,
                    "limited_animation_mode": limited_mode,
                }
            )

    qa08_violations = validate_qa08_maritime_motion(spec, resolved_layer_presets)
    if qa08_violations:
        violations.extend(qa08_violations)

    return R12ValidationReport(
        passed=len(violations) == 0,
        violations=violations,
        resolved_layer_presets=resolved_layer_presets,
    )
