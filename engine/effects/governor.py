"""Hybrid Effect Selection, Variety Governor, and 4-Tier Graceful CPU Degradation."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from engine.effects.registry import EffectRegistry


@dataclass
class EffectEvent:
    effect_id: str
    start_s: float
    duration_s: float
    intensity: str | float = "medium"
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class VarietyHistory:
    recent_hooks: list[str] = field(default_factory=list)
    recent_effect_ids: list[str] = field(default_factory=list)
    recent_categories: list[str] = field(default_factory=list)
    last_signature_s: float | None = None

    @classmethod
    def load(cls, path: Path) -> VarietyHistory:
        if not path.is_file():
            return cls()
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            recent_hooks=list(raw.get("recent_hooks", [])),
            recent_effect_ids=list(raw.get("recent_effect_ids", [])),
            recent_categories=list(raw.get("recent_categories", [])),
            last_signature_s=raw.get("last_signature_s"),
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "recent_hooks": self.recent_hooks[-10:],
                    "recent_effect_ids": self.recent_effect_ids[-30:],
                    "recent_categories": self.recent_categories[-20:],
                    "last_signature_s": self.last_signature_s,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load_from_storage(
        cls,
        storage: Any,
        work_dir: Path,
        remote_key: str = "kiv/variety_history.json",
    ) -> VarietyHistory:
        if storage is None or not storage.exists(remote_key):
            return cls()
        local_path = Path(work_dir) / "variety_history.json"
        try:
            storage.download(remote_key, local_path)
            return cls.load(local_path)
        except Exception:
            return cls()

    def save_to_storage(
        self,
        storage: Any,
        work_dir: Path,
        remote_key: str = "kiv/variety_history.json",
    ) -> None:
        if storage is None:
            return
        local_path = Path(work_dir) / "variety_history.json"
        self.save(local_path)
        storage.upload(local_path, remote_key)


def _conflicts_with(manifest_a: dict[str, Any], manifest_b: dict[str, Any]) -> bool:
    id_a, cat_a = manifest_a["id"], manifest_a["category"]
    id_b, cat_b = manifest_b["id"], manifest_b["category"]
    c_a = set(manifest_a.get("conflicts", []))
    c_b = set(manifest_b.get("conflicts", []))
    return (
        id_b in c_a
        or f"category:{cat_b}" in c_a
        or id_a in c_b
        or f"category:{cat_a}" in c_b
    )


def select_and_govern_effects(
    requested_events: Sequence[EffectEvent],
    scene_duration_s: float,
    registry: EffectRegistry,
    history: VarietyHistory | None = None,
    scene_index: int = 0,
    episode_time_offset_s: float = 0.0,
) -> list[EffectEvent]:
    """Enforce baseline drift (<= 2.5s motion floor), density caps, cooldowns, and category streaks."""
    hist = history or VarietyHistory()
    max_onsets = max(1, int(scene_duration_s * 0.5))  # <= 0.5 onsets/s
    accepted: list[EffectEvent] = []
    last_seen_scene: dict[str, int] = {}

    for idx, eid in enumerate(reversed(hist.recent_effect_ids)):
        last_seen_scene.setdefault(eid, scene_index - 1 - idx)

    sorted_reqs = sorted(requested_events, key=lambda e: e.start_s)
    for ev in sorted_reqs:
        if len(accepted) >= max_onsets:
            break
        if ev.effect_id not in registry.list_ids():
            continue
        manifest = registry.get_manifest(ev.effect_id)
        cat = str(manifest["category"])

        # Cooldown check
        cooldown = int(manifest.get("cooldown_scenes", 0))
        if ev.effect_id in last_seen_scene and (scene_index - last_seen_scene[ev.effect_id]) <= cooldown:
            continue

        # Category streak cap <= 2 consecutive
        if len(hist.recent_categories) >= 2 and hist.recent_categories[-2:] == [cat, cat]:
            continue

        # Signature effect cap <= 1 per 2.5 min (150 s)
        abs_t = episode_time_offset_s + ev.start_s
        if manifest.get("is_signature") and hist.last_signature_s is not None:
            if (abs_t - hist.last_signature_s) < 150.0:
                continue

        # Concurrent frame density <= 3 and conflict check
        ev_end = ev.start_s + ev.duration_s
        overlapping = [
            a for a in accepted if not (ev_end <= a.start_s or ev.start_s >= (a.start_s + a.duration_s))
        ]
        if len(overlapping) >= 3:
            continue
        if any(_conflicts_with(manifest, registry.get_manifest(a.effect_id)) for a in overlapping):
            continue

        accepted.append(ev)
        last_seen_scene[ev.effect_id] = scene_index
        hist.recent_effect_ids.append(ev.effect_id)
        hist.recent_categories.append(cat)
        if manifest.get("is_signature"):
            hist.last_signature_s = abs_t

    # Stage 1 mandatory baseline: ensure continuous camera motion if no camera effect spans scene
    has_camera = any(
        registry.get_manifest(a.effect_id)["category"] == "camera"
        and a.duration_s >= max(2.5, scene_duration_s * 0.7)
        for a in accepted
    )
    if not has_camera and "fx_cam_ken_burns_drift" in registry.list_ids():
        drift_ev = EffectEvent(
            effect_id="fx_cam_ken_burns_drift",
            start_s=0.0,
            duration_s=scene_duration_s,
            intensity="subtle",
            params={"zoom_start": 1.0, "zoom_end": 1.04},
        )
        # Ensure no conflict with existing camera effects
        accepted = [
            a for a in accepted
            if registry.get_manifest(a.effect_id)["category"] != "camera"
        ]
        accepted.insert(0, drift_ev)

    return accepted


def estimate_scene_cost_ms_per_frame(
    events: Sequence[EffectEvent],
    registry: EffectRegistry,
    scene_duration_s: float,
) -> float:
    """Estimate average per-frame CPU effect cost in ms/frame."""
    if scene_duration_s <= 0.0:
        return 0.0
    total_ms = 0.0
    for ev in events:
        if ev.effect_id not in registry.list_ids():
            continue
        cost = float(registry.get_manifest(ev.effect_id)["render_cost_ms"])
        weight = min(1.0, ev.duration_s / scene_duration_s)
        total_ms += cost * weight
    return total_ms


def apply_four_tier_degradation(
    events: Sequence[EffectEvent],
    registry: EffectRegistry,
    scene_duration_s: float,
    budget_ms_per_frame: float = 12.0,
) -> tuple[list[EffectEvent], int]:
    """4-tier graceful degradation while preserving the <= 2.5 s motion floor."""
    cur = list(events)
    if estimate_scene_cost_ms_per_frame(cur, registry, scene_duration_s) <= budget_ms_per_frame:
        return cur, 0

    # Tier 1: Drop optional atmosphere washes
    cur = [
        e for e in cur
        if registry.get_manifest(e.effect_id)["category"] != "atmosphere"
    ]
    if estimate_scene_cost_ms_per_frame(cur, registry, scene_duration_s) <= budget_ms_per_frame:
        return cur, 1

    # Tier 2: Swap medium-cost effects to their declared fallback
    t2: list[EffectEvent] = []
    for e in cur:
        m = registry.get_manifest(e.effect_id)
        if m["cost_tier"] == "medium" and m.get("fallback"):
            t2.append(EffectEvent(m["fallback"], e.start_s, e.duration_s, e.intensity, e.params))
        else:
            t2.append(e)
    cur = t2
    if estimate_scene_cost_ms_per_frame(cur, registry, scene_duration_s) <= budget_ms_per_frame:
        return cur, 2

    # Tier 3: Swap SVG trace to feathered wipe
    t3: list[EffectEvent] = []
    for e in cur:
        if e.effect_id == "fx_ink_draw_svg":
            t3.append(EffectEvent("fx_ink_wipe_feathered", e.start_s, e.duration_s, e.intensity, e.params))
        else:
            t3.append(e)
    cur = t3
    if estimate_scene_cost_ms_per_frame(cur, registry, scene_duration_s) <= budget_ms_per_frame:
        return cur, 3

    # Tier 4: Simplify to FFmpeg-native / baseline Ken Burns drift (never violating <= 2.5 s motion floor)
    baseline = [
        EffectEvent(
            effect_id="fx_cam_ken_burns_drift",
            start_s=0.0,
            duration_s=scene_duration_s,
            intensity="subtle",
            params={"zoom_start": 1.0, "zoom_end": 1.04},
        )
    ]
    return baseline, 4
