"""Zero-core-touch plugin auto-discovery, acyclic fallback validation, sandboxing & schema gen."""

from __future__ import annotations

import importlib.util
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from engine.render.backend import Canvas2D
from engine.scene.primitives import CameraState

REQUIRED_MANIFEST_FIELDS = (
    "id",
    "version",
    "category",
    "stage",
    "intent_tags",
    "duration_range",
    "intensity_levels",
    "render_cost_ms",
    "cost_tier",
    "is_signature",
    "cooldown_scenes",
    "conflicts",
    "fallback",
    "params_schema",
    "entrypoint",
)

COST_TIER_RANK = {"trivial": 0, "low": 1, "medium": 2, "high": 3}

DEFAULT_PLUGINS_DIR = Path(__file__).resolve().parent.parent.parent / "plugins" / "effects"


class PluginRegistryError(RuntimeError):
    """Raised when a plugin manifest or fallback graph is invalid."""


@dataclass
class EffectRenderContext:
    canvas: Canvas2D
    camera: CameraState
    scene_state: dict[str, Any] = field(default_factory=dict)
    fallback_events: list[dict[str, str]] = field(default_factory=list)


class EffectPlugin(ABC):
    """Base class for all zero-core-touch effect plugins."""

    def __init__(self, manifest: dict[str, Any]) -> None:
        self.manifest = manifest

    @property
    def effect_id(self) -> str:
        return str(self.manifest["id"])

    @abstractmethod
    def evaluate(
        self,
        u: float,
        dt: float,
        ctx: EffectRenderContext,
        params: dict[str, Any],
        seed: int,
    ) -> None:
        """Apply effect deterministically at normalized time u in [0, 1]."""


class EffectRegistry:
    """Discovers, validates, and sandboxes effect plugins from plugins/effects/<id>/."""

    def __init__(self, plugins_dir: Path | None = None) -> None:
        self.plugins_dir = Path(plugins_dir) if plugins_dir else DEFAULT_PLUGINS_DIR
        self._plugins: dict[str, EffectPlugin] = {}
        self._manifests: dict[str, dict[str, Any]] = {}

    def discover(self) -> EffectRegistry:
        """Scan plugins_dir for <id>/manifest.json + plugin.py and validate fallback DAG."""
        self._plugins.clear()
        self._manifests.clear()
        if not self.plugins_dir.is_dir():
            return self

        for sub in sorted(self.plugins_dir.iterdir()):
            if not sub.is_dir() or sub.name.startswith((".", "_")):
                continue
            manifest_path = sub / "manifest.json"
            plugin_path = sub / "plugin.py"
            if not manifest_path.is_file() or not plugin_path.is_file():
                continue

            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self._validate_manifest(manifest, sub.name)
            plugin = self._load_plugin(plugin_path, manifest)
            eid = str(manifest["id"])
            self._manifests[eid] = manifest
            self._plugins[eid] = plugin

        self.validate_fallback_graph()
        return self

    @staticmethod
    def _validate_manifest(manifest: dict[str, Any], folder_name: str) -> None:
        for req in REQUIRED_MANIFEST_FIELDS:
            if req not in manifest:
                raise PluginRegistryError(
                    f"Plugin '{folder_name}' manifest missing required field '{req}'."
                )
        if manifest["id"] != folder_name:
            raise PluginRegistryError(
                f"Plugin folder '{folder_name}' does not match manifest id '{manifest['id']}'."
            )
        if manifest["cost_tier"] not in COST_TIER_RANK:
            raise PluginRegistryError(
                f"Plugin '{folder_name}' invalid cost_tier '{manifest['cost_tier']}'."
            )

    @staticmethod
    def _load_plugin(plugin_path: Path, manifest: dict[str, Any]) -> EffectPlugin:
        module_name = f"ink_plugin_{manifest['id']}"
        spec = importlib.util.spec_from_file_location(module_name, str(plugin_path))
        if spec is None or spec.loader is None:
            raise PluginRegistryError(f"Could not load module spec for {plugin_path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        entrypoint = str(manifest["entrypoint"])
        cls = getattr(mod, entrypoint, None)
        if cls is None or not isinstance(cls, type) or not issubclass(cls, EffectPlugin):
            raise PluginRegistryError(
                f"Plugin '{manifest['id']}' entrypoint '{entrypoint}' must subclass EffectPlugin."
            )
        return cls(manifest)

    def validate_fallback_graph(self) -> None:
        """Ensure fallback chain is acyclic and strictly cost-lowering (or equal)."""
        for eid, manifest in self._manifests.items():
            visited: set[str] = {eid}
            cur_id = eid
            while True:
                fb = self._manifests[cur_id].get("fallback")
                if fb is None:
                    break
                if fb not in self._manifests:
                    raise PluginRegistryError(
                        f"Plugin '{cur_id}' declares unknown fallback '{fb}'."
                    )
                if fb in visited:
                    raise PluginRegistryError(
                        f"Cycle detected in plugin fallback graph involving '{fb}'."
                    )
                cur_cost = float(self._manifests[cur_id]["render_cost_ms"])
                fb_cost = float(self._manifests[fb]["render_cost_ms"])
                if fb_cost > cur_cost:
                    raise PluginRegistryError(
                        f"Fallback '{fb}' ({fb_cost} ms) is more expensive than '{cur_id}' ({cur_cost} ms)."
                    )
                visited.add(fb)
                cur_id = fb

    def list_ids(self) -> list[str]:
        return sorted(self._plugins.keys())

    def get(self, effect_id: str) -> EffectPlugin:
        if effect_id not in self._plugins:
            raise KeyError(f"Unknown effect_id: {effect_id}")
        return self._plugins[effect_id]

    def get_manifest(self, effect_id: str) -> dict[str, Any]:
        return self._manifests[effect_id]

    def execute_sandboxed(
        self,
        effect_id: str,
        u: float,
        dt: float,
        ctx: EffectRenderContext,
        params: dict[str, Any] | None = None,
        seed: int = 20261211,
    ) -> str | None:
        """Execute effect inside exception sandbox; auto-fallback on failure."""
        p = dict(params or {})
        cur_id: str | None = effect_id
        visited: set[str] = set()
        while cur_id is not None and cur_id not in visited:
            visited.add(cur_id)
            plugin = self._plugins.get(cur_id)
            if plugin is None:
                return None
            try:
                plugin.evaluate(u, dt, ctx, p, seed)
                return cur_id
            except Exception as exc:  # noqa: BLE001
                fb = self._manifests[cur_id].get("fallback")
                ctx.fallback_events.append(
                    {
                        "failed_effect": cur_id,
                        "fallback_to": str(fb),
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                cur_id = fb
        return None


def generate_director_effects_schema(registry: EffectRegistry) -> dict[str, Any]:
    """Generate dynamic JSON Schema Draft 2020-12 enum of all discovered plugin IDs."""
    effect_ids = registry.list_ids()
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "Dynamic LLM Director Effect Selection Schema",
        "type": "object",
        "additionalProperties": false_flag(),
        "required": ["effect_id", "start_s", "duration_s"],
        "properties": {
            "effect_id": {
                "type": "string",
                "enum": effect_ids,
            },
            "start_s": {"type": "number", "minimum": 0.0},
            "duration_s": {"type": "number", "exclusiveMinimum": 0.0},
            "intensity": {"type": ["string", "number"]},
            "params": {"type": "object"},
        },
    }


def false_flag() -> bool:
    return False
