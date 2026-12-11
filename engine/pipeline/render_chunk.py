"""Stage 2: Deterministic Content-Addressed Chunk Renderer (skia-python + FFmpegVideoPipe)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from engine.effects.registry import EffectRegistry, EffectRenderContext
from engine.render.backend import create_canvas
from engine.render.pipe import FFmpegVideoPipe
from engine.scene.primitives import (
    INK_DARK,
    PAPER_BASE,
    CameraState,
    ParallaxPlane,
    ParallaxStack,
    build_warm_paper_texture,
    eval_ken_burns_drift,
    render_chapter_card,
)
from engine.storage import LocalStorageBackend, StorageBackend, build_storage_backend


def _render_scene_frame(
    canvas,
    scene: dict[str, Any],
    u: float,
    dt: float,
    seed: int,
    paper_tex,
    registry: EffectRegistry,
    parallax: ParallaxStack,
) -> None:
    canvas.clear(PAPER_BASE)
    cam = CameraState()
    drift = eval_ken_burns_drift(u, dt, {"zoom_start": 1.0, "zoom_end": 1.04}, seed)
    cam.zoom = drift["zoom"]
    cam.pan_x_px = drift["pan_x_px"]
    cam.pan_y_px = drift["pan_y_px"]

    layout = str(scene.get("layout_archetype", "full_bleed_diagram"))
    scene_id = str(scene.get("scene_id", "scene"))
    title_text = str((scene.get("burn_in_callout") or {}).get("text") or scene_id.replace("_", " ").title())

    def draw_bg(c, _u: float) -> None:
        c.draw_image_rgba(paper_tex, 0.0, 0.0, float(c.width), float(c.height))

    def draw_wash(c, t_u: float) -> None:
        # Subtle moving watercolor wash so every frame has organic motion
        cx = c.width * (0.35 + 0.15 * math.sin(t_u * math.pi))
        cy = c.height * 0.48
        c.draw_ellipse(cx, cy, 340.0, 180.0, fill=(214, 156, 66, 95))

    def draw_mid(c, t_u: float) -> None:
        # Layout-specific editorial geometry within 16:9 safe margins (>=96px LR, >=108px bottom)
        if layout == "chapter_card_editorial":
            render_chapter_card(c, t_u, "CHAPTER", title_text[:28])
        else:
            cx = c.width * 0.5
            cy = c.height * 0.46
            r = 110.0 + 18.0 * math.sin(t_u * math.pi * 2.0)
            c.draw_circle(cx, cy, r, fill=(78, 132, 146, 120), stroke=INK_DARK, stroke_width=3.5)

    def draw_hero(c, t_u: float) -> None:
        for eff in scene.get("effects", []):
            eid = str(eff["effect_id"])
            if eid not in registry.list_ids():
                continue
            es = float(eff.get("start_s", 0.0))
            ed = max(0.05, float(eff.get("duration_s", dt)))
            t_cur = t_u * dt
            if es <= t_cur <= es + ed:
                eu = (t_cur - es) / ed
                ctx = EffectRenderContext(canvas=c, camera=cam)
                registry.execute_sandboxed(
                    eid, eu, ed, ctx, params=dict(eff.get("params", {})), seed=seed
                )

    def draw_typo(c, _u: float) -> None:
        # Positioned strictly inside 16:9 safe zone (x >= 120, y <= height - 140)
        c.draw_text(title_text[:36], 140.0, 140.0, size=34.0, color=INK_DARK, serif=True)

    planes = [
        ParallaxPlane("bg_paper", draw_bg),
        ParallaxPlane("distant_wash", draw_wash),
        ParallaxPlane("midground_props", draw_mid),
        ParallaxPlane("hero_actor", draw_hero),
        ParallaxPlane("typography_overlay", draw_typo),
    ]
    parallax.render(canvas, cam, planes, u)


def render_chunk_from_manifest(
    manifest: dict[str, Any],
    chunk_index: int,
    work_dir: Path,
    storage: StorageBackend,
    plugins_dir: Path | None = None,
    backend: str = "auto",
) -> dict[str, Any]:
    """Render a single chunk or skip immediately on SHA-256 cache hit."""
    chunks = manifest["chunks"]
    chunk = next((c for c in chunks if c["chunk_index"] == chunk_index), None)
    if chunk is None:
        raise KeyError(f"Chunk index {chunk_index} not found in manifest")

    remote_key = str(chunk["remote_key"])
    if storage.exists(remote_key):
        return {
            "chunk_index": chunk_index,
            "remote_key": remote_key,
            "cache_hit": True,
            "frames_rendered": 0,
        }

    meta = manifest["episode_meta"]
    w, h = int(meta["target_resolution"][0]), int(meta["target_resolution"][1])
    fps = int(meta["fps"])
    base_seed = int(meta["seed"])

    registry = (EffectRegistry(plugins_dir) if plugins_dir else EffectRegistry()).discover()
    canvas = create_canvas(w, h, backend=backend)  # type: ignore[arg-type]
    paper_tex = build_warm_paper_texture(w, h, seed=base_seed)
    parallax = ParallaxStack(overscan_scale=1.08)

    local_chunk = Path(work_dir) / "chunks" / f"chunk_{chunk_index:04d}_{chunk['chunk_hash']}.mp4"
    frames_written = 0
    with FFmpegVideoPipe(local_chunk, width=w, height=h, fps=fps) as pipe:
        for sc_idx, sc in enumerate(chunk["scenes"]):
            dur_s = float(sc["duration_s"])
            n_frames = max(1, int(round(dur_s * fps)))
            scene_seed = base_seed + chunk_index * 1000 + sc_idx
            for f in range(n_frames):
                u = f / float(max(1, n_frames - 1)) if n_frames > 1 else 0.0
                _render_scene_frame(canvas, sc, u, dur_s, scene_seed, paper_tex, registry, parallax)
                pipe.write_frame(canvas.to_raw_rgba_bytes())
                frames_written += 1

    storage.upload(local_chunk, remote_key)
    local_chunk.unlink(missing_ok=True)
    return {
        "chunk_index": chunk_index,
        "remote_key": remote_key,
        "cache_hit": False,
        "frames_rendered": frames_written,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 2: Render single chunk from plan_manifest.json")
    parser.add_argument("manifest_path", type=Path, nargs="?", default=None)
    parser.add_argument("--manifest-remote-key", type=str, default=None)
    parser.add_argument("--chunk-index", type=int, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--storage-dir", type=Path, default=None)
    parser.add_argument("--drive-folder-id", type=str, default=None)
    args = parser.parse_args(argv)

    storage = build_storage_backend(storage_dir=args.storage_dir, drive_folder_id=args.drive_folder_id)
    manifest_path = args.manifest_path
    if args.manifest_remote_key:
        manifest_path = Path(args.work_dir) / "plan_manifest.json"
        storage.download(args.manifest_remote_key, manifest_path)
    if manifest_path is None:
        raise ValueError("Either manifest_path or --manifest-remote-key must be provided")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    res = render_chunk_from_manifest(manifest, args.chunk_index, args.work_dir, storage)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
