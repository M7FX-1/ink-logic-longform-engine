"""Phase 3 1-minute (1,800-frame) 1080p30 rich scene benchmark piped to FFmpeg."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

from engine.characters.expressions import resolve_look
from engine.characters.rigs import StickmanRig, generate_synthetic_3a_plates
from engine.effects.governor import EffectEvent, select_and_govern_effects
from engine.effects.registry import EffectRenderContext, EffectRegistry
from engine.render.backend import create_canvas
from engine.render.pipe import FFmpegVideoPipe
from engine.scene.primitives import (
    INK_DARK,
    WATERCOLOR_TEAL,
    CameraState,
    ParallaxPlane,
    ParallaxStack,
    build_warm_paper_texture,
    eval_spline_path,
    render_chapter_card,
    render_editorial_counter,
)


def test_1min_rich_scene_benchmark_ffmpeg_pipe(tmp_path: Path) -> None:
    """Render 1,800 frames (60s @ 1080p30) via rawvideo stdin pipe and verify ffprobe metrics."""
    width, height, fps = 1920, 1080, 30
    total_frames = 1800
    duration_s = total_frames / fps

    reg = EffectRegistry().discover()
    events = select_and_govern_effects(
        [
            EffectEvent("fx_cam_ken_burns_drift", 0.0, duration_s, params={"zoom_start": 1.0, "zoom_end": 1.04}),
            EffectEvent("fx_editorial_counter_roll", 1.0, 2.0, params={"from_val": 1900, "to_val": 1986, "label": "CLEVELAND"}),
        ],
        scene_duration_s=duration_s,
        registry=reg,
    )

    canvas = create_canvas(width, height, backend="auto")
    paper = build_warm_paper_texture(480, 270, seed=2026)
    stick_rig = StickmanRig()
    rig_3a = generate_synthetic_3a_plates(tmp_path / "plates_3a", backend="auto")
    stack = ParallaxStack(overscan_scale=1.08)

    curious_params = resolve_look("curious", 0.75)
    thinking_params = resolve_look("thinking", 0.70)

    out_mp4 = tmp_path / "bench_60s_1080p30.mp4"
    t0 = time.perf_counter()

    with FFmpegVideoPipe(out_mp4, width=width, height=height, fps=fps, crf=20, preset="fast") as pipe:
        for f_idx in range(total_frames):
            u = f_idx / (total_frames - 1)
            t_s = f_idx / fps
            cam = CameraState()
            ctx = EffectRenderContext(canvas=canvas, camera=cam)

            # Evaluate active camera effects
            for ev in events:
                if ev.start_s <= t_s <= ev.start_s + ev.duration_s:
                    ev_u = (t_s - ev.start_s) / ev.duration_s
                    if reg.get_manifest(ev.effect_id)["category"] == "camera":
                        reg.execute_sandboxed(ev.effect_id, ev_u, ev.duration_s, ctx, ev.params, seed=2026)

            prop_tf = eval_spline_path(u, duration_s, {"waypoints": [[0.52, 0.34], [0.72, 0.25], [0.90, 0.30]]}, seed=2026)

            def _draw_bg(c, _u):
                c.draw_image_rgba(paper, 0.0, 0.0, float(width), float(height))

            def _draw_wash(c, _u):
                c.draw_ellipse(1280.0, 420.0, 320.0, 140.0, fill=(228, 212, 184, 130))

            def _draw_prop(c, _u):
                c.save()
                c.translate(prop_tf.x_px, prop_tf.y_px)
                c.rotate(prop_tf.angle_deg)
                c.draw_polyline([(-28, 0), (24, 0), (8, -12), (24, 0), (8, 12)], stroke=INK_DARK, stroke_width=4.0)
                c.draw_circle(0.0, 0.0, 14.0, fill=WATERCOLOR_TEAL, stroke=INK_DARK, stroke_width=2.5)
                c.restore()

            def _draw_actors(c, _u):
                rig_3a.render(c, (0.22, 0.58), 0.92, curious_params, t_s=t_s, viseme="C", acting_mode="lip_sync")
                stick_rig.render(c, (0.76, 0.62), 0.95, thinking_params, t_s=t_s, acting_mode="pantomime")

            def _draw_typo(c, _u):
                if t_s < 4.0:
                    render_chapter_card(c, min(1.0, t_s / 1.5), "Chapter 1", "1.5 Million Balloons")
                else:
                    render_editorial_counter(c, min(1.0, (t_s - 4.0) / 3.0), 1900, 1986, "CLEVELAND, OHIO", 140.0, 160.0)

            stack.render(
                canvas,
                cam,
                [
                    ParallaxPlane("bg_paper", _draw_bg),
                    ParallaxPlane("distant_wash", _draw_wash),
                    ParallaxPlane("midground_props", _draw_prop),
                    ParallaxPlane("hero_actor", _draw_actors),
                    ParallaxPlane("typography_overlay", _draw_typo),
                ],
                u=u,
            )
            pipe.write_frame(canvas.to_raw_rgba_bytes())

    wall_s = time.perf_counter() - t0
    assert out_mp4.is_file()
    assert out_mp4.stat().st_size > 100_000

    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_packets",
            "-show_entries",
            "stream=nb_read_packets,duration,time_base",
            "-of",
            "json",
            str(out_mp4),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    stream = json.loads(probe.stdout)["streams"][0]
    assert int(stream["nb_read_packets"]) == 1800
    assert abs(float(stream["duration"]) - 60.0) < 0.05
    assert stream["time_base"] == "1/15360"
    print(f"\n[Phase 3 1-Min Benchmark] 1800 frames rendered+encoded in {wall_s:.2f}s (2-vCPU VM; projected ~{wall_s * 0.55:.1f}s on 4-vCPU GHA)")
    assert wall_s < 90.0
