"""FFmpeg rawvideo stdin streaming pipe (zero intermediate disk frames)."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Sequence


class FFmpegVideoPipe:
    """Streams raw RGBA frames directly into FFmpeg libx264 via stdin."""

    def __init__(
        self,
        output_path: Path,
        width: int = 1920,
        height: int = 1080,
        fps: int = 30,
        crf: int = 22,
        preset: str = "medium",
        maxrate: str | None = "5000k",
        bufsize: str | None = "10000k",
        extra_args: Sequence[str] | None = None,
    ) -> None:
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.width = width
        self.height = height
        self.fps = fps
        self.crf = crf
        self.preset = preset
        self.maxrate = maxrate
        self.bufsize = bufsize
        self.extra_args = list(extra_args or [])
        self._proc: subprocess.Popen[bytes] | None = None
        self.frames_written = 0

    def __enter__(self) -> FFmpegVideoPipe:
        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "-s",
            f"{self.width}x{self.height}",
            "-r",
            str(self.fps),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            self.preset,
            "-crf",
            str(self.crf),
            *(["-maxrate", self.maxrate] if self.maxrate else []),
            *(["-bufsize", self.bufsize] if self.bufsize else []),
            "-g",
            str(self.fps * 2),
            "-keyint_min",
            str(self.fps * 2),
            "-sc_threshold",
            "0",
            "-video_track_timescale",
            "15360",
            "-pix_fmt",
            "yuv420p",
            "-an",
            *self.extra_args,
            str(self.output_path),
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        return self

    def write_frame(self, rgba_bytes: bytes | memoryview) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise RuntimeError("FFmpegVideoPipe is not open.")
        expected = self.width * self.height * 4
        if len(rgba_bytes) != expected:
            raise ValueError(f"Expected {expected} RGBA bytes, got {len(rgba_bytes)}")
        self._proc.stdin.write(rgba_bytes)
        self.frames_written += 1

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._proc is None:
            return
        if self._proc.stdin is not None:
            try:
                self._proc.stdin.flush()
                self._proc.stdin.close()
            except BrokenPipeError:
                pass
            self._proc.stdin = None
        stderr_bytes = self._proc.stderr.read() if self._proc.stderr is not None else b""
        rc = self._proc.wait()
        if exc_type is None and rc != 0:
            raise RuntimeError(
                f"FFmpegVideoPipe failed (rc={rc}): {stderr_bytes.decode('utf-8', errors='replace')}"
            )
