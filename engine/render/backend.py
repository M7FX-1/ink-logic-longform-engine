"""Unified 2D Canvas abstraction with skia-python primary and pycairo fallback."""

from __future__ import annotations

import math
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Literal, Sequence

import numpy as np

RGBA = tuple[int, int, int, int]
Point = tuple[float, float]
BackendName = Literal["auto", "skia", "pycairo"]

_SVG_TOKEN_RE = re.compile(r"[MmLlHhVvCcQqZz]|[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?")


def _rgba_to_float(color: RGBA) -> tuple[float, float, float, float]:
    return (color[0] / 255.0, color[1] / 255.0, color[2] / 255.0, color[3] / 255.0)


def parse_svg_path_commands(svg_d: str) -> list[tuple[str, tuple[float, ...]]]:
    """Parse common SVG path d commands (M/m, L/l, H/h, V/v, C/c, Q/q, Z/z) to absolute ops."""
    tokens = _SVG_TOKEN_RE.findall(svg_d)
    ops: list[tuple[str, tuple[float, ...]]] = []
    idx = 0
    cx, cy = 0.0, 0.0
    sx, sy = 0.0, 0.0
    cmd = ""

    def _is_cmd(tok: str) -> bool:
        return len(tok) == 1 and tok.isalpha()

    while idx < len(tokens):
        if _is_cmd(tokens[idx]):
            cmd = tokens[idx]
            idx += 1
            if cmd in ("Z", "z"):
                ops.append(("Z", ()))
                cx, cy = sx, sy
                continue
        if not cmd:
            break

        if cmd in ("M", "m"):
            x, y = float(tokens[idx]), float(tokens[idx + 1])
            idx += 2
            if cmd == "m":
                x, y = cx + x, cy + y
            ops.append(("M", (x, y)))
            cx, cy = x, y
            sx, sy = x, y
            cmd = "L" if cmd == "M" else "l"
        elif cmd in ("L", "l"):
            x, y = float(tokens[idx]), float(tokens[idx + 1])
            idx += 2
            if cmd == "l":
                x, y = cx + x, cy + y
            ops.append(("L", (x, y)))
            cx, cy = x, y
        elif cmd in ("H", "h"):
            x = float(tokens[idx])
            idx += 1
            if cmd == "h":
                x = cx + x
            ops.append(("L", (x, cy)))
            cx = x
        elif cmd in ("V", "v"):
            y = float(tokens[idx])
            idx += 1
            if cmd == "v":
                y = cy + y
            ops.append(("L", (cx, y)))
            cy = y
        elif cmd in ("C", "c"):
            x1, y1, x2, y2, x, y = (float(tokens[idx + k]) for k in range(6))
            idx += 6
            if cmd == "c":
                x1, y1 = cx + x1, cy + y1
                x2, y2 = cx + x2, cy + y2
                x, y = cx + x, cy + y
            ops.append(("C", (x1, y1, x2, y2, x, y)))
            cx, cy = x, y
        elif cmd in ("Q", "q"):
            x1, y1, x, y = (float(tokens[idx + k]) for k in range(4))
            idx += 4
            if cmd == "q":
                x1, y1 = cx + x1, cy + y1
                x, y = cx + x, cy + y
            ops.append(("Q", (x1, y1, x, y)))
            cx, cy = x, y
        else:
            idx += 1
    return ops


class Canvas2D(ABC):
    """Abstract 2D drawing surface producing RGBA uint8 buffers."""

    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height

    @property
    @abstractmethod
    def backend_name(self) -> str:
        """Return 'skia' or 'pycairo'."""

    @abstractmethod
    def clear(self, color: RGBA) -> None:
        """Fill canvas with solid RGBA color."""

    @abstractmethod
    def save(self) -> None:
        """Push transform/clip state."""

    @abstractmethod
    def restore(self) -> None:
        """Pop transform/clip state."""

    @abstractmethod
    def translate(self, dx: float, dy: float) -> None:
        """Translate current transform."""

    @abstractmethod
    def rotate(self, degrees: float) -> None:
        """Rotate current transform in degrees clockwise."""

    @abstractmethod
    def scale(self, sx: float, sy: float) -> None:
        """Scale current transform."""

    @abstractmethod
    def clip_rect(self, x: float, y: float, w: float, h: float) -> None:
        """Clip subsequent drawing to rectangle."""

    @abstractmethod
    def draw_rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        fill: RGBA | None = None,
        stroke: RGBA | None = None,
        stroke_width: float = 2.0,
    ) -> None:
        """Draw an axis-aligned rectangle."""

    @abstractmethod
    def draw_rounded_rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        radius: float,
        fill: RGBA | None = None,
        stroke: RGBA | None = None,
        stroke_width: float = 2.0,
    ) -> None:
        """Draw a rounded rectangle."""

    @abstractmethod
    def draw_circle(
        self,
        cx: float,
        cy: float,
        radius: float,
        fill: RGBA | None = None,
        stroke: RGBA | None = None,
        stroke_width: float = 2.0,
    ) -> None:
        """Draw a circle."""

    @abstractmethod
    def draw_ellipse(
        self,
        cx: float,
        cy: float,
        rx: float,
        ry: float,
        fill: RGBA | None = None,
        stroke: RGBA | None = None,
        stroke_width: float = 2.0,
    ) -> None:
        """Draw an axis-aligned ellipse."""

    @abstractmethod
    def draw_line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        stroke: RGBA,
        stroke_width: float = 2.0,
        cap: str = "round",
    ) -> None:
        """Draw a line segment."""

    @abstractmethod
    def draw_cubic_bezier(
        self,
        p0: Point,
        p1: Point,
        p2: Point,
        p3: Point,
        stroke: RGBA | None = None,
        stroke_width: float = 2.0,
        fill: RGBA | None = None,
        cap: str = "round",
        closed: bool = False,
    ) -> None:
        """Draw a cubic Bezier curve (optionally closed/filled)."""

    @abstractmethod
    def draw_polyline(
        self,
        points: Sequence[Point],
        stroke: RGBA | None = None,
        stroke_width: float = 2.0,
        fill: RGBA | None = None,
        closed: bool = False,
        cap: str = "round",
    ) -> None:
        """Draw a polyline or polygon."""

    @abstractmethod
    def draw_svg_path(
        self,
        svg_d: str,
        stroke: RGBA | None = None,
        stroke_width: float = 2.5,
        fill: RGBA | None = None,
        trim_end: float = 1.0,
        cap: str = "round",
    ) -> None:
        """Draw an SVG path string with optional stroke trim_end in [0.0, 1.0]."""

    @abstractmethod
    def draw_image_rgba(
        self,
        rgba_array: np.ndarray,
        x: float,
        y: float,
        w: float | None = None,
        h: float | None = None,
        alpha: float = 1.0,
        *,
        cache_image: bool = True,
        blend_mode: str = "normal",
        high_quality_scale: bool = False,
    ) -> None:
        """Composite an RGBA uint8 (H, W, 4) image onto the canvas."""

    def clear_image_cache(self) -> None:
        """Release any backend-cached image handles."""
        return None

    @abstractmethod
    def draw_text(
        self,
        text: str,
        x: float,
        y: float,
        size: float = 18.0,
        color: RGBA = (30, 30, 30, 255),
        serif: bool = False,
    ) -> None:
        """Draw label or editorial typography text."""

    def measure_text_width(self, text: str, size: float = 18.0, serif: bool = False) -> float:
        """Estimate or measure horizontal advance width in pixels."""
        return float(len(text)) * float(size) * (0.56 if serif else 0.54)

    @abstractmethod
    def to_numpy_rgba(self) -> np.ndarray:
        """Return (H, W, 4) uint8 RGBA array."""

    def to_raw_rgba_bytes(self) -> bytes:
        """Return contiguous RGBA8 raw bytes for FFmpeg rawvideo pipe."""
        return np.ascontiguousarray(self.to_numpy_rgba(), dtype=np.uint8).tobytes()

    @abstractmethod
    def save_png(self, path: Path) -> Path:
        """Write current canvas to PNG file."""


class SkiaCanvas2D(Canvas2D):
    """Primary CPU 2D backend using skia-python."""

    def __init__(self, width: int, height: int) -> None:
        super().__init__(width, height)
        import skia  # type: ignore[import-not-found]

        self._skia = skia
        info = skia.ImageInfo.Make(
            width, height, skia.ColorType.kRGBA_8888_ColorType, skia.AlphaType.kUnpremul_AlphaType
        )
        self._info = info
        self._surface = skia.Surface.MakeRaster(info)
        self._readback_buf = np.empty((height, width, 4), dtype=np.uint8)
        self._canvas = self._surface.getCanvas()
        self._img_cache: dict[int, object] = {}
        self._typeface_sans = skia.Typeface("DejaVu Sans")
        self._typeface_serif = skia.Typeface("DejaVu Serif")

    @property
    def backend_name(self) -> str:
        return "skia"

    def _color(self, rgba: RGBA) -> int:
        return self._skia.ColorSetARGB(rgba[3], rgba[0], rgba[1], rgba[2])

    def _make_paint(
        self,
        color: RGBA,
        style: str,
        stroke_width: float = 2.0,
        cap: str = "round",
    ):
        skia = self._skia
        paint = skia.Paint(Color=self._color(color), AntiAlias=True)
        paint.setStyle(skia.Paint.kFill_Style if style == "fill" else skia.Paint.kStroke_Style)
        if style == "stroke":
            paint.setStrokeWidth(float(stroke_width))
            paint.setStrokeCap(
                skia.Paint.kRound_Cap if cap == "round" else skia.Paint.kButt_Cap
            )
            paint.setStrokeJoin(skia.Paint.kRound_Join)
        return paint

    def clear(self, color: RGBA) -> None:
        self._canvas.clear(self._color(color))

    def save(self) -> None:
        self._canvas.save()

    def restore(self) -> None:
        self._canvas.restore()

    def translate(self, dx: float, dy: float) -> None:
        self._canvas.translate(float(dx), float(dy))

    def rotate(self, degrees: float) -> None:
        self._canvas.rotate(float(degrees))

    def scale(self, sx: float, sy: float) -> None:
        self._canvas.scale(float(sx), float(sy))

    def clip_rect(self, x: float, y: float, w: float, h: float) -> None:
        rect = self._skia.Rect.MakeXYWH(float(x), float(y), float(w), float(h))
        self._canvas.clipRect(rect)

    def draw_rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        fill: RGBA | None = None,
        stroke: RGBA | None = None,
        stroke_width: float = 2.0,
    ) -> None:
        rect = self._skia.Rect.MakeXYWH(float(x), float(y), float(w), float(h))
        if fill is not None:
            self._canvas.drawRect(rect, self._make_paint(fill, "fill"))
        if stroke is not None:
            self._canvas.drawRect(rect, self._make_paint(stroke, "stroke", stroke_width))

    def draw_rounded_rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        radius: float,
        fill: RGBA | None = None,
        stroke: RGBA | None = None,
        stroke_width: float = 2.0,
    ) -> None:
        rect = self._skia.Rect.MakeXYWH(float(x), float(y), float(w), float(h))
        if fill is not None:
            self._canvas.drawRoundRect(rect, float(radius), float(radius), self._make_paint(fill, "fill"))
        if stroke is not None:
            self._canvas.drawRoundRect(
                rect, float(radius), float(radius), self._make_paint(stroke, "stroke", stroke_width)
            )

    def draw_circle(
        self,
        cx: float,
        cy: float,
        radius: float,
        fill: RGBA | None = None,
        stroke: RGBA | None = None,
        stroke_width: float = 2.0,
    ) -> None:
        if fill is not None:
            self._canvas.drawCircle(cx, cy, radius, self._make_paint(fill, "fill"))
        if stroke is not None:
            self._canvas.drawCircle(
                cx, cy, radius, self._make_paint(stroke, "stroke", stroke_width)
            )

    def draw_ellipse(
        self,
        cx: float,
        cy: float,
        rx: float,
        ry: float,
        fill: RGBA | None = None,
        stroke: RGBA | None = None,
        stroke_width: float = 2.0,
    ) -> None:
        rect = self._skia.Rect.MakeLTRB(cx - rx, cy - ry, cx + rx, cy + ry)
        if fill is not None:
            self._canvas.drawOval(rect, self._make_paint(fill, "fill"))
        if stroke is not None:
            self._canvas.drawOval(rect, self._make_paint(stroke, "stroke", stroke_width))

    def draw_line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        stroke: RGBA,
        stroke_width: float = 2.0,
        cap: str = "round",
    ) -> None:
        self._canvas.drawLine(x1, y1, x2, y2, self._make_paint(stroke, "stroke", stroke_width, cap))

    def draw_cubic_bezier(
        self,
        p0: Point,
        p1: Point,
        p2: Point,
        p3: Point,
        stroke: RGBA | None = None,
        stroke_width: float = 2.0,
        fill: RGBA | None = None,
        cap: str = "round",
        closed: bool = False,
    ) -> None:
        path = self._skia.Path()
        path.moveTo(p0[0], p0[1])
        path.cubicTo(p1[0], p1[1], p2[0], p2[1], p3[0], p3[1])
        if closed:
            path.close()
        if fill is not None:
            self._canvas.drawPath(path, self._make_paint(fill, "fill"))
        if stroke is not None:
            self._canvas.drawPath(path, self._make_paint(stroke, "stroke", stroke_width, cap))

    def draw_polyline(
        self,
        points: Sequence[Point],
        stroke: RGBA | None = None,
        stroke_width: float = 2.0,
        fill: RGBA | None = None,
        closed: bool = False,
        cap: str = "round",
    ) -> None:
        if not points:
            return
        path = self._skia.Path()
        path.moveTo(points[0][0], points[0][1])
        for x, y in points[1:]:
            path.lineTo(x, y)
        if closed:
            path.close()
        if fill is not None:
            self._canvas.drawPath(path, self._make_paint(fill, "fill"))
        if stroke is not None:
            self._canvas.drawPath(path, self._make_paint(stroke, "stroke", stroke_width, cap))

    def draw_svg_path(
        self,
        svg_d: str,
        stroke: RGBA | None = None,
        stroke_width: float = 2.5,
        fill: RGBA | None = None,
        trim_end: float = 1.0,
        cap: str = "round",
    ) -> None:
        ops = parse_svg_path_commands(svg_d)
        if not ops:
            return
        path = self._skia.Path()
        for cmd, args in ops:
            if cmd == "M":
                path.moveTo(args[0], args[1])
            elif cmd == "L":
                path.lineTo(args[0], args[1])
            elif cmd == "C":
                path.cubicTo(args[0], args[1], args[2], args[3], args[4], args[5])
            elif cmd == "Q":
                path.quadTo(args[0], args[1], args[2], args[3])
            elif cmd == "Z":
                path.close()

        t_clamped = max(0.0, min(1.0, float(trim_end)))
        if fill is not None and t_clamped > 0.05:
            f_alpha = int(fill[3] * min(1.0, t_clamped))
            self._canvas.drawPath(path, self._make_paint((fill[0], fill[1], fill[2], f_alpha), "fill"))
        if stroke is not None and t_clamped > 0.0:
            paint = self._make_paint(stroke, "stroke", stroke_width, cap)
            if t_clamped < 1.0:
                paint.setPathEffect(self._skia.TrimPathEffect.Make(0.0, t_clamped))
            self._canvas.drawPath(path, paint)

    def clear_image_cache(self) -> None:
        self._img_cache.clear()

    def draw_image_rgba(
        self,
        rgba_array: np.ndarray,
        x: float,
        y: float,
        w: float | None = None,
        h: float | None = None,
        alpha: float = 1.0,
        *,
        cache_image: bool = True,
        blend_mode: str = "normal",
        high_quality_scale: bool = False,
    ) -> None:
        ih, iw = rgba_array.shape[:2]
        if cache_image:
            key = id(rgba_array)
            img = self._img_cache.get(key)
            if img is None:
                arr = np.ascontiguousarray(rgba_array, dtype=np.uint8)
                img = self._skia.Image.fromarray(arr, colorType=self._skia.ColorType.kRGBA_8888_ColorType)
                self._img_cache[key] = img
        else:
            arr = np.ascontiguousarray(rgba_array, dtype=np.uint8)
            img = self._skia.Image.fromarray(arr, colorType=self._skia.ColorType.kRGBA_8888_ColorType)

        dst_w = float(w if w is not None else iw)
        dst_h = float(h if h is not None else ih)
        rect = self._skia.Rect.MakeXYWH(float(x), float(y), dst_w, dst_h)

        is_multiply = str(blend_mode or "normal").strip().lower() == "multiply"
        need_paint = (alpha < 0.999) or is_multiply
        paint = None
        if need_paint:
            paint = self._skia.Paint(Alphaf=max(0.0, min(1.0, float(alpha))))
            if is_multiply:
                paint.setBlendMode(self._skia.BlendMode.kMultiply)

        if high_quality_scale and hasattr(self._skia, "SamplingOptions") and hasattr(self._skia, "CubicResampler"):
            sampling = self._skia.SamplingOptions(self._skia.CubicResampler.CatmullRom())
            if paint is not None:
                self._canvas.drawImageRect(img, rect, sampling, paint)
            else:
                self._canvas.drawImageRect(img, rect, sampling)
        elif paint is not None:
            self._canvas.drawImageRect(img, rect, paint=paint)
        else:
            self._canvas.drawImageRect(img, rect)

    def draw_text(
        self,
        text: str,
        x: float,
        y: float,
        size: float = 18.0,
        color: RGBA = (30, 30, 30, 255),
        serif: bool = False,
    ) -> None:
        tf = self._typeface_serif if serif else self._typeface_sans
        font = self._skia.Font(tf, float(size))
        paint = self._make_paint(color, "fill")
        self._canvas.drawString(text, float(x), float(y), font, paint)

    def measure_text_width(self, text: str, size: float = 18.0, serif: bool = False) -> float:
        tf = self._typeface_serif if serif else self._typeface_sans
        font = self._skia.Font(tf, float(size))
        return float(font.measureText(text))

    def to_numpy_rgba(self) -> np.ndarray:
        arr = self._surface.toarray(
            colorType=self._skia.ColorType.kRGBA_8888_ColorType,
            alphaType=self._skia.AlphaType.kUnpremul_AlphaType,
        )
        return np.array(arr, dtype=np.uint8, copy=True)

    def to_raw_rgba_bytes(self) -> memoryview:
        self._surface.readPixels(self._info, self._readback_buf, self.width * 4, 0, 0)
        return memoryview(self._readback_buf).cast("B")

    def save_png(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        img = self._surface.makeImageSnapshot()
        img.save(str(path), self._skia.kPNG)
        return path


class CairoCanvas2D(Canvas2D):
    """Verified drop-in CPU 2D fallback using pycairo."""

    def __init__(self, width: int, height: int) -> None:
        super().__init__(width, height)
        import cairo  # type: ignore[import-not-found]

        self._cairo = cairo
        self._surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, width, height)
        self._ctx = cairo.Context(self._surface)
        self._ctx.set_antialias(cairo.ANTIALIAS_BEST)

    @property
    def backend_name(self) -> str:
        return "pycairo"

    def _set_color(self, rgba: RGBA) -> None:
        r, g, b, a = _rgba_to_float(rgba)
        self._ctx.set_source_rgba(r, g, b, a)

    def _set_cap(self, cap: str) -> None:
        self._ctx.set_line_cap(
            self._cairo.LINE_CAP_ROUND if cap == "round" else self._cairo.LINE_CAP_BUTT
        )
        self._ctx.set_line_join(self._cairo.LINE_JOIN_ROUND)

    def clear(self, color: RGBA) -> None:
        self._ctx.save()
        self._ctx.set_operator(self._cairo.OPERATOR_SOURCE)
        self._set_color(color)
        self._ctx.paint()
        self._ctx.restore()

    def save(self) -> None:
        self._ctx.save()

    def restore(self) -> None:
        self._ctx.restore()

    def translate(self, dx: float, dy: float) -> None:
        self._ctx.translate(float(dx), float(dy))

    def rotate(self, degrees: float) -> None:
        self._ctx.rotate(math.radians(float(degrees)))

    def scale(self, sx: float, sy: float) -> None:
        self._ctx.scale(float(sx), float(sy))

    def clip_rect(self, x: float, y: float, w: float, h: float) -> None:
        self._ctx.rectangle(float(x), float(y), float(w), float(h))
        self._ctx.clip()

    def draw_rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        fill: RGBA | None = None,
        stroke: RGBA | None = None,
        stroke_width: float = 2.0,
    ) -> None:
        self._ctx.new_path()
        self._ctx.rectangle(float(x), float(y), float(w), float(h))
        if fill is not None:
            self._set_color(fill)
            if stroke is not None:
                self._ctx.fill_preserve()
            else:
                self._ctx.fill()
        if stroke is not None:
            self._set_color(stroke)
            self._ctx.set_line_width(float(stroke_width))
            self._ctx.stroke()

    def draw_rounded_rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        radius: float,
        fill: RGBA | None = None,
        stroke: RGBA | None = None,
        stroke_width: float = 2.0,
    ) -> None:
        r = max(0.0, min(radius, min(w, h) * 0.5))
        self._ctx.new_path()
        self._ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
        self._ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
        self._ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
        self._ctx.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
        self._ctx.close_path()
        if fill is not None:
            self._set_color(fill)
            if stroke is not None:
                self._ctx.fill_preserve()
            else:
                self._ctx.fill()
        if stroke is not None:
            self._set_color(stroke)
            self._ctx.set_line_width(float(stroke_width))
            self._ctx.stroke()

    def draw_circle(
        self,
        cx: float,
        cy: float,
        radius: float,
        fill: RGBA | None = None,
        stroke: RGBA | None = None,
        stroke_width: float = 2.0,
    ) -> None:
        self._ctx.new_path()
        self._ctx.arc(cx, cy, max(0.1, radius), 0.0, 2.0 * math.pi)
        if fill is not None:
            self._set_color(fill)
            if stroke is not None:
                self._ctx.fill_preserve()
            else:
                self._ctx.fill()
        if stroke is not None:
            self._set_color(stroke)
            self._ctx.set_line_width(float(stroke_width))
            self._ctx.stroke()

    def draw_ellipse(
        self,
        cx: float,
        cy: float,
        rx: float,
        ry: float,
        fill: RGBA | None = None,
        stroke: RGBA | None = None,
        stroke_width: float = 2.0,
    ) -> None:
        self._ctx.save()
        self._ctx.translate(cx, cy)
        self._ctx.scale(max(0.1, rx), max(0.1, ry))
        self._ctx.new_path()
        self._ctx.arc(0.0, 0.0, 1.0, 0.0, 2.0 * math.pi)
        self._ctx.restore()
        if fill is not None:
            self._set_color(fill)
            if stroke is not None:
                self._ctx.fill_preserve()
            else:
                self._ctx.fill()
        if stroke is not None:
            self._set_color(stroke)
            self._ctx.set_line_width(float(stroke_width))
            self._ctx.stroke()

    def draw_line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        stroke: RGBA,
        stroke_width: float = 2.0,
        cap: str = "round",
    ) -> None:
        self._set_color(stroke)
        self._ctx.set_line_width(float(stroke_width))
        self._set_cap(cap)
        self._ctx.new_path()
        self._ctx.move_to(x1, y1)
        self._ctx.line_to(x2, y2)
        self._ctx.stroke()

    def draw_cubic_bezier(
        self,
        p0: Point,
        p1: Point,
        p2: Point,
        p3: Point,
        stroke: RGBA | None = None,
        stroke_width: float = 2.0,
        fill: RGBA | None = None,
        cap: str = "round",
        closed: bool = False,
    ) -> None:
        self._ctx.new_path()
        self._ctx.move_to(p0[0], p0[1])
        self._ctx.curve_to(p1[0], p1[1], p2[0], p2[1], p3[0], p3[1])
        if closed:
            self._ctx.close_path()
        if fill is not None:
            self._set_color(fill)
            if stroke is not None:
                self._ctx.fill_preserve()
            else:
                self._ctx.fill()
        if stroke is not None:
            self._set_color(stroke)
            self._ctx.set_line_width(float(stroke_width))
            self._set_cap(cap)
            self._ctx.stroke()

    def draw_polyline(
        self,
        points: Sequence[Point],
        stroke: RGBA | None = None,
        stroke_width: float = 2.0,
        fill: RGBA | None = None,
        closed: bool = False,
        cap: str = "round",
    ) -> None:
        if not points:
            return
        self._ctx.new_path()
        self._ctx.move_to(points[0][0], points[0][1])
        for x, y in points[1:]:
            self._ctx.line_to(x, y)
        if closed:
            self._ctx.close_path()
        if fill is not None:
            self._set_color(fill)
            if stroke is not None:
                self._ctx.fill_preserve()
            else:
                self._ctx.fill()
        if stroke is not None:
            self._set_color(stroke)
            self._ctx.set_line_width(float(stroke_width))
            self._set_cap(cap)
            self._ctx.stroke()

    def draw_svg_path(
        self,
        svg_d: str,
        stroke: RGBA | None = None,
        stroke_width: float = 2.5,
        fill: RGBA | None = None,
        trim_end: float = 1.0,
        cap: str = "round",
    ) -> None:
        ops = parse_svg_path_commands(svg_d)
        if not ops:
            return
        t_clamped = max(0.0, min(1.0, float(trim_end)))
        max_ops = max(1, int(math.ceil(len(ops) * t_clamped))) if t_clamped < 1.0 else len(ops)
        self._ctx.new_path()
        for cmd, args in ops[:max_ops]:
            if cmd == "M":
                self._ctx.move_to(args[0], args[1])
            elif cmd == "L":
                self._ctx.line_to(args[0], args[1])
            elif cmd == "C":
                self._ctx.curve_to(args[0], args[1], args[2], args[3], args[4], args[5])
            elif cmd == "Q":
                cx, cy = self._ctx.get_current_point()
                x1, y1, x2, y2 = args
                self._ctx.curve_to(
                    cx + (2.0 / 3.0) * (x1 - cx),
                    cy + (2.0 / 3.0) * (y1 - cy),
                    x2 + (2.0 / 3.0) * (x1 - x2),
                    y2 + (2.0 / 3.0) * (y1 - y2),
                    x2,
                    y2,
                )
            elif cmd == "Z":
                self._ctx.close_path()
        if fill is not None and t_clamped > 0.05:
            self._set_color((fill[0], fill[1], fill[2], int(fill[3] * t_clamped)))
            if stroke is not None:
                self._ctx.fill_preserve()
            else:
                self._ctx.fill()
        if stroke is not None and t_clamped > 0.0:
            self._set_color(stroke)
            self._ctx.set_line_width(float(stroke_width))
            self._set_cap(cap)
            self._ctx.stroke()

    def draw_image_rgba(
        self,
        rgba_array: np.ndarray,
        x: float,
        y: float,
        w: float | None = None,
        h: float | None = None,
        alpha: float = 1.0,
        *,
        cache_image: bool = True,
        blend_mode: str = "normal",
        high_quality_scale: bool = False,
    ) -> None:
        _ = cache_image
        arr = np.ascontiguousarray(rgba_array, dtype=np.uint8)
        ih, iw = arr.shape[:2]
        a_mult = max(0.0, min(1.0, float(alpha)))
        alpha_chan = (arr[:, :, 3:4].astype(np.float32) / 255.0) * a_mult
        rgb_pre = np.round(arr[:, :, :3].astype(np.float32) * alpha_chan).astype(np.uint8)
        bgra = np.empty((ih, iw, 4), dtype=np.uint8)
        bgra[:, :, 0] = rgb_pre[:, :, 2]
        bgra[:, :, 1] = rgb_pre[:, :, 1]
        bgra[:, :, 2] = rgb_pre[:, :, 0]
        bgra[:, :, 3] = np.round(arr[:, :, 3].astype(np.float32) * a_mult).astype(np.uint8)
        img_surf = self._cairo.ImageSurface.create_for_data(
            bgra, self._cairo.FORMAT_ARGB32, iw, ih, iw * 4
        )
        dst_w = float(w if w is not None else iw)
        dst_h = float(h if h is not None else ih)
        self._ctx.save()
        if str(blend_mode or "normal").strip().lower() == "multiply":
            self._ctx.set_operator(self._cairo.OPERATOR_MULTIPLY)
        self._ctx.translate(float(x), float(y))
        self._ctx.scale(dst_w / iw, dst_h / ih)
        self._ctx.set_source_surface(img_surf, 0.0, 0.0)
        if high_quality_scale and hasattr(self._cairo, "FILTER_BEST"):
            self._ctx.get_source().set_filter(self._cairo.FILTER_BEST)
        self._ctx.paint()
        self._ctx.restore()

    def draw_text(
        self,
        text: str,
        x: float,
        y: float,
        size: float = 18.0,
        color: RGBA = (30, 30, 30, 255),
        serif: bool = False,
    ) -> None:
        self._ctx.save()
        family = "Serif" if serif else "Sans"
        self._ctx.select_font_face(family, self._cairo.FONT_SLANT_NORMAL, self._cairo.FONT_WEIGHT_BOLD)
        self._ctx.set_font_size(float(size))
        self._set_color(color)
        self._ctx.move_to(float(x), float(y))
        self._ctx.show_text(text)
        self._ctx.restore()

    def measure_text_width(self, text: str, size: float = 18.0, serif: bool = False) -> float:
        self._ctx.save()
        family = "Serif" if serif else "Sans"
        self._ctx.select_font_face(family, self._cairo.FONT_SLANT_NORMAL, self._cairo.FONT_WEIGHT_BOLD)
        self._ctx.set_font_size(float(size))
        ext = self._ctx.text_extents(text)
        self._ctx.restore()
        return float(ext.x_advance)

    def to_numpy_rgba(self) -> np.ndarray:
        self._surface.flush()
        buf = np.frombuffer(self._surface.get_data(), dtype=np.uint8).reshape(
            self.height, self.width, 4
        )
        rgba = np.empty_like(buf)
        rgba[:, :, 0] = buf[:, :, 2]
        rgba[:, :, 1] = buf[:, :, 1]
        rgba[:, :, 2] = buf[:, :, 0]
        rgba[:, :, 3] = buf[:, :, 3]
        return rgba

    def save_png(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._surface.flush()
        self._surface.write_to_png(str(path))
        return path


def create_canvas(width: int, height: int, backend: BackendName = "auto") -> Canvas2D:
    """Instantiate SkiaCanvas2D (primary) or CairoCanvas2D (fallback)."""
    if backend == "skia":
        return SkiaCanvas2D(width, height)
    if backend == "pycairo":
        return CairoCanvas2D(width, height)
    try:
        return SkiaCanvas2D(width, height)
    except ImportError:
        return CairoCanvas2D(width, height)
