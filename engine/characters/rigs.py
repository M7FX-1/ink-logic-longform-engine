"""Dual Character Rigs: Parametric Stickman + Host 3A Layered-Anchor Rig."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from engine.characters.expressions import (
    FaceRigParams,
    IdleLifeState,
    compute_idle_state,
)
from engine.render.backend import Canvas2D, RGBA, create_canvas

INK_COLOR: RGBA = (28, 26, 24, 255)
PAPER_WHITE: RGBA = (252, 248, 240, 255)
TONGUE_WARM: RGBA = (196, 98, 92, 255)
MOUTH_DARK: RGBA = (48, 28, 28, 255)
SWEAT_BLUE: RGBA = (118, 178, 218, 220)
ACCENT_GOLD: RGBA = (214, 152, 54, 255)

ActingMode = Literal["lip_sync", "pantomime"]


def _boil_offset(seed: int, frame_boil_idx: int, key: int, amp_px: float = 1.0) -> float:
    """Deterministic 7.5 fps ink line boil jitter."""
    digest = hashlib.sha256(f"{seed}:{frame_boil_idx}:{key}".encode("utf-8")).digest()
    val = (int.from_bytes(digest[:4], "big") / 0xFFFFFFFF) * 2.0 - 1.0
    return val * amp_px


class ParametricFaceRenderer:
    """Silhouette-first parametric face renderer (brows 5.5-6.5px, eyes, Preston Blair visemes)."""

    def draw_face(
        self,
        canvas: Canvas2D,
        face_cx: float,
        face_cy: float,
        face_w: float,
        face_h: float,
        params: FaceRigParams,
        idle: IdleLifeState | None = None,
        viseme: str | None = None,
        acting_mode: ActingMode = "lip_sync",
        ink_color: RGBA = INK_COLOR,
    ) -> None:
        s = min(face_w, face_h) / 140.0  # Normalize to 140px canonical face box
        blink = idle.blink_closed if idle else 0.0
        sac_x = idle.saccade_dx if idle else 0.0
        sac_y = idle.saccade_dy if idle else 0.0

        eye_sep = 28.0 * s
        eye_y = face_cy - 10.0 * s
        eye_rx = 12.0 * s
        eye_ry_base = 14.0 * s

        # 1. Eyebrows (thickest facial feature: 5.5-6.5 px at canonical scale)
        brow_stroke = max(5.5, min(6.5, params.brow_stroke_px)) * s
        for side, sign in (("L", -1.0), ("R", 1.0)):
            bx = face_cx + sign * eye_sep
            by = face_cy + (params.brow_l_y if side == "L" else params.brow_r_y) * s
            tilt = params.brow_l_tilt_deg if side == "L" else params.brow_r_tilt_deg
            arch = (params.brow_l_arch if side == "L" else params.brow_r_arch) * s
            bw = 17.0 * s
            rad = math.radians(tilt)
            dx = bw * math.cos(rad)
            dy = bw * math.sin(rad)
            p0 = (bx - dx, by - dy)
            p3 = (bx + dx, by + dy)
            p1 = (bx - dx * 0.35, by - dy * 0.35 - arch)
            p2 = (bx + dx * 0.35, by + dy * 0.35 - arch)
            canvas.draw_cubic_bezier(p0, p1, p2, p3, stroke=ink_color, stroke_width=brow_stroke)

        # 2. Eyes
        for side, sign in (("L", -1.0), ("R", 1.0)):
            ex = face_cx + sign * eye_sep
            open_ratio = (params.eye_open_l if side == "L" else params.eye_open_r) * (1.0 - 0.92 * blink)
            open_ratio = max(0.06, open_ratio)

            if params.happy_arc > 0.6 and blink < 0.5:
                # ^ ^ happy arcs at excited >= 0.9
                canvas.draw_cubic_bezier(
                    (ex - 12 * s, eye_y + 4 * s),
                    (ex - 4 * s, eye_y - 12 * s),
                    (ex + 4 * s, eye_y - 12 * s),
                    (ex + 12 * s, eye_y + 4 * s),
                    stroke=ink_color,
                    stroke_width=3.6 * s,
                )
                continue

            if open_ratio < 0.16:
                # Closed blink line
                canvas.draw_cubic_bezier(
                    (ex - eye_rx, eye_y),
                    (ex - eye_rx * 0.3, eye_y + 3 * s),
                    (ex + eye_rx * 0.3, eye_y + 3 * s),
                    (ex + eye_rx, eye_y),
                    stroke=ink_color,
                    stroke_width=3.2 * s,
                )
                continue

            ry = eye_ry_base * open_ratio
            canvas.draw_ellipse(ex, eye_y, eye_rx, ry, fill=PAPER_WHITE, stroke=ink_color, stroke_width=2.6 * s)

            # Pupil + specular highlight
            gx = max(-0.5, min(0.5, params.gaze_x + sac_x)) * (eye_rx * 0.45)
            gy = max(-0.5, min(0.5, params.gaze_y + sac_y)) * (ry * 0.45)
            p_rad = max(2.2 * s, 6.0 * s * params.pupil_scale)
            p_rad = min(p_rad, min(eye_rx, ry) * 0.78)
            canvas.draw_circle(ex + gx, eye_y + gy, p_rad, fill=ink_color)
            if p_rad >= 3.0 * s:
                canvas.draw_circle(ex + gx - p_rad * 0.32, eye_y + gy - p_rad * 0.32, max(1.2 * s, p_rad * 0.28), fill=PAPER_WHITE)

            # Heavy flat upper lid (angry / sarcastic / proud)
            if params.flat_top_lid > 0.15:
                lid_y = eye_y - ry * (1.0 - params.flat_top_lid * 0.85)
                canvas.draw_line(ex - eye_rx - 1 * s, lid_y, ex + eye_rx + 1 * s, lid_y, stroke=ink_color, stroke_width=3.2 * s)

            # Drooping outer lid (sad / worried)
            if params.droop_outer_lid > 0.2:
                drop = params.droop_outer_lid * 7.0 * s
                if sign < 0:
                    canvas.draw_line(ex - eye_rx, eye_y - ry * 0.2 + drop, ex + eye_rx * 0.6, eye_y - ry * 0.7, stroke=ink_color, stroke_width=2.8 * s)
                else:
                    canvas.draw_line(ex - eye_rx * 0.6, eye_y - ry * 0.7, ex + eye_rx, eye_y - ry * 0.2 + drop, stroke=ink_color, stroke_width=2.8 * s)

        # 3. Mouth (Lip-sync Preston Blair viseme + emotion modulation OR closed expression)
        mouth_cx = face_cx
        mouth_cy = face_cy + 30.0 * s
        use_viseme = acting_mode == "lip_sync" and viseme is not None and viseme != "X"

        if use_viseme and viseme is not None:
            self._draw_viseme_mouth(canvas, mouth_cx, mouth_cy, s, viseme, params, ink_color)
        else:
            self._draw_expression_mouth(canvas, mouth_cx, mouth_cy, s, params, ink_color)

        # 4. Micro-accents (contained inside face bounding box)
        if params.accent == "question":
            canvas.draw_text("?", face_cx + face_w * 0.34, face_cy - face_h * 0.28, size=24.0 * s, color=ACCENT_GOLD)
        elif params.accent == "starburst":
            sx, sy = face_cx + face_w * 0.34, face_cy - face_h * 0.32
            for ang in (-35, 0, 35):
                r_ang = math.radians(ang - 45)
                canvas.draw_line(
                    sx + 4 * s * math.cos(r_ang), sy + 4 * s * math.sin(r_ang),
                    sx + 14 * s * math.cos(r_ang), sy + 14 * s * math.sin(r_ang),
                    stroke=ACCENT_GOLD, stroke_width=3.0 * s,
                )
        elif params.accent == "shock_lines":
            for sign in (-1.0, 1.0):
                lx = face_cx + sign * face_w * 0.42
                canvas.draw_line(lx, face_cy - 28 * s, lx + sign * 8 * s, face_cy - 36 * s, stroke=ink_color, stroke_width=2.5 * s)
                canvas.draw_line(lx, face_cy - 12 * s, lx + sign * 10 * s, face_cy - 14 * s, stroke=ink_color, stroke_width=2.5 * s)
        elif params.accent == "sweat_drop":
            dx, dy = face_cx + face_w * 0.33, face_cy - face_h * 0.16
            canvas.draw_ellipse(dx, dy, 4.5 * s, 7.5 * s, fill=SWEAT_BLUE, stroke=ink_color, stroke_width=1.6 * s)

    def _draw_expression_mouth(
        self,
        canvas: Canvas2D,
        mx: float,
        my: float,
        s: float,
        params: FaceRigParams,
        ink_color: RGBA,
    ) -> None:
        mw = 22.0 * params.mouth_width * s
        curve = params.mouth_curve * 1.4 * s
        skew = params.mouth_skew * 6.0 * s

        if params.mouth_open >= 0.35:
            ry = max(4.0 * s, 10.5 * params.mouth_open * s)
            rx = max(7.0 * s, mw * 0.72)
            canvas.draw_ellipse(mx, my + 2 * s, rx, ry, fill=MOUTH_DARK, stroke=ink_color, stroke_width=2.8 * s)
            if ry > 7.0 * s:
                canvas.draw_ellipse(mx, my + ry * 0.48, rx * 0.55, ry * 0.32, fill=TONGUE_WARM)
            return

        if params.mouth_wavy > 0.5:
            pts = [
                (mx - mw, my - skew * 0.4),
                (mx - mw * 0.35, my - 4.5 * s),
                (mx + mw * 0.35, my + 4.5 * s),
                (mx + mw, my + skew * 0.4),
            ]
            canvas.draw_polyline(pts, stroke=ink_color, stroke_width=3.2 * s)
            return

        p0 = (mx - mw, my - curve * 0.4 - skew * 0.5)
        p3 = (mx + mw, my - curve * 0.4 + skew * 0.5)
        p1 = (mx - mw * 0.35, my + curve)
        p2 = (mx + mw * 0.35, my + curve)
        canvas.draw_cubic_bezier(p0, p1, p2, p3, stroke=ink_color, stroke_width=3.4 * s)

    def _draw_viseme_mouth(
        self,
        canvas: Canvas2D,
        mx: float,
        my: float,
        s: float,
        viseme: str,
        params: FaceRigParams,
        ink_color: RGBA,
    ) -> None:
        # Additive emotion modulation on top of Preston Blair A-H shapes
        w_mult = max(0.75, min(1.25, params.mouth_width))
        cy = my - params.corner_y_mod * 0.6 * s

        if viseme == "A":  # Closed bilabial press
            canvas.draw_line(mx - 16 * w_mult * s, cy, mx + 16 * w_mult * s, cy, stroke=ink_color, stroke_width=3.8 * s)
        elif viseme == "B":  # Teeth together / narrow horizontal
            canvas.draw_ellipse(mx, cy, 18 * w_mult * s, 5.0 * s, fill=PAPER_WHITE, stroke=ink_color, stroke_width=2.6 * s)
            canvas.draw_line(mx - 15 * w_mult * s, cy, mx + 15 * w_mult * s, cy, stroke=ink_color, stroke_width=1.4 * s)
        elif viseme == "C":  # Open-mid oval
            canvas.draw_ellipse(mx, cy + 2 * s, 16 * w_mult * s, 8.5 * s, fill=MOUTH_DARK, stroke=ink_color, stroke_width=2.6 * s)
        elif viseme == "D":  # Wide open
            canvas.draw_ellipse(mx, cy + 4 * s, 18 * w_mult * s, 14.0 * s, fill=MOUTH_DARK, stroke=ink_color, stroke_width=2.8 * s)
            canvas.draw_ellipse(mx, cy + 12 * s, 10 * w_mult * s, 4.5 * s, fill=TONGUE_WARM)
        elif viseme == "E":  # Rounded O
            canvas.draw_ellipse(mx, cy + 2 * s, 11 * s, 11 * s, fill=MOUTH_DARK, stroke=ink_color, stroke_width=2.8 * s)
        elif viseme == "F":  # Tightly pursed oo/w
            canvas.draw_circle(mx, cy + 2 * s, 6.5 * s, fill=MOUTH_DARK, stroke=ink_color, stroke_width=2.8 * s)
        elif viseme == "G":  # Labiodental (upper teeth on lower lip)
            canvas.draw_ellipse(mx, cy + 1 * s, 15 * w_mult * s, 5.5 * s, fill=PAPER_WHITE, stroke=ink_color, stroke_width=2.6 * s)
            canvas.draw_line(mx - 12 * w_mult * s, cy + 3 * s, mx + 12 * w_mult * s, cy + 3 * s, stroke=ink_color, stroke_width=2.2 * s)
        elif viseme == "H":  # L-shape with visible tongue tip
            canvas.draw_ellipse(mx, cy + 2 * s, 16 * w_mult * s, 9.0 * s, fill=MOUTH_DARK, stroke=ink_color, stroke_width=2.6 * s)
            canvas.draw_ellipse(mx, cy - 1 * s, 8 * s, 3.5 * s, fill=TONGUE_WARM)
        else:
            self._draw_expression_mouth(canvas, mx, my, s, params, ink_color)


class StickmanRig:
    """100% parametric Bezier head/face + 2-segment FK/IK ink limbs + 7.5 fps ink boil."""

    def __init__(self, face_renderer: ParametricFaceRenderer | None = None) -> None:
        self.face_renderer = face_renderer or ParametricFaceRenderer()

    def render(
        self,
        canvas: Canvas2D,
        anchor_xy: tuple[float, float],
        scale: float,
        params: FaceRigParams,
        t_s: float = 0.0,
        seed: int = 20261211,
        viseme: str | None = None,
        acting_mode: ActingMode = "pantomime",
        head_turn_delta_deg: float = 0.0,
    ) -> tuple[float, float, float, float]:
        """Render stickman onto canvas and return head bounding box (x, y, w, h)."""
        idle = compute_idle_state(t_s, seed=seed, head_turn_delta_deg=head_turn_delta_deg)
        boil_idx = int(t_s * 7.5)
        bx = _boil_offset(seed, boil_idx, 1, 0.9)
        by = _boil_offset(seed, boil_idx, 2, 0.9)

        cx = anchor_xy[0] * canvas.width
        cy = anchor_xy[1] * canvas.height + idle.breath_body_dy
        s = scale

        shoulder_y = cy - 42 * s
        hip_y = cy + 68 * s
        head_r = 58 * s
        head_cx = cx + params.head_dx * s + bx * 0.5
        head_cy = shoulder_y - head_r - 12 * s + params.head_dy * s + idle.breath_head_dy

        stroke_w = 5.0 * s

        # Torso (slightly curved ink spine)
        canvas.draw_cubic_bezier(
            (cx + bx, shoulder_y),
            (cx + bx - 4 * s, (shoulder_y + hip_y) * 0.5),
            (cx + bx + 3 * s, (shoulder_y + hip_y) * 0.5),
            (cx + bx, hip_y),
            stroke=INK_COLOR,
            stroke_width=stroke_w,
        )

        # 2-segment Legs (FK/IK)
        for sign in (-1.0, 1.0):
            knee = (cx + sign * 18 * s + bx, hip_y + 42 * s)
            foot = (cx + sign * 28 * s + bx, hip_y + 84 * s)
            canvas.draw_polyline([(cx + bx, hip_y), knee, foot], stroke=INK_COLOR, stroke_width=stroke_w)

        # 2-segment Arms driven by pose
        l_elbow, l_hand, r_elbow, r_hand = self._pose_arms(cx, shoulder_y, head_cx, head_cy, s, params.pose)
        canvas.draw_polyline([(cx, shoulder_y + 6 * s), l_elbow, l_hand], stroke=INK_COLOR, stroke_width=stroke_w)
        canvas.draw_polyline([(cx, shoulder_y + 6 * s), r_elbow, r_hand], stroke=INK_COLOR, stroke_width=stroke_w)

        # Head + Parametric Face inheriting head affine transform
        canvas.save()
        canvas.translate(head_cx, head_cy)
        canvas.rotate(params.head_tilt_deg)
        canvas.draw_circle(0.0, 0.0, head_r, fill=PAPER_WHITE, stroke=INK_COLOR, stroke_width=4.5 * s)
        self.face_renderer.draw_face(
            canvas,
            face_cx=0.0,
            face_cy=0.0,
            face_w=head_r * 1.9,
            face_h=head_r * 1.9,
            params=params,
            idle=idle,
            viseme=viseme,
            acting_mode=acting_mode,
        )
        canvas.restore()

        return (head_cx - head_r, head_cy - head_r, head_r * 2, head_r * 2)

    @staticmethod
    def _pose_arms(
        cx: float,
        sy: float,
        hcx: float,
        hcy: float,
        s: float,
        pose: str,
    ) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]]:
        if pose in {"both_hands_raised", "excited"}:
            return (
                (cx - 38 * s, sy - 10 * s), (cx - 52 * s, sy - 44 * s),
                (cx + 38 * s, sy - 10 * s), (cx + 52 * s, sy - 44 * s),
            )
        if pose == "hands_on_hips":
            return (
                (cx - 34 * s, sy + 28 * s), (cx - 12 * s, sy + 52 * s),
                (cx + 34 * s, sy + 28 * s), (cx + 12 * s, sy + 52 * s),
            )
        if pose == "chin_stroke":
            return (
                (cx - 26 * s, sy + 36 * s), (cx - 18 * s, sy + 64 * s),
                (cx + 34 * s, sy + 18 * s), (hcx + 12 * s, hcy + 42 * s),
            )
        if pose == "index_up":
            return (
                (cx - 26 * s, sy + 34 * s), (cx - 22 * s, sy + 62 * s),
                (cx + 36 * s, sy - 4 * s), (cx + 42 * s, sy - 42 * s),
            )
        if pose in {"hands_framing_face", "defensive_hands"}:
            return (
                (cx - 36 * s, sy - 8 * s), (hcx - 46 * s, hcy + 12 * s),
                (cx + 36 * s, sy - 8 * s), (hcx + 46 * s, hcy + 12 * s),
            )
        if pose == "head_scratch":
            return (
                (cx - 24 * s, sy + 34 * s), (cx - 20 * s, sy + 62 * s),
                (cx + 36 * s, sy - 18 * s), (hcx + 38 * s, hcy - 28 * s),
            )
        if pose == "clenched_fist":
            return (
                (cx - 32 * s, sy + 24 * s), (cx - 24 * s, sy + 44 * s),
                (cx + 42 * s, sy + 12 * s), (cx + 64 * s, sy - 2 * s),
            )
        if pose in {"open_palm_explain", "open_palms", "slight_shrug"}:
            return (
                (cx - 38 * s, sy + 24 * s), (cx - 56 * s, sy + 8 * s),
                (cx + 38 * s, sy + 24 * s), (cx + 56 * s, sy + 8 * s),
            )
        return (
            (cx - 26 * s, sy + 34 * s), (cx - 28 * s, sy + 66 * s),
            (cx + 26 * s, sy + 34 * s), (cx + 28 * s, sy + 66 * s),
        )


@dataclass(frozen=True)
class PlateCalibration:
    neck_pivot: tuple[float, float]  # Normalized [0..1] in body plate
    head_pivot: tuple[float, float]  # Normalized [0..1] in head plate
    face_anchor_box: tuple[float, float, float, float]  # (cx, cy, w, h) normalized in head plate


class LayeredAnchor3ARig:
    """Host '3A' layered-anchor rig: blank body plate + neck-pivoted head + parametric face."""

    def __init__(
        self,
        body_rgba: np.ndarray,
        head_rgba: np.ndarray,
        calibration: PlateCalibration,
        face_renderer: ParametricFaceRenderer | None = None,
    ) -> None:
        self.body_rgba = body_rgba
        self.head_rgba = head_rgba
        self.calibration = calibration
        self.face_renderer = face_renderer or ParametricFaceRenderer()

    @staticmethod
    def _load_rgba_plate(plate_dir: Path, candidates: tuple[str, ...]) -> np.ndarray:
        for name in candidates:
            p = plate_dir / name
            if not p.is_file():
                continue
            if p.suffix == ".npy":
                return np.load(p)
            import cv2

            img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
            if img is None:
                raise FileNotFoundError(f"Failed to decode plate image: {p}")
            if img.ndim == 2:
                return cv2.cvtColor(img, cv2.COLOR_GRAY2RGBA)
            if img.shape[2] == 3:
                return cv2.cvtColor(img, cv2.COLOR_BGR2RGBA)
            return cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)
        raise FileNotFoundError(f"No plate file found in {plate_dir} among {candidates}")

    @classmethod
    def from_directory(cls, plate_dir: Path) -> LayeredAnchor3ARig:
        """Load body plate, head plate (.png or .npy), and anchor calibration JSON."""
        plate_dir = Path(plate_dir)
        cal_path = next(
            (plate_dir / name for name in ("3a_rig_config.json", "calibration.json") if (plate_dir / name).is_file()),
            plate_dir / "calibration.json",
        )
        cal_raw = json.loads(cal_path.read_text(encoding="utf-8"))
        cal = PlateCalibration(
            neck_pivot=(float(cal_raw["neck_pivot"][0]), float(cal_raw["neck_pivot"][1])),
            head_pivot=(float(cal_raw["head_pivot"][0]), float(cal_raw["head_pivot"][1])),
            face_anchor_box=(
                float(cal_raw["face_anchor_box"][0]),
                float(cal_raw["face_anchor_box"][1]),
                float(cal_raw["face_anchor_box"][2]),
                float(cal_raw["face_anchor_box"][3]),
            ),
        )
        body_rgba = cls._load_rgba_plate(plate_dir, ("3A_blank_plate.png", "body_plate.png", "body_plate.npy"))
        head_rgba = cls._load_rgba_plate(plate_dir, ("3A_head_plate.png", "head_plate.png", "head_plate.npy"))
        return cls(body_rgba=body_rgba, head_rgba=head_rgba, calibration=cal)

    def render(
        self,
        canvas: Canvas2D,
        anchor_xy: tuple[float, float],
        scale: float,
        params: FaceRigParams,
        t_s: float = 0.0,
        seed: int = 20261211,
        viseme: str | None = None,
        acting_mode: ActingMode = "lip_sync",
        head_turn_delta_deg: float = 0.0,
    ) -> tuple[float, float, float, float]:
        """Composite 3A body, neck-pivoted head, and registered parametric face."""
        idle = compute_idle_state(t_s, seed=seed, head_turn_delta_deg=head_turn_delta_deg)
        bh, bw = self.body_rgba.shape[:2]
        hh, hw = self.head_rgba.shape[:2]

        breath_scale = 1.0 + 0.008 * math.sin(2.0 * math.pi * 0.28 * t_s)
        sway_deg = 0.75 * math.sin(2.0 * math.pi * 0.22 * t_s + 0.5)
        eff_scale = scale * breath_scale
        body_w = bw * eff_scale
        body_h = bh * eff_scale
        body_cx = anchor_xy[0] * canvas.width
        body_cy = anchor_xy[1] * canvas.height + idle.breath_body_dy
        body_x = body_cx - body_w * 0.5
        body_y = body_cy - body_h * 0.5

        # 1. Body plate (with subtle breathing scale & gentle micro-sway)
        canvas.save()
        canvas.translate(body_cx, body_cy)
        canvas.rotate(sway_deg)
        canvas.draw_image_rgba(self.body_rgba, -body_w * 0.5, -body_h * 0.5, body_w, body_h)
        canvas.restore()

        # 2. Neck-pivoted Head plate + Face overlay inheriting head affine transforms
        neck_x = body_x + self.calibration.neck_pivot[0] * body_w + params.head_dx * scale
        neck_y = body_y + self.calibration.neck_pivot[1] * body_h + params.head_dy * scale + idle.breath_head_dy

        head_w = hw * scale
        head_h = hh * scale
        hp_x = self.calibration.head_pivot[0] * head_w
        hp_y = self.calibration.head_pivot[1] * head_h

        canvas.save()
        canvas.translate(neck_x, neck_y)
        canvas.rotate(params.head_tilt_deg)
        canvas.draw_image_rgba(self.head_rgba, -hp_x, -hp_y, head_w, head_h)

        fcx = -hp_x + self.calibration.face_anchor_box[0] * head_w
        fcy = -hp_y + self.calibration.face_anchor_box[1] * head_h
        fw = self.calibration.face_anchor_box[2] * head_w
        fh = self.calibration.face_anchor_box[3] * head_h
        self.face_renderer.draw_face(
            canvas,
            face_cx=fcx,
            face_cy=fcy,
            face_w=fw,
            face_h=fh,
            params=params,
            idle=idle,
            viseme=viseme,
            acting_mode=acting_mode,
        )
        canvas.restore()

        return (neck_x - hp_x, neck_y - hp_y, head_w, head_h)


def generate_synthetic_3a_plates(out_dir: Path, backend: str = "auto") -> LayeredAnchor3ARig:
    """Generate a synthetic ink-and-watercolor Host 3A test plate in tmp_path (never committed)."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # Synthetic 3A body plate (220 x 260): warm coat + ink collar
    body_c = create_canvas(220, 260, backend=backend)  # type: ignore[arg-type]
    body_c.clear((0, 0, 0, 0))
    body_c.draw_polyline(
        [(55, 250), (65, 110), (110, 95), (155, 110), (165, 250)],
        stroke=INK_COLOR,
        stroke_width=4.5,
        fill=(74, 98, 122, 255),
        closed=True,
    )
    body_c.draw_polyline(
        [(90, 102), (110, 145), (130, 102)],
        stroke=INK_COLOR,
        stroke_width=3.5,
        fill=(238, 232, 218, 255),
        closed=True,
    )
    body_rgba = body_c.to_numpy_rgba()

    # Synthetic 3A blank-face head plate (180 x 180): warm watercolor skin + hair silhouette
    head_c = create_canvas(180, 180, backend=backend)  # type: ignore[arg-type]
    head_c.clear((0, 0, 0, 0))
    # Hair back
    head_c.draw_ellipse(90, 74, 66, 62, fill=(58, 44, 38, 255), stroke=INK_COLOR, stroke_width=4.0)
    # Blank face oval
    head_c.draw_ellipse(90, 92, 54, 62, fill=(244, 224, 202, 255), stroke=INK_COLOR, stroke_width=4.0)
    # Hair bangs sweep
    head_c.draw_cubic_bezier(
        (42, 68), (70, 32), (115, 30), (140, 62),
        stroke=INK_COLOR, stroke_width=4.0, fill=(58, 44, 38, 255), closed=True,
    )
    head_rgba = head_c.to_numpy_rgba()

    cal = PlateCalibration(
        neck_pivot=(0.50, 0.38),
        head_pivot=(0.50, 0.88),
        face_anchor_box=(0.50, 0.56, 0.58, 0.58),
    )

    np.save(out_dir / "body_plate.npy", body_rgba)
    np.save(out_dir / "head_plate.npy", head_rgba)
    (out_dir / "calibration.json").write_text(
        json.dumps(
            {
                "neck_pivot": list(cal.neck_pivot),
                "head_pivot": list(cal.head_pivot),
                "face_anchor_box": list(cal.face_anchor_box),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return LayeredAnchor3ARig(body_rgba=body_rgba, head_rgba=head_rgba, calibration=cal)
