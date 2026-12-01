"""Render Lunar Bad Apple!! videos from match metadata (``matches.json``).

Cuts each matched region directly from the original high-resolution NASA lunar
maps (``data/moon/lroc_color_poles_8k.tif`` and ``data/moon/ldem_16.tif``) using
the exact rotation, mirroring, inversion, and threshold tone-mapping parameters
stored in ``data/moon-chosen/matches.json``, and encodes an H.264 MP4 with
time-aligned audio from ``data/bad-apple.mp4``.

Usage:
    # Render real lunar video from all matched frames (or a sub-range)
    python render.py --output output/lunar_bad_apple.mp4
    python render.py --start 1150 --end 1269 --output output/pilot_real.mp4

    # Render 3-panel side-by-side comparison (Original | Binary Moon | Real Moon)
    python render.py --start 1150 --end 1269 --layout compare --output output/pilot_compare.mp4

    # Render raw vs threshold tone-mapping comparison in motion
    python render.py --start 1150 --end 1269 --layout compare-tone --output output/pilot_tone.mp4
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

import match


def find_ffmpeg() -> str | None:
    """Locate an ffmpeg executable on PATH or via ``imageio_ffmpeg``."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def to_bgr(img: np.ndarray) -> np.ndarray:
    """Ensure an image is 3-channel uint8 BGR."""
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img


def lunar_lat_lon_str(rec: dict[str, object]) -> str:
    """Convert equirectangular pixel center (0° lon centered) to lunar lat/lon string."""
    mw = float(rec.get("orig_map_width", 0) or 0)
    mh = float(rec.get("orig_map_height", 0) or 0)
    if mw <= 0 or mh <= 0:
        return ""
    cx = float(rec["orig_cx"])
    cy = float(rec["orig_cy"])
    lon = (cx / mw - 0.5) * 360.0
    lat = (0.5 - cy / mh) * 180.0
    ns = "N" if lat >= 0 else "S"
    ew = "E" if lon >= 0 else "W"
    return f"{abs(lat):4.1f}{ns}, {abs(lon):5.1f}{ew}"


def draw_hud(frame_bgr: np.ndarray, rec: dict[str, object]) -> np.ndarray:
    """Draw a compact translucent telemetry bar at the bottom of a real lunar frame."""
    out = frame_bgr.copy()
    h, w = out.shape[:2]
    bar_h = max(22, int(h * 0.065))
    overlay = out.copy()
    cv2.rectangle(overlay, (0, h - bar_h), (w, h), (12, 12, 16), -1)
    cv2.addWeighted(overlay, 0.62, out, 0.38, 0, out)

    tags = [f"{float(rec['angle']):.1f}deg"]
    if rec.get("flip_h"):
        tags.append("flip")
    if rec.get("inverted"):
        tags.append("inv")
    coord = lunar_lat_lon_str(rec)
    text = (
        f"#{int(rec['frame_index']):05d} | {rec['map_kind']}/s{rec['scale']}/{rec['quantile']} "
        f"({','.join(tags)}) | {coord} | acc {float(rec['accuracy']) * 100:.1f}%"
    )
    font_scale = max(0.35, min(0.5, w / 1150.0))
    cv2.putText(
        out,
        text,
        (8, h - max(6, bar_h // 4)),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (230, 235, 245),
        1,
        cv2.LINE_AA,
    )
    return out


def make_labeled_panel(
    img_bgr: np.ndarray, title: str, header_h: int = 28
) -> np.ndarray:
    """Attach a crisp dark header label above a panel image."""
    h, w = img_bgr.shape[:2]
    canvas = np.full((h + header_h, w, 3), 18, dtype=np.uint8)
    canvas[header_h:, :] = img_bgr
    cv2.putText(
        canvas,
        title,
        (10, header_h - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (235, 238, 245),
        1,
        cv2.LINE_AA,
    )
    return canvas


def load_binary_frame_for_compare(
    rec: dict[str, object], binary_dir: Path, size: tuple[int, int]
) -> np.ndarray:
    """Load matched binary PNG (or resample from lunar binary pyramid if not saved)."""
    cached_path = binary_dir / str(rec["frame"])
    if cached_path.exists():
        img = cv2.imread(str(cached_path), cv2.IMREAD_GRAYSCALE)
    else:
        M_bin = match.load_binary_uint8(Path(str(rec["binary_map"])))
        img = (
            match.sample_binary_patch_exact(
                M_bin,
                float(rec["cx"]),
                float(rec["cy"]),
                int(rec["w"]),
                int(rec["h"]),
                float(rec["angle"]),
                bool(rec["flip_h"]),
                bool(rec["inverted"]),
            )
            * 255
        )
    resized = cv2.resize(img, size, interpolation=cv2.INTER_NEAREST)
    return to_bgr(resized)


def build_frame_image(
    rec: dict[str, object],
    layout: str,
    panel_size: tuple[int, int],
    source_cache: dict[str, tuple[np.ndarray, tuple[int, int]]],
    frames_dir: Path,
    binary_dir: Path,
    real_tone: str,
    tone_gamma: float,
    hud: bool,
) -> np.ndarray:
    """Render one output video frame in BGR uint8."""
    if layout == "real":
        real_img = to_bgr(
            match.crop_real_lunar_patch(
                rec,
                source_cache,
                out_size=panel_size,
                tone_mode=real_tone,
                tone_gamma=tone_gamma,
            )
        )
        return draw_hud(real_img, rec) if hud else real_img

    # Load target Bad Apple!! frame
    target_path = frames_dir / str(rec["frame"])
    target_gray = cv2.imread(str(target_path), cv2.IMREAD_GRAYSCALE)
    if target_gray is None:
        raise FileNotFoundError(f"Target frame not found: {target_path}")
    target_bgr = to_bgr(
        cv2.resize(target_gray, panel_size, interpolation=cv2.INTER_NEAREST)
    )

    sep = np.full((panel_size[1] + 28, 4, 3), 45, dtype=np.uint8)
    acc_pct = float(rec["accuracy"]) * 100.0
    tags = [f"{float(rec['angle']):.1f}deg"]
    if rec.get("flip_h"):
        tags.append("flip")
    if rec.get("inverted"):
        tags.append("inv")
    pose_tag = ",".join(tags)

    if layout == "compare":
        bin_bgr = load_binary_frame_for_compare(rec, binary_dir, panel_size)
        real_bgr = to_bgr(
            match.crop_real_lunar_patch(
                rec,
                source_cache,
                out_size=panel_size,
                tone_mode=real_tone,
                tone_gamma=tone_gamma,
            )
        )
        if hud:
            real_bgr = draw_hud(real_bgr, rec)

        p1 = make_labeled_panel(target_bgr, f"Bad Apple!! ({rec['frame']})")
        p2 = make_labeled_panel(
            bin_bgr, f"Binary Match ({rec['map_kind']}/s{rec['scale']}/{rec['quantile']} {acc_pct:.1f}%)"
        )
        p3 = make_labeled_panel(
            real_bgr, f"Real Lunar Map ({real_tone}, {pose_tag})"
        )
        return np.concatenate([p1, sep, p2, sep, p3], axis=1)

    if layout == "compare-tone":
        raw_bgr = to_bgr(
            match.crop_real_lunar_patch(
                rec, source_cache, out_size=panel_size, tone_mode="raw"
            )
        )
        thr_bgr = to_bgr(
            match.crop_real_lunar_patch(
                rec,
                source_cache,
                out_size=panel_size,
                tone_mode="threshold",
                tone_gamma=tone_gamma,
            )
        )
        p1 = make_labeled_panel(target_bgr, f"Bad Apple!! ({rec['frame']})")
        p2 = make_labeled_panel(
            raw_bgr, f"Real Moon RAW ({rec['map_kind']}/s{rec['scale']})"
        )
        p3 = make_labeled_panel(
            thr_bgr, f"Real Moon THRESHOLD (g={tone_gamma}, {acc_pct:.1f}%)"
        )
        return np.concatenate([p1, sep, p2, sep, p3], axis=1)

    raise ValueError(f"Unsupported layout: {layout}")


def build_compare_kinds_frame(
    rec_color: dict[str, object],
    rec_ldem: dict[str, object],
    panel_size: tuple[int, int],
    source_cache: dict[str, tuple[np.ndarray, tuple[int, int]]],
    frames_dir: Path,
    real_tone: str,
    tone_gamma: float,
    hud: bool,
) -> np.ndarray:
    """Render 3-panel comparison: Bad Apple!! | Pure Color Moon | Pure LDEM Moon."""
    frame_name = str(rec_color["frame"])
    target_path = frames_dir / frame_name
    target_gray = cv2.imread(str(target_path), cv2.IMREAD_GRAYSCALE)
    if target_gray is None:
        raise FileNotFoundError(f"Target frame not found: {target_path}")
    target_bgr = to_bgr(
        cv2.resize(target_gray, panel_size, interpolation=cv2.INTER_NEAREST)
    )

    color_bgr = to_bgr(
        match.crop_real_lunar_patch(
            rec_color,
            source_cache,
            out_size=panel_size,
            tone_mode=real_tone,
            tone_gamma=tone_gamma,
        )
    )
    ldem_bgr = to_bgr(
        match.crop_real_lunar_patch(
            rec_ldem,
            source_cache,
            out_size=panel_size,
            tone_mode=real_tone,
            tone_gamma=tone_gamma,
        )
    )
    if hud:
        color_bgr = draw_hud(color_bgr, rec_color)
        ldem_bgr = draw_hud(ldem_bgr, rec_ldem)

    def _fmt_label(prefix: str, rec: dict[str, object]) -> str:
        acc = float(rec["accuracy"]) * 100.0
        tags = [f"{float(rec['angle']):.0f}deg"]
        if rec.get("flip_h"):
            tags.append("F")
        if rec.get("inverted"):
            tags.append("I")
        return f"{prefix} ({rec['quantile']}, {','.join(tags)}, {acc:.1f}%)"

    sep = np.full((panel_size[1] + 28, 4, 3), 45, dtype=np.uint8)
    p1 = make_labeled_panel(target_bgr, f"Bad Apple!! ({frame_name})")
    p2 = make_labeled_panel(color_bgr, _fmt_label("Color LROC", rec_color))
    p3 = make_labeled_panel(ldem_bgr, _fmt_label("LDEM LOLA", rec_ldem))
    return np.concatenate([p1, sep, p2, sep, p3], axis=1)


def _load_ui_font(candidates: tuple[str, ...], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    fonts_dir = Path(r"C:\Windows\Fonts")
    for name in candidates:
        p = fonts_dir / name
        if p.exists():
            return ImageFont.truetype(str(p), size=size)
    return ImageFont.load_default()


def crop_real_lunar_patch_hires(
    record: dict[str, object],
    source_cache: dict[str, tuple[np.ndarray, tuple[int, int]]],
    out_size: tuple[int, int],
    tone_mode: str = "threshold",
    tone_gamma: float = 0.55,
) -> np.ndarray:
    """Single-pass high-res warpAffine directly to ``out_size`` + fast LUT threshold curve.

    Avoids stair-step jaggies when upscaling s1 (128x96) to 1360x1020 by applying
    cubic interpolation on raw NASA lunar intensities first and running the
    threshold-centered S-curve via a 256-entry uint8 LUT at target resolution.
    """
    kind = str(record["map_kind"])
    src, (W, H) = source_cache[kind]

    orig_cx = float(record["orig_cx"])
    orig_cy = float(record["orig_cy"])
    orig_w = int(record["orig_w"])
    orig_h = int(record["orig_h"])
    angle = float(record["angle"])
    flip_h = bool(record["flip_h"])
    inverted = bool(record["inverted"])
    thresh_val = record.get("threshold")
    use_threshold = tone_mode == "threshold" and thresh_val is not None

    out_w, out_h = out_size
    rx, ry = match.rotated_half_extents(orig_w, orig_h, angle)
    x0 = max(0, int(math.floor(orig_cx - rx)) - 4)
    y0 = max(0, int(math.floor(orig_cy - ry)) - 4)
    x1 = min(W, int(math.ceil(orig_cx + rx)) + 5)
    y1 = min(H, int(math.ceil(orig_cy + ry)) + 5)

    roi = src[y0:y1, x0:x1]
    alpha = math.radians(angle)
    ca = math.cos(alpha)
    sa = math.sin(alpha)
    su = -1.0 if flip_h else 1.0
    sx = orig_w / float(out_w)
    sy = orig_h / float(out_h)
    uc_out = (out_w - 1) * 0.5
    vc_out = (out_h - 1) * 0.5

    a00 = su * ca * sx
    a01 = -sa * sy
    a10 = su * sa * sx
    a11 = ca * sy
    tx = (orig_cx - x0) - a00 * uc_out - a01 * vc_out
    ty = (orig_cy - y0) - a10 * uc_out - a11 * vc_out
    A = np.array([[a00, a01, tx], [a10, a11, ty]], dtype=np.float64)

    interp = cv2.INTER_CUBIC if out_w >= orig_w else cv2.INTER_AREA
    warped = cv2.warpAffine(
        roi,
        A,
        (out_w, out_h),
        flags=interp | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )

    if kind == "ldem":
        if use_threshold:
            patch_vis = match.apply_threshold_tone_curve(
                warped, float(thresh_val), gamma=tone_gamma, min_span=0.15
            )
        else:
            p_min = float(np.nanmin(warped))
            p_max = float(np.nanmax(warped))
            if p_max - p_min > 1e-6:
                norm = (warped - p_min) / (p_max - p_min) * 255.0
            else:
                norm = np.zeros_like(warped, dtype=np.float32)
            patch_vis = np.clip(norm, 0, 255).astype(np.uint8)
        patch_bgr = cv2.cvtColor(patch_vis, cv2.COLOR_GRAY2BGR)
    else:
        patch_bgr = np.clip(warped, 0, 255).astype(np.uint8)
        if use_threshold:
            ycrcb = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2YCrCb)
            y_ch = ycrcb[:, :, 0]
            sample = y_ch[::4, ::4].astype(np.float32)
            p_low = float(np.percentile(sample, 1.0))
            p_high = float(np.percentile(sample, 99.0))
            span_total = max(p_high - p_low, 8.0)
            t = float(thresh_val)
            r_neg = max(t - p_low, 0.25 * span_total, 8.0)
            r_pos = max(p_high - t, 0.25 * span_total, 8.0)

            vals = np.arange(256, dtype=np.float32)
            diff = vals - t
            u = np.where(diff < 0.0, diff / r_neg, diff / r_pos)
            u = np.clip(u, -1.0, 1.0)
            y_lut = 0.5 + 0.5 * np.sign(u) * (np.abs(u) ** float(tone_gamma))
            lut = np.clip(y_lut * 255.0, 0.0, 255.0).astype(np.uint8)
            ycrcb[:, :, 0] = cv2.LUT(y_ch, lut)
            patch_bgr = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)

    if inverted:
        patch_bgr = 255 - patch_bgr
    return patch_bgr


class OriginalVideoReader:
    """Frame-accurate sequential reader for the original Bad Apple!! MP4."""

    def __init__(self, video_path: Path, frames_dir: Path, size: tuple[int, int]) -> None:
        self.frames_dir = frames_dir
        self.size = size
        self.cap = cv2.VideoCapture(str(video_path)) if video_path.exists() else None
        self.next_pos = 0  # 0-based index of next frame cap.read() will return

    def get_frame(self, frame_index_1based: int, frame_name: str) -> np.ndarray:
        target_pos = max(0, frame_index_1based - 1)
        if self.cap is not None and self.cap.isOpened():
            if target_pos != self.next_pos:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, target_pos)
                self.next_pos = target_pos
            ok, frame = self.cap.read()
            if ok and frame is not None:
                self.next_pos += 1
                return cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)

        # Fallback to binarized frame if original video unavailable
        gray = cv2.imread(str(self.frames_dir / frame_name), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            return np.zeros((self.size[1], self.size[0], 3), dtype=np.uint8)
        return to_bgr(cv2.resize(gray, self.size, interpolation=cv2.INTER_NEAREST))

    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()


class ShowcaseRenderer:
    """1920x1080 widescreen showcase layout: large Lunar HUD + right Original PV & Map."""

    W = 1920
    H = 1080

    # Left main lunar stage (exact 4:3)
    MAIN_X, MAIN_Y, MAIN_W, MAIN_H = 24, 30, 1360, 1020
    MAIN_HUD_H = 44

    # Right sidebar cards (x: 1408..1896, width 488)
    SIDE_X, SIDE_W = 1408, 488
    PV_CARD_Y, PV_CARD_H = 30, 404
    PV_X, PV_Y, PV_W, PV_H = 1412, 68, 480, 360

    MAP_CARD_Y, MAP_CARD_H = 450, 286
    MAP_X, MAP_Y, MAP_W, MAP_H = 1412, 488, 480, 240

    INFO_CARD_Y, INFO_CARD_H = 752, 298

    def __init__(
        self,
        kind: str,
        source_cache: dict[str, tuple[np.ndarray, tuple[int, int]]],
        orig_video_path: Path,
        frames_dir: Path,
        total_frames: int,
        fps: float,
        real_tone: str,
        tone_gamma: float,
    ) -> None:
        self.kind = kind
        self.source_cache = source_cache
        self.total_frames = total_frames
        self.fps = fps
        self.real_tone = real_tone
        self.tone_gamma = tone_gamma
        self.orig_reader = OriginalVideoReader(
            orig_video_path, frames_dir, (self.PV_W, self.PV_H)
        )
        self.trail: deque[tuple[int, int]] = deque(maxlen=15)

        # Load crisp system fonts
        self.f_title = _load_ui_font(("seguisb.ttf", "arialbd.ttf"), 24)
        self.f_sub = _load_ui_font(("segoeui.ttf", "arial.ttf"), 14)
        self.f_hdr = _load_ui_font(("seguisb.ttf", "arialbd.ttf"), 14)
        self.f_mono_hdr = _load_ui_font(("consolab.ttf", "consola.ttf"), 14)
        self.f_hud = _load_ui_font(("consolab.ttf", "consola.ttf"), 17)
        self.f_label = _load_ui_font(("segoeui.ttf", "arial.ttf"), 13)
        self.f_val = _load_ui_font(("consolab.ttf", "consola.ttf"), 18)
        self.f_acc = _load_ui_font(("consolab.ttf", "consola.ttf"), 30)

        self.base_canvas = self._build_static_canvas()
        self.base_minimap = self._build_minimap_base()

    def _build_static_canvas(self) -> np.ndarray:
        # Deep space charcoal background (RGB -> converted to BGR at end)
        img = Image.new("RGB", (self.W, self.H), (11, 14, 20))
        draw = ImageDraw.Draw(img)

        card_bg = (18, 23, 34)
        border = (42, 52, 70)
        accent = (82, 205, 255)

        # Main stage frame
        draw.rectangle(
            [
                self.MAIN_X - 1,
                self.MAIN_Y - 1,
                self.MAIN_X + self.MAIN_W,
                self.MAIN_Y + self.MAIN_H,
            ],
            outline=border,
            width=1,
        )

        # Card 1: Original PV
        draw.rectangle(
            [
                self.SIDE_X,
                self.PV_CARD_Y,
                self.SIDE_X + self.SIDE_W - 1,
                self.PV_CARD_Y + self.PV_CARD_H - 1,
            ],
            fill=card_bg,
            outline=border,
            width=1,
        )
        draw.ellipse(
            [self.SIDE_X + 12, self.PV_CARD_Y + 14, self.SIDE_X + 20, self.PV_CARD_Y + 22],
            fill=accent,
        )
        draw.text(
            (self.SIDE_X + 28, self.PV_CARD_Y + 10),
            "ORIGINAL PV",
            font=self.f_hdr,
            fill=(226, 234, 246),
        )

        # Card 2: Lunar Surface Locator
        draw.rectangle(
            [
                self.SIDE_X,
                self.MAP_CARD_Y,
                self.SIDE_X + self.SIDE_W - 1,
                self.MAP_CARD_Y + self.MAP_CARD_H - 1,
            ],
            fill=card_bg,
            outline=border,
            width=1,
        )
        draw.ellipse(
            [self.SIDE_X + 12, self.MAP_CARD_Y + 14, self.SIDE_X + 20, self.MAP_CARD_Y + 22],
            fill=(255, 198, 92),
        )
        draw.text(
            (self.SIDE_X + 28, self.MAP_CARD_Y + 10),
            "LUNAR SURFACE MAP",
            font=self.f_hdr,
            fill=(226, 234, 246),
        )

        # Card 3: Telemetry panel frame
        draw.rectangle(
            [
                self.SIDE_X,
                self.INFO_CARD_Y,
                self.SIDE_X + self.SIDE_W - 1,
                self.INFO_CARD_Y + self.INFO_CARD_H - 1,
            ],
            fill=card_bg,
            outline=border,
            width=1,
        )
        return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

    def _build_minimap_base(self) -> np.ndarray:
        src_kind = "color" if "color" in self.source_cache else self.kind
        src, _ = self.source_cache[src_kind]
        mini = cv2.resize(src, (self.MAP_W, self.MAP_H), interpolation=cv2.INTER_AREA)
        if mini.ndim == 2:
            p_lo, p_hi = np.nanpercentile(mini, [2, 98])
            mini = np.clip((mini - p_lo) / max(p_hi - p_lo, 1e-4) * 255.0, 0, 255).astype(
                np.uint8
            )
            mini = cv2.cvtColor(mini, cv2.COLOR_GRAY2BGR)
        # Slightly dim and cool-tint the full Moon map so the live reticle pops
        mini = (mini.astype(np.float32) * 0.58).astype(np.uint8)
        # Subtle equirectangular lat/lon grid (60° lon, 30° lat)
        grid_col = (68, 62, 54)
        for frac in (1 / 6, 2 / 6, 3 / 6, 4 / 6, 5 / 6):
            gx = int(round(frac * self.MAP_W))
            cv2.line(mini, (gx, 0), (gx, self.MAP_H - 1), grid_col, 1)
        for frac in (1 / 6, 2 / 6, 3 / 6, 4 / 6, 5 / 6):
            gy = int(round(frac * self.MAP_H))
            cv2.line(mini, (0, gy), (self.MAP_W - 1, gy), grid_col, 1)
        # Slightly brighter equator & prime meridian
        cv2.line(mini, (0, self.MAP_H // 2), (self.MAP_W - 1, self.MAP_H // 2), (96, 86, 74), 1)
        cv2.line(mini, (self.MAP_W // 2, 0), (self.MAP_W // 2, self.MAP_H - 1), (96, 86, 74), 1)
        return mini

    def _fmt_time(self, sec: float) -> str:
        m = int(sec // 60)
        s = sec - m * 60
        return f"{m:02d}:{s:04.1f}"

    def render_frame(self, rec: dict[str, object], seq_idx: int) -> np.ndarray:
        canvas = self.base_canvas.copy()
        frame_idx = int(rec["frame_index"])
        frame_name = str(rec["frame"])
        acc = float(rec["accuracy"])
        acc_pct = acc * 100.0
        angle = float(rec["angle"])
        flip_h = bool(rec["flip_h"])
        inverted = bool(rec["inverted"])
        coord = lunar_lat_lon_str(rec)

        # 1. Main high-res lunar stage (1360x1020)
        main_img = crop_real_lunar_patch_hires(
            rec,
            self.source_cache,
            out_size=(self.MAIN_W, self.MAIN_H),
            tone_mode=self.real_tone,
            tone_gamma=self.tone_gamma,
        )

        # Translucent HUD strip on bottom of main stage (matching lunar_bad_apple_color_hud)
        hud_y0 = self.MAIN_H - self.MAIN_HUD_H
        hud_strip = main_img[hud_y0:, :].copy()
        hud_bg = np.full_like(hud_strip, (20, 14, 11))
        cv2.addWeighted(hud_bg, 0.70, hud_strip, 0.30, 0, hud_strip)
        cv2.line(hud_strip, (0, 0), (self.MAIN_W - 1, 0), (80, 68, 54), 1)

        hud_pil = Image.fromarray(cv2.cvtColor(hud_strip, cv2.COLOR_BGR2RGB))
        hd = ImageDraw.Draw(hud_pil)
        tags = [f"{angle:5.1f}°"]
        if flip_h:
            tags.append("MIRROR")
        if inverted:
            tags.append("INVERT")
        kind_tag = "LROC 8K" if self.kind == "color" else "LOLA LDEM"
        hud_left = (
            f"#{frame_idx:05d} / {self.total_frames:05d}   |   "
            f"{kind_tag}  s{rec['scale']}/{rec['quantile']}   |   "
            f"{' · '.join(tags)}   |   {coord}"
        )
        hud_right = f"ACC {acc_pct:5.1f}%"
        hd.text((16, 12), hud_left, font=self.f_hud, fill=(232, 238, 248))
        rw = hd.textlength(hud_right, font=self.f_hud)
        hd.text(
            (self.MAIN_W - 16 - rw, 12),
            hud_right,
            font=self.f_hud,
            fill=(100, 232, 210),
        )
        main_img[hud_y0:, :] = cv2.cvtColor(np.array(hud_pil), cv2.COLOR_RGB2BGR)
        canvas[
            self.MAIN_Y : self.MAIN_Y + self.MAIN_H,
            self.MAIN_X : self.MAIN_X + self.MAIN_W,
        ] = main_img

        # 2. Original Bad Apple!! mini-screen (480x360)
        orig_pv = self.orig_reader.get_frame(frame_idx, frame_name)
        canvas[
            self.PV_Y : self.PV_Y + self.PV_H,
            self.PV_X : self.PV_X + self.PV_W,
        ] = orig_pv

        # 3. Live lunar locator minimap (480x240)
        mini = self.base_minimap.copy()
        mw = float(rec.get("orig_map_width", 8192) or 8192)
        mh = float(rec.get("orig_map_height", 4096) or 4096)
        mx = int(np.clip(round(float(rec["orig_cx"]) / mw * (self.MAP_W - 1)), 0, self.MAP_W - 1))
        my = int(np.clip(round(float(rec["orig_cy"]) / mh * (self.MAP_H - 1)), 0, self.MAP_H - 1))
        self.trail.append((mx, my))

        pts = list(self.trail)
        for ti, (px, py) in enumerate(pts[:-1]):
            alpha_f = (ti + 1) / max(len(pts), 1)
            col = (int(220 * alpha_f), int(180 * alpha_f), int(70 * alpha_f))
            cv2.circle(mini, (px, py), 2, col, -1, cv2.LINE_AA)

        # Glowing target reticle at current lunar match
        cv2.line(mini, (max(0, mx - 16), my), (min(self.MAP_W - 1, mx + 16), my), (255, 215, 85), 1, cv2.LINE_AA)
        cv2.line(mini, (mx, max(0, my - 16)), (mx, min(self.MAP_H - 1, my + 16)), (255, 215, 85), 1, cv2.LINE_AA)
        cv2.circle(mini, (mx, my), 9, (255, 205, 70), 2, cv2.LINE_AA)
        cv2.circle(mini, (mx, my), 3, (110, 235, 255), -1, cv2.LINE_AA)
        canvas[
            self.MAP_Y : self.MAP_Y + self.MAP_H,
            self.MAP_X : self.MAP_X + self.MAP_W,
        ] = mini

        # 4. Crisp Pillow rendering for sidebar dynamic headers + bottom telemetry card
        # 4a. PV card timecode badge
        cur_t = self._fmt_time((frame_idx - 1) / self.fps)
        tot_t = self._fmt_time(self.total_frames / self.fps)
        pv_hdr = canvas[self.PV_CARD_Y : self.PV_CARD_Y + 34, self.SIDE_X : self.SIDE_X + self.SIDE_W]
        pv_pil = Image.fromarray(cv2.cvtColor(pv_hdr, cv2.COLOR_BGR2RGB))
        pvd = ImageDraw.Draw(pv_pil)
        tc_str = f"{cur_t} / {tot_t}"
        tw = pvd.textlength(tc_str, font=self.f_mono_hdr)
        pvd.text((self.SIDE_W - 14 - tw, 10), tc_str, font=self.f_mono_hdr, fill=(145, 165, 192))
        canvas[self.PV_CARD_Y : self.PV_CARD_Y + 34, self.SIDE_X : self.SIDE_X + self.SIDE_W] = (
            cv2.cvtColor(np.array(pv_pil), cv2.COLOR_RGB2BGR)
        )

        # 4b. Map card lat/lon badge
        map_hdr = canvas[self.MAP_CARD_Y : self.MAP_CARD_Y + 34, self.SIDE_X : self.SIDE_X + self.SIDE_W]
        map_pil = Image.fromarray(cv2.cvtColor(map_hdr, cv2.COLOR_BGR2RGB))
        md = ImageDraw.Draw(map_pil)
        cw = md.textlength(coord, font=self.f_mono_hdr)
        md.text((self.SIDE_W - 14 - cw, 10), coord, font=self.f_mono_hdr, fill=(255, 206, 105))
        canvas[self.MAP_CARD_Y : self.MAP_CARD_Y + 34, self.SIDE_X : self.SIDE_X + self.SIDE_W] = (
            cv2.cvtColor(np.array(map_pil), cv2.COLOR_RGB2BGR)
        )

        # 4c. Bottom telemetry card (488 x 298)
        info_pil = Image.new("RGB", (self.SIDE_W - 2, self.INFO_CARD_H - 2), (18, 23, 34))
        idraw = ImageDraw.Draw(info_pil)
        cw_in = self.SIDE_W - 2

        idraw.text((18, 14), "LUNAR BAD APPLE!!", font=self.f_title, fill=(242, 246, 255))
        edition = (
            "NASA CGI Moon Kit  ·  LROC 8K Color Edition"
            if self.kind == "color"
            else "NASA CGI Moon Kit  ·  LOLA LDEM Edition"
        )
        idraw.text((18, 46), edition, font=self.f_sub, fill=(138, 154, 180))
        idraw.line([(18, 72), (cw_in - 18, 72)], fill=(38, 48, 66), width=1)

        # Accuracy section
        idraw.text((18, 84), "PIXEL ACCURACY", font=self.f_label, fill=(138, 154, 180))
        acc_str = f"{acc_pct:5.2f}%"
        aw = idraw.textlength(acc_str, font=self.f_acc)
        idraw.text((cw_in - 18 - aw, 78), acc_str, font=self.f_acc, fill=(100, 232, 210))

        bar_x0, bar_x1, bar_y0, bar_y1 = 18, cw_in - 18, 118, 128
        idraw.rounded_rectangle([bar_x0, bar_y0, bar_x1, bar_y1], radius=4, fill=(32, 40, 56))
        fill_w = max(8, int((bar_x1 - bar_x0) * np.clip(acc, 0.0, 1.0)))
        idraw.rounded_rectangle(
            [bar_x0, bar_y0, bar_x0 + fill_w, bar_y1], radius=4, fill=(82, 214, 215)
        )

        # 2x2 telemetry pills
        pills = [
            ("ROTATION", f"{angle:5.1f}°", (236, 242, 252)),
            ("POLARITY", "INVERTED" if inverted else "NORMAL", (255, 198, 108) if inverted else (175, 225, 255)),
            ("MIRROR", "FLIPPED" if flip_h else "NORMAL", (255, 198, 108) if flip_h else (175, 225, 255)),
            ("QUANTILE", f"{rec['quantile']} (t={rec.get('threshold', '-')})", (210, 222, 240)),
        ]
        pill_w = (cw_in - 18 * 2 - 12) // 2
        pill_h = 44
        for idx_p, (lbl, val, vcol) in enumerate(pills):
            col_i = idx_p % 2
            row_i = idx_p // 2
            px0 = 18 + col_i * (pill_w + 12)
            py0 = 142 + row_i * (pill_h + 10)
            idraw.rounded_rectangle(
                [px0, py0, px0 + pill_w, py0 + pill_h],
                radius=6,
                fill=(25, 32, 46),
                outline=(42, 54, 74),
                width=1,
            )
            idraw.text((px0 + 10, py0 + 5), lbl, font=self.f_label, fill=(130, 146, 172))
            idraw.text((px0 + 10, py0 + 21), val, font=self.f_val, fill=vcol)

        # Bottom frame timeline bar
        prog = frame_idx / max(float(self.total_frames), 1.0)
        idraw.text(
            (18, 252),
            f"FRAME  {frame_idx:05d} / {self.total_frames:05d}",
            font=self.f_mono_hdr,
            fill=(165, 180, 205),
        )
        pct_s = f"{prog * 100:5.1f}%"
        pw = idraw.textlength(pct_s, font=self.f_mono_hdr)
        idraw.text((cw_in - 18 - pw, 252), pct_s, font=self.f_mono_hdr, fill=(165, 180, 205))

        tb_y0, tb_y1 = 274, 282
        idraw.rounded_rectangle([18, tb_y0, cw_in - 18, tb_y1], radius=3, fill=(32, 40, 56))
        tb_fill = max(6, int((cw_in - 36) * np.clip(prog, 0.0, 1.0)))
        idraw.rounded_rectangle([18, tb_y0, 18 + tb_fill, tb_y1], radius=3, fill=(92, 184, 255))

        canvas[
            self.INFO_CARD_Y + 1 : self.INFO_CARD_Y + self.INFO_CARD_H - 1,
            self.SIDE_X + 1 : self.SIDE_X + self.SIDE_W - 1,
        ] = cv2.cvtColor(np.array(info_pil), cv2.COLOR_RGB2BGR)

        return canvas

    def close(self) -> None:
        self.orig_reader.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render Lunar Bad Apple!! MP4 video from matches.json and real NASA lunar maps."
    )
    parser.add_argument(
        "--kind",
        choices=("color", "ldem"),
        default="color",
        help="Lunar map kind for single-kind layouts (default: color)",
    )
    parser.add_argument(
        "--meta",
        type=Path,
        default=None,
        help="Path to match metadata JSON (default: data/moon-chosen/<kind>/matches.json)",
    )
    parser.add_argument(
        "--color-meta",
        type=Path,
        default=Path("data/moon-chosen/color/matches.json"),
        help="Color metadata JSON for --layout compare-kinds",
    )
    parser.add_argument(
        "--ldem-meta",
        type=Path,
        default=Path("data/moon-chosen/ldem/matches.json"),
        help="LDEM metadata JSON for --layout compare-kinds",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output MP4 path (default: output/lunar_bad_apple_<kind>.mp4 or compare_kinds.mp4)",
    )
    parser.add_argument(
        "--layout",
        choices=("real", "compare", "compare-tone", "compare-kinds", "showcase"),
        default="real",
        help=(
            "Video layout: 'real' (full lunar), 'compare' (Target|Binary|Real), "
            "'compare-tone' (Target|Raw|Threshold), 'compare-kinds' (Target|Color|LDEM), "
            "'showcase' (1920x1080 widescreen: large Lunar HUD + right Original PV & Map)"
        ),
    )
    parser.add_argument(
        "--save-sample-frame",
        type=Path,
        default=None,
        help="Optional path to export only the first rendered frame as a PNG (skip video encoding)",
    )
    parser.add_argument(
        "--start",
        type=int,
        default=None,
        help="Optional 1-based start frame index filter",
    )
    parser.add_argument(
        "--end",
        type=int,
        default=None,
        help="Optional 1-based inclusive end frame index filter",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=None,
        help="Panel width in pixels (default: 512 for real, 384 for compare layouts)",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=None,
        help="Panel height in pixels (default: 384 for real, 288 for compare layouts)",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=30.0,
        help="Output video FPS (default: 30.0)",
    )
    parser.add_argument(
        "--real-tone",
        choices=("threshold", "raw"),
        default="threshold",
        help="Tone mapping mode for real lunar patches (default: threshold)",
    )
    parser.add_argument(
        "--tone-gamma",
        type=float,
        default=0.55,
        help="Threshold S-curve gamma (default: 0.55; lower = sharper silhouette)",
    )
    parser.add_argument(
        "--hud",
        action="store_true",
        help="Overlay subtle lunar coordinate / match info bar on real lunar frames",
    )
    parser.add_argument(
        "--audio-source",
        type=Path,
        default=Path("data/bad-apple.mp4"),
        help="Original video to extract time-aligned audio from (default: data/bad-apple.mp4)",
    )
    parser.add_argument(
        "--no-audio",
        action="store_true",
        help="Skip muxing audio track",
    )
    parser.add_argument(
        "--frames-dir",
        type=Path,
        default=Path("data/bad-apple-img"),
        help="Target Bad Apple!! frames directory (default: data/bad-apple-img)",
    )
    parser.add_argument(
        "--binary-dir",
        type=Path,
        default=None,
        help="Matched binary frames directory (default: data/moon-chosen/<kind>)",
    )
    parser.add_argument(
        "--crf",
        type=int,
        default=18,
        help="H.264 CRF quality (lower = higher quality, default: 18)",
    )
    return parser.parse_args()


def _load_filtered_records(
    meta_path: Path, start: int | None, end: int | None
) -> list[dict[str, object]]:
    if not meta_path.exists():
        raise FileNotFoundError(f"Metadata file not found: {meta_path}")
    data = json.loads(meta_path.read_text(encoding="utf-8"))
    recs: list[dict[str, object]] = list(data.get("matches", []))
    recs.sort(key=lambda r: int(r["frame_index"]))
    if start is not None:
        recs = [r for r in recs if int(r["frame_index"]) >= start]
    if end is not None:
        recs = [r for r in recs if int(r["frame_index"]) <= end]
    return recs


def main() -> None:
    args = parse_args()

    if args.width is None or args.height is None:
        panel_w, panel_h = (512, 384) if args.layout == "real" else (384, 288)
    else:
        panel_w, panel_h = args.width, args.height

    if args.layout == "compare-kinds":
        output_path = (
            args.output
            if args.output is not None
            else Path("output/lunar_bad_apple_compare_kinds.mp4")
        )
        color_recs = _load_filtered_records(args.color_meta, args.start, args.end)
        ldem_recs = _load_filtered_records(args.ldem_meta, args.start, args.end)
        ldem_by_frame = {str(r["frame"]): r for r in ldem_recs}
        paired = [
            (rc, ldem_by_frame[str(rc["frame"])])
            for rc in color_recs
            if str(rc["frame"]) in ldem_by_frame
        ]
        if not paired:
            raise ValueError(
                "No overlapping matched frames found between --color-meta and --ldem-meta."
            )
        num_frames = len(paired)
        first_idx = int(paired[0][0]["frame_index"])
        last_idx = int(paired[-1][0]["frame_index"])
    else:
        meta_path = (
            args.meta
            if args.meta is not None
            else Path("data/moon-chosen") / args.kind / "matches.json"
        )
        binary_dir = (
            args.binary_dir
            if args.binary_dir is not None
            else Path("data/moon-chosen") / args.kind
        )
        output_path = (
            args.output
            if args.output is not None
            else Path(
                f"output/lunar_bad_apple_{args.kind}_showcase_1080p.mp4"
                if args.layout == "showcase"
                else f"output/lunar_bad_apple_{args.kind}.mp4"
            )
        )
        records = _load_filtered_records(meta_path, args.start, args.end)
        if not records:
            raise ValueError("No matched frames found for the requested frame range.")
        num_frames = len(records)
        first_idx = int(records[0]["frame_index"])
        last_idx = int(records[-1]["frame_index"])

    print("Loading high-resolution NASA lunar source maps...")
    source_cache = match.load_source_lunar_maps()

    showcase_renderer: ShowcaseRenderer | None = None
    if args.layout == "showcase":
        all_count = len(json.loads(meta_path.read_text(encoding="utf-8")).get("matches", []))
        showcase_renderer = ShowcaseRenderer(
            kind=args.kind,
            source_cache=source_cache,
            orig_video_path=args.audio_source,
            frames_dir=args.frames_dir,
            total_frames=max(all_count, last_idx),
            fps=args.fps,
            real_tone=args.real_tone,
            tone_gamma=args.tone_gamma,
        )

    def render_index(i: int) -> np.ndarray:
        if args.layout == "showcase":
            assert showcase_renderer is not None
            return showcase_renderer.render_frame(records[i], i)
        if args.layout == "compare-kinds":
            rc, rl = paired[i]
            return build_compare_kinds_frame(
                rc,
                rl,
                panel_size=(panel_w, panel_h),
                source_cache=source_cache,
                frames_dir=args.frames_dir,
                real_tone=args.real_tone,
                tone_gamma=args.tone_gamma,
                hud=args.hud,
            )
        return build_frame_image(
            records[i],
            layout=args.layout,
            panel_size=(panel_w, panel_h),
            source_cache=source_cache,
            frames_dir=args.frames_dir,
            binary_dir=binary_dir,
            real_tone=args.real_tone,
            tone_gamma=args.tone_gamma,
            hud=args.hud,
        )

    first_frame = render_index(0)
    if args.save_sample_frame is not None:
        args.save_sample_frame.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.save_sample_frame), first_frame)
        if showcase_renderer is not None:
            showcase_renderer.close()
        print(f"Saved sample frame ({first_frame.shape[1]}x{first_frame.shape[0]}) to {args.save_sample_frame}")
        return
    out_h, out_w = first_frame.shape[:2]
    pad_w = out_w % 2
    pad_h = out_h % 2
    enc_w = out_w + pad_w
    enc_h = out_h + pad_h

    output_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = find_ffmpeg()

    start_sec = max(0.0, (first_idx - 1) / args.fps)
    dur_sec = num_frames / args.fps
    use_audio = (
        not args.no_audio
        and ffmpeg_exe is not None
        and args.audio_source.exists()
    )

    print(
        f"Rendering {num_frames} frames (#{first_idx:05d}..#{last_idx:05d}, "
        f"{dur_sec:.2f}s @ {args.fps:.2f} fps) -> {output_path} "
        f"({enc_w}x{enc_h}, layout={args.layout}, tone={args.real_tone}, "
        f"audio={'yes' if use_audio else 'no'})"
    )

    if ffmpeg_exe is not None:
        cmd = [
            ffmpeg_exe,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{enc_w}x{enc_h}",
            "-r",
            f"{args.fps}",
            "-i",
            "-",
        ]
        if use_audio:
            cmd.extend(
                [
                    "-ss",
                    f"{start_sec:.6f}",
                    "-t",
                    f"{dur_sec:.6f}",
                    "-i",
                    str(args.audio_source),
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0?",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    "-shortest",
                ]
            )
        cmd.extend(
            [
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                str(args.crf),
                "-preset",
                "medium",
                "-movflags",
                "+faststart",
                str(output_path),
            ]
        )

        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        assert proc.stdin is not None
        try:
            for i in tqdm(range(num_frames), desc="Encoding video", unit="frame"):
                frame = first_frame if i == 0 else render_index(i)
                if pad_w or pad_h:
                    frame = cv2.copyMakeBorder(
                        frame, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=(0, 0, 0)
                    )
                proc.stdin.write(frame.tobytes())
        finally:
            proc.stdin.close()
            ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg exited with code {ret}")
    else:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_path), fourcc, args.fps, (enc_w, enc_h))
        if not writer.isOpened():
            raise RuntimeError(f"Failed to open VideoWriter for {output_path}")
        try:
            for i in tqdm(range(num_frames), desc="Encoding video", unit="frame"):
                frame = first_frame if i == 0 else render_index(i)
                if pad_w or pad_h:
                    frame = cv2.copyMakeBorder(
                        frame, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=(0, 0, 0)
                    )
                writer.write(frame)
        finally:
            writer.release()

    if showcase_renderer is not None:
        showcase_renderer.close()

    size_mib = output_path.stat().st_size / (1024 * 1024)
    if args.layout == "compare-kinds":
        c_acc = np.mean([float(rc["accuracy"]) for rc, _ in paired]) * 100.0
        l_acc = np.mean([float(rl["accuracy"]) for _, rl in paired]) * 100.0
        print(
            f"Done! Saved {output_path} ({size_mib:.2f} MiB) | "
            f"color mean acc={c_acc:.2f}%, ldem mean acc={l_acc:.2f}%"
        )
    else:
        accs = [float(r["accuracy"]) for r in records]
        print(
            f"Done! Saved {output_path} ({size_mib:.2f} MiB) | "
            f"mean acc={np.mean(accs) * 100:.2f}% (min={np.min(accs) * 100:.2f}%, max={np.max(accs) * 100:.2f}%)"
        )


if __name__ == "__main__":
    main()
