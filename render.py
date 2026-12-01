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
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render Lunar Bad Apple!! MP4 video from matches.json and real NASA lunar maps."
    )
    parser.add_argument(
        "--meta",
        type=Path,
        default=Path("data/moon-chosen/matches.json"),
        help="Path to match metadata JSON (default: data/moon-chosen/matches.json)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output/lunar_bad_apple.mp4"),
        help="Output MP4 file path (default: output/lunar_bad_apple.mp4)",
    )
    parser.add_argument(
        "--layout",
        choices=("real", "compare", "compare-tone"),
        default="real",
        help="Video layout: 'real' (full lunar), 'compare' (3-panel), 'compare-tone' (raw vs threshold)",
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
        default=Path("data/moon-chosen"),
        help="Matched binary frames directory (default: data/moon-chosen)",
    )
    parser.add_argument(
        "--crf",
        type=int,
        default=18,
        help="H.264 CRF quality (lower = higher quality, default: 18)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.meta.exists():
        raise FileNotFoundError(f"Metadata file not found: {args.meta}")

    data = json.loads(args.meta.read_text(encoding="utf-8"))
    records: list[dict[str, object]] = list(data.get("matches", []))
    records.sort(key=lambda r: int(r["frame_index"]))

    if args.start is not None:
        records = [r for r in records if int(r["frame_index"]) >= args.start]
    if args.end is not None:
        records = [r for r in records if int(r["frame_index"]) <= args.end]
    if not records:
        raise ValueError("No matched frames found for the requested frame range.")

    if args.width is None or args.height is None:
        panel_w, panel_h = (512, 384) if args.layout == "real" else (384, 288)
    else:
        panel_w, panel_h = args.width, args.height

    print(f"Loading high-resolution NASA lunar source maps...")
    source_cache = match.load_source_lunar_maps()

    # Probe exact output frame dimensions (ensure even width/height for yuv420p H.264)
    first_frame = build_frame_image(
        records[0],
        layout=args.layout,
        panel_size=(panel_w, panel_h),
        source_cache=source_cache,
        frames_dir=args.frames_dir,
        binary_dir=args.binary_dir,
        real_tone=args.real_tone,
        tone_gamma=args.tone_gamma,
        hud=args.hud,
    )
    out_h, out_w = first_frame.shape[:2]
    pad_w = out_w % 2
    pad_h = out_h % 2
    enc_w = out_w + pad_w
    enc_h = out_h + pad_h

    args.output.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = find_ffmpeg()

    first_idx = int(records[0]["frame_index"])
    last_idx = int(records[-1]["frame_index"])
    start_sec = max(0.0, (first_idx - 1) / args.fps)
    dur_sec = len(records) / args.fps
    use_audio = (
        not args.no_audio
        and ffmpeg_exe is not None
        and args.audio_source.exists()
    )

    print(
        f"Rendering {len(records)} frames (#{first_idx:05d}..#{last_idx:05d}, "
        f"{dur_sec:.2f}s @ {args.fps:.2f} fps) -> {args.output} "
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
                str(args.output),
            ]
        )

        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        assert proc.stdin is not None
        try:
            for i, rec in enumerate(tqdm(records, desc="Encoding video", unit="frame")):
                frame = (
                    first_frame
                    if i == 0
                    else build_frame_image(
                        rec,
                        layout=args.layout,
                        panel_size=(panel_w, panel_h),
                        source_cache=source_cache,
                        frames_dir=args.frames_dir,
                        binary_dir=args.binary_dir,
                        real_tone=args.real_tone,
                        tone_gamma=args.tone_gamma,
                        hud=args.hud,
                    )
                )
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
        writer = cv2.VideoWriter(str(args.output), fourcc, args.fps, (enc_w, enc_h))
        if not writer.isOpened():
            raise RuntimeError(f"Failed to open VideoWriter for {args.output}")
        try:
            for i, rec in enumerate(tqdm(records, desc="Encoding video", unit="frame")):
                frame = (
                    first_frame
                    if i == 0
                    else build_frame_image(
                        rec,
                        layout=args.layout,
                        panel_size=(panel_w, panel_h),
                        source_cache=source_cache,
                        frames_dir=args.frames_dir,
                        binary_dir=args.binary_dir,
                        real_tone=args.real_tone,
                        tone_gamma=args.tone_gamma,
                        hud=args.hud,
                    )
                )
                if pad_w or pad_h:
                    frame = cv2.copyMakeBorder(
                        frame, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=(0, 0, 0)
                    )
                writer.write(frame)
        finally:
            writer.release()

    size_mib = args.output.stat().st_size / (1024 * 1024)
    accs = [float(r["accuracy"]) for r in records]
    print(
        f"Done! Saved {args.output} ({size_mib:.2f} MiB) | "
        f"mean acc={np.mean(accs) * 100:.2f}% (min={np.min(accs) * 100:.2f}%, max={np.max(accs) * 100:.2f}%)"
    )


if __name__ == "__main__":
    main()
