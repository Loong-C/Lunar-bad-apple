"""Extract, downsample, and binarize frames from the Bad Apple!! video.

Usage:
    python prepare.py
    python prepare.py --video data/bad-apple.mp4 --output data/bad-apple-img --width 128 --height 96
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def binarize_frame(
    gray_frame: np.ndarray,
    method: str = "otsu",
    threshold: int = 128,
    min_dynamic_range: int = 40,
    min_std: float = 12.0,
) -> np.ndarray:
    """Binarize a grayscale frame into strictly 0 / 255 uint8 values.

    When using Otsu's method, near-uniform frames (such as pure-black intro/outro
    or pure-white flashes with minor video compression noise) fall back to the
    fixed threshold so compression noise is not amplified into speckles.
    """
    if method == "fixed":
        _, binary = cv2.threshold(gray_frame, threshold, 255, cv2.THRESH_BINARY)
        return binary

    if method == "otsu":
        dynamic_range = int(gray_frame.max()) - int(gray_frame.min())
        if dynamic_range < min_dynamic_range or float(gray_frame.std()) < min_std:
            _, binary = cv2.threshold(gray_frame, threshold, 255, cv2.THRESH_BINARY)
            return binary
        _, binary = cv2.threshold(
            gray_frame, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        return binary

    raise ValueError(f"Unsupported binarization method: {method}")


def prepare_frames(
    video_path: Path,
    output_dir: Path,
    width: int = 128,
    height: int = 96,
    target_fps: float | None = None,
    method: str = "otsu",
    threshold: int = 128,
) -> dict[str, float | int | str]:
    """Decode video, downsample each frame, binarize it, and save as sequential PNGs."""
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    for old_img in output_dir.glob("*.png"):
        old_img.unlink()

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    src_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_src_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if target_fps is not None and (target_fps <= 0 or target_fps > src_fps):
        target_fps = None

    saved_count = 0
    src_index = 0
    next_sample_time = 0.0
    sample_interval = (1.0 / target_fps) if target_fps is not None else 0.0

    png_params = [cv2.IMWRITE_PNG_COMPRESSION, 9]

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if target_fps is not None:
                current_time = src_index / src_fps
                src_index += 1
                if current_time + 1e-9 < next_sample_time:
                    continue
                next_sample_time += sample_interval
            else:
                src_index += 1

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            resized = cv2.resize(gray, (width, height), interpolation=cv2.INTER_AREA)
            binary = binarize_frame(resized, method=method, threshold=threshold)

            saved_count += 1
            out_path = output_dir / f"{saved_count:05d}.png"
            if not cv2.imwrite(str(out_path), binary, png_params):
                raise RuntimeError(f"Failed to write frame to {out_path}")

            if saved_count % 1000 == 0:
                print(f"Processed {saved_count} frames...")
    finally:
        cap.release()

    effective_fps = target_fps if target_fps is not None else src_fps
    return {
        "src_width": src_width,
        "src_height": src_height,
        "src_fps": src_fps,
        "src_frames": total_src_frames,
        "read_frames": src_index,
        "saved_frames": saved_count,
        "width": width,
        "height": height,
        "effective_fps": effective_fps,
        "method": method,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Downsample and binarize Bad Apple!! video frames."
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=Path("data/bad-apple.mp4"),
        help="Path to the input Bad Apple!! video file (default: data/bad-apple.mp4)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/bad-apple-img"),
        help="Directory to save binarized frames (default: data/bad-apple-img)",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=128,
        help="Target width after downsampling (default: 128)",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=96,
        help="Target height after downsampling (default: 96)",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=None,
        help="Optional target FPS for temporal downsampling (default: keep source FPS)",
    )
    parser.add_argument(
        "--method",
        choices=("otsu", "fixed"),
        default="otsu",
        help="Binarization method: uniform-guarded 'otsu' or 'fixed' (default: otsu)",
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=128,
        help="Fixed threshold (0-255), also used as fallback for near-uniform frames (default: 128)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stats = prepare_frames(
        video_path=args.video,
        output_dir=args.output,
        width=args.width,
        height=args.height,
        target_fps=args.fps,
        method=args.method,
        threshold=args.threshold,
    )
    print(
        f"Done! Read {stats['read_frames']} frames "
        f"({stats['src_width']}x{stats['src_height']} @ {stats['src_fps']:.2f} fps) -> "
        f"saved {stats['saved_frames']} binarized frames "
        f"({stats['width']}x{stats['height']} @ {stats['effective_fps']:.2f} fps, "
        f"method={stats['method']}) to {args.output}"
    )


if __name__ == "__main__":
    main()
