"""Binarize full-resolution lunar surface maps using multiple quantile thresholds.

Generates categorized binary texture maps (no downsampling) under
``data/moon-processed/`` so downstream frame matching can draw from a rich
variety of light/dark lunar surface patterns across both albedo (color) and
topography (LDEM elevation) data.

Usage:
    python preprocess.py
    python preprocess.py --quantiles 10 20 30 40 50 60 70 80 90
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

DEFAULT_QUANTILES: tuple[float, ...] = (5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95)


def format_quantile_tag(q: float) -> str:
    """Format a percentile value (0-100) into a sortable filename tag like 'q05' or 'q12_5'."""
    if float(q).is_integer():
        return f"q{int(q):02d}"
    text = f"{q:g}".replace(".", "_")
    int_part = text.split("_", 1)[0]
    if len(int_part) == 1:
        text = "0" + text
    return f"q{text}"


def load_lunar_scalar_map(path: Path, kind: str) -> np.ndarray:
    """Load a lunar map at native resolution as a 2D scalar array."""
    if not path.exists():
        raise FileNotFoundError(f"Lunar map not found: {path}")

    if kind == "color":
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"Failed to read color map: {path}")
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    if kind == "ldem":
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise RuntimeError(f"Failed to read elevation map: {path}")
        if img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return img.astype(np.float32, copy=False)

    raise ValueError(f"Unsupported map kind: {kind}")


def binarize_by_quantiles(
    image_path: Path,
    kind: str,
    output_subdir: Path,
    quantiles: list[float] | tuple[float, ...],
    png_compression: int = 6,
) -> list[dict[str, float | int | str]]:
    """Binarize a full-resolution scalar map at each quantile threshold and save PNGs."""
    scalar = load_lunar_scalar_map(image_path, kind)
    height, width = scalar.shape

    output_subdir.mkdir(parents=True, exist_ok=True)
    for old_png in output_subdir.glob("*.png"):
        old_png.unlink()

    thresholds = np.nanpercentile(scalar, quantiles)
    valid_mask = ~np.isnan(scalar) if np.issubdtype(scalar.dtype, np.floating) else None
    png_params = [cv2.IMWRITE_PNG_COMPRESSION, png_compression]

    stem = image_path.stem
    results: list[dict[str, float | int | str]] = []

    for q, thresh in zip(quantiles, thresholds):
        binary = np.where(scalar >= thresh, 255, 0).astype(np.uint8)
        if valid_mask is not None:
            binary = np.where(valid_mask, binary, 0).astype(np.uint8)

        tag = format_quantile_tag(q)
        out_path = output_subdir / f"{stem}_{tag}.png"
        if not cv2.imwrite(str(out_path), binary, png_params):
            raise RuntimeError(f"Failed to write binary map: {out_path}")

        white_ratio = float((binary == 255).mean())
        size_mib = out_path.stat().st_size / (1024 * 1024)
        results.append(
            {
                "quantile": float(q),
                "threshold": float(thresh),
                "white_ratio": white_ratio,
                "width": width,
                "height": height,
                "size_mib": size_mib,
                "path": str(out_path),
            }
        )
        print(
            f"  [{kind}] {out_path.name}: {width}x{height}, "
            f"q={q:g}%, thresh={thresh:.4f}, white={white_ratio * 100:5.2f}%, "
            f"size={size_mib:.2f} MiB"
        )

    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Binarize full-resolution lunar color and LDEM elevation maps "
            "using multiple quantile thresholds."
        )
    )
    parser.add_argument(
        "--color-map",
        type=Path,
        default=Path("data/moon/lroc_color_poles_8k.tif"),
        help="Path to the lunar color/albedo map (default: data/moon/lroc_color_poles_8k.tif)",
    )
    parser.add_argument(
        "--ldem-map",
        type=Path,
        default=Path("data/moon/ldem_16.tif"),
        help="Path to the lunar elevation map (default: data/moon/ldem_16.tif)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/moon-processed"),
        help="Root output directory for categorized binary maps (default: data/moon-processed)",
    )
    parser.add_argument(
        "--quantiles",
        type=float,
        nargs="+",
        default=list(DEFAULT_QUANTILES),
        help=(
            "Percentile thresholds in (0, 100) "
            "(default: 5 10 20 30 40 50 60 70 80 90 95)"
        ),
    )
    parser.add_argument(
        "--compression",
        type=int,
        default=6,
        choices=range(0, 10),
        help="PNG compression level 0-9 (default: 6)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    quantiles = sorted(set(args.quantiles))
    if not quantiles or any(q <= 0 or q >= 100 for q in quantiles):
        raise ValueError("All quantiles must be strictly between 0 and 100.")

    print(f"Processing lunar color map: {args.color_map}")
    color_results = binarize_by_quantiles(
        image_path=args.color_map,
        kind="color",
        output_subdir=args.output / "color",
        quantiles=quantiles,
        png_compression=args.compression,
    )

    print(f"Processing lunar elevation map: {args.ldem_map}")
    ldem_results = binarize_by_quantiles(
        image_path=args.ldem_map,
        kind="ldem",
        output_subdir=args.output / "ldem",
        quantiles=quantiles,
        png_compression=args.compression,
    )

    total_files = len(color_results) + len(ldem_results)
    total_mib = sum(r["size_mib"] for r in color_results + ldem_results)
    print(
        f"Done! Generated {total_files} full-resolution binary lunar maps "
        f"({total_mib:.2f} MiB total) under {args.output}"
    )


if __name__ == "__main__":
    main()
