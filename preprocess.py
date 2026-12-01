"""Build a multi-scale binary pyramid from lunar color and LDEM elevation maps.

For each lunar source map (``lroc_color_poles_8k.tif`` and ``ldem_16.tif``),
builds pyramid levels ``s1, s2, s4, s8, s16`` (exact integer downscale factors
for both 8192x4096 and 5760x2880), and binarizes each level with multiple
quantile thresholds so downstream matching can capture both fine craters and
large lunar maria silhouettes.

Output layout::

    data/moon-processed/
    ├── color/
    │   ├── s1/   # 8192x4096 (native resolution, no downsampling)
    │   ├── s2/   # 4096x2048
    │   ├── s4/   # 2048x1024
    │   ├── s8/   # 1024x512
    │   └── s16/  # 512x256
    └── ldem/
        ├── s1/   # 5760x2880 (native resolution, no downsampling)
        ├── s2/   # 2880x1440
        ├── s4/   # 1440x720
        ├── s8/   # 720x360
        └── s16/  # 360x180

Usage:
    python preprocess.py
    python preprocess.py --scales 1 2 4 8 16 --quantiles 5 10 20 30 40 50 60 70 80 90 95
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

DEFAULT_SCALES: tuple[int, ...] = (1, 2, 4, 8, 16)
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


def downsample_scalar_map(scalar: np.ndarray, scale: int) -> np.ndarray:
    """Downsample a 2D scalar map by an exact integer factor using area averaging."""
    if scale == 1:
        return scalar
    height, width = scalar.shape
    if height % scale != 0 or width % scale != 0:
        raise ValueError(
            f"Map size {width}x{height} is not evenly divisible by scale {scale}."
        )
    target_w = width // scale
    target_h = height // scale
    return cv2.resize(scalar, (target_w, target_h), interpolation=cv2.INTER_AREA)


def build_pyramid_for_map(
    image_path: Path,
    kind: str,
    kind_dir: Path,
    scales: list[int] | tuple[int, ...],
    quantiles: list[float] | tuple[float, ...],
    png_compression: int = 6,
) -> list[dict[str, float | int | str]]:
    """Generate multi-scale quantile-binarized PNGs under ``kind_dir/s{scale}/``."""
    scalar_full = load_lunar_scalar_map(image_path, kind)
    kind_dir.mkdir(parents=True, exist_ok=True)

    # Remove any legacy flat PNGs directly under color/ or ldem/
    for legacy_png in kind_dir.glob("*.png"):
        legacy_png.unlink()

    png_params = [cv2.IMWRITE_PNG_COMPRESSION, png_compression]
    stem = image_path.stem
    results: list[dict[str, float | int | str]] = []

    for scale in scales:
        level_scalar = downsample_scalar_map(scalar_full, scale)
        height, width = level_scalar.shape

        scale_dir = kind_dir / f"s{scale}"
        scale_dir.mkdir(parents=True, exist_ok=True)
        for old_png in scale_dir.glob("*.png"):
            old_png.unlink()

        thresholds = np.nanpercentile(level_scalar, quantiles)
        level_min = float(np.nanmin(level_scalar))
        level_max = float(np.nanmax(level_scalar))
        level_std = float(np.nanstd(level_scalar))
        valid_mask = (
            ~np.isnan(level_scalar)
            if np.issubdtype(level_scalar.dtype, np.floating)
            else None
        )

        print(f"  [{kind}/s{scale}] {width}x{height} (1/{scale} scale)")
        for q, thresh in zip(quantiles, thresholds):
            binary = np.where(level_scalar >= thresh, 255, 0).astype(np.uint8)
            if valid_mask is not None:
                binary = np.where(valid_mask, binary, 0).astype(np.uint8)

            tag = format_quantile_tag(q)
            out_path = scale_dir / f"{stem}_s{scale}_{tag}.png"
            if not cv2.imwrite(str(out_path), binary, png_params):
                raise RuntimeError(f"Failed to write binary map: {out_path}")

            white_ratio = float((binary == 255).mean())
            size_mib = out_path.stat().st_size / (1024 * 1024)
            results.append(
                {
                    "kind": kind,
                    "source_map": image_path.as_posix(),
                    "binary_map": out_path.as_posix(),
                    "scale": int(scale),
                    "quantile": float(q),
                    "quantile_tag": tag,
                    "threshold": float(thresh),
                    "unit": "gray_uint8" if kind == "color" else "elevation_km",
                    "level_min": level_min,
                    "level_max": level_max,
                    "level_std": level_std,
                    "white_ratio": round(white_ratio, 6),
                    "width": width,
                    "height": height,
                    "size_mib": round(size_mib, 4),
                }
            )
        level_mib = sum(
            r["size_mib"] for r in results if r["kind"] == kind and r["scale"] == scale
        )
        print(
            f"    -> saved {len(quantiles)} quantile maps ({level_mib:.2f} MiB)"
        )

    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build multi-scale quantile-binarized pyramids from lunar color "
            "and LDEM elevation maps."
        )
    )
    parser.add_argument(
        "--color-map",
        type=Path,
        default=Path("data/moon/lroc_color_poles_8k.tif"),
        help="Path to lunar color map (default: data/moon/lroc_color_poles_8k.tif)",
    )
    parser.add_argument(
        "--ldem-map",
        type=Path,
        default=Path("data/moon/ldem_16.tif"),
        help="Path to lunar elevation map (default: data/moon/ldem_16.tif)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/moon-processed"),
        help="Root output directory (default: data/moon-processed)",
    )
    parser.add_argument(
        "--scales",
        type=int,
        nargs="+",
        default=list(DEFAULT_SCALES),
        help="Integer pyramid downscale factors (default: 1 2 4 8 16)",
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
    scales = sorted(set(args.scales))
    if not scales or any(s < 1 for s in scales):
        raise ValueError("All scales must be positive integers (>= 1).")

    quantiles = sorted(set(args.quantiles))
    if not quantiles or any(q <= 0 or q >= 100 for q in quantiles):
        raise ValueError("All quantiles must be strictly between 0 and 100.")

    print(f"Building pyramid for lunar color map: {args.color_map}")
    color_results = build_pyramid_for_map(
        image_path=args.color_map,
        kind="color",
        kind_dir=args.output / "color",
        scales=scales,
        quantiles=quantiles,
        png_compression=args.compression,
    )

    print(f"Building pyramid for lunar elevation map: {args.ldem_map}")
    ldem_results = build_pyramid_for_map(
        image_path=args.ldem_map,
        kind="ldem",
        kind_dir=args.output / "ldem",
        scales=scales,
        quantiles=quantiles,
        png_compression=args.compression,
    )

    all_results = color_results + ldem_results
    manifest_path = args.output / "manifest.json"
    manifest = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "scales": scales,
        "quantiles": quantiles,
        "maps": {r["binary_map"]: r for r in all_results},
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    total_files = len(all_results)
    total_mib = sum(float(r["size_mib"]) for r in all_results)
    print(
        f"Done! Generated {total_files} binary pyramid maps across scales {scales} "
        f"({total_mib:.2f} MiB total) under {args.output}\n"
        f"Saved threshold manifest to {manifest_path}"
    )


if __name__ == "__main__":
    main()
