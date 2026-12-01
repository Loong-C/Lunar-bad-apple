"""GPU-accelerated multi-scale lunar surface matching for Bad Apple!! frames.

Searches across the multi-scale quantile-binarized lunar pyramid under
``data/moon-processed/{color,ldem}/s{1,2,4,8,16}/`` using PyTorch CUDA
batched 2D FFT cross-correlation + integral window sums (with automatic CPU
fallback). Preserves exact original-map crop coordinates in
``data/moon-chosen/matches.json`` so the final video composer can cut directly
from the real high-resolution lunar maps in ``data/moon/``.

Usage:
    # Test on a single frame (exact multi-scale GPU search)
    python match.py --frame 01000.png

    # Match all 6,573 frames (exact GPU search)
    python match.py --all

    # Match all frames with 2x coarse-to-fine acceleration on s1 maps
    python match.py --all --fast

    # Also export real lunar texture crops for visual inspection
    python match.py --frame 01000.png --save-real
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

SOURCE_MAPS: dict[str, Path] = {
    "color": Path("data/moon/lroc_color_poles_8k.tif"),
    "ldem": Path("data/moon/ldem_16.tif"),
}

SCALE_DIR_RE = re.compile(r"^s(\d+)$")
QUANTILE_RE = re.compile(r"_(q\d+(?:_\d+)?)$")


@dataclass(frozen=True)
class LunarMapSpec:
    kind: str
    scale: int
    quantile: str
    binary_path: Path
    source_path: Path


def discover_lunar_maps(
    processed_dir: Path,
    allowed_kinds: set[str] | None = None,
    allowed_scales: set[int] | None = None,
) -> list[LunarMapSpec]:
    """Discover pyramid binary lunar maps under ``data/moon-processed/{kind}/s{scale}/``."""
    specs: list[LunarMapSpec] = []
    for path in sorted(processed_dir.rglob("*.png")):
        rel = path.relative_to(processed_dir)
        parts = rel.parts
        if len(parts) < 3:
            continue
        kind, scale_dir = parts[0], parts[1]
        if kind not in SOURCE_MAPS:
            continue
        m_scale = SCALE_DIR_RE.match(scale_dir)
        if not m_scale:
            continue
        scale = int(m_scale.group(1))
        if allowed_kinds is not None and kind not in allowed_kinds:
            continue
        if allowed_scales is not None and scale not in allowed_scales:
            continue

        m_q = QUANTILE_RE.search(path.stem)
        quantile = m_q.group(1) if m_q else "unknown"
        specs.append(
            LunarMapSpec(
                kind=kind,
                scale=scale,
                quantile=quantile,
                binary_path=path,
                source_path=SOURCE_MAPS[kind],
            )
        )

    # Search coarse (small) scales first so upper bounds tighten quickly
    specs.sort(key=lambda s: (-s.scale, s.kind, s.binary_path.name))
    return specs


def load_binary_uint8(path: Path) -> np.ndarray:
    """Load a 0/255 binary PNG as a {0, 1} uint8 array."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise RuntimeError(f"Failed to read binary image: {path}")
    return (img >= 128).astype(np.uint8)


def compute_window_sums(M: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """Compute exact sum of every h x w sliding window using an int32 integral image."""
    H, W = M.shape
    P = torch.zeros((H + 1, W + 1), dtype=torch.int32, device=M.device)
    P[1:, 1:] = M.to(torch.int32).cumsum(dim=0).cumsum(dim=1)
    S_M = P[h:, w:] - P[:-h, w:] - P[h:, :-w] + P[:-h, :-w]
    return S_M.to(torch.float32)


def compute_box_sums_float(X: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """Compute float64-accumulated sliding window sums for coarse-to-fine screening."""
    H, W = X.shape
    P = torch.zeros((H + 1, W + 1), dtype=torch.float64, device=X.device)
    P[1:, 1:] = X.to(torch.float64).cumsum(dim=0).cumsum(dim=1)
    S = P[h:, w:] - P[:-h, w:] - P[h:, :-w] + P[:-h, :-w]
    return S.to(torch.float32)


def choose_chunk_and_batch(
    H: int, W: int, device: torch.device, coarse: bool = False
) -> tuple[int, int]:
    """Select VRAM-safe (maps_per_chunk, frames_per_batch) for a given map shape."""
    eff_H = H // 2 if coarse else H
    eff_W = W // 2 if coarse else W
    pixels = eff_H * eff_W

    if device.type != "cuda":
        if pixels >= 16_000_000:
            return 1, 2
        if pixels >= 4_000_000:
            return 2, 8
        return 11, 32

    # Conservative budgets safe for 8 GB GPUs (e.g. RTX 4060 Ti with ~4-5 GB free)
    # Resident map cost: F_M (~4*pixels) + S_M (~4*pixels) [+ M_bin (1*pixels) if coarse]
    bytes_per_map = pixels * (12 if coarse else 8)
    maps_budget = 1024 * 1024 * 1024  # ~1.0 GiB for cached maps
    maps_per_chunk = max(1, min(11, int(maps_budget // max(bytes_per_map, 1))))

    # Active batch cost: F_B + C + cuFFT workspace (~20 * pixels per frame in batch)
    bytes_per_frame = pixels * 24
    batch_budget = 900 * 1024 * 1024  # ~0.9 GiB for batched FFT
    frames_per_batch = max(1, min(128, int(batch_budget // max(bytes_per_frame, 1))))
    return maps_per_chunk, frames_per_batch


@torch.inference_mode()
def match_group_exact(
    group_specs: list[LunarMapSpec],
    unique_frames: np.ndarray,
    frame_sums: np.ndarray,
    best_errors: np.ndarray,
    best_specs: list[LunarMapSpec | None],
    best_coords: np.ndarray,
    device: torch.device,
) -> None:
    """Exact exhaustive GPU/CPU batched FFT matching across all maps of one (kind, scale)."""
    N, h, w = unique_frames.shape
    total_pixels = h * w

    sample_map = load_binary_uint8(group_specs[0].binary_path)
    H, W = sample_map.shape
    out_H, out_W = H - h + 1, W - w + 1
    if out_H <= 0 or out_W <= 0:
        return

    maps_per_chunk, batch_size = choose_chunk_and_batch(H, W, device, coarse=False)

    # Identify pure-black / pure-white frames (exact shortcut, zero FFT needed)
    pure_black_idx = np.flatnonzero(frame_sums == 0)
    pure_white_idx = np.flatnonzero(frame_sums == total_pixels)
    normal_idx = np.flatnonzero((frame_sums > 0) & (frame_sums < total_pixels))

    for chunk_start in range(0, len(group_specs), maps_per_chunk):
        chunk_specs = group_specs[chunk_start : chunk_start + maps_per_chunk]
        prepared = []

        for spec in chunk_specs:
            M_np = load_binary_uint8(spec.binary_path)
            M_t = torch.from_numpy(M_np).to(device=device, dtype=torch.float32)
            S_M = compute_window_sums(M_t, h, w)
            min_sm = float(S_M.min().item())
            max_sm = float(S_M.max().item())

            # Pure-black / pure-white frame exact shortcuts
            if len(pure_black_idx) > 0:
                flat_min = int(torch.argmin(S_M).item())
                err = min_sm
                y0, x0 = divmod(flat_min, out_W)
                for idx in pure_black_idx:
                    if err < best_errors[idx]:
                        best_errors[idx] = err
                        best_specs[idx] = spec
                        best_coords[idx] = (x0, y0)

            if len(pure_white_idx) > 0:
                flat_max = int(torch.argmax(S_M).item())
                err = float(total_pixels) - max_sm
                y0, x0 = divmod(flat_max, out_W)
                for idx in pure_white_idx:
                    if err < best_errors[idx]:
                        best_errors[idx] = err
                        best_specs[idx] = spec
                        best_coords[idx] = (x0, y0)

            if len(normal_idx) > 0:
                F_M = torch.fft.rfft2(M_t)
                prepared.append((spec, F_M, S_M, min_sm, max_sm))
            del M_t

        if not prepared or len(normal_idx) == 0:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            continue

        # Process normal frames in batches, reusing F_B_conj across all maps in this chunk
        for b_start in range(0, len(normal_idx), batch_size):
            batch_ids = normal_idx[b_start : b_start + batch_size]

            # Check if ANY map in this chunk can possibly beat current best_errors
            active_mask = np.zeros(len(batch_ids), dtype=bool)
            for _, _, _, min_sm, max_sm in prepared:
                sb = frame_sums[batch_ids]
                lb = np.where(sb < min_sm, min_sm - sb, np.where(sb > max_sm, sb - max_sm, 0.0))
                active_mask |= lb < best_errors[batch_ids]

            if not np.any(active_mask):
                continue

            sub_ids = batch_ids[active_mask]
            B_t = torch.from_numpy(unique_frames[sub_ids]).to(
                device=device, dtype=torch.float32
            )
            S_B_t = torch.from_numpy(frame_sums[sub_ids]).to(
                device=device, dtype=torch.float32
            )
            F_B_conj = torch.fft.rfft2(B_t, s=(H, W)).conj()
            del B_t

            for spec, F_M, S_M, min_sm, max_sm in prepared:
                sb_sub = frame_sums[sub_ids]
                lb_sub = np.where(
                    sb_sub < min_sm,
                    min_sm - sb_sub,
                    np.where(sb_sub > max_sm, sb_sub - max_sm, 0.0),
                )
                keep = lb_sub < best_errors[sub_ids]
                if not np.any(keep):
                    continue

                if np.all(keep):
                    F_sel = F_B_conj
                    S_B_sel = S_B_t
                    eval_ids = sub_ids
                else:
                    keep_t = torch.from_numpy(keep).to(device=device)
                    F_sel = F_B_conj[keep_t]
                    S_B_sel = S_B_t[keep_t]
                    eval_ids = sub_ids[keep]

                C = torch.fft.irfft2(F_M.unsqueeze(0) * F_sel, s=(H, W))
                C = torch.round(C[:, :out_H, :out_W])
                D = S_M.unsqueeze(0) + S_B_sel[:, None, None] - 2.0 * C
                flat_D = D.reshape(len(eval_ids), -1)
                min_vals, flat_idxs = torch.min(flat_D, dim=1)

                min_vals_np = min_vals.cpu().numpy()
                flat_idxs_np = flat_idxs.cpu().numpy()

                for j, frame_idx in enumerate(eval_ids):
                    err = float(min_vals_np[j])
                    if err < best_errors[frame_idx]:
                        best_errors[frame_idx] = err
                        best_specs[frame_idx] = spec
                        y0, x0 = divmod(int(flat_idxs_np[j]), out_W)
                        best_coords[frame_idx] = (x0, y0)

            del F_B_conj, S_B_t

        del prepared
        if device.type == "cuda":
            torch.cuda.empty_cache()


@torch.inference_mode()
def match_group_coarse_to_fine(
    group_specs: list[LunarMapSpec],
    unique_frames: np.ndarray,
    frame_sums: np.ndarray,
    best_errors: np.ndarray,
    best_specs: list[LunarMapSpec | None],
    best_coords: np.ndarray,
    device: torch.device,
    topk: int = 32,
) -> None:
    """2x coarse-to-fine GPU FFT screening + exact full-res 3x3 neighborhood verification.

    ~4x faster on huge s1 maps (8192x4096 / 5760x2880) while preserving exact
    binary Hamming error verification around the top-K coarse candidates.
    """
    N, h, w = unique_frames.shape
    total_pixels = h * w
    h2, w2 = h // 2, w // 2

    sample_map = load_binary_uint8(group_specs[0].binary_path)
    H, W = sample_map.shape
    H2, W2 = H // 2, W // 2
    out_H, out_W = H - h + 1, W - w + 1
    out_H2, out_W2 = H2 - h2 + 1, W2 - w2 + 1
    if out_H <= 0 or out_W <= 0 or out_H2 <= 0 or out_W2 <= 0:
        return

    maps_per_chunk, batch_size = choose_chunk_and_batch(H, W, device, coarse=True)

    pure_black_idx = np.flatnonzero(frame_sums == 0)
    pure_white_idx = np.flatnonzero(frame_sums == total_pixels)
    normal_idx = np.flatnonzero((frame_sums > 0) & (frame_sums < total_pixels))

    # Precompute 2x2 block averages of all unique frames on CPU (tiny)
    B_all = torch.from_numpy(unique_frames).to(dtype=torch.float32)
    B2_all = F.avg_pool2d(B_all.unsqueeze(1), kernel_size=2, stride=2).squeeze(1)
    S_B2_all = (B2_all * B2_all).sum(dim=(1, 2)).numpy()
    B2_np = B2_all.numpy()
    del B_all, B2_all

    # 3x3 fine offset grid around (2*y2, 2*x2)
    offsets_dy = torch.tensor([-1, -1, -1, 0, 0, 0, 1, 1, 1], device=device)
    offsets_dx = torch.tensor([-1, 0, 1, -1, 0, 1, -1, 0, 1], device=device)
    grid_y = torch.arange(h, device=device)
    grid_x = torch.arange(w, device=device)

    for chunk_start in range(0, len(group_specs), maps_per_chunk):
        chunk_specs = group_specs[chunk_start : chunk_start + maps_per_chunk]
        prepared = []

        for spec in chunk_specs:
            M_np = load_binary_uint8(spec.binary_path)
            M_u8 = torch.from_numpy(M_np).to(device=device)
            M_f = M_u8.to(torch.float32)

            if len(pure_black_idx) > 0 or len(pure_white_idx) > 0:
                S_M = compute_window_sums(M_f, h, w)
                if len(pure_black_idx) > 0:
                    flat_min = int(torch.argmin(S_M).item())
                    err = float(S_M.view(-1)[flat_min].item())
                    y0, x0 = divmod(flat_min, out_W)
                    for idx in pure_black_idx:
                        if err < best_errors[idx]:
                            best_errors[idx] = err
                            best_specs[idx] = spec
                            best_coords[idx] = (x0, y0)
                if len(pure_white_idx) > 0:
                    flat_max = int(torch.argmax(S_M).item())
                    err = float(total_pixels) - float(S_M.view(-1)[flat_max].item())
                    y0, x0 = divmod(flat_max, out_W)
                    for idx in pure_white_idx:
                        if err < best_errors[idx]:
                            best_errors[idx] = err
                            best_specs[idx] = spec
                            best_coords[idx] = (x0, y0)
                del S_M

            if len(normal_idx) > 0:
                M2 = F.avg_pool2d(
                    M_f.unsqueeze(0).unsqueeze(0), kernel_size=2, stride=2
                ).squeeze(0).squeeze(0)
                S_M2 = compute_box_sums_float(M2 * M2, h2, w2)
                F_M2 = torch.fft.rfft2(M2)
                prepared.append((spec, M_u8, F_M2, S_M2))
                del M2
            else:
                del M_u8
            del M_f

        if not prepared or len(normal_idx) == 0:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            continue

        k_eff = min(topk, out_H2 * out_W2)

        for b_start in range(0, len(normal_idx), batch_size):
            sub_ids = normal_idx[b_start : b_start + batch_size]
            B2_t = torch.from_numpy(B2_np[sub_ids]).to(device=device, dtype=torch.float32)
            S_B2_t = torch.from_numpy(S_B2_all[sub_ids]).to(
                device=device, dtype=torch.float32
            )
            B_u8 = torch.from_numpy(unique_frames[sub_ids]).to(device=device)
            F_B2_conj = torch.fft.rfft2(B2_t, s=(H2, W2)).conj()
            del B2_t

            for spec, M_u8, F_M2, S_M2 in prepared:
                C2 = torch.fft.irfft2(F_M2.unsqueeze(0) * F_B2_conj, s=(H2, W2))
                C2 = C2[:, :out_H2, :out_W2]
                D2 = S_M2.unsqueeze(0) + S_B2_t[:, None, None] - 2.0 * C2
                flat_D2 = D2.reshape(len(sub_ids), -1)

                _, top_idxs = torch.topk(flat_D2, k=k_eff, dim=1, largest=False)
                top_y2 = torch.div(top_idxs, out_W2, rounding_mode="floor")
                top_x2 = top_idxs % out_W2

                # Expand each coarse candidate into 3x3 fine positions clamped to valid bounds
                cand_y = (top_y2.unsqueeze(-1) * 2 + offsets_dy).clamp(0, out_H - 1).reshape(len(sub_ids), -1)
                cand_x = (top_x2.unsqueeze(-1) * 2 + offsets_dx).clamp(0, out_W - 1).reshape(len(sub_ids), -1)

                # Exact full-resolution binary Hamming verification on GPU
                for j, frame_idx in enumerate(sub_ids):
                    ys = cand_y[j]  # (C,)
                    xs = cand_x[j]  # (C,)
                    patches = M_u8[
                        ys[:, None, None] + grid_y[None, :, None],
                        xs[:, None, None] + grid_x[None, None, :],
                    ]  # (C, h, w)
                    errs = (patches != B_u8[j].unsqueeze(0)).sum(dim=(1, 2))
                    best_c = int(torch.argmin(errs).item())
                    err = float(errs[best_c].item())
                    if err < best_errors[frame_idx]:
                        best_errors[frame_idx] = err
                        best_specs[frame_idx] = spec
                        best_coords[frame_idx] = (
                            int(xs[best_c].item()),
                            int(ys[best_c].item()),
                        )

            del F_B2_conj, S_B2_t, B_u8

        del prepared
        if device.type == "cuda":
            torch.cuda.empty_cache()


def load_source_lunar_maps() -> dict[str, tuple[np.ndarray, tuple[int, int]]]:
    """Load real high-resolution lunar source maps and return (array, (W, H))."""
    loaded: dict[str, tuple[np.ndarray, tuple[int, int]]] = {}
    for kind, path in SOURCE_MAPS.items():
        if not path.exists():
            continue
        if kind == "color":
            img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        else:
            img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise RuntimeError(f"Failed to read source map: {path}")
        H, W = img.shape[:2]
        loaded[kind] = (img, (W, H))
    return loaded


def crop_real_lunar_patch(
    record: dict[str, int | float | str],
    source_cache: dict[str, tuple[np.ndarray, tuple[int, int]]],
    out_size: tuple[int, int] | None = None,
) -> np.ndarray:
    """Cut the matched region from the original high-resolution lunar map.

    For ``color`` (lroc_color_poles_8k.tif), returns a uint8 BGR crop.
    For ``ldem`` (ldem_16.tif float32 km), normalizes the crop to uint8 grayscale
    (using local contrast stretching with a safe epsilon) so terrain craters are
    clearly visible.
    """
    kind = str(record["map_kind"])
    src, _ = source_cache[kind]
    x = int(record["orig_x"])
    y = int(record["orig_y"])
    w = int(record["orig_w"])
    h = int(record["orig_h"])
    patch = src[y : y + h, x : x + w]

    if kind == "ldem":
        p_min = float(np.nanmin(patch))
        p_max = float(np.nanmax(patch))
        if p_max - p_min > 1e-6:
            norm = (patch - p_min) / (p_max - p_min) * 255.0
        else:
            norm = np.zeros_like(patch, dtype=np.float32)
        patch_vis = np.clip(norm, 0, 255).astype(np.uint8)
    else:
        patch_vis = patch.copy()

    if out_size is not None and (patch_vis.shape[1], patch_vis.shape[0]) != out_size:
        interp = cv2.INTER_AREA if patch_vis.shape[1] > out_size[0] else cv2.INTER_CUBIC
        patch_vis = cv2.resize(patch_vis, out_size, interpolation=interp)

    return patch_vis


def verify_and_export(
    frame_paths: list[Path],
    frame_to_unique: list[int],
    unique_frames: np.ndarray,
    best_specs: list[LunarMapSpec | None],
    best_coords: np.ndarray,
    output_dir: Path,
    meta_path: Path,
    save_binary: bool,
    save_real: bool,
    real_dir: Path,
    elapsed_sec: float,
    device_name: str,
    mode: str,
    scales: list[int],
) -> list[dict[str, int | float | str]]:
    """Verify exact pixel error against winning binary maps, write images & JSON metadata."""
    output_dir.mkdir(parents=True, exist_ok=True)
    if save_real:
        real_dir.mkdir(parents=True, exist_ok=True)

    _, h, w = unique_frames.shape
    total_pixels = h * w

    # Group unique frames by winning binary map so each winning PNG is read only once
    map_to_unique_ids: dict[Path, list[int]] = defaultdict(list)
    for uid, spec in enumerate(best_specs):
        if spec is None:
            raise RuntimeError(f"No match found for unique frame index {uid}")
        map_to_unique_ids[spec.binary_path].append(uid)

    exact_errors = np.zeros(len(best_specs), dtype=np.int64)
    winning_patches: dict[int, np.ndarray] = {}

    for bin_path, uids in map_to_unique_ids.items():
        M_bin = load_binary_uint8(bin_path)
        for uid in uids:
            x, y = int(best_coords[uid, 0]), int(best_coords[uid, 1])
            patch = M_bin[y : y + h, x : x + w]
            exact_errors[uid] = int(np.count_nonzero(patch != unique_frames[uid]))
            if save_binary:
                winning_patches[uid] = patch * 255

    # Native source dimensions (needed for metadata even if save_real is False)
    source_cache = load_source_lunar_maps() if save_real else {}
    source_dims: dict[str, tuple[int, int]] = {}
    for kind, src_path in SOURCE_MAPS.items():
        if kind in source_cache:
            source_dims[kind] = source_cache[kind][1]
        elif src_path.exists():
            # Read header dimensions quickly via PIL if available, else cv2
            from PIL import Image

            Image.MAX_IMAGE_PIXELS = None
            with Image.open(src_path) as im:
                source_dims[kind] = (int(im.size[0]), int(im.size[1]))

    records: list[dict[str, int | float | str]] = []
    for frame_path, uid in zip(frame_paths, frame_to_unique):
        spec = best_specs[uid]
        assert spec is not None
        x, y = int(best_coords[uid, 0]), int(best_coords[uid, 1])
        scale = spec.scale
        err = int(exact_errors[uid])
        acc = 1.0 - err / total_pixels
        orig_map_w, orig_map_h = source_dims.get(spec.kind, (0, 0))

        m_idx = re.search(r"(\d+)", frame_path.stem)
        frame_index = int(m_idx.group(1)) if m_idx else -1

        rec: dict[str, int | float | str] = {
            "frame": frame_path.name,
            "frame_index": frame_index,
            "map_kind": spec.kind,
            "source_map": spec.source_path.as_posix(),
            "binary_map": spec.binary_path.as_posix(),
            "quantile": spec.quantile,
            "scale": scale,
            "x": x,
            "y": y,
            "w": w,
            "h": h,
            "orig_x": x * scale,
            "orig_y": y * scale,
            "orig_w": w * scale,
            "orig_h": h * scale,
            "orig_map_width": orig_map_w,
            "orig_map_height": orig_map_h,
            "error": err,
            "total_pixels": total_pixels,
            "accuracy": round(acc, 6),
        }
        records.append(rec)

        if save_binary:
            cv2.imwrite(str(output_dir / frame_path.name), winning_patches[uid])

        if save_real:
            real_patch = crop_real_lunar_patch(rec, source_cache)
            cv2.imwrite(str(real_dir / frame_path.name), real_patch)

    accs = [float(r["accuracy"]) for r in records]
    scale_counts = Counter(int(r["scale"]) for r in records)
    kind_counts = Counter(str(r["map_kind"]) for r in records)

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "device": device_name,
        "mode": mode,
        "frame_size": {"width": w, "height": h},
        "scales_searched": scales,
        "sources": {
            k: {
                "path": p.as_posix(),
                "width": source_dims.get(k, (0, 0))[0],
                "height": source_dims.get(k, (0, 0))[1],
            }
            for k, p in SOURCE_MAPS.items()
        },
        "summary": {
            "num_frames": len(records),
            "unique_frames": len(best_specs),
            "mean_accuracy": round(float(np.mean(accs)), 6),
            "min_accuracy": round(float(np.min(accs)), 6),
            "max_accuracy": round(float(np.max(accs)), 6),
            "scale_distribution": {f"s{k}": v for k, v in sorted(scale_counts.items())},
            "kind_distribution": dict(sorted(kind_counts.items())),
            "elapsed_seconds": round(elapsed_sec, 3),
        },
        "matches": records,
    }

    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return records


def save_comparison_preview(
    frame_path: Path,
    record: dict[str, int | float | str],
    binary_moon_path: Path,
    preview_path: Path,
) -> None:
    """Save a 4-panel visual comparison: Target | Binary Moon | Real Moon | Difference."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    target = load_binary_uint8(frame_path)
    binary_moon = load_binary_uint8(binary_moon_path)
    diff = (target != binary_moon).astype(np.uint8)

    source_cache = load_source_lunar_maps()
    real_patch = crop_real_lunar_patch(record, source_cache)
    if real_patch.ndim == 3:
        real_vis = cv2.cvtColor(real_patch, cv2.COLOR_BGR2RGB)
    else:
        real_vis = real_patch

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    axes[0].imshow(target, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title(f"Target ({frame_path.name})")

    axes[1].imshow(binary_moon, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title(
        f"Binary ({record['map_kind']}/s{record['scale']}/{record['quantile']})"
    )

    axes[2].imshow(real_vis, cmap="gray" if real_vis.ndim == 2 else None)
    axes[2].set_title(
        f"Real Moon ({record['orig_w']}x{record['orig_h']})"
    )

    axes[3].imshow(diff, cmap="gray", vmin=0, vmax=1)
    axes[3].set_title(f"Diff (acc={float(record['accuracy']) * 100:.2f}%)")

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(preview_path, dpi=150)
    plt.close(fig)


def resolve_frame_paths(args: argparse.Namespace) -> list[Path]:
    """Resolve target frame paths based on CLI flags."""
    if args.all or args.start is not None or args.end is not None:
        all_frames = sorted(args.frames_dir.glob("*.png"))
        start = (args.start - 1) if args.start is not None else 0
        end = args.end if args.end is not None else len(all_frames)
        selected = all_frames[max(0, start) : end]
        if not selected:
            raise FileNotFoundError(f"No frame PNGs matched under {args.frames_dir}")
        return selected

    frame_path = Path(args.frame)
    if not frame_path.exists():
        frame_path = args.frames_dir / args.frame
    if not frame_path.exists():
        raise FileNotFoundError(f"Frame not found: {args.frame}")
    return [frame_path]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="GPU-accelerated multi-scale lunar surface matching for Bad Apple!!."
    )
    parser.add_argument(
        "--frame",
        type=str,
        default="01000.png",
        help="Single frame filename or path to match (default: 01000.png)",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Match all frames in --frames-dir",
    )
    parser.add_argument(
        "--start",
        type=int,
        default=None,
        help="1-based start frame index for range matching",
    )
    parser.add_argument(
        "--end",
        type=int,
        default=None,
        help="1-based inclusive end frame index for range matching",
    )
    parser.add_argument(
        "--frames-dir",
        type=Path,
        default=Path("data/bad-apple-img"),
        help="Directory containing binarized Bad Apple!! frames (default: data/bad-apple-img)",
    )
    parser.add_argument(
        "--moon-dir",
        type=Path,
        default=Path("data/moon-processed"),
        help="Root directory of multi-scale binary lunar pyramid (default: data/moon-processed)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/moon-chosen"),
        help="Output directory for matched frames and matches.json (default: data/moon-chosen)",
    )
    parser.add_argument(
        "--meta",
        type=Path,
        default=None,
        help="Metadata JSON output path (default: <output-dir>/matches.json)",
    )
    parser.add_argument(
        "--kinds",
        type=str,
        nargs="+",
        choices=("color", "ldem"),
        default=None,
        help="Optional subset of lunar map kinds to search (default: both color and ldem)",
    )
    parser.add_argument(
        "--scales",
        type=int,
        nargs="+",
        default=None,
        help="Optional subset of pyramid scales to search, e.g. 1 2 4 8 16 (default: all)",
    )
    parser.add_argument(
        "--device",
        type=str,
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Compute device (default: auto -> use CUDA GPU if available)",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Use 2x coarse-to-fine GPU FFT screening + exact fine verification on large s1 maps",
    )
    parser.add_argument(
        "--topk",
        type=int,
        default=32,
        help="Coarse candidates per map when --fast is enabled (default: 32)",
    )
    parser.add_argument(
        "--no-save-binary",
        action="store_true",
        help="Skip writing matched binary PNGs (only write matches.json)",
    )
    parser.add_argument(
        "--save-real",
        action="store_true",
        help="Also crop and save real high-res lunar patches to --real-dir",
    )
    parser.add_argument(
        "--real-dir",
        type=Path,
        default=Path("data/moon-chosen/real"),
        help="Directory for real lunar texture crops when --save-real is set",
    )
    parser.add_argument(
        "--save-preview",
        type=Path,
        default=None,
        help="Optional path to save a 4-panel visual comparison image (single-frame mode)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()):
        device = torch.device("cuda")
        device_name = torch.cuda.get_device_name(0)
    else:
        device = torch.device("cpu")
        device_name = "CPU"

    frame_paths = resolve_frame_paths(args)
    allowed_kinds = set(args.kinds) if args.kinds else None
    allowed_scales = set(args.scales) if args.scales else None
    map_specs = discover_lunar_maps(args.moon_dir, allowed_kinds, allowed_scales)
    if not map_specs:
        raise FileNotFoundError(
            f"No multi-scale binary lunar maps found under {args.moon_dir}. "
            "Run `python preprocess.py` first."
        )

    # Load and deduplicate target frames
    unique_list: list[np.ndarray] = []
    hash_to_uid: dict[str, int] = {}
    frame_to_unique: list[int] = []

    for fp in frame_paths:
        arr = load_binary_uint8(fp)
        digest = hashlib.md5(arr.tobytes()).hexdigest()
        uid = hash_to_uid.get(digest)
        if uid is None:
            uid = len(unique_list)
            hash_to_uid[digest] = uid
            unique_list.append(arr)
        frame_to_unique.append(uid)

    unique_frames = np.stack(unique_list, axis=0)  # (U, h, w) uint8 {0, 1}
    frame_sums = unique_frames.reshape(len(unique_list), -1).sum(axis=1).astype(np.float32)

    # Group lunar maps by (kind, scale)
    groups: list[tuple[tuple[int, str], list[LunarMapSpec]]] = []
    by_key: dict[tuple[int, str], list[LunarMapSpec]] = defaultdict(list)
    for spec in map_specs:
        by_key[(spec.scale, spec.kind)].append(spec)
    # Process small (coarse) scales first -> tighter lower bounds for larger scales
    for key in sorted(by_key.keys(), key=lambda k: (-k[0], k[1])):
        groups.append((key, by_key[key]))

    scales_searched = sorted({s.scale for s in map_specs})
    mode = "coarse-to-fine" if args.fast else "exact"

    print(
        f"Device: {device_name} | Mode: {mode} | "
        f"Frames: {len(frame_paths)} ({len(unique_list)} unique) | "
        f"Maps: {len(map_specs)} across scales {scales_searched}"
    )

    best_errors = np.full(len(unique_list), np.inf, dtype=np.float64)
    best_specs: list[LunarMapSpec | None] = [None] * len(unique_list)
    best_coords = np.zeros((len(unique_list), 2), dtype=np.int64)  # (x, y)

    t0 = time.perf_counter()
    pbar = tqdm(groups, desc="Matching pyramid levels", unit="group")
    for (scale, kind), group_specs in pbar:
        pbar.set_postfix_str(f"{kind}/s{scale} ({len(group_specs)} maps)")
        use_c2f = args.fast and scale == 1
        if use_c2f:
            match_group_coarse_to_fine(
                group_specs=group_specs,
                unique_frames=unique_frames,
                frame_sums=frame_sums,
                best_errors=best_errors,
                best_specs=best_specs,
                best_coords=best_coords,
                device=device,
                topk=args.topk,
            )
        else:
            match_group_exact(
                group_specs=group_specs,
                unique_frames=unique_frames,
                frame_sums=frame_sums,
                best_errors=best_errors,
                best_specs=best_specs,
                best_coords=best_coords,
                device=device,
            )

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    meta_path = args.meta if args.meta is not None else (args.output_dir / "matches.json")
    records = verify_and_export(
        frame_paths=frame_paths,
        frame_to_unique=frame_to_unique,
        unique_frames=unique_frames,
        best_specs=best_specs,
        best_coords=best_coords,
        output_dir=args.output_dir,
        meta_path=meta_path,
        save_binary=not args.no_save_binary,
        save_real=args.save_real,
        real_dir=args.real_dir,
        elapsed_sec=elapsed,
        device_name=device_name,
        mode=mode,
        scales=scales_searched,
    )

    accs = [float(r["accuracy"]) for r in records]
    print(
        f"Done in {elapsed:.2f}s! Mean accuracy: {np.mean(accs) * 100:.2f}% "
        f"(min={np.min(accs) * 100:.2f}%, max={np.max(accs) * 100:.2f}%)"
    )
    if len(records) == 1:
        r = records[0]
        print(
            f"Best match for {r['frame']}: {r['binary_map']} "
            f"@ ({r['x']}, {r['y']}) -> source {r['source_map']} "
            f"[{r['orig_x']}:{r['orig_x'] + r['orig_w']}, {r['orig_y']}:{r['orig_y'] + r['orig_h']}] "
            f"({r['orig_w']}x{r['orig_h']}), error={r['error']}/{r['total_pixels']} "
            f"(acc={float(r['accuracy']) * 100:.2f}%)"
        )
        if args.save_preview is not None and not args.no_save_binary:
            save_comparison_preview(
                frame_path=frame_paths[0],
                record=r,
                binary_moon_path=args.output_dir / r["frame"],
                preview_path=args.save_preview,
            )
            print(f"Saved 4-panel preview to {args.save_preview}")
    print(f"Metadata saved to {meta_path}")


if __name__ == "__main__":
    main()
