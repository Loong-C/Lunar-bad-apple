"""GPU-accelerated multi-scale lunar matching with inversion, mirroring, and arbitrary rotation.

Implements a two-stage coarse-to-fine matching pipeline (Scheme A) across the
multi-scale quantile-binarized lunar pyramid ``data/moon-processed/{color,ldem}/s*/``:

1. **Stage 1 — Global GPU FFT search (coarse angles x mirror x free inversion)**
   For each frame, constructs rotated/mirrored bipolar masked templates
   ``T = W - 2 * B_rot`` in ``{-1, 0, +1}``, where ``W`` masks out the empty
   rotated corners. A single 2D ``irfft2`` evaluates the exact masked Hamming
   distance ``D = S_B + (M ★ T)`` at every valid position, while ``argmax``
   simultaneously yields the exact **inverted** lunar match ``D_inv = S_W - D``
   at zero extra FFT cost. Retains the Top-K spatially diverse candidates per
   frame across all scales, quantiles, angles, flips, and polarities.

2. **Stage 2 — Local continuous angle & shift refinement on GPU**
   Refines each frame's Top-K candidates directly on the native binary pyramid
   maps using batched ``torch.nn.functional.grid_sample``:
   - Fine angle sweep over ``[coarse_angle - step/2, coarse_angle + step/2]``
     at ``1°`` increments;
   - Local position + half-degree polish (``±2 px`` / ``±3 px`` x ``±0.5°``).

Saves exact original-map geometry (``source_map``, ``orig_cx``, ``orig_cy``,
``orig_w``, ``orig_h``, ``angle``, ``flip_h``, ``inverted``) in
``data/moon-chosen/matches.json`` so the final video synthesizer can cut
border-free rotated/mirrored real lunar textures directly from ``data/moon/``.

Usage:
    # Single-frame test with real lunar crop & 4-panel preview
    python match.py --frame 01000.png --save-real

    # Full-video match (all 6,573 frames, 30° coarse -> 0.5° fine)
    python match.py --all

    # Finer 15° coarse sweep or disable inversion
    python match.py --frame 01000.png --angle-step 15
    python match.py --frame 01000.png --no-invert
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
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


@dataclass
class Candidate:
    err_rate: float
    spec: LunarMapSpec
    cx: float
    cy: float
    angle: float
    flip_h: bool
    inverted: bool
    coarse_step: int  # 2 if from 2x-downsampled s1 screening, else 1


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

    # Smallest (coarsest) scales first
    specs.sort(key=lambda s: (-s.scale, s.kind, s.binary_path.name))
    return specs


def load_binary_uint8(path: Path) -> np.ndarray:
    """Load a 0/255 binary PNG as a {0, 1} uint8 array."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise RuntimeError(f"Failed to read binary image: {path}")
    return (img >= 128).astype(np.uint8)


def build_patch_to_map_affine(
    cx: float,
    cy: float,
    w: int,
    h: int,
    angle_deg: float,
    flip_h: bool,
) -> np.ndarray:
    """Build 2x3 inverse-map affine matrix mapping patch (u, v) -> map (x, y).

    Exact canonical transform shared by Stage 1, Stage 2, verification, and
    real high-resolution lunar map cropping:
        du = -(u - uc) if flip_h else (u - uc)
        dv = v - vc
        x  = cx + du * cos(a) - dv * sin(a)
        y  = cy + du * sin(a) + dv * cos(a)
    """
    alpha = math.radians(angle_deg)
    ca = math.cos(alpha)
    sa = math.sin(alpha)
    su = -1.0 if flip_h else 1.0
    uc = (w - 1) * 0.5
    vc = (h - 1) * 0.5
    tx = cx - su * uc * ca + vc * sa
    ty = cy - su * uc * sa - vc * ca
    return np.array(
        [[su * ca, -sa, tx], [su * sa, ca, ty]],
        dtype=np.float64,
    )


def rotated_half_extents(w: int, h: int, angle_deg: float) -> tuple[float, float]:
    """Return half-extents (rx, ry) in map coordinates for a rotated w x h patch."""
    alpha = math.radians(angle_deg)
    ca = abs(math.cos(alpha))
    sa = abs(math.sin(alpha))
    rx = 0.5 * ((w - 1) * ca + (h - 1) * sa)
    ry = 0.5 * ((w - 1) * sa + (h - 1) * ca)
    return rx, ry


def sample_binary_patch_exact(
    M: np.ndarray,
    cx: float,
    cy: float,
    w: int,
    h: int,
    angle_deg: float,
    flip_h: bool,
    inverted: bool,
) -> np.ndarray:
    """Sample a binary {0, 1} patch from map M using the canonical affine transform."""
    H, W = M.shape
    rx, ry = rotated_half_extents(w, h, angle_deg)
    x0 = max(0, int(math.floor(cx - rx)) - 2)
    y0 = max(0, int(math.floor(cy - ry)) - 2)
    x1 = min(W, int(math.ceil(cx + rx)) + 3)
    y1 = min(H, int(math.ceil(cy + ry)) + 3)
    roi = M[y0:y1, x0:x1]
    A = build_patch_to_map_affine(cx - x0, cy - y0, w, h, angle_deg, flip_h)
    patch = cv2.warpAffine(
        roi,
        A,
        (w, h),
        flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    patch = (patch > 0).astype(np.uint8)
    if inverted:
        patch = 1 - patch
    return patch


def build_orientation_geometry(
    w: int, h: int, angle_deg: float, flip_h: bool
) -> tuple[int, int, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute rotated template box (bh, bw), mask W, and nearest (v, u) lookup indices.

    Vectorized across any number of frames B of shape (N, h, w):
        B_rot = where(W, B[:, v_idx, u_idx], 0)
        T = W - 2 * B_rot
    """
    rx, ry = rotated_half_extents(w, h, angle_deg)
    bw = int(math.ceil(2.0 * rx)) + 1
    bh = int(math.ceil(2.0 * ry)) + 1
    bxc = (bw - 1) * 0.5
    byc = (bh - 1) * 0.5

    by, bx = np.mgrid[0:bh, 0:bw].astype(np.float64)
    dx = bx - bxc
    dy = by - byc

    alpha = math.radians(angle_deg)
    ca = math.cos(alpha)
    sa = math.sin(alpha)
    su = -1.0 if flip_h else 1.0

    # Inverse of (dx, dy) = (du*ca - dv*sa, du*sa + dv*ca)
    du = dx * ca + dy * sa
    dv = -dx * sa + dy * ca

    uc = (w - 1) * 0.5
    vc = (h - 1) * 0.5
    u = uc + su * du
    v = vc + dv

    valid = (u >= -0.5) & (u <= w - 0.5) & (v >= -0.5) & (v <= h - 0.5)
    u_idx = np.clip(np.rint(u).astype(np.int64), 0, w - 1)
    v_idx = np.clip(np.rint(v).astype(np.int64), 0, h - 1)
    return bh, bw, valid, v_idx, u_idx


def insert_candidate(
    pool: list[Candidate],
    cand: Candidate,
    topk: int,
    min_dist_px: float = 16.0,
) -> None:
    """Maintain a Top-K spatially diverse candidate list (sorted ascending by err_rate)."""
    if len(pool) >= topk and cand.err_rate >= pool[-1].err_rate:
        return

    min_dist_sq = min_dist_px * min_dist_px
    for i, existing in enumerate(pool):
        if (
            existing.spec.binary_path == cand.spec.binary_path
            and existing.flip_h == cand.flip_h
            and existing.inverted == cand.inverted
        ):
            dx = existing.cx - cand.cx
            dy = existing.cy - cand.cy
            ang_diff = abs((existing.angle - cand.angle + 180.0) % 360.0 - 180.0)
            if dx * dx + dy * dy < min_dist_sq and ang_diff < 20.0:
                if cand.err_rate < existing.err_rate:
                    pool[i] = cand
                    pool.sort(key=lambda c: c.err_rate)
                return

    pool.append(cand)
    pool.sort(key=lambda c: c.err_rate)
    if len(pool) > topk:
        pool.pop()


def choose_chunk_and_batch(
    eff_H: int, eff_W: int, device: torch.device
) -> tuple[int, int]:
    """Select VRAM-safe (maps_per_chunk, templates_per_batch) for effective FFT size."""
    pixels = eff_H * eff_W
    if device.type != "cuda":
        if pixels >= 16_000_000:
            return 1, 2
        if pixels >= 4_000_000:
            return 2, 6
        return 11, 24

    # Resident map cost: F_M (complex64 ~ 4*pixels bytes)
    bytes_per_map = pixels * 5
    maps_budget = 900 * 1024 * 1024  # ~900 MiB for cached F_M
    maps_per_chunk = max(1, min(11, int(maps_budget // max(bytes_per_map, 1))))

    # Active batch cost: F_T + R + cuFFT workspace (~20*pixels per template)
    bytes_per_tpl = pixels * 22
    batch_budget = 950 * 1024 * 1024  # ~950 MiB for batched FFT
    batch_size = max(1, min(128, int(batch_budget // max(bytes_per_tpl, 1))))
    return maps_per_chunk, batch_size


def build_coarse_orientations(
    angle_step: float, allow_flip: bool
) -> list[tuple[float, bool]]:
    """Build list of (angle_deg, flip_h) orientations covering [0, 360)."""
    if angle_step <= 0 or angle_step >= 360:
        angles = [0.0]
    else:
        n_angles = max(1, int(round(360.0 / angle_step)))
        angles = [(i * 360.0) / n_angles for i in range(n_angles)]

    flips = [False, True] if allow_flip else [False]
    return [(ang, fl) for ang in angles for fl in flips]


@torch.inference_mode()
def stage1_search_group(
    group_specs: list[LunarMapSpec],
    unique_frames: np.ndarray,
    orientations: list[tuple[float, bool]],
    candidate_pools: list[list[Candidate]],
    device: torch.device,
    topk: int,
    allow_invert: bool,
    coarse_factor: int = 1,
) -> None:
    """Stage 1: Vectorized GPU batched FFT across one (kind, scale) and all orientations.

    Groups orientations by identical bounding-box shape ``(bh, bw)`` so templates
    are constructed directly on GPU and ``torch.min`` / ``torch.max`` run in a
    single batched GPU reduction per map, with only one host sync per batch.
    """
    U, h_full, w_full = unique_frames.shape
    sample_map = load_binary_uint8(group_specs[0].binary_path)
    H_full, W_full = sample_map.shape

    if coarse_factor == 2:
        eff_H, eff_W = H_full // 2, W_full // 2
        h_t, w_t = h_full // 2, w_full // 2
        frames_f = torch.from_numpy(unique_frames).to(dtype=torch.float32)
        frames_half = F.avg_pool2d(frames_f.unsqueeze(1), 2, 2).squeeze(1).numpy()
        frames_eval = (frames_half >= 0.5).astype(np.uint8)
    else:
        eff_H, eff_W = H_full, W_full
        h_t, w_t = h_full, w_full
        frames_eval = unique_frames

    # Group orientations by exact rotated bounding box (bh, bw)
    buckets: dict[
        tuple[int, int],
        list[tuple[float, bool, np.ndarray, np.ndarray, np.ndarray]],
    ] = defaultdict(list)
    for ang, fl in orientations:
        bh, bw, valid, v_idx, u_idx = build_orientation_geometry(w_t, h_t, ang, fl)
        if eff_H - bh + 1 <= 0 or eff_W - bw + 1 <= 0:
            continue
        buckets[(bh, bw)].append((ang, fl, valid, v_idx, u_idx))

    if not buckets:
        return

    maps_per_chunk, batch_size = choose_chunk_and_batch(eff_H, eff_W, device)
    frames_g = torch.from_numpy(frames_eval).to(device=device, dtype=torch.uint8)

    # Pre-upload bucket orientation lookup tables to GPU (tiny: a few hundred KB total)
    gpu_buckets = []
    for (bh, bw), items in buckets.items():
        angs = [it[0] for it in items]
        flips = [it[1] for it in items]
        valid_g = torch.from_numpy(
            np.stack([it[2].astype(np.float32) for it in items], axis=0)
        ).to(device=device)
        v_g = torch.from_numpy(
            np.stack([it[3] for it in items], axis=0)
        ).to(device=device, dtype=torch.long)
        u_g = torch.from_numpy(
            np.stack([it[4] for it in items], axis=0)
        ).to(device=device, dtype=torch.long)
        sw_g = valid_g.sum(dim=(1, 2))
        gpu_buckets.append((bh, bw, angs, flips, valid_g, v_g, u_g, sw_g))

    for chunk_start in range(0, len(group_specs), maps_per_chunk):
        chunk_specs = group_specs[chunk_start : chunk_start + maps_per_chunk]
        n_maps = len(chunk_specs)
        prepared_F_M: list[torch.Tensor] = []

        for spec in chunk_specs:
            M_np = load_binary_uint8(spec.binary_path)
            M_t = torch.from_numpy(M_np).to(device=device, dtype=torch.float32)
            if coarse_factor == 2:
                M_t = F.avg_pool2d(
                    M_t.unsqueeze(0).unsqueeze(0), kernel_size=2, stride=2
                ).squeeze(0).squeeze(0)
            prepared_F_M.append(torch.fft.rfft2(M_t))
            del M_t

        for bh, bw, angs, flips, valid_g, v_g, u_g, sw_g in gpu_buckets:
            out_H = eff_H - bh + 1
            out_W = eff_W - bw + 1
            n_orient = len(angs)
            total_jobs = U * n_orient

            # Job index j -> (uid = j // n_orient, local_o = j % n_orient)
            for j_start in range(0, total_jobs, batch_size):
                j_end = min(total_jobs, j_start + batch_size)
                B_len = j_end - j_start
                j_idx = torch.arange(j_start, j_end, device=device, dtype=torch.long)
                uids_t = torch.div(j_idx, n_orient, rounding_mode="floor")
                oids_t = j_idx % n_orient

                # Build all bipolar templates directly on GPU (zero CPU loop!)
                v_sel = v_g[oids_t]
                u_sel = u_g[oids_t]
                val_sel = valid_g[oids_t]
                b_rot = frames_g[uids_t[:, None, None], v_sel, u_sel].to(torch.float32) * val_sel
                T_t = val_sel - 2.0 * b_rot
                S_B_t = b_rot.sum(dim=(1, 2))
                S_W_t = sw_g[oids_t]
                F_T_conj = torch.fft.rfft2(T_t, s=(eff_H, eff_W)).conj()
                del b_rot, T_t

                norm_rates = torch.empty((n_maps, B_len), device=device, dtype=torch.float32)
                norm_idxs = torch.empty((n_maps, B_len), device=device, dtype=torch.long)
                if allow_invert:
                    inv_rates = torch.empty((n_maps, B_len), device=device, dtype=torch.float32)
                    inv_idxs = torch.empty((n_maps, B_len), device=device, dtype=torch.long)

                for m_idx, F_M in enumerate(prepared_F_M):
                    R = torch.fft.irfft2(F_M.unsqueeze(0) * F_T_conj, s=(eff_H, eff_W))
                    R_flat = R[:, :out_H, :out_W].reshape(B_len, -1)
                    min_v, min_i = torch.min(R_flat, dim=1)
                    norm_rates[m_idx] = (S_B_t + min_v) / S_W_t
                    norm_idxs[m_idx] = min_i
                    if allow_invert:
                        max_v, max_i = torch.max(R_flat, dim=1)
                        inv_rates[m_idx] = (S_W_t - S_B_t - max_v) / S_W_t
                        inv_idxs[m_idx] = max_i
                    del R, R_flat

                del F_T_conj

                # Single batched GPU -> CPU sync for the entire (n_maps x B_len) batch!
                norm_rates_np = norm_rates.cpu().numpy()
                norm_idxs_np = norm_idxs.cpu().numpy()
                if allow_invert:
                    inv_rates_np = inv_rates.cpu().numpy()
                    inv_idxs_np = inv_idxs.cpu().numpy()

                half_bw = (bw - 1) * 0.5
                half_bh = (bh - 1) * 0.5
                min_dist = 12.0 * coarse_factor

                # Fast CPU pool update: skip immediately if rate >= current worst in pool
                for k in range(B_len):
                    j = j_start + k
                    uid = j // n_orient
                    oid = j % n_orient
                    pool = candidate_pools[uid]
                    worst_rate = pool[-1].err_rate if len(pool) >= topk else 1.0
                    ang = angs[oid]
                    fl = flips[oid]

                    col_norm = norm_rates_np[:, k]
                    if col_norm.min() < worst_rate + 0.02:
                        for m_idx in np.flatnonzero(col_norm < worst_rate + 0.02):
                            rate = float(col_norm[m_idx])
                            y0, x0 = divmod(int(norm_idxs_np[m_idx, k]), out_W)
                            cx_eff = x0 + half_bw
                            cy_eff = y0 + half_bh
                            if coarse_factor == 2:
                                cx = (cx_eff + 0.5) * 2.0 - 0.5
                                cy = (cy_eff + 0.5) * 2.0 - 0.5
                            else:
                                cx, cy = cx_eff, cy_eff
                            insert_candidate(
                                pool,
                                Candidate(
                                    err_rate=rate,
                                    spec=chunk_specs[int(m_idx)],
                                    cx=cx,
                                    cy=cy,
                                    angle=ang,
                                    flip_h=fl,
                                    inverted=False,
                                    coarse_step=coarse_factor,
                                ),
                                topk=topk,
                                min_dist_px=min_dist,
                            )
                            if len(pool) >= topk:
                                worst_rate = pool[-1].err_rate

                    if allow_invert:
                        col_inv = inv_rates_np[:, k]
                        if col_inv.min() < worst_rate + 0.02:
                            for m_idx in np.flatnonzero(col_inv < worst_rate + 0.02):
                                rate = float(col_inv[m_idx])
                                y0, x0 = divmod(int(inv_idxs_np[m_idx, k]), out_W)
                                cx_eff = x0 + half_bw
                                cy_eff = y0 + half_bh
                                if coarse_factor == 2:
                                    cx = (cx_eff + 0.5) * 2.0 - 0.5
                                    cy = (cy_eff + 0.5) * 2.0 - 0.5
                                else:
                                    cx, cy = cx_eff, cy_eff
                                insert_candidate(
                                    pool,
                                    Candidate(
                                        err_rate=rate,
                                        spec=chunk_specs[int(m_idx)],
                                        cx=cx,
                                        cy=cy,
                                        angle=ang,
                                        flip_h=fl,
                                        inverted=True,
                                        coarse_step=coarse_factor,
                                    ),
                                    topk=topk,
                                    min_dist_px=min_dist,
                                )
                                if len(pool) >= topk:
                                    worst_rate = pool[-1].err_rate

        del prepared_F_M
        if device.type == "cuda":
            torch.cuda.empty_cache()

    del frames_g, gpu_buckets


@torch.inference_mode()
def evaluate_pose_batch_gpu(
    M_t: torch.Tensor,
    target_t: torch.Tensor,
    du_base: torch.Tensor,
    dv_base: torch.Tensor,
    cxs: torch.Tensor,
    cys: torch.Tensor,
    angles_deg: torch.Tensor,
    flip_h: bool,
    inverted: bool,
) -> torch.Tensor:
    """Evaluate exact binary Hamming error for a batch of (cx, cy, angle) poses via grid_sample.

    Args:
        M_t: (1, 1, H, W) float32 binary {0.0, 1.0} map tensor on GPU/CPU.
        target_t: (h, w) uint8 {0, 1} target frame tensor.
        du_base, dv_base: (h, w) float32 centered coordinates (u - uc, v - vc).
        cxs, cys, angles_deg: (K,) float32 pose parameters.

    Returns:
        errors: (K,) int32 exact pixel mismatch counts (out-of-bounds poses set to 10^9).
    """
    _, _, H, W = M_t.shape
    K = cxs.shape[0]
    h, w = du_base.shape

    rad = angles_deg * (math.pi / 180.0)
    ca = torch.cos(rad)[:, None, None]  # (K, 1, 1)
    sa = torch.sin(rad)[:, None, None]  # (K, 1, 1)

    du = (-du_base if flip_h else du_base)[None, :, :]  # (1, h, w)
    dv = dv_base[None, :, :]  # (1, h, w)

    x_map = cxs[:, None, None] + du * ca - dv * sa
    y_map = cys[:, None, None] + du * sa + dv * ca

    # Strict in-bounds check (all 4 corners inside [0, W-1] x [0, H-1])
    rx = 0.5 * ((w - 1) * torch.abs(ca[:, 0, 0]) + (h - 1) * torch.abs(sa[:, 0, 0]))
    ry = 0.5 * ((w - 1) * torch.abs(sa[:, 0, 0]) + (h - 1) * torch.abs(ca[:, 0, 0]))
    in_bounds = (
        (cxs >= rx)
        & (cxs <= (W - 1.0) - rx)
        & (cys >= ry)
        & (cys <= (H - 1.0) - ry)
    )

    # Normalize to [-1, 1] matching align_corners=True
    x_norm = 2.0 * x_map / (W - 1.0) - 1.0
    y_norm = 2.0 * y_map / (H - 1.0) - 1.0
    grid = torch.stack((x_norm, y_norm), dim=-1)  # (K, h, w, 2)

    # Sample directly from M_t without copying M_t K times:
    # Pack K grids along spatial height -> single (1, 1, K*h, w) grid_sample call!
    grid_packed = grid.reshape(1, K * h, w, 2)
    sampled = F.grid_sample(
        M_t,
        grid_packed,
        mode="nearest",
        padding_mode="border",
        align_corners=True,
    ).reshape(K, h, w)

    sampled_bin = (sampled > 0.5).to(torch.uint8)
    if inverted:
        sampled_bin = 1 - sampled_bin

    errs = (sampled_bin != target_t.unsqueeze(0)).sum(dim=(1, 2), dtype=torch.int32)
    errs = torch.where(in_bounds, errs, torch.full_like(errs, 1_000_000_000))
    return errs


@torch.inference_mode()
def stage2_refine_candidates(
    candidate_pools: list[list[Candidate]],
    unique_frames: np.ndarray,
    device: torch.device,
    angle_step: float,
    fine_angle_step: float,
) -> list[tuple[LunarMapSpec, float, float, float, bool, bool, int]]:
    """Stage 2: Locally refine each frame's Top-K candidates in angle & position on native binary maps."""
    U, h, w = unique_frames.shape

    # Group all (uid, candidate) tasks by binary_path so each map is loaded to GPU once
    tasks_by_map: dict[Path, list[tuple[int, Candidate]]] = defaultdict(list)
    for uid, pool in enumerate(candidate_pools):
        for cand in pool:
            tasks_by_map[cand.spec.binary_path].append((uid, cand))

    v_grid, u_grid = torch.meshgrid(
        torch.arange(h, device=device, dtype=torch.float32) - (h - 1) * 0.5,
        torch.arange(w, device=device, dtype=torch.float32) - (w - 1) * 0.5,
        indexing="ij",
    )

    best_final: list[tuple[LunarMapSpec, float, float, float, bool, bool, int] | None] = [
        None
    ] * U

    # Pre-upload unique frames (tiny: 6369 * 96 * 128 ~ 78 MB uint8!)
    frames_t = torch.from_numpy(unique_frames).to(device=device, dtype=torch.uint8)

    do_fine_angle = angle_step > 0 and fine_angle_step > 0
    if do_fine_angle:
        half_span = angle_step * 0.5
        n_steps = max(1, int(round(angle_step / fine_angle_step)))
        angle_offsets = torch.linspace(
            -half_span, half_span, n_steps + 1, device=device, dtype=torch.float32
        )
    else:
        angle_offsets = torch.tensor([0.0], device=device, dtype=torch.float32)

    pbar = tqdm(
        sorted(tasks_by_map.items(), key=lambda kv: str(kv[0])),
        desc="Stage 2 fine refinement",
        unit="map",
    )
    for bin_path, tasks in pbar:
        M_np = load_binary_uint8(bin_path)
        M_t = (
            torch.from_numpy(M_np)
            .to(device=device, dtype=torch.float32)
            .unsqueeze(0)
            .unsqueeze(0)
        )
        H, W = M_np.shape

        for uid, cand in tasks:
            target_t = frames_t[uid]

            # Clamp initial center strictly inside valid bounds for cand.angle
            rx0, ry0 = rotated_half_extents(w, h, cand.angle)
            cx0 = min(max(cand.cx, rx0), W - 1.0 - rx0)
            cy0 = min(max(cand.cy, ry0), H - 1.0 - ry0)

            # Pass 2a: Continuous fine angle sweep at (cx0, cy0)
            test_angles = (cand.angle + angle_offsets) % 360.0
            n_a = test_angles.shape[0]
            cxs_a = torch.full((n_a,), cx0, device=device, dtype=torch.float32)
            cys_a = torch.full((n_a,), cy0, device=device, dtype=torch.float32)
            errs_a = evaluate_pose_batch_gpu(
                M_t, target_t, u_grid, v_grid, cxs_a, cys_a, test_angles,
                cand.flip_h, cand.inverted,
            )
            best_a_idx = int(torch.argmin(errs_a).item())
            best_angle = float(test_angles[best_a_idx].item())
            best_cx, best_cy = cx0, cy0
            best_err = int(errs_a[best_a_idx].item())

            # Pass 2b: Local position shift x sub-degree angle polish
            shift_rad = 3 if cand.coarse_step >= 2 else 2
            shifts = torch.arange(
                -shift_rad, shift_rad + 1, device=device, dtype=torch.float32
            )
            sub_ang_offsets = (
                torch.tensor([-0.5, 0.0, 0.5], device=device, dtype=torch.float32)
                if do_fine_angle and fine_angle_step >= 1.0
                else torch.tensor([0.0], device=device, dtype=torch.float32)
            )
            dy_m, dx_m, da_m = torch.meshgrid(
                shifts, shifts, sub_ang_offsets, indexing="ij"
            )
            cxs_b = (best_cx + dx_m).reshape(-1)
            cys_b = (best_cy + dy_m).reshape(-1)
            angs_b = (best_angle + da_m).reshape(-1) % 360.0

            errs_b = evaluate_pose_batch_gpu(
                M_t, target_t, u_grid, v_grid, cxs_b, cys_b, angs_b,
                cand.flip_h, cand.inverted,
            )
            best_b_idx = int(torch.argmin(errs_b).item())
            err_b = int(errs_b[best_b_idx].item())
            if err_b < best_err:
                best_err = err_b
                best_cx = float(cxs_b[best_b_idx].item())
                best_cy = float(cys_b[best_b_idx].item())
                best_angle = float(angs_b[best_b_idx].item())

            cur = best_final[uid]
            if cur is None or best_err < cur[6]:
                best_final[uid] = (
                    cand.spec,
                    best_cx,
                    best_cy,
                    best_angle,
                    cand.flip_h,
                    cand.inverted,
                    best_err,
                )

        del M_t
        if device.type == "cuda":
            torch.cuda.empty_cache()

    del frames_t
    out: list[tuple[LunarMapSpec, float, float, float, bool, bool, int]] = []
    for uid, item in enumerate(best_final):
        if item is None:
            raise RuntimeError(f"Refinement failed to find valid pose for unique frame {uid}")
        out.append(item)
    return out


def load_threshold_manifest(moon_dir: Path) -> dict[str, dict[str, object]]:
    """Load per-map binarization thresholds saved by ``preprocess.py`` (if present)."""
    manifest_path = moon_dir / "manifest.json"
    if not manifest_path.exists():
        return {}
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    maps = data.get("maps", {})
    return maps if isinstance(maps, dict) else {}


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


def get_source_dims(
    source_cache: dict[str, tuple[np.ndarray, tuple[int, int]]],
) -> dict[str, tuple[int, int]]:
    """Return native (width, height) of each source lunar map without full load if cached."""
    dims: dict[str, tuple[int, int]] = {}
    for kind, src_path in SOURCE_MAPS.items():
        if kind in source_cache:
            dims[kind] = source_cache[kind][1]
        elif src_path.exists():
            from PIL import Image

            Image.MAX_IMAGE_PIXELS = None
            with Image.open(src_path) as im:
                dims[kind] = (int(im.size[0]), int(im.size[1]))
    return dims


def apply_threshold_tone_curve(
    scalar: np.ndarray,
    threshold: float,
    gamma: float = 0.55,
    min_span: float = 1e-3,
) -> np.ndarray:
    """Enhance contrast around ``threshold`` (-> 128) while preserving terrain texture.

    Maps values below ``threshold`` smoothly into ``[0, 128)`` and values above
    ``threshold`` into ``[128, 255]`` using a symmetric power S-curve:
        y = 0.5 + 0.5 * sign(u) * |u|^gamma
    so crater/mare shading remains rich while the Bad Apple!! silhouette pops.
    """
    arr = scalar.astype(np.float32, copy=False)
    p_low = float(np.nanpercentile(arr, 1.0))
    p_high = float(np.nanpercentile(arr, 99.0))
    span_total = max(p_high - p_low, min_span)
    r_neg = max(threshold - p_low, 0.25 * span_total, min_span)
    r_pos = max(p_high - threshold, 0.25 * span_total, min_span)

    diff = arr - float(threshold)
    u = np.where(diff < 0.0, diff / r_neg, diff / r_pos)
    u = np.clip(u, -1.0, 1.0)
    y = 0.5 + 0.5 * np.sign(u) * (np.abs(u) ** float(gamma))
    return np.clip(y * 255.0, 0.0, 255.0).astype(np.uint8)


def crop_real_lunar_patch(
    record: dict[str, object],
    source_cache: dict[str, tuple[np.ndarray, tuple[int, int]]],
    out_size: tuple[int, int] | None = None,
    tone_mode: str = "threshold",
    tone_gamma: float = 0.55,
) -> np.ndarray:
    """Cut the matched rotated/mirrored/inverted region from the real high-res lunar map.

    Args:
        record: Frame match metadata dict from ``matches.json``.
        source_cache: Loaded source lunar maps from ``load_source_lunar_maps()``.
        out_size: Optional ``(width, height)`` to resize the output patch.
        tone_mode: ``"threshold"`` centers a texture-preserving S-curve around
            ``record["threshold"]`` so the silhouette stays legible on real lunar
            terrain; ``"raw"`` keeps original color / min-max normalized elevation.
        tone_gamma: Exponent (<1 boosts separation near threshold; default 0.55).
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

    rx, ry = rotated_half_extents(orig_w, orig_h, angle)
    x0 = max(0, int(math.floor(orig_cx - rx)) - 4)
    y0 = max(0, int(math.floor(orig_cy - ry)) - 4)
    x1 = min(W, int(math.ceil(orig_cx + rx)) + 5)
    y1 = min(H, int(math.ceil(orig_cy + ry)) + 5)

    roi = src[y0:y1, x0:x1]
    A = build_patch_to_map_affine(
        orig_cx - x0, orig_cy - y0, orig_w, orig_h, angle, flip_h
    )
    interp = cv2.INTER_LINEAR if kind == "ldem" else cv2.INTER_CUBIC
    warped = cv2.warpAffine(
        roi,
        A,
        (orig_w, orig_h),
        flags=interp | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )

    if kind == "ldem":
        if use_threshold:
            patch_vis = apply_threshold_tone_curve(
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
    else:
        patch_bgr = np.clip(warped, 0, 255).astype(np.uint8)
        if use_threshold:
            ycrcb = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2YCrCb)
            y_enh = apply_threshold_tone_curve(
                ycrcb[:, :, 0], float(thresh_val), gamma=tone_gamma, min_span=8.0
            )
            ycrcb[:, :, 0] = y_enh
            patch_vis = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
        else:
            patch_vis = patch_bgr

    if inverted:
        patch_vis = 255 - patch_vis

    if out_size is not None and (patch_vis.shape[1], patch_vis.shape[0]) != out_size:
        resize_interp = (
            cv2.INTER_AREA if patch_vis.shape[1] > out_size[0] else cv2.INTER_CUBIC
        )
        patch_vis = cv2.resize(patch_vis, out_size, interpolation=resize_interp)

    return patch_vis


def verify_chunk_records(
    frame_paths: list[Path],
    frame_to_unique: list[int],
    unique_frames: np.ndarray,
    refined_results: list[tuple[LunarMapSpec, float, float, float, bool, bool, int]],
    manifest_maps: dict[str, dict[str, object]],
    source_dims: dict[str, tuple[int, int]],
    source_cache: dict[str, tuple[np.ndarray, tuple[int, int]]],
    output_dir: Path,
    save_binary: bool,
    save_real: bool,
    real_dir: Path,
    real_tone: str,
    tone_gamma: float,
) -> list[dict[str, object]]:
    """Verify exact OpenCV warpAffine binary patches for one chunk and export PNGs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    if save_real:
        real_dir.mkdir(parents=True, exist_ok=True)

    _, h, w = unique_frames.shape
    total_pixels = h * w

    map_to_uids: dict[Path, list[int]] = defaultdict(list)
    for uid, (spec, *_) in enumerate(refined_results):
        map_to_uids[spec.binary_path].append(uid)

    exact_errors = np.zeros(len(refined_results), dtype=np.int64)
    winning_patches: dict[int, np.ndarray] = {}

    for bin_path, uids in map_to_uids.items():
        M_bin = load_binary_uint8(bin_path)
        for uid in uids:
            _, cx, cy, angle, flip_h, inverted, _ = refined_results[uid]
            patch = sample_binary_patch_exact(
                M_bin, cx, cy, w, h, angle, flip_h, inverted
            )
            exact_errors[uid] = int(np.count_nonzero(patch != unique_frames[uid]))
            if save_binary:
                winning_patches[uid] = patch * 255

    records: list[dict[str, object]] = []
    for frame_path, uid in zip(frame_paths, frame_to_unique):
        spec, cx, cy, angle, flip_h, inverted, _ = refined_results[uid]
        scale = spec.scale
        err = int(exact_errors[uid])
        acc = 1.0 - err / total_pixels
        orig_map_w, orig_map_h = source_dims.get(spec.kind, (0, 0))

        orig_cx = (cx + 0.5) * scale - 0.5
        orig_cy = (cy + 0.5) * scale - 0.5
        orig_w = w * scale
        orig_h = h * scale

        m_idx = re.search(r"(\d+)", frame_path.stem)
        frame_index = int(m_idx.group(1)) if m_idx else -1

        bin_key = spec.binary_path.as_posix()
        manifest_entry = manifest_maps.get(bin_key, {})
        threshold = manifest_entry.get("threshold")
        threshold_unit = manifest_entry.get(
            "unit", "gray_uint8" if spec.kind == "color" else "elevation_km"
        )

        rec: dict[str, object] = {
            "frame": frame_path.name,
            "frame_index": frame_index,
            "map_kind": spec.kind,
            "source_map": spec.source_path.as_posix(),
            "binary_map": bin_key,
            "quantile": spec.quantile,
            "threshold": round(float(threshold), 6) if threshold is not None else None,
            "threshold_unit": threshold_unit,
            "scale": scale,
            "cx": round(cx, 3),
            "cy": round(cy, 3),
            "w": w,
            "h": h,
            "angle": round(angle % 360.0, 3),
            "flip_h": bool(flip_h),
            "inverted": bool(inverted),
            "orig_cx": round(orig_cx, 3),
            "orig_cy": round(orig_cy, 3),
            "orig_w": orig_w,
            "orig_h": orig_h,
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
            real_patch = crop_real_lunar_patch(
                rec, source_cache, tone_mode=real_tone, tone_gamma=tone_gamma
            )
            cv2.imwrite(str(real_dir / frame_path.name), real_patch)

    return records


def save_matches_atomic(
    records_by_frame: dict[str, dict[str, object]],
    meta_path: Path,
    frame_size: tuple[int, int],
    source_dims: dict[str, tuple[int, int]],
    device_name: str,
    config_info: dict[str, object],
    elapsed_sec: float,
    stage1_sec: float,
    stage2_sec: float,
) -> list[dict[str, object]]:
    """Atomically write sorted match records and summary to ``meta_path``."""
    records = [records_by_frame[k] for k in sorted(records_by_frame.keys())]
    accs = [float(r["accuracy"]) for r in records]
    scale_counts = Counter(int(r["scale"]) for r in records)
    kind_counts = Counter(str(r["map_kind"]) for r in records)
    flip_count = sum(1 for r in records if bool(r["flip_h"]))
    invert_count = sum(1 for r in records if bool(r["inverted"]))

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "device": device_name,
        "config": config_info,
        "frame_size": {"width": frame_size[0], "height": frame_size[1]},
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
            "mean_accuracy": round(float(np.mean(accs)), 6) if accs else 0.0,
            "min_accuracy": round(float(np.min(accs)), 6) if accs else 0.0,
            "max_accuracy": round(float(np.max(accs)), 6) if accs else 0.0,
            "scale_distribution": {f"s{k}": v for k, v in sorted(scale_counts.items())},
            "kind_distribution": dict(sorted(kind_counts.items())),
            "flipped_frames": flip_count,
            "inverted_frames": invert_count,
            "stage1_seconds": round(stage1_sec, 3),
            "stage2_seconds": round(stage2_sec, 3),
            "elapsed_seconds": round(elapsed_sec, 3),
        },
        "matches": records,
    }

    meta_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = meta_path.with_name(meta_path.name + ".tmp")
    tmp_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    os.replace(tmp_path, meta_path)
    return records


def save_comparison_preview(
    frame_path: Path,
    record: dict[str, object],
    binary_moon_path: Path,
    preview_path: Path,
    tone_gamma: float = 0.55,
) -> None:
    """Save a 5-panel comparison: Target | Binary | Real (raw) | Real (threshold) | Diff."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    target = load_binary_uint8(frame_path)
    binary_moon = load_binary_uint8(binary_moon_path)
    diff = (target != binary_moon).astype(np.uint8)

    source_cache = load_source_lunar_maps()
    real_raw = crop_real_lunar_patch(record, source_cache, tone_mode="raw")
    real_thr = crop_real_lunar_patch(
        record, source_cache, tone_mode="threshold", tone_gamma=tone_gamma
    )
    if real_raw.ndim == 3:
        real_raw_vis = cv2.cvtColor(real_raw, cv2.COLOR_BGR2RGB)
        real_thr_vis = cv2.cvtColor(real_thr, cv2.COLOR_BGR2RGB)
    else:
        real_raw_vis = real_raw
        real_thr_vis = real_thr

    tags = [f"{record['angle']}°"]
    if record["flip_h"]:
        tags.append("flip")
    if record["inverted"]:
        tags.append("inv")
    pose_str = ", ".join(tags)
    thr_str = (
        f"t={record['threshold']}" if record.get("threshold") is not None else "no-t"
    )

    fig, axes = plt.subplots(1, 5, figsize=(21, 4.2))
    axes[0].imshow(target, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title(f"Target ({frame_path.name})")

    axes[1].imshow(binary_moon, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title(
        f"Binary ({record['map_kind']}/s{record['scale']}/{record['quantile']})\n[{pose_str}]"
    )

    axes[2].imshow(real_raw_vis, cmap="gray" if real_raw_vis.ndim == 2 else None)
    axes[2].set_title(f"Real Moon (raw)\n{record['orig_w']}x{record['orig_h']}")

    axes[3].imshow(real_thr_vis, cmap="gray" if real_thr_vis.ndim == 2 else None)
    axes[3].set_title(
        f"Real Moon (threshold)\n[{thr_str}, g={tone_gamma}]"
    )

    axes[4].imshow(diff, cmap="gray", vmin=0, vmax=1)
    axes[4].set_title(f"Diff (acc={float(record['accuracy']) * 100:.2f}%)")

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
        description=(
            "GPU-accelerated multi-scale lunar matching with inversion, "
            "mirroring, and continuous arbitrary-angle rotation (Scheme A)."
        )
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
        help=(
            "Root output directory; results are saved under <output-dir>/<kind>/ "
            "(default: data/moon-chosen)"
        ),
    )
    parser.add_argument(
        "--meta",
        type=Path,
        default=None,
        help="Optional custom metadata JSON path (single --kind only; default: <output-dir>/<kind>/matches.json)",
    )
    parser.add_argument(
        "--kind",
        type=str,
        choices=("color", "ldem", "both"),
        default="both",
        help=(
            "Lunar map kind to match: 'color' (LROC albedo), 'ldem' (LOLA elevation), "
            "or 'both' (run each separately into <output-dir>/color and <output-dir>/ldem; default: both)"
        ),
    )
    parser.add_argument(
        "--scales",
        type=int,
        nargs="+",
        default=[1],
        help="Pyramid scales to search, e.g. 1 or 1 2 4 8 16 (default: 1 -> s1 only)",
    )
    parser.add_argument(
        "--angle-step",
        type=float,
        default=30.0,
        help="Stage 1 coarse rotation step in degrees (default: 30.0 -> 12 angles; 0 disables rotation)",
    )
    parser.add_argument(
        "--fine-angle-step",
        type=float,
        default=1.0,
        help="Stage 2 fine rotation step in degrees (default: 1.0, plus 0.5° polish; 0 disables)",
    )
    parser.add_argument(
        "--no-flip",
        action="store_true",
        help="Disable horizontal mirroring (enabled by default)",
    )
    parser.add_argument(
        "--no-invert",
        action="store_true",
        help="Disable lunar polarity inversion (enabled by default)",
    )
    parser.add_argument(
        "--topk",
        type=int,
        default=32,
        help="Number of diverse Stage 1 candidates per frame refined in Stage 2 (default: 32)",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=200,
        help="Checkpoint interval in frames for incremental saving (default: 200; 0 disables chunking)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing --meta JSON, skipping already-matched frames and merging new chunks",
    )
    parser.add_argument(
        "--s1-exact",
        action="store_true",
        help="Run Stage 1 on native s1 size instead of 2x coarse screening (slower, Stage 2 still refines on native s1)",
    )
    parser.add_argument(
        "--device",
        type=str,
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Compute device (default: auto -> use CUDA GPU if available)",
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
        default=None,
        help="Directory for real lunar crops when --save-real is set (default: <output-dir>/<kind>/real)",
    )
    parser.add_argument(
        "--real-tone",
        type=str,
        choices=("threshold", "raw"),
        default="threshold",
        help="Tone mapping for --save-real crops: threshold-centered S-curve or raw (default: threshold)",
    )
    parser.add_argument(
        "--tone-gamma",
        type=float,
        default=0.55,
        help="Contrast gamma for --real-tone threshold (<1 boosts separation near threshold; default: 0.55)",
    )
    parser.add_argument(
        "--save-preview",
        type=Path,
        default=None,
        help="Optional path to save a 5-panel visual comparison image (single-frame mode)",
    )
    return parser.parse_args()


def run_matching_for_kind(
    kind: str,
    args: argparse.Namespace,
    device: torch.device,
    device_name: str,
    frame_paths: list[Path],
    manifest_maps: dict[str, dict[str, object]],
    source_cache: dict[str, tuple[np.ndarray, tuple[int, int]]],
    source_dims: dict[str, tuple[int, int]],
    single_kind_mode: bool,
) -> None:
    """Run the full two-stage matching pipeline for one isolated lunar map kind."""
    allowed_scales = set(args.scales) if args.scales else {1}
    map_specs = discover_lunar_maps(args.moon_dir, {kind}, allowed_scales)
    if not map_specs:
        raise FileNotFoundError(
            f"No binary lunar maps found for kind='{kind}', scales={sorted(allowed_scales)} "
            f"under {args.moon_dir}. Run `python preprocess.py` first."
        )

    kind_output_dir = args.output_dir / kind
    meta_path = (
        args.meta
        if (args.meta is not None and single_kind_mode)
        else (kind_output_dir / "matches.json")
    )
    real_dir = (
        args.real_dir
        if (args.real_dir is not None and single_kind_mode)
        else (kind_output_dir / "real")
    )

    print(f"\n================ Matching kind: {kind} -> {kind_output_dir} ================")

    # Resume support: load previously saved matches and skip already-completed frames
    records_by_frame: dict[str, dict[str, object]] = {}
    cum_stage1 = 0.0
    cum_stage2 = 0.0
    cum_elapsed = 0.0
    if args.resume and meta_path.exists():
        prev_data = json.loads(meta_path.read_text(encoding="utf-8"))
        for rec in prev_data.get("matches", []):
            if isinstance(rec, dict) and "frame" in rec:
                records_by_frame[str(rec["frame"])] = rec
        prev_sum = prev_data.get("summary", {})
        cum_stage1 = float(prev_sum.get("stage1_seconds", 0.0))
        cum_stage2 = float(prev_sum.get("stage2_seconds", 0.0))
        cum_elapsed = float(prev_sum.get("elapsed_seconds", 0.0))

    pending_paths = (
        [fp for fp in frame_paths if fp.name not in records_by_frame]
        if args.resume
        else list(frame_paths)
    )

    if args.resume:
        already = len(frame_paths) - len(pending_paths)
        print(
            f"Resume [{kind}]: {already} frame(s) already matched in {meta_path}, "
            f"{len(pending_paths)} remaining."
        )
        if not pending_paths:
            print(f"[{kind}] All requested frames are already matched!")
            return

    allow_flip = not args.no_flip
    allow_invert = not args.no_invert
    orientations = build_coarse_orientations(args.angle_step, allow_flip)

    by_key: dict[tuple[int, str], list[LunarMapSpec]] = defaultdict(list)
    for spec in map_specs:
        by_key[(spec.scale, spec.kind)].append(spec)
    groups = [
        (key, by_key[key]) for key in sorted(by_key.keys(), key=lambda k: (-k[0], k[1]))
    ]
    scales_searched = sorted({s.scale for s in map_specs})

    chunk_size = args.chunk_size if args.chunk_size > 0 else len(pending_paths)
    num_chunks = (len(pending_paths) + chunk_size - 1) // chunk_size

    config_info: dict[str, object] = {
        "scheme": "A_coarse_fft_plus_continuous_refinement",
        "map_kind": kind,
        "scales_searched": scales_searched,
        "coarse_angle_step": args.angle_step,
        "fine_angle_step": args.fine_angle_step,
        "allow_flip": allow_flip,
        "allow_invert": allow_invert,
        "topk": args.topk,
        "s1_exact": args.s1_exact,
        "chunk_size": chunk_size,
        "real_tone": args.real_tone,
        "tone_gamma": args.tone_gamma,
    }

    print(
        f"Device: {device_name} | Kind: {kind} | Pending frames: {len(pending_paths)} "
        f"(chunks={num_chunks}, chunk_size={chunk_size}) | "
        f"Maps: {len(map_specs)} across scales {scales_searched}\n"
        f"Scheme A -> coarse_step={args.angle_step}°, fine_step={args.fine_angle_step}°, "
        f"orientations={len(orientations)} (flip={allow_flip}), invert={allow_invert} "
        f"(effective {len(orientations) * (2 if allow_invert else 1)}x coarse poses), topk={args.topk}"
    )

    sample_frame = load_binary_uint8(pending_paths[0])
    frame_h, frame_w = sample_frame.shape

    global_hash_cache: dict[str, dict[str, object]] = {}
    if args.resume and records_by_frame:
        for fp in frame_paths:
            if fp.name in records_by_frame:
                arr = load_binary_uint8(fp)
                digest = hashlib.md5(arr.tobytes()).hexdigest()
                global_hash_cache.setdefault(digest, records_by_frame[fp.name])

    all_records: list[dict[str, object]] = []
    run_t0 = time.perf_counter()

    for c_idx in range(num_chunks):
        c_start = c_idx * chunk_size
        chunk_paths = pending_paths[c_start : c_start + chunk_size]
        if num_chunks > 1:
            print(
                f"\n=== [{kind}] Chunk {c_idx + 1}/{num_chunks}: "
                f"{chunk_paths[0].name} .. {chunk_paths[-1].name} ({len(chunk_paths)} frames) ==="
            )

        reused_paths: list[tuple[Path, dict[str, object]]] = []
        compute_paths: list[Path] = []
        compute_digests: list[str] = []
        unique_list: list[np.ndarray] = []
        hash_to_uid: dict[str, int] = {}
        frame_to_unique: list[int] = []

        for fp in chunk_paths:
            arr = load_binary_uint8(fp)
            digest = hashlib.md5(arr.tobytes()).hexdigest()
            cached = global_hash_cache.get(digest)
            if cached is not None:
                reused_paths.append((fp, cached))
                continue
            uid = hash_to_uid.get(digest)
            if uid is None:
                uid = len(unique_list)
                hash_to_uid[digest] = uid
                unique_list.append(arr)
            compute_paths.append(fp)
            compute_digests.append(digest)
            frame_to_unique.append(uid)

        kind_output_dir.mkdir(parents=True, exist_ok=True)
        if args.save_real:
            real_dir.mkdir(parents=True, exist_ok=True)

        for fp, cached_rec in reused_paths:
            m_idx = re.search(r"(\d+)", fp.stem)
            rec = dict(cached_rec)
            rec["frame"] = fp.name
            rec["frame_index"] = int(m_idx.group(1)) if m_idx else -1
            records_by_frame[fp.name] = rec
            if not args.no_save_binary:
                src_bin = kind_output_dir / str(cached_rec["frame"])
                if src_bin.exists():
                    cv2.imwrite(
                        str(kind_output_dir / fp.name),
                        cv2.imread(str(src_bin), cv2.IMREAD_GRAYSCALE),
                    )
                else:
                    M_bin = load_binary_uint8(Path(str(rec["binary_map"])))
                    patch = sample_binary_patch_exact(
                        M_bin,
                        float(rec["cx"]),
                        float(rec["cy"]),
                        frame_w,
                        frame_h,
                        float(rec["angle"]),
                        bool(rec["flip_h"]),
                        bool(rec["inverted"]),
                    )
                    cv2.imwrite(str(kind_output_dir / fp.name), patch * 255)
            if args.save_real:
                real_patch = crop_real_lunar_patch(
                    rec, source_cache, tone_mode=args.real_tone, tone_gamma=args.tone_gamma
                )
                cv2.imwrite(str(real_dir / fp.name), real_patch)

        chunk_t0 = time.perf_counter()
        if unique_list:
            unique_frames = np.stack(unique_list, axis=0)
            candidate_pools: list[list[Candidate]] = [[] for _ in range(len(unique_list))]

            pbar = tqdm(groups, desc=f"Stage 1 [{kind}] FFT", unit="group")
            for (scale, g_kind), group_specs in pbar:
                coarse_factor = 1 if (scale != 1 or args.s1_exact) else 2
                pbar.set_postfix_str(
                    f"{g_kind}/s{scale} ({len(group_specs)} maps, c={coarse_factor})"
                )
                stage1_search_group(
                    group_specs=group_specs,
                    unique_frames=unique_frames,
                    orientations=orientations,
                    candidate_pools=candidate_pools,
                    device=device,
                    topk=args.topk,
                    allow_invert=allow_invert,
                    coarse_factor=coarse_factor,
                )

            if device.type == "cuda":
                torch.cuda.synchronize()
            chunk_t1 = time.perf_counter()

            refined_results = stage2_refine_candidates(
                candidate_pools=candidate_pools,
                unique_frames=unique_frames,
                device=device,
                angle_step=args.angle_step,
                fine_angle_step=args.fine_angle_step,
            )

            if device.type == "cuda":
                torch.cuda.synchronize()
            chunk_t2 = time.perf_counter()

            chunk_records = verify_chunk_records(
                frame_paths=compute_paths,
                frame_to_unique=frame_to_unique,
                unique_frames=unique_frames,
                refined_results=refined_results,
                manifest_maps=manifest_maps,
                source_dims=source_dims,
                source_cache=source_cache,
                output_dir=kind_output_dir,
                save_binary=not args.no_save_binary,
                save_real=args.save_real,
                real_dir=real_dir,
                real_tone=args.real_tone,
                tone_gamma=args.tone_gamma,
            )

            for rec, digest in zip(chunk_records, compute_digests):
                records_by_frame[str(rec["frame"])] = rec
                global_hash_cache.setdefault(digest, rec)

            cum_stage1 += chunk_t1 - chunk_t0
            cum_stage2 += chunk_t2 - chunk_t1
            cum_elapsed += chunk_t2 - chunk_t0

        all_records = save_matches_atomic(
            records_by_frame=records_by_frame,
            meta_path=meta_path,
            frame_size=(frame_w, frame_h),
            source_dims=source_dims,
            device_name=device_name,
            config_info=config_info,
            elapsed_sec=cum_elapsed,
            stage1_sec=cum_stage1,
            stage2_sec=cum_stage2,
        )

        if num_chunks > 1:
            chunk_accs = [float(records_by_frame[p.name]["accuracy"]) for p in chunk_paths]
            print(
                f"Checkpoint [{kind}] saved ({len(all_records)} total frames in {meta_path}) | "
                f"chunk mean acc={np.mean(chunk_accs) * 100:.2f}%"
            )

    run_elapsed = time.perf_counter() - run_t0
    accs = [float(r["accuracy"]) for r in all_records]
    print(
        f"[{kind}] Done in {run_elapsed:.2f}s (total accumulated: {cum_elapsed:.2f}s, "
        f"Stage1={cum_stage1:.2f}s, Stage2={cum_stage2:.2f}s)! "
        f"Mean accuracy: {np.mean(accs) * 100:.2f}% "
        f"(min={np.min(accs) * 100:.2f}%, max={np.max(accs) * 100:.2f}%)"
    )
    if len(frame_paths) == 1 and frame_paths[0].name in records_by_frame:
        r = records_by_frame[frame_paths[0].name]
        print(
            f"Best [{kind}] match for {r['frame']}: {r['binary_map']} (threshold={r['threshold']}) "
            f"@ center=({r['cx']}, {r['cy']}), angle={r['angle']}°, "
            f"flip_h={r['flip_h']}, inverted={r['inverted']} -> "
            f"source {r['source_map']} center=({r['orig_cx']}, {r['orig_cy']}), "
            f"size={r['orig_w']}x{r['orig_h']}, "
            f"error={r['error']}/{r['total_pixels']} (acc={float(r['accuracy']) * 100:.2f}%)"
        )
        if args.save_preview is not None and not args.no_save_binary:
            prev_path = (
                args.save_preview
                if single_kind_mode
                else args.save_preview.with_stem(f"{args.save_preview.stem}_{kind}")
            )
            save_comparison_preview(
                frame_path=frame_paths[0],
                record=r,
                binary_moon_path=kind_output_dir / str(r["frame"]),
                preview_path=prev_path,
                tone_gamma=args.tone_gamma,
            )
            print(f"Saved 5-panel preview to {prev_path}")
    print(f"Metadata saved to {meta_path}")


def main() -> None:
    args = parse_args()

    if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()):
        device = torch.device("cuda")
        device_name = torch.cuda.get_device_name(0)
    else:
        device = torch.device("cpu")
        device_name = "CPU"

    frame_paths = resolve_frame_paths(args)
    manifest_maps = load_threshold_manifest(args.moon_dir)
    if not manifest_maps:
        print(
            f"Warning: {args.moon_dir / 'manifest.json'} not found; "
            "threshold metadata will be null. Run `python preprocess.py` to generate it."
        )

    kinds_to_run = ["color", "ldem"] if args.kind == "both" else [args.kind]
    single_kind_mode = len(kinds_to_run) == 1

    source_cache = load_source_lunar_maps() if args.save_real else {}
    source_dims = get_source_dims(source_cache)

    for kind in kinds_to_run:
        run_matching_for_kind(
            kind=kind,
            args=args,
            device=device,
            device_name=device_name,
            frame_paths=frame_paths,
            manifest_maps=manifest_maps,
            source_cache=source_cache,
            source_dims=source_dims,
            single_kind_mode=single_kind_mode,
        )


if __name__ == "__main__":
    main()
