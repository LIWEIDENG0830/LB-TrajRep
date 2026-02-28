"""Training-free landmark embedding for trajectories.

We sample M landmark *points* in the spatial domain and embed each trajectory T
as a vector of distances from each landmark point to T.

Default point-to-trajectory distance is the minimum Euclidean distance between
the landmark point and all (discrete) points on the trajectory.

This file is self-contained (numpy only) so it won't affect existing training code.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Tuple

import numpy as np
import time

@dataclass
class LandmarkConfig:
    num_landmarks: int = 128
    sample_method: str = "random"  # "random" | "fps"
    traj_point_subsample: int | None = None  # e.g., 64 to speed up; None keeps all
    random_seed: int = 666


def _traj_to_array(traj: Iterable) -> np.ndarray:
    """Convert a trajectory (list of [lon,lat] or [x,y]) to (L,2) float32 array."""
    arr = np.asarray(traj, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError(f"Unexpected traj shape: {arr.shape}")
    return arr[:, :2]


def _subsample_points(points: np.ndarray, k: int) -> np.ndarray:
    """Evenly subsample to k points (including endpoints when possible)."""
    n = points.shape[0]
    if k is None or k >= n:
        return points
    if k <= 1:
        return points[[0]]
    idx = np.linspace(0, n - 1, num=k).round().astype(np.int64)
    return points[idx]


def sample_landmark_points(traj_list: List, cfg: LandmarkConfig) -> np.ndarray:
    """Sample landmark points from all points in traj_list.

    Returns:
        landmarks: (M,2) float32
    """
    rng = np.random.default_rng(cfg.random_seed)

    # Gather a pool of candidate points.
    # To avoid huge memory on Porto, we cap the pool size.
    pool_cap = max(20000, cfg.num_landmarks * 200)
    pool = []
    for traj in traj_list:
        pts = _traj_to_array(traj)
        if cfg.traj_point_subsample is not None:
            pts = _subsample_points(pts, cfg.traj_point_subsample)
        pool.append(pts)
        if sum(p.shape[0] for p in pool) >= pool_cap:
            break
    pool_pts = np.concatenate(pool, axis=0)
    if pool_pts.shape[0] < cfg.num_landmarks:
        raise ValueError(f"Candidate pool too small: {pool_pts.shape[0]} < {cfg.num_landmarks}")

    if cfg.sample_method.lower() == "random":
        idx = rng.choice(pool_pts.shape[0], size=cfg.num_landmarks, replace=False)
        return pool_pts[idx].astype(np.float32)

    if cfg.sample_method.lower() == "fps":
        # Farthest point sampling in 2D.
        # Start from a random point; iteratively pick farthest to current set.
        m = cfg.num_landmarks
        chosen = np.empty((m,), dtype=np.int64)
        chosen[0] = int(rng.integers(0, pool_pts.shape[0]))
        # squared distances to nearest chosen landmark
        diff = pool_pts - pool_pts[chosen[0]]
        d2 = (diff * diff).sum(axis=1)
        for i in range(1, m):
            chosen[i] = int(np.argmax(d2))
            diff = pool_pts - pool_pts[chosen[i]]
            d2 = np.minimum(d2, (diff * diff).sum(axis=1))
        return pool_pts[chosen].astype(np.float32)

    raise ValueError(f"Unknown sample_method: {cfg.sample_method}")


def embed_traj_list_by_landmarks_with_se(
    traj_list: List,
    landmarks: np.ndarray,
    traj_point_subsample: int | None = None,
    batch_size: int = 2048,
) -> np.ndarray:
    """Embed each trajectory as distances to landmark points.

    Embedding definition:
        phi(T)[j] = min_{p in T} ||p - landmarks[j]||_2

    Args:
        traj_list: list of trajectories
        landmarks: (M,2)
        traj_point_subsample: subsample per trajectory for speed
        batch_size: how many trajectories to process per outer loop

    Returns:
        emb: (N,M) float32
    """
    landmarks = np.asarray(landmarks, dtype=np.float32)
    M = landmarks.shape[0]
    N = len(traj_list)
    emb = np.empty((N, M * 3), dtype=np.float32)

    for s in range(0, N, batch_size):
        e = min(s + batch_size, N)
        for i in range(s, e):
            pts = _traj_to_array(traj_list[i])
            if traj_point_subsample is not None:
                pts = _subsample_points(pts, traj_point_subsample)
            # compute min distance from each landmark to any traj point
            # (M,1,2) - (1,L,2) -> (M,L,2)
            diff = landmarks[:, None, :] - pts[None, :, :]
            d2 = (diff * diff).sum(axis=2)  # (M,L)
            s_dist = d2[:, 0]
            e_dist = d2[:, -1]
            traj_dist = np.sqrt(d2.min(axis=1))
            emb[i] = np.concatenate([traj_dist, s_dist, e_dist], axis=0)

    return emb

def embed_traj_list_by_landmarks(
    traj_list: List,
    landmarks: np.ndarray,
    traj_point_subsample: int | None = None,
    batch_size: int = 2048,
) -> np.ndarray:
    """Embed each trajectory as distances to landmark points.

    Embedding definition:
        phi(T)[j] = min_{p in T} ||p - landmarks[j]||_2

    Args:
        traj_list: list of trajectories
        landmarks: (M,2)
        traj_point_subsample: subsample per trajectory for speed
        batch_size: how many trajectories to process per outer loop

    Returns:
        emb: (N,M) float32
    """
    landmarks = np.asarray(landmarks, dtype=np.float32)
    M = landmarks.shape[0]
    N = len(traj_list)
    emb = np.empty((N, M), dtype=np.float32)

    for s in range(0, N, batch_size):
        e = min(s + batch_size, N)
        for i in range(s, e):
            pts = _traj_to_array(traj_list[i])
            if traj_point_subsample is not None:
                pts = _subsample_points(pts, traj_point_subsample)
            # compute min distance from each landmark to any traj point
            # (M,1,2) - (1,L,2) -> (M,L,2)
            diff = landmarks[:, None, :] - pts[None, :, :]
            d2 = (diff * diff).sum(axis=2)  # (M,L)
            traj_dist = np.sqrt(d2.min(axis=1))
            emb[i] = traj_dist

    return emb


# ============================================================================
# GPU-Optimized Embedding Functions
# ============================================================================

def embed_traj_list_by_landmarks_gpu(
    traj_list: List,
    landmarks: np.ndarray,
    traj_point_subsample: int | None = None,
    batch_size: int = 1024,
    stack_mode: str = "bucket",   # "pad" / "bucket"
    bucket_edges: tuple = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096),
    device: str = "cuda:0",
    eps: float = 1e-12,
) -> np.ndarray:
    """GPU-accelerated embedding of trajectories by landmark distances.

    Embedding definition:
        phi(T)[j] = min_{p in T} ||p - landmarks[j]||_2

    Key optimizations:
      - Stack trajectories with padding or bucketing to enable batched GPU operations
      - Batch process landmarks to avoid OOM on large landmark sets
      - MPS-compatible nanmin implementation (isnan->inf + min)

    Args:
        traj_list: list of trajectories
        landmarks: (M,2) landmark points
        traj_point_subsample: subsample per trajectory for speed (None = no subsample)
        batch_size: how many trajectories to process per outer loop on GPU
        stack_mode: "pad" for global padding, "bucket" for length-bucket padding
        bucket_edges: length bucket boundaries for bucket mode
        device: "cuda:0" / "mps" / "cpu"
        eps: small value for numerical stability

    Returns:
        emb: (N, M) float32
    """
    import torch

    if stack_mode not in {"pad", "bucket"}:
        raise ValueError(f"stack_mode must be 'pad' or 'bucket', got {stack_mode}")

    # Device resolution

    dev = torch.device(device)

    landmarks = np.asarray(landmarks, dtype=np.float32)
    M = landmarks.shape[0]
    N = len(traj_list)

    # Transfer landmarks to GPU
    landmarks_t = torch.as_tensor(landmarks, dtype=torch.float32, device=dev)  # (M, 2)

    # Prepare trajectory point lists with optional subsampling
    rng = np.random.default_rng(42)
    S_fix = int(traj_point_subsample) if traj_point_subsample and int(traj_point_subsample) > 0 else None

    traj_pts_list = []
    lengths = np.empty((N,), dtype=np.int32)

    for i in range(N):
        pts = _traj_to_array(traj_list[i]).astype(np.float32)
        L = int(pts.shape[0])
        if L <= 0:
            pts = np.empty((0, 2), dtype=np.float32)
            L = 0
        else:
            if S_fix is not None and L > S_fix:
                idx = rng.choice(L, size=S_fix, replace=False)
                pts = pts[idx]
                L = S_fix
        traj_pts_list.append(pts)
        lengths[i] = L

    # Helper: MPS-friendly "nanmin" over last dim
    def _min_ignore_nan(x: torch.Tensor, dim: int):
        inf = torch.tensor(float("inf"), device=x.device, dtype=x.dtype)
        x_safe = torch.where(torch.isnan(x), inf, x)
        return torch.min(x_safe, dim=dim).values

    # Compute phi for a stack of trajectories
    # stack_t: (Nb, Sb, 2), landmarks_t: (M, 2) -> (Nb, M)
    def _phi_stack(stack_t: torch.Tensor) -> torch.Tensor:
        # stack_t: (Nb, Sb, 2)
        # landmarks_t: (M, 2)
        # diff: (Nb, Sb, M, 2) = stack_t[:, :, None, :] - landmarks_t[None, None, :, :]
        Nb, Sb, _ = stack_t.shape
        diff = stack_t[:, :, None, :] - landmarks_t[None, None, :, :]  # (Nb, Sb, M, 2)
        d2 = (diff * diff).sum(dim=-1)  # (Nb, Sb, M)
        # min over trajectory points (dim=1)
        m = _min_ignore_nan(d2, dim=1)  # (Nb, M)
        return torch.sqrt(m + eps)

    # Build output embedding
    emb = np.empty((N, M), dtype=np.float32)

    if stack_mode == "pad":
        # Global padded stack
        if S_fix is None:
            S = int(lengths.max()) if int(lengths.max()) > 0 else 1
        else:
            S = int(S_fix)

        # Process in batches to avoid OOM
        for s in range(0, N, batch_size):
            e = min(s + batch_size, N)
            Nb = e - s

            stack = np.full((Nb, S, 2), np.nan, dtype=np.float32)
            for i in range(s, e):
                pts = traj_pts_list[i]
                L = int(pts.shape[0])
                if L > 0:
                    stack[i - s, :L, :] = pts

            stack_t = torch.as_tensor(stack, dtype=torch.float32, device=dev)
            phi = _phi_stack(stack_t)  # (Nb, M)
            emb[s:e] = phi.cpu().numpy()

    else:  # bucket mode
        edges = np.array(bucket_edges, dtype=np.int32)
        bucket_id = np.searchsorted(edges, lengths, side="right")

        for bid in np.unique(bucket_id):
            idx_cpu = np.where(bucket_id == bid)[0]
            if idx_cpu.size == 0:
                continue

            Sb = int(lengths[idx_cpu].max())
            if Sb <= 0:
                # All empty trajectories in this bucket
                emb[idx_cpu] = np.inf
                continue

            # Process bucket in batches
            for bs in range(0, idx_cpu.size, batch_size):
                be = min(bs + batch_size, idx_cpu.size)
                batch_idx = idx_cpu[bs:be]
                Nb = batch_idx.size

                stack = np.full((Nb, Sb, 2), np.nan, dtype=np.float32)
                for j, ui in enumerate(batch_idx.tolist()):
                    pts = traj_pts_list[ui]
                    L = int(pts.shape[0])
                    if L > 0:
                        stack[j, :L, :] = pts

                stack_t = torch.as_tensor(stack, dtype=torch.float32, device=dev)
                phi = _phi_stack(stack_t)  # (Nb, M)
                emb[batch_idx] = phi.cpu().numpy()
    return emb


def embed_traj_list_by_landmarks_with_se_gpu(
    traj_list: List,
    landmarks: np.ndarray,
    traj_point_subsample: int | None = None,
    batch_size: int = 256,
    stack_mode: str = "bucket",   # "pad" / "bucket"
    bucket_edges: tuple = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096),
    device: str = "cuda:0",
    eps: float = 1e-12,
) -> np.ndarray:
    """GPU-accelerated embedding with start/end point distances.

    Embedding includes:
        - phi(T)[j] = min_{p in T} ||p - landmarks[j]||_2  (M values)
        - start_dist[j] = ||start - landmarks[j]||^2       (M values)
        - end_dist[j] = ||end - landmarks[j]||^2           (M values)

    Total embedding dimension: 3*M

    Key optimizations:
      - Stack trajectories with padding or bucketing
      - Batch process on GPU
      - MPS-compatible nanmin implementation

    Args:
        traj_list: list of trajectories
        landmarks: (M,2) landmark points
        traj_point_subsample: subsample per trajectory for speed
        batch_size: trajectories per GPU batch
        stack_mode: "pad" for global padding, "bucket" for length-bucket padding
        bucket_edges: length bucket boundaries
        device: "cuda:0" / "mps" / "cpu"
        eps: numerical stability constant

    Returns:
        emb: (N, M*3) float32
    """
    import torch

    if stack_mode not in {"pad", "bucket"}:
        raise ValueError(f"stack_mode must be 'pad' or 'bucket', got {stack_mode}")

    # Device resolution
    if device == "mps":
        if not torch.backends.mps.is_available():
            device = "cpu"
    dev = torch.device(device)

    landmarks = np.asarray(landmarks, dtype=np.float32)
    M = landmarks.shape[0]
    N = len(traj_list)

    # Transfer landmarks to GPU
    landmarks_t = torch.as_tensor(landmarks, dtype=torch.float32, device=dev)  # (M, 2)

    # Prepare trajectory data
    rng = np.random.default_rng(42)
    S_fix = int(traj_point_subsample) if traj_point_subsample and int(traj_point_subsample) > 0 else None

    traj_pts_list = []
    start_pts = np.empty((N, 2), dtype=np.float32)
    end_pts = np.empty((N, 2), dtype=np.float32)
    lengths = np.empty((N,), dtype=np.int32)

    for i in range(N):
        pts = _traj_to_array(traj_list[i]).astype(np.float32)
        L = int(pts.shape[0])
        if L <= 0:
            pts = np.empty((0, 2), dtype=np.float32)
            start_pts[i] = [np.nan, np.nan]
            end_pts[i] = [np.nan, np.nan]
            L = 0
        else:
            start_pts[i] = pts[0]
            end_pts[i] = pts[-1]
            if S_fix is not None and L > S_fix:
                idx = rng.choice(L, size=S_fix, replace=False)
                pts = pts[idx]
                L = S_fix
        traj_pts_list.append(pts)
        lengths[i] = L

    # Helper: MPS-friendly "nanmin"
    def _min_ignore_nan(x: torch.Tensor, dim: int):
        inf = torch.tensor(float("inf"), device=x.device, dtype=x.dtype)
        x_safe = torch.where(torch.isnan(x), inf, x)
        return torch.min(x_safe, dim=dim).values

    # Compute phi for a stack
    def _phi_stack(stack_t: torch.Tensor) -> torch.Tensor:
        Nb, Sb, _ = stack_t.shape
        diff = stack_t[:, :, None, :] - landmarks_t[None, None, :, :]  # (Nb, Sb, M, 2)
        d2 = (diff * diff).sum(dim=-1)  # (Nb, Sb, M)
        m = _min_ignore_nan(d2, dim=1)  # (Nb, M)
        return torch.sqrt(m + eps)

    # Compute squared distances from points to landmarks
    def _sq_dist_to_landmarks(pts_t: torch.Tensor) -> torch.Tensor:
        # pts_t: (Nb, 2), landmarks_t: (M, 2) -> (Nb, M)
        diff = pts_t[:, None, :] - landmarks_t[None, :, :]  # (Nb, M, 2)
        return (diff * diff).sum(dim=-1)  # (Nb, M)

    # Build output embedding
    emb = np.empty((N, M * 3), dtype=np.float32)

    if stack_mode == "pad":
        if S_fix is None:
            S = int(lengths.max()) if int(lengths.max()) > 0 else 1
        else:
            S = int(S_fix)

        for s in range(0, N, batch_size):
            e = min(s + batch_size, N)
            Nb = e - s

            stack = np.full((Nb, S, 2), np.nan, dtype=np.float32)
            for i in range(s, e):
                pts = traj_pts_list[i]
                L = int(pts.shape[0])
                if L > 0:
                    stack[i - s, :L, :] = pts

            stack_t = torch.as_tensor(stack, dtype=torch.float32, device=dev)
            start_t = torch.as_tensor(start_pts[s:e], dtype=torch.float32, device=dev)
            end_t = torch.as_tensor(end_pts[s:e], dtype=torch.float32, device=dev)

            phi = _phi_stack(stack_t)  # (Nb, M)
            s_dist = _sq_dist_to_landmarks(start_t)  # (Nb, M)
            e_dist = _sq_dist_to_landmarks(end_t)  # (Nb, M)

            emb[s:e] = torch.cat([phi, s_dist, e_dist], dim=1).cpu().numpy()

    else:  # bucket mode
        edges = np.array(bucket_edges, dtype=np.int32)
        bucket_id = np.searchsorted(edges, lengths, side="right")

        for bid in np.unique(bucket_id):
            idx_cpu = np.where(bucket_id == bid)[0]
            if idx_cpu.size == 0:
                continue

            Sb = int(lengths[idx_cpu].max())
            if Sb <= 0:
                emb[idx_cpu] = np.inf
                continue

            for bs in range(0, idx_cpu.size, batch_size):
                be = min(bs + batch_size, idx_cpu.size)
                batch_idx = idx_cpu[bs:be]
                Nb = batch_idx.size

                stack = np.full((Nb, Sb, 2), np.nan, dtype=np.float32)
                for j, ui in enumerate(batch_idx.tolist()):
                    pts = traj_pts_list[ui]
                    L = int(pts.shape[0])
                    if L > 0:
                        stack[j, :L, :] = pts

                stack_t = torch.as_tensor(stack, dtype=torch.float32, device=dev)
                start_t = torch.as_tensor(start_pts[batch_idx], dtype=torch.float32, device=dev)
                end_t = torch.as_tensor(end_pts[batch_idx], dtype=torch.float32, device=dev)

                phi = _phi_stack(stack_t)
                s_dist = _sq_dist_to_landmarks(start_t)
                e_dist = _sq_dist_to_landmarks(end_t)

                emb[batch_idx] = torch.cat([phi, s_dist, e_dist], dim=1).cpu().numpy()
    return emb