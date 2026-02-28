import numpy as np
from typing import List, Literal, Tuple

def select_random_pivot_trajs(D: np.ndarray, K: int, seed: int = 0) -> np.ndarray:
    N = D.shape[0]
    rng = np.random.default_rng(seed)
    K = min(K, N)
    return rng.choice(N, size=K, replace=False).astype(np.int64)

def select_fps_pivot_trajs(D: np.ndarray, K: int, seed: int = 0) -> np.ndarray:
    """
    Farthest Point Sampling on trajectories using distance matrix D (N,N).
    O(KN), good baseline.
    """
    N = D.shape[0]
    K = min(K, N)
    rng = np.random.default_rng(seed)

    p0 = int(rng.integers(0, N))
    pivots = [p0]
    min_dist = D[:, p0].copy()

    for _ in range(1, K):
        p = int(np.argmax(min_dist))
        pivots.append(p)
        min_dist = np.minimum(min_dist, D[:, p])
    return np.array(pivots, dtype=np.int64)

def _sample_pairs(N: int, num_pairs: int, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    a = rng.integers(0, N, size=num_pairs, endpoint=False)
    b = rng.integers(0, N, size=num_pairs, endpoint=False)
    mask = a != b
    a, b = a[mask], b[mask]
    if a.shape[0] < num_pairs:
        extra = num_pairs - a.shape[0]
        a2, b2 = _sample_pairs(N, extra, seed + 1)
        a = np.concatenate([a, a2])
        b = np.concatenate([b, b2])
    return a[:num_pairs], b[:num_pairs]

def select_tightness_greedy_pivot_trajs(
    D: np.ndarray,
    K: int,
    cand_pool: int = 512,
    num_pairs: int = 20000,
    seed: int = 0,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Greedy pivots to maximize mean (LB/D) tightness on sampled pairs.
    LB_P(i,j)=max_{p in P} |D[i,p]-D[j,p]|
    Only uses D.
    """
    N = D.shape[0]
    K = min(K, N)
    rng = np.random.default_rng(seed)

    a, b = _sample_pairs(N, num_pairs=num_pairs, seed=seed)
    dab = D[a, b] + eps

    lb = np.zeros_like(dab, dtype=np.float64)
    remaining = np.arange(N, dtype=np.int64)
    pivots: List[int] = []

    for it in range(K):
        # candidate subset
        if remaining.shape[0] > cand_pool:
            cand = rng.choice(remaining, size=cand_pool, replace=False)
        else:
            cand = remaining

        cur_obj = (lb / dab).mean()
        best_p, best_gain = None, -1e18

        for p in cand:
            diff = np.abs(D[a, p] - D[b, p])
            new_lb = np.maximum(lb, diff)
            obj = (new_lb / dab).mean()
            gain = obj - cur_obj
            if gain > best_gain:
                best_gain = gain
                best_p = int(p)

        pivots.append(best_p)
        lb = np.maximum(lb, np.abs(D[a, best_p] - D[b, best_p]))
        remaining = remaining[remaining != best_p]

    return np.array(pivots, dtype=np.int64)

import numpy as np
from typing import List, Literal

def _traj_to_array(traj) -> np.ndarray:
    # 兼容你项目里 traj 可能是 list/np/torch
    arr = np.asarray(traj, dtype=np.float32)
    # 期望 shape (L,2)
    return arr

def extract_pivot_points_from_trajs(
    traj_list: List,
    pivot_traj_idx: np.ndarray,
    point_rule: Literal["mid", "start", "end", "max_dev"] = "mid",
) -> np.ndarray:
    """
    Convert selected pivot trajectories -> pivot points (K,2).
    """
    pts = np.empty((len(pivot_traj_idx), 2), dtype=np.float32)

    for k, tid in enumerate(pivot_traj_idx):
        t = _traj_to_array(traj_list[int(tid)])
        L = t.shape[0]
        if L == 0:
            raise ValueError("Empty trajectory encountered.")

        if point_rule == "start":
            pts[k] = t[0]
        elif point_rule == "end":
            pts[k] = t[-1]
        elif point_rule == "mid":
            pts[k] = t[L // 2]
        elif point_rule == "max_dev":
            # pick point with max distance to the straight line segment (start->end)
            s = t[0]; e = t[-1]
            se = e - s
            denom = float(np.dot(se, se)) + 1e-12
            # projection distance to line
            v = t - s
            proj = (v @ se) / denom  # (L,)
            foot = s + proj[:, None] * se[None, :]
            dev2 = ((t - foot) ** 2).sum(axis=1)
            pts[k] = t[int(np.argmax(dev2))]
        else:
            raise ValueError(f"Unknown point_rule={point_rule}")

    return pts

import numpy as np
from typing import List, Optional, Tuple

def traj_to_np(traj) -> np.ndarray:
    arr = np.asarray(traj, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"traj shape should be (L,2), got {arr.shape}")
    return arr

def build_point_pool(
    traj_list: List,
    per_traj: int = 16,
    seed: int = 0,
    include_start_end: bool = True,
) -> np.ndarray:
    """
    Build candidate point pool C from training trajectories.
    per_traj: sample this many points per trajectory uniformly (for speed)
    """
    rng = np.random.default_rng(seed)
    pts_all = []
    for traj in traj_list:
        pts = traj_to_np(traj)
        L = pts.shape[0]
        if L == 0: 
            continue
        if include_start_end:
            pts_all.append(pts[0])
            pts_all.append(pts[-1])
        if per_traj > 0 and L > 2:
            idx = rng.choice(L, size=min(per_traj, L), replace=False)
            pts_all.append(pts[idx])
    pts_all = np.vstack([p if p.ndim == 2 else p[None, :] for p in pts_all]).astype(np.float32)
    return pts_all  # (C,2)

def point_fps(points: np.ndarray, K: int, seed: int = 0) -> np.ndarray:
    """
    Farthest Point Sampling in Euclidean space.
    points: (C,2)
    return pivots: (K,2)
    """
    rng = np.random.default_rng(seed)
    C = points.shape[0]
    K = min(K, C)

    p0 = int(rng.integers(0, C))
    piv_idx = [p0]

    # min squared dist to selected pivots
    diff = points - points[p0]
    min_d2 = (diff * diff).sum(axis=1)

    for _ in range(1, K):
        p = int(np.argmax(min_d2))
        piv_idx.append(p)
        diff = points - points[p]
        d2 = (diff * diff).sum(axis=1)
        min_d2 = np.minimum(min_d2, d2)

    return points[np.array(piv_idx, dtype=np.int64)]


##### Hard-sample-based selection #####

def traj_min_dist_to_point(traj: np.ndarray, p: np.ndarray) -> float:
    diff = traj - p[None, :]
    return float(np.sqrt(np.minimum(((diff*diff).sum(axis=1)).min(), 0.0) if False else ((diff*diff).sum(axis=1)).min()))

def select_points_hard_greedy(
    traj_list: List,
    D_train: np.ndarray,          # (N,N) training distance matrix (true)
    points_pool: np.ndarray,      # (C,2)
    K: int = 32,
    cand_pool: int = 512,
    anchors: int = 512,
    hard_T: int = 50,
    seed: int = 0,
) -> np.ndarray:
    """
    Greedy pick point pivots to increase separability on hard region.
    Uses a cheap proxy: min-dist-to-point.
    """
    rng = np.random.default_rng(seed)
    N = len(traj_list)
    K = min(K, points_pool.shape[0])

    # sample anchor set
    A = rng.choice(N, size=min(anchors, N), replace=False)

    # build hard pairs: (a, b) where b in top-hard_T neighbors of a (true)
    pairs_a, pairs_b = [], []
    for a in A:
        row = D_train[a].copy()
        row[a] = np.inf
        nn = np.argpartition(row, hard_T)[:hard_T]
        b = rng.choice(nn, size=min(5, nn.shape[0]), replace=False)  # 5 positives per anchor
        pairs_a.extend([a]*len(b))
        pairs_b.extend(list(b))
    pairs_a = np.array(pairs_a, dtype=np.int64)
    pairs_b = np.array(pairs_b, dtype=np.int64)

    # preconvert trajs
    traj_np = [traj_to_np(t) for t in traj_list]

    # current "lb" on pairs (max over selected pivots of proxy diff)
    cur = np.zeros(pairs_a.shape[0], dtype=np.float32)
    selected = []

    # candidate indices
    rem_idx = np.arange(points_pool.shape[0], dtype=np.int64)

    for it in range(K):
        cand_idx = rng.choice(rem_idx, size=min(cand_pool, rem_idx.shape[0]), replace=False)
        best, best_gain = None, -1e18

        # current objective: mean(cur)
        cur_obj = float(cur.mean())

        for ci in cand_idx:
            p = points_pool[ci]
            # compute proxy diff on hard pairs
            da = np.array([traj_min_dist_to_point(traj_np[a], p) for a in pairs_a], dtype=np.float32)
            db = np.array([traj_min_dist_to_point(traj_np[b], p) for b in pairs_b], dtype=np.float32)
            diff = np.abs(da - db)
            new = np.maximum(cur, diff)
            gain = float(new.mean() - cur_obj)
            if gain > best_gain:
                best_gain = gain
                best = int(ci)

        selected.append(best)
        # update
        p = points_pool[best]
        da = np.array([traj_min_dist_to_point(traj_np[a], p) for a in pairs_a], dtype=np.float32)
        db = np.array([traj_min_dist_to_point(traj_np[b], p) for b in pairs_b], dtype=np.float32)
        cur = np.maximum(cur, np.abs(da - db))

        rem_idx = rem_idx[rem_idx != best]

    return points_pool[np.array(selected, dtype=np.int64)]

def ndcg_at_k(rels: np.ndarray, k: int) -> float:
    # rels: relevance scores sorted by predicted ranking (higher better)
    rels = rels[:k]
    gains = (2.0 ** rels - 1.0)
    discounts = 1.0 / np.log2(np.arange(2, rels.size + 2))
    dcg = float((gains * discounts).sum())
    # ideal
    ideal = np.sort(rels)[::-1]
    idcg = float(((2.0**ideal - 1.0) * discounts).sum()) + 1e-12
    return dcg / idcg

def select_points_ndcg_greedy(
    traj_list: List,
    D_train: np.ndarray,        # true distances (N,N), smaller=more relevant
    points_pool: np.ndarray,    # (C,2)
    K: int = 32,
    cand_pool: int = 256,
    anchors: int = 256,
    eval_K: int = 50,
    seed: int = 0,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    N = len(traj_list)
    traj_np = [traj_to_np(t) for t in traj_list]

    A = rng.choice(N, size=min(anchors, N), replace=False)

    # define relevance from true distances: closer => higher relevance
    # simplest: rel = -rank (or inverse distance). Here use rank-based relevance in [0,1].
    true_rank = []
    for a in A:
        row = D_train[a].copy()
        row[a] = np.inf
        idx = np.argpartition(row, eval_K)[:eval_K]
        # sort by true distance
        idx = idx[np.argsort(row[idx])]
        true_rank.append(idx)
    true_rank = np.stack(true_rank, axis=0)  # (A, eval_K)

    # current selected pivots and current phi for anchors + all items? too heavy.
    # We do evaluation only on candidate set: top eval_K true neighbors + some random negatives
    # Here keep it simple: evaluate ndcg among true top eval_K only (still meaningful for tie-breaking).
    selected = []
    rem = np.arange(points_pool.shape[0], dtype=np.int64)

    # precompute phi for anchors to all points_pool candidates on the fly (cheap enough for small anchors)
    # store current phi for anchors with selected pivots: dict pivot_idx -> phi_anchor
    phi_anchor = None  # (len(A), |P|)
    phi_nb = None      # (len(A), eval_K, |P|)

    def compute_phi_for_trajs(traj_ids: np.ndarray, p: np.ndarray) -> np.ndarray:
        return np.array([traj_min_dist_to_point(traj_np[int(tid)], p) for tid in traj_ids], dtype=np.float32)

    def score_linf(phi_a: np.ndarray, phi_b: np.ndarray) -> np.ndarray:
        # phi_a: (A,P), phi_b: (A,eval_K,P) => score (A,eval_K)
        return np.max(np.abs(phi_b - phi_a[:, None, :]), axis=2)

    for it in range(min(K, rem.shape[0])):
        cand = rng.choice(rem, size=min(cand_pool, rem.shape[0]), replace=False)

        best, best_val = None, -1e18

        for ci in cand:
            p = points_pool[ci]

            # compute phi for anchors and their true neighbors for this candidate pivot
            a_phi = compute_phi_for_trajs(A, p)  # (A,)
            nb_ids = true_rank.reshape(-1)
            nb_phi = compute_phi_for_trajs(nb_ids, p).reshape(true_rank.shape)  # (A,eval_K)

            if phi_anchor is None:
                new_phi_a = a_phi[:, None]                 # (A,1)
                new_phi_nb = nb_phi[:, :, None]            # (A,eval_K,1)
            else:
                new_phi_a = np.concatenate([phi_anchor, a_phi[:, None]], axis=1)
                new_phi_nb = np.concatenate([phi_nb, nb_phi[:, :, None]], axis=2)

            # predicted ranking among these eval_K candidates by score (smaller is better)
            scores = score_linf(new_phi_a, new_phi_nb)     # (A,eval_K)
            pred_order = np.argsort(scores, axis=1)

            # define relevance by true order: position j -> rel = (eval_K-j)/eval_K
            rel = (np.arange(eval_K, 0, -1) / eval_K).astype(np.float32)  # (eval_K,)
            # NDCG per anchor
            ndcg = 0.0
            for r in range(pred_order.shape[0]):
                ndcg += ndcg_at_k(rel[pred_order[r]], k=min(10, eval_K))
            ndcg /= pred_order.shape[0]

            if ndcg > best_val:
                best_val = ndcg
                best = int(ci)

        # commit best
        selected.append(best)
        p = points_pool[best]
        a_phi = compute_phi_for_trajs(A, p)
        nb_phi = compute_phi_for_trajs(true_rank.reshape(-1), p).reshape(true_rank.shape)

        if phi_anchor is None:
            phi_anchor = a_phi[:, None]
            phi_nb = nb_phi[:, :, None]
        else:
            phi_anchor = np.concatenate([phi_anchor, a_phi[:, None]], axis=1)
            phi_nb = np.concatenate([phi_nb, nb_phi[:, :, None]], axis=2)

        rem = rem[rem != best]

    return points_pool[np.array(selected, dtype=np.int64)]
