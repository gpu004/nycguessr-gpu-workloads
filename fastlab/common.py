from __future__ import annotations

import hashlib
import math
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import StratifiedGroupKFold

from nycguessr_results import BOROUGH_TO_IDX, BOROUGHS, competition_score, haversine_km

SPLIT_SEED = 42
N_FOLDS = 10
REQUIRED_SKLEARN = "1.9.1"
FOLD0_QUERY_SHA256 = "4b70054a9d00b05d1ad7f9f0864098b5982b38441ed14f3e2ec42a58913a68b1"

LAT_ORIGIN = 40.5
LON_ORIGIN = -74.3
KM_PER_LAT = 111.195
KM_PER_LON = 111.195 * math.cos(math.radians(40.7))
CAR_HOOD_CROP_FRAC = 0.875


def array_sha256(values: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def read_train_table(train_csv: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    frame = pd.read_csv(train_csv)
    borough = frame["borough"].map(BOROUGH_TO_IDX)
    coords = frame[["latitude", "longitude"]].to_numpy(dtype=np.float64)
    if borough.isna().any() or not np.isfinite(coords).all():
        raise ValueError("Invalid labels or coordinates in train.csv")
    return frame["sample_id"].to_numpy(dtype=np.int64), coords, borough.to_numpy(dtype=np.int64)


def grouped_split(
    ids: np.ndarray, coords: np.ndarray, borough: np.ndarray, fold: int
) -> tuple[np.ndarray, np.ndarray]:
    import sklearn

    if sklearn.__version__ != REQUIRED_SKLEARN:
        raise RuntimeError(
            f"Exact splits require scikit-learn=={REQUIRED_SKLEARN}, got {sklearn.__version__}"
        )
    groups = np.unique(coords, axis=0, return_inverse=True)[1].reshape(-1)
    splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SPLIT_SEED)
    gallery, query = next(islice(splitter.split(borough, borough, groups=groups), fold, None))
    if len(query) == 0 or np.intersect1d(groups[gallery], groups[query]).size:
        raise ValueError("Invalid coordinate-grouped split")
    if fold == 0:
        digest = array_sha256(ids[query])
        if digest != FOLD0_QUERY_SHA256:
            raise ValueError(f"Fold 0 query SHA-256 mismatch: {digest}")
    return gallery, query


def project_km_np(coords: np.ndarray) -> np.ndarray:
    lat = coords[:, 0]
    lon = coords[:, 1]
    return np.column_stack(
        ((lat - LAT_ORIGIN) * KM_PER_LAT, (lon - LON_ORIGIN) * KM_PER_LON)
    ).astype(np.float32)


def pairwise_km_direct(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    diff = left[:, None, :] - right[None, :, :]
    return torch.linalg.vector_norm(diff, dim=-1)


def geometric_median(points: torch.Tensor, weights: torch.Tensor, steps: int = 64) -> torch.Tensor:
    scale = points.new_tensor((KM_PER_LAT, KM_PER_LON))
    origin = points[:, :1]
    centered = (points - origin) * scale
    current = (centered * weights[:, :, None]).sum(dim=1, keepdim=True)
    active = torch.ones_like(current[:, :, :1], dtype=torch.bool)
    for _ in range(steps):
        distance = torch.linalg.vector_norm(centered - current, dim=-1)
        adjusted = weights / distance.clamp_min(1e-6)
        adjusted = adjusted / adjusted.sum(dim=1, keepdim=True)
        update = (centered * adjusted[:, :, None]).sum(dim=1, keepdim=True)
        step = torch.linalg.vector_norm(update - current, dim=-1)
        current = torch.where(active, update, current)
        active = active & (step >= 1e-6)[:, :, None]
    return (current / scale + origin).squeeze(1)


def gallery_csls_scores(
    query_emb: torch.Tensor,
    gallery_emb: torch.Tensor,
    *,
    k_hub: int = 10,
    hub_weight: float = 0.5,
) -> torch.Tensor:
    q = F.normalize(query_emb.float(), dim=-1)
    g = F.normalize(gallery_emb.float(), dim=-1)
    gg = g @ g.T
    gg.fill_diagonal_(-1e4)
    k_eff = min(k_hub, max(1, len(g) - 1))
    g_hub = gg.topk(k_eff, dim=1).values.mean(dim=1)
    raw = q @ g.T
    return raw - hub_weight * g_hub[None, :]


def eval_retrieval_metrics(
    sim: torch.Tensor,
    query_xy: torch.Tensor,
    gallery_xy: torch.Tensor,
    query_coords: np.ndarray,
    gallery_coords: np.ndarray,
    query_borough: np.ndarray,
    gallery_borough: np.ndarray,
    *,
    temps: tuple[float, ...] = (0.02, 0.035, 0.05),
    ks: tuple[int, ...] = (1, 5, 10, 20),
) -> dict[str, dict[str, float]]:
    top50_idx = sim.topk(min(50, sim.shape[1]), dim=1).indices
    top50_xy = gallery_xy[top50_idx]
    d50 = torch.linalg.vector_norm(query_xy[:, None, :] - top50_xy, dim=-1)
    recall = {
        "r1_250m": float((d50[:, :1].amin(dim=1) <= 0.25).float().mean()),
        "r5_250m": float((d50[:, :5].amin(dim=1) <= 0.25).float().mean()),
        "r20_250m": float((d50[:, :20].amin(dim=1) <= 0.25).float().mean()),
        "r1_1km": float((d50[:, :1].amin(dim=1) <= 1.0).float().mean()),
        "r5_1km": float((d50[:, :5].amin(dim=1) <= 1.0).float().mean()),
        "oracle20_km": float(d50[:, :20].amin(dim=1).mean()),
    }
    gal_coords_t = torch.as_tensor(gallery_coords, dtype=torch.float64, device=sim.device)
    gal_bor_t = torch.as_tensor(gallery_borough, dtype=torch.long, device=sim.device)
    results: dict[str, dict[str, float]] = {"recall": recall}
    for k in ks:
        vals, idx = sim.topk(min(k, sim.shape[1]), dim=1)
        for temp in temps:
            if k == 1 and temp != temps[0]:
                continue
            w = (vals / temp).softmax(dim=1)
            pts = (
                gal_coords_t[idx[:, 0]].cpu().numpy()
                if k == 1
                else geometric_median(gal_coords_t[idx], w).cpu().numpy()
            )
            votes = (w[:, :, None] * F.one_hot(gal_bor_t[idx], len(BOROUGHS)).float()).sum(dim=1)
            pred_b = votes.argmax(dim=1).cpu().numpy()
            m = score_predictions(pred_b, pts, query_coords, query_borough)
            key = "top1" if k == 1 else f"knn_k{k}_t{temp:g}"
            results[key] = m
    return results


def score_predictions(
    pred_borough: np.ndarray,
    pred_coords: np.ndarray,
    true_coords: np.ndarray,
    true_borough: np.ndarray,
) -> dict[str, float]:
    errors = haversine_km(
        true_coords[:, 0], true_coords[:, 1], pred_coords[:, 0], pred_coords[:, 1]
    )
    metric = competition_score(
        true_borough,
        pred_borough,
        true_coords[:, 0],
        true_coords[:, 1],
        pred_coords[:, 0],
        pred_coords[:, 1],
    )
    p50, p90, p95 = np.percentile(errors, [50, 90, 95])
    metric["p50_km"] = float(p50)
    metric["p90_km"] = float(p90)
    metric["p95_km"] = float(p95)
    metric["under_250m"] = float((errors <= 0.25).mean())
    metric["under_1km"] = float((errors <= 1.0).mean())
    metric["over_5km"] = float((errors > 5.0).mean())
    return metric


def borough_breakdown(errors: np.ndarray, true_borough: np.ndarray) -> dict[str, dict[str, float]]:
    out = {}
    for idx, name in enumerate(BOROUGHS):
        mask = true_borough == idx
        if mask.any():
            sub = errors[mask]
            out[name] = {
                "count": int(mask.sum()),
                "mean_km": float(sub.mean()),
                "p90_km": float(np.percentile(sub, 90)),
                "over_5km": float((sub > 5.0).mean()),
            }
    return out
