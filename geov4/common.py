from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import MiniBatchKMeans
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

COARSE_K = 128
MEDIUM_K = 512
FINE_K = 2048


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
            f"Exact repo splits require scikit-learn=={REQUIRED_SKLEARN}, got {sklearn.__version__}"
        )
    groups = np.unique(coords, axis=0, return_inverse=True)[1].reshape(-1)
    splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SPLIT_SEED)
    gallery, query = next(islice(splitter.split(borough, borough, groups=groups), fold, None))
    if len(query) == 0 or np.intersect1d(groups[gallery], groups[query]).size:
        raise ValueError("Invalid coordinate-grouped split")
    if fold == 0:
        digest = array_sha256(ids[query])
        if digest != FOLD0_QUERY_SHA256:
            raise ValueError(
                f"Fold 0 query IDs SHA-256 mismatch: got {digest}, expected {FOLD0_QUERY_SHA256}"
            )
    return gallery, query


def project_km_np(coords: np.ndarray) -> np.ndarray:
    lat = coords[:, 0]
    lon = coords[:, 1]
    return np.column_stack(
        ((lat - LAT_ORIGIN) * KM_PER_LAT, (lon - LON_ORIGIN) * KM_PER_LON)
    ).astype(np.float32)


def unproject_km_torch(xy: torch.Tensor) -> torch.Tensor:
    lat = xy[..., 0] / KM_PER_LAT + LAT_ORIGIN
    lon = xy[..., 1] / KM_PER_LON + LON_ORIGIN
    return torch.stack((lat, lon), dim=-1)


def pairwise_km_direct(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    diff = left[:, None, :] - right[None, :, :]
    return torch.linalg.vector_norm(diff, dim=-1)


@dataclass(frozen=True)
class Hierarchy:
    fine_xy: torch.Tensor
    fine_coords: torch.Tensor
    med_xy: torch.Tensor
    coarse_xy: torch.Tensor
    gallery_fine: torch.Tensor

    def to(self, device: torch.device) -> Hierarchy:
        return Hierarchy(
            fine_xy=self.fine_xy.to(device),
            fine_coords=self.fine_coords.to(device),
            med_xy=self.med_xy.to(device),
            coarse_xy=self.coarse_xy.to(device),
            gallery_fine=self.gallery_fine.to(device),
        )


def _fit_kmeans_level(
    xy: np.ndarray, coords: np.ndarray, k: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    k_eff = min(k, len(xy))
    model = MiniBatchKMeans(
        n_clusters=k_eff,
        random_state=seed,
        batch_size=2048,
        n_init=5,
        max_iter=200,
    )
    labels = model.fit_predict(xy)
    unique, inverse = np.unique(labels, return_inverse=True)
    counts = np.bincount(inverse).astype(np.float64)
    centers_xy = np.zeros((len(unique), 2), dtype=np.float64)
    centers_coords = np.zeros((len(unique), 2), dtype=np.float64)
    np.add.at(centers_xy, inverse, xy)
    np.add.at(centers_coords, inverse, coords)
    centers_xy /= counts[:, None]
    centers_coords /= counts[:, None]
    return (
        centers_xy.astype(np.float32),
        centers_coords.astype(np.float64),
        inverse.astype(np.int64),
    )


def build_hierarchy(
    gallery_xy: np.ndarray,
    gallery_coords: np.ndarray,
    *,
    fine_k: int = FINE_K,
    med_k: int = MEDIUM_K,
    coarse_k: int = COARSE_K,
    seed: int = 42,
) -> Hierarchy:
    fine_xy, fine_coords, gallery_fine = _fit_kmeans_level(gallery_xy, gallery_coords, fine_k, seed)
    med_xy, _, _ = _fit_kmeans_level(gallery_xy, gallery_coords, med_k, seed + 1)
    coarse_xy, _, _ = _fit_kmeans_level(gallery_xy, gallery_coords, coarse_k, seed + 2)
    return Hierarchy(
        fine_xy=torch.from_numpy(fine_xy),
        fine_coords=torch.from_numpy(fine_coords),
        med_xy=torch.from_numpy(med_xy),
        coarse_xy=torch.from_numpy(coarse_xy),
        gallery_fine=torch.from_numpy(gallery_fine),
    )


class GeoV4Head(nn.Module):
    def __init__(
        self,
        in_dim: int,
        n_fine: int,
        n_med: int,
        n_coarse: int,
        emb_dim: int = 512,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.drop = nn.Dropout(dropout)
        self.fine = nn.Linear(in_dim, n_fine)
        self.med = nn.Linear(in_dim, n_med)
        self.coarse = nn.Linear(in_dim, n_coarse)
        self.borough = nn.Linear(in_dim, len(BOROUGHS))
        self.offset = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.GELU(),
            nn.Linear(256, 2),
        )
        nn.init.zeros_(self.offset[-1].weight)
        nn.init.zeros_(self.offset[-1].bias)
        self.embed = nn.Sequential(
            nn.Linear(in_dim, emb_dim),
            nn.LayerNorm(emb_dim),
        )

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.drop(self.norm(features.float()))
        emb = F.normalize(self.embed(h), dim=-1)
        offset_km = 0.6 * torch.tanh(self.offset(h))
        return {
            "fine": self.fine(h),
            "med": self.med(h),
            "coarse": self.coarse(h),
            "borough": self.borough(h),
            "offset_km": offset_km,
            "emb": emb,
        }


def _all_gather_with_grad(tensor: torch.Tensor) -> torch.Tensor:
    if not (dist.is_available() and dist.is_initialized()):
        return tensor
    world = dist.get_world_size()
    if world <= 1:
        return tensor
    gathered = [torch.empty_like(tensor) for _ in range(world)]
    dist.all_gather(gathered, tensor.detach())
    gathered[dist.get_rank()] = tensor
    return torch.cat(gathered, dim=0)


def geov4_loss(
    out: dict[str, torch.Tensor],
    xy: torch.Tensor,
    borough: torch.Tensor,
    hierarchy: Hierarchy,
    *,
    use_metric: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    d_fine = pairwise_km_direct(xy, hierarchy.fine_xy)
    d_med = pairwise_km_direct(xy, hierarchy.med_xy)
    d_coarse = pairwise_km_direct(xy, hierarchy.coarse_xy)

    q_fine = (-d_fine / 0.25).softmax(dim=1)
    q_med = (-d_med / 0.60).softmax(dim=1)
    q_coarse = (-d_coarse / 1.50).softmax(dim=1)

    fine = out["fine"].float()
    med = out["med"].float()
    coarse = out["coarse"].float()
    bor = out["borough"].float()
    offset_km = out["offset_km"].float()
    emb = out["emb"].float()

    loss_fine = F.cross_entropy(fine, q_fine)
    loss_med = F.cross_entropy(med, q_med)
    loss_coarse = F.cross_entropy(coarse, q_coarse)
    loss_borough = F.cross_entropy(bor, borough, label_smoothing=0.05)

    p_fine = fine.softmax(dim=1)
    loss_eh = (p_fine * d_fine).sum(dim=1).mean()

    pred_xy = p_fine @ hierarchy.fine_xy + offset_km
    loss_coord = torch.sqrt((pred_xy - xy).square().sum(dim=-1) + 1e-4).mean()

    loss_metric = 0.0 * emb.sum()
    if use_metric:
        emb_all = _all_gather_with_grad(emb)
        xy_all = _all_gather_with_grad(xy)
        n = len(emb_all)
        if n >= 4:
            sim = (emb_all @ emb_all.T) / 0.08
            dist_mat = pairwise_km_direct(xy_all, xy_all)
            eye = torch.eye(n, device=xy.device, dtype=torch.bool)
            sim = sim.masked_fill(eye, -1e4)
            target = (-dist_mat / 1.2).masked_fill(eye, -1e4).softmax(dim=1)
            loss_metric = F.cross_entropy(sim, target)

    total = (
        1.0 * loss_fine
        + 0.5 * loss_med
        + 0.3 * loss_coarse
        + 0.3 * loss_borough
        + 0.35 * loss_eh
        + 0.35 * loss_coord
        + 0.25 * loss_metric
    )
    parts = {
        "total": float(total.detach()),
        "fine_ce": float(loss_fine.detach()),
        "eh_km": float(loss_eh.detach()),
        "coord_km": float(loss_coord.detach()),
        "bor_ce": float(loss_borough.detach()),
        "metric": float(loss_metric.detach()),
    }
    return total, parts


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


def decode_geometric_median(
    probs: torch.Tensor,
    cell_coords: torch.Tensor,
    *,
    power: float = 1.0,
    top_k: int = 64,
) -> np.ndarray:
    located = []
    for part in probs.split(256):
        w = part.clamp_min(1e-12)
        if power != 1.0:
            w = w.pow(power)
            w = w / w.sum(dim=1, keepdim=True)
        vals, idx = w.topk(min(top_k, w.shape[1]), dim=1)
        vals = vals / vals.sum(dim=1, keepdim=True)
        located.append(geometric_median(cell_coords[idx], vals))
    return torch.cat(located).cpu().numpy()


def decode_grid_eh_minimizer(
    probs: torch.Tensor,
    cell_xy: torch.Tensor,
    cell_coords: torch.Tensor,
    *,
    power: float = 1.0,
    top_k: int = 128,
) -> np.ndarray:
    located = []
    for part in probs.split(128):
        w = part.clamp_min(1e-12)
        if power != 1.0:
            w = w.pow(power)
            w = w / w.sum(dim=1, keepdim=True)
        vals, idx = w.topk(min(top_k, w.shape[1]), dim=1)
        vals = vals / vals.sum(dim=1, keepdim=True)
        pts_xy = cell_xy[idx]
        dist = torch.linalg.vector_norm(pts_xy[:, :, None, :] - pts_xy[:, None, :, :], dim=-1)
        expected = (dist * vals[:, None, :]).sum(dim=-1)
        best = expected.argmin(dim=1)
        chosen = idx[torch.arange(len(part), device=probs.device), best]
        located.append(cell_coords[chosen])
    return torch.cat(located).cpu().numpy()


def decode_bayesian_gallery(
    val_probs: torch.Tensor,
    val_emb: torch.Tensor,
    gallery_emb: torch.Tensor,
    gallery_fine: torch.Tensor,
    gallery_coords: torch.Tensor,
    *,
    alpha: float = 1.0,
    beta: float = 12.0,
    top_k: int = 32,
) -> np.ndarray:
    located = []
    gallery_coords_t = gallery_coords.to(val_probs.device)
    for start in range(0, len(val_probs), 128):
        end = min(start + 128, len(val_probs))
        log_p = val_probs[start:end].clamp_min(1e-9).log()
        geo_score = log_p[:, gallery_fine]
        vis_score = val_emb[start:end] @ gallery_emb.T
        joint = alpha * geo_score + beta * vis_score
        vals, idx = joint.topk(min(top_k, joint.shape[1]), dim=1)
        weights = (vals - vals.amax(dim=1, keepdim=True)).softmax(dim=1)
        located.append(geometric_median(gallery_coords_t[idx], weights))
    return torch.cat(located).cpu().numpy()


def score_predictions(
    pred_borough: np.ndarray,
    pred_coords: np.ndarray,
    true_coords: np.ndarray,
    true_borough: np.ndarray,
) -> tuple[dict[str, float], np.ndarray]:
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
    metric["over_10km"] = float((errors > 10.0).mean())
    return metric, errors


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


def evaluate_suite(
    val_probs: torch.Tensor,
    val_borough: torch.Tensor,
    val_offset_km: torch.Tensor,
    val_emb: torch.Tensor,
    true_coords: np.ndarray,
    true_borough: np.ndarray,
    hierarchy: Hierarchy,
    *,
    gallery_emb: torch.Tensor | None = None,
    gallery_coords: np.ndarray | None = None,
) -> tuple[dict[str, dict[str, float]], dict[str, np.ndarray]]:
    pred_b = val_borough.argmax(dim=1).cpu().numpy()
    metrics: dict[str, dict[str, float]] = {}
    errors: dict[str, np.ndarray] = {}

    for power in (1.0, 1.35, 1.75):
        pts = decode_geometric_median(val_probs, hierarchy.fine_coords, power=power, top_k=64)
        metrics[f"gmed_p{power:g}"], errors[f"gmed_p{power:g}"] = score_predictions(
            pred_b, pts, true_coords, true_borough
        )

    pts_eh = decode_grid_eh_minimizer(
        val_probs, hierarchy.fine_xy, hierarchy.fine_coords, power=1.0, top_k=128
    )
    metrics["grid_eh_p1"], errors["grid_eh_p1"] = score_predictions(
        pred_b, pts_eh, true_coords, true_borough
    )

    exp_xy = val_probs @ hierarchy.fine_xy + val_offset_km
    exp_coords = unproject_km_torch(exp_xy).cpu().numpy()
    metrics["expected_offset"], errors["expected_offset"] = score_predictions(
        pred_b, exp_coords, true_coords, true_borough
    )

    if gallery_emb is not None and gallery_coords is not None:
        g_coords_t = torch.as_tensor(gallery_coords, dtype=torch.float64, device=val_probs.device)
        for alpha, beta in ((1.0, 8.0), (1.0, 15.0), (0.5, 15.0), (1.5, 10.0)):
            key = f"bayes_a{alpha:g}_b{beta:g}"
            pts_b = decode_bayesian_gallery(
                val_probs,
                val_emb,
                gallery_emb,
                hierarchy.gallery_fine,
                g_coords_t,
                alpha=alpha,
                beta=beta,
                top_k=32,
            )
            metrics[key], errors[key] = score_predictions(pred_b, pts_b, true_coords, true_borough)

    return metrics, errors
