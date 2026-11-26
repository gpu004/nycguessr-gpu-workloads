from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.cluster import MiniBatchKMeans
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

from fastlab.common import (
    CAR_HOOD_CROP_FRAC,
    array_sha256,
    eval_retrieval_metrics,
    gallery_csls_scores,
    geometric_median,
    grouped_split,
    pairwise_km_direct,
    project_km_np,
    read_train_table,
    score_predictions,
)
from nycguessr_results import BOROUGHS, DIRECTIONS, write_submission


@dataclass(frozen=True)
class RetrievalSpec:
    name: str
    repo: str
    size: int
    width: int
    depth: int
    patch: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    unfreeze_blocks: int
    backbone_lr: float
    head_lr: float
    layer_decay: float


RETRIEVAL_SPECS: dict[str, RetrievalSpec] = {
    "dinov2-392": RetrievalSpec(
        name="dinov2-392",
        repo="facebook/dinov2-with-registers-large",
        size=392,
        width=1024,
        depth=24,
        patch=14,
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        unfreeze_blocks=16,
        backbone_lr=2.5e-5,
        head_lr=5e-4,
        layer_decay=0.90,
    ),
    "dinov2-518": RetrievalSpec(
        name="dinov2-518",
        repo="facebook/dinov2-with-registers-large",
        size=518,
        width=1024,
        depth=24,
        patch=14,
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        unfreeze_blocks=16,
        backbone_lr=2.0e-5,
        head_lr=4e-4,
        layer_decay=0.90,
    ),
}


def build_positive_neighbors(xy: np.ndarray, radius_km: float = 0.26) -> list[np.ndarray]:
    xy_t = torch.from_numpy(xy.astype(np.float32))
    n = len(xy_t)
    neighbors: list[np.ndarray] = []
    for start in range(0, n, 1024):
        end = min(start + 1024, n)
        d = pairwise_km_direct(xy_t[start:end], xy_t)
        for row_i in range(end - start):
            idx = start + row_i
            dist_row = d[row_i]
            dist_row[idx] = 1e6
            close = torch.nonzero(dist_row <= radius_km, as_tuple=False).reshape(-1)
            if len(close) == 0:
                close = dist_row.topk(2, largest=False).indices
            neighbors.append(close.numpy().astype(np.int64))
    return neighbors


def spatial_proxy_subset(
    xy: np.ndarray, frac: float, seed: int = 42, *, tile_km: float = 1.5
) -> np.ndarray:
    if frac >= 0.999:
        return np.arange(len(xy), dtype=np.int64)
    tile = np.floor(xy / tile_km).astype(np.int64)
    keys = tile[:, 0] * 10000 + tile[:, 1]
    unique_tiles = np.unique(keys)
    rng = np.random.default_rng(seed)
    n_keep = max(1, int(round(len(unique_tiles) * frac)))
    keep_tiles = set(rng.choice(unique_tiles, size=n_keep, replace=False).tolist())
    mask = np.array([int(k) in keep_tiles for k in keys], dtype=bool)
    return np.nonzero(mask)[0].astype(np.int64)


class PairLocationDataset(Dataset):
    def __init__(
        self,
        image_dir: Path,
        sample_ids: np.ndarray,
        xy: np.ndarray,
        borough: np.ndarray,
        neighbors: list[np.ndarray],
        active_indices: np.ndarray,
        spec: RetrievalSpec,
    ) -> None:
        self.image_dir = Path(image_dir)
        self.sample_ids = sample_ids
        self.xy = xy.astype(np.float32)
        self.borough = borough.astype(np.int64)
        self.neighbors = neighbors
        self.active_indices = active_indices
        self.transform = v2.Compose(
            [
                v2.RandomResizedCrop(
                    (spec.size, spec.size),
                    scale=(0.78, 1.0),
                    ratio=(0.95, 1.22),
                    antialias=True,
                ),
                v2.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.03),
                v2.ToImage(),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(mean=spec.mean, std=spec.std),
            ]
        )

    def __len__(self) -> int:
        return len(self.active_indices)

    def _load_four(self, row: int) -> torch.Tensor:
        sid = int(self.sample_ids[row])
        views = []
        for direction in DIRECTIONS:
            path = self.image_dir / f"img_{sid:06d}_{direction}.jpg"
            with Image.open(path) as raw:
                img = raw.convert("RGB")
                w, h = img.size
                img = img.crop((0, 0, w, int(h * CAR_HOOD_CROP_FRAC)))
                views.append(self.transform(img))
        return torch.stack(views, dim=0)

    def __getitem__(
        self, idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        a_row = int(self.active_indices[idx])
        cands = self.neighbors[a_row]
        p_row = int(cands[int(np.random.randint(0, len(cands)))])
        return (
            self._load_four(a_row),
            self._load_four(p_row),
            torch.from_numpy(self.xy[a_row]),
            torch.from_numpy(self.xy[p_row]),
            torch.tensor(self.borough[a_row], dtype=torch.long),
            torch.tensor(self.borough[p_row], dtype=torch.long),
        )


class EvalLocationDataset(Dataset):
    def __init__(self, image_dir: Path, sample_ids: np.ndarray, spec: RetrievalSpec) -> None:
        self.image_dir = Path(image_dir)
        self.sample_ids = sample_ids
        self.transform = v2.Compose(
            [
                v2.Resize((spec.size, spec.size), antialias=True),
                v2.ToImage(),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(mean=spec.mean, std=spec.std),
            ]
        )

    def __len__(self) -> int:
        return len(self.sample_ids)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        sid = int(self.sample_ids[idx])
        views = []
        for direction in DIRECTIONS:
            path = self.image_dir / f"img_{sid:06d}_{direction}.jpg"
            with Image.open(path) as raw:
                img = raw.convert("RGB")
                w, h = img.size
                img = img.crop((0, 0, w, int(h * CAR_HOOD_CROP_FRAC)))
                views.append(self.transform(img))
        return torch.stack(views, dim=0), idx


class GeM2d(nn.Module):
    def __init__(self, p: float = 3.0, eps: float = 1e-6) -> None:
        super().__init__()
        self.p = nn.Parameter(torch.tensor(p, dtype=torch.float32))
        self.eps = eps

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        p = self.p.clamp(1.0, 6.0)
        shifted = F.relu(tokens.float()) + self.eps
        return shifted.pow(p).mean(dim=1).pow(1.0 / p)


class CompassRetrievalNet(nn.Module):
    def __init__(
        self,
        spec: RetrievalSpec,
        n_cells: int = 1024,
        emb_dim: int = 1024,
    ) -> None:
        super().__init__()
        from transformers import AutoModel

        self.spec = spec
        self.grid = spec.size // spec.patch
        self.backbone = AutoModel.from_pretrained(spec.repo, attn_implementation="sdpa")
        self.backbone.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        self.gem = GeM2d(p=3.0)
        self.view_proj = nn.Sequential(
            nn.LayerNorm(spec.width * 2),
            nn.Linear(spec.width * 2, 384),
            nn.GELU(),
        )
        self.dir_emb = nn.Parameter(torch.randn(1, 4, 384) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=384,
            nhead=6,
            dim_feedforward=1536,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.cross_view = nn.TransformerEncoder(encoder_layer, num_layers=2)
        fused_dim = 4 * 384
        self.emb_head = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Linear(fused_dim, emb_dim),
        )
        self.cell_head = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Dropout(0.15),
            nn.Linear(fused_dim, n_cells),
        )
        self.borough_head = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Dropout(0.15),
            nn.Linear(fused_dim, len(BOROUGHS)),
        )

    def set_trainable(self) -> None:
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        for p in self.backbone.layernorm.parameters():
            p.requires_grad_(True)
        layers = list(self.backbone.encoder.layer)
        for layer in layers[max(0, len(layers) - self.spec.unfreeze_blocks) :]:
            for p in layer.parameters():
                p.requires_grad_(True)

    def parameter_groups(self) -> list[dict]:
        backbone_ids = {id(p) for p in self.backbone.parameters()}
        head_params = [p for p in self.parameters() if id(p) not in backbone_ids]
        groups: list[dict] = [
            {"params": head_params, "lr": self.spec.head_lr, "weight_decay": 0.03},
            {
                "params": list(self.backbone.layernorm.parameters()),
                "lr": self.spec.backbone_lr,
                "weight_decay": 0.01,
            },
        ]
        layers = list(self.backbone.encoder.layer)
        n_layers = len(layers)
        for offset in range(min(self.spec.unfreeze_blocks, n_layers)):
            lr = self.spec.backbone_lr * (self.spec.layer_decay**offset)
            groups.append(
                {
                    "params": list(layers[n_layers - 1 - offset].parameters()),
                    "lr": lr,
                    "weight_decay": 0.01,
                }
            )
        return groups

    def forward(
        self, views: torch.Tensor, *, view_drop_prob: float = 0.0
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, n_views, c, h, w = views.shape
        seq = self.backbone(pixel_values=views.reshape(bsz * n_views, c, h, w)).last_hidden_state
        n_patches = self.grid * self.grid
        cls_tok = seq[:, 0]
        gem_tok = self.gem(seq[:, -n_patches:])
        v = self.view_proj(torch.cat((cls_tok.float(), gem_tok.float()), dim=-1)).reshape(
            bsz, n_views, -1
        )
        v = v + self.dir_emb
        if self.training and view_drop_prob > 0.0:
            keep = torch.rand((bsz, n_views), device=views.device) >= view_drop_prob
            all_drop = ~keep.any(dim=1)
            if all_drop.any():
                keep[
                    all_drop,
                    torch.randint(n_views, (int(all_drop.sum()),), device=views.device),
                ] = True
            v = v * keep[:, :, None].to(v.dtype)
        fused = self.cross_view(v).reshape(bsz, -1)
        emb = F.normalize(self.emb_head(fused), dim=-1)
        return emb, self.cell_head(fused), self.borough_head(fused)


class XBMQueue:
    def __init__(self, size: int, dim: int, device: torch.device) -> None:
        self.size = size
        self.emb = torch.zeros((size, dim), dtype=torch.float32, device=device)
        self.xy = torch.zeros((size, 2), dtype=torch.float32, device=device)
        self.ptr = 0
        self.filled = 0

    @torch.no_grad()
    def enqueue(self, emb: torch.Tensor, xy: torch.Tensor) -> None:
        n = len(emb)
        if n >= self.size:
            self.emb.copy_(emb[-self.size :].detach())
            self.xy.copy_(xy[-self.size :].detach())
            self.ptr = 0
            self.filled = self.size
            return
        end = self.ptr + n
        if end <= self.size:
            self.emb[self.ptr : end].copy_(emb.detach())
            self.xy[self.ptr : end].copy_(xy.detach())
        else:
            first = self.size - self.ptr
            self.emb[self.ptr :].copy_(emb[:first].detach())
            self.xy[self.ptr :].copy_(xy[:first].detach())
            self.emb[: n - first].copy_(emb[first:].detach())
            self.xy[: n - first].copy_(xy[first:].detach())
        self.ptr = end % self.size
        self.filled = min(self.size, self.filled + n)

    def get(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.emb[: self.filled], self.xy[: self.filled]


def multi_similarity_xbm_loss(
    emb: torch.Tensor,
    xy: torch.Tensor,
    queue: XBMQueue,
    *,
    pos_km: float = 0.28,
    neg_km: float = 0.75,
    alpha: float = 2.0,
    beta: float = 40.0,
    base: float = 0.5,
) -> torch.Tensor:
    if queue.filled > 0:
        q_emb, q_xy = queue.get()
        ref_emb = torch.cat((emb, q_emb), dim=0)
        ref_xy = torch.cat((xy, q_xy), dim=0)
    else:
        ref_emb, ref_xy = emb, xy

    sim = emb @ ref_emb.T
    dist = pairwise_km_direct(xy, ref_xy)
    b = len(emb)
    self_mask = torch.zeros_like(dist, dtype=torch.bool)
    self_mask[torch.arange(b, device=emb.device), torch.arange(b, device=emb.device)] = True
    pos_mask = (dist <= pos_km) & (~self_mask)
    neg_mask = dist >= neg_km

    pos_logits = -alpha * (sim - base)
    pos_logits = pos_logits.masked_fill(~pos_mask, -1e4)
    pos_pad = torch.cat((pos_logits.new_zeros((b, 1)), pos_logits), dim=1)
    pos_term = torch.logsumexp(pos_pad, dim=1) / alpha

    neg_logits = beta * (sim - base)
    neg_logits = neg_logits.masked_fill(~neg_mask, -1e4)
    neg_pad = torch.cat((neg_logits.new_zeros((b, 1)), neg_logits), dim=1)
    neg_term = torch.logsumexp(neg_pad, dim=1) / beta

    valid = pos_mask.any(dim=1) & neg_mask.any(dim=1)
    if not valid.any():
        return emb.sum() * 0.0
    return (pos_term + neg_term)[valid].mean()


def fit_cells(
    xy: np.ndarray, coords: np.ndarray, k: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    km = MiniBatchKMeans(n_clusters=min(k, len(xy)), random_state=seed, batch_size=2048, n_init=5)
    labels = km.fit_predict(xy)
    uniq, inv = np.unique(labels, return_inverse=True)
    counts = np.bincount(inv).astype(np.float64)
    c_xy = np.zeros((len(uniq), 2), dtype=np.float64)
    c_ll = np.zeros((len(uniq), 2), dtype=np.float64)
    np.add.at(c_xy, inv, xy)
    np.add.at(c_ll, inv, coords)
    return (c_xy / counts[:, None]).astype(np.float32), (c_ll / counts[:, None]).astype(np.float64)


@torch.inference_mode()
def extract_all(
    model: CompassRetrievalNet,
    loader: DataLoader,
    total: int,
    n_cells: int,
    emb_dim: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    model.eval()
    embs = torch.zeros((total, emb_dim), dtype=torch.float32, device=device)
    probs = torch.zeros((total, n_cells), dtype=torch.float32, device=device)
    bors = torch.zeros((total, len(BOROUGHS)), dtype=torch.float32, device=device)
    for views, idxs in loader:
        views = views.to(device, non_blocking=True)
        idx = idxs.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            emb, c_log, b_log = model(views, view_drop_prob=0.0)
        embs[idx] = emb.float()
        probs[idx] = c_log.float().softmax(dim=1)
        bors[idx] = b_log.float().softmax(dim=1)
    return F.normalize(embs, dim=-1), probs, bors


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--backbone", choices=tuple(RETRIEVAL_SPECS), default="dinov2-392")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--proxy-frac", type=float, default=0.35)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--pairs-per-batch", type=int, default=16)
    parser.add_argument("--xbm-size", type=int, default=4096)
    parser.add_argument("--n-cells", type=int, default=1024)
    parser.add_argument("--geo-weight", type=float, default=0.5)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--predict-test", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed + args.fold)
    np.random.seed(args.seed + args.fold)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    spec = RETRIEVAL_SPECS[args.backbone]

    ids, coords, borough = read_train_table(args.data / "train.csv")
    gallery, query = grouped_split(ids, coords, borough, args.fold)
    xy_all = project_km_np(coords)
    gal_xy = xy_all[gallery]
    gal_coords = coords[gallery]
    gal_bor = borough[gallery]

    neighbors = build_positive_neighbors(gal_xy, radius_km=0.26)
    active_gal = spatial_proxy_subset(gal_xy, args.proxy_frac, seed=args.seed)
    cell_xy_np, cell_coords_np = fit_cells(gal_xy, gal_coords, args.n_cells, args.seed)
    cell_xy = torch.from_numpy(cell_xy_np).to(device)
    cell_coords = torch.from_numpy(cell_coords_np).to(device)
    gal_cell_idx = pairwise_km_direct(torch.from_numpy(gal_xy).to(device), cell_xy).argmin(dim=1)

    args.out.mkdir(parents=True, exist_ok=True)
    print(
        f"[FastLab-Retrieval] backbone={spec.name} fold={args.fold} proxy={args.proxy_frac} "
        f"active_anchors={len(active_gal)}/{len(gallery)} val={len(query)} "
        f"query_sha256={array_sha256(ids[query])[:16]}",
        flush=True,
    )

    train_ds = PairLocationDataset(
        args.data / "train", ids[gallery], gal_xy, gal_bor, neighbors, active_gal, spec
    )
    val_ds = EvalLocationDataset(args.data / "train", ids[query], spec)
    gal_eval_ds = EvalLocationDataset(args.data / "train", ids[gallery], spec)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.pairs_per_batch,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=24, shuffle=False, num_workers=args.workers, pin_memory=True
    )
    gal_loader = DataLoader(
        gal_eval_ds, batch_size=24, shuffle=False, num_workers=args.workers, pin_memory=True
    )

    model = CompassRetrievalNet(spec, n_cells=len(cell_xy_np), emb_dim=1024).to(device)
    model.set_trainable()
    optimizer = torch.optim.AdamW(model.parameter_groups(), betas=(0.9, 0.999))
    steps_per_epoch = max(1, len(train_loader))
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = min(100, max(10, steps_per_epoch // 2))

    def lr_fn(step: int) -> float:
        warm = min(1.0, (step + 1) / warmup_steps)
        cos = 0.5 * (1.0 + math.cos(math.pi * min(step, total_steps) / max(1, total_steps)))
        return warm * max(0.03, cos)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_fn)
    queue = XBMQueue(args.xbm_size, 1024, device)

    t0 = time.monotonic()
    history: list[dict] = []
    best_final = -1.0
    best_state = None
    best_oof: dict[str, np.ndarray] | None = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_t = time.monotonic()
        losses_ms, losses_geo = [], []
        for a_v, p_v, a_xy, p_xy, a_b, p_b in train_loader:
            views = torch.cat((a_v, p_v), dim=0).to(device, non_blocking=True)
            xy_b = torch.cat((a_xy, p_xy), dim=0).to(device, non_blocking=True)
            bor_b = torch.cat((a_b, p_b), dim=0).to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                emb, cell_logits, bor_logits = model(views, view_drop_prob=0.10)
            loss_ms = multi_similarity_xbm_loss(emb.float(), xy_b, queue)
            d_cell = pairwise_km_direct(xy_b, cell_xy)
            q_cell = (-d_cell / 0.30).softmax(dim=1)
            loss_ce = F.cross_entropy(cell_logits.float(), q_cell)
            loss_eh = (cell_logits.float().softmax(dim=1) * d_cell).sum(dim=1).mean()
            loss_bor = F.cross_entropy(bor_logits.float(), bor_b, label_smoothing=0.05)
            loss_geo = loss_ce + 0.35 * loss_eh + 0.3 * loss_bor
            loss = loss_ms + args.geo_weight * loss_geo
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            optimizer.step()
            scheduler.step()
            queue.enqueue(emb.float(), xy_b)
            losses_ms.append(float(loss_ms.detach()))
            losses_geo.append(float(loss_geo.detach()))

        ep_sec = time.monotonic() - ep_t
        entry: dict = {
            "epoch": epoch,
            "seconds": round(ep_sec, 1),
            "loss_ms": float(np.mean(losses_ms)),
            "loss_geo": float(np.mean(losses_geo)),
        }

        if epoch in (2, 4, 6, args.epochs) or epoch == args.epochs:
            q_emb, q_probs, q_bor = extract_all(
                model, val_loader, len(query), len(cell_xy_np), 1024, device
            )
            g_emb, _, _ = extract_all(
                model, gal_loader, len(gallery), len(cell_xy_np), 1024, device
            )
            q_xy_t = torch.from_numpy(xy_all[query]).to(device)
            g_xy_t = torch.from_numpy(gal_xy).to(device)
            raw_sim = q_emb @ g_emb.T
            csls_sim = gallery_csls_scores(q_emb, g_emb, k_hub=10, hub_weight=0.5)

            raw_res = eval_retrieval_metrics(
                raw_sim, q_xy_t, g_xy_t, coords[query], gal_coords, borough[query], gal_bor
            )
            csls_res = eval_retrieval_metrics(
                csls_sim, q_xy_t, g_xy_t, coords[query], gal_coords, borough[query], gal_bor
            )

            log_p = q_probs.clamp_min(1e-9).log()
            geo_gal = log_p[:, gal_cell_idx]
            gal_coords_t = torch.as_tensor(gal_coords, dtype=torch.float64, device=device)
            gal_bor_t = torch.as_tensor(gal_bor, dtype=torch.long, device=device)
            bayes_res = {}
            for alpha, beta in ((0.6, 14.0), (1.0, 14.0), (1.0, 20.0), (1.5, 16.0)):
                joint = alpha * geo_gal + beta * csls_sim
                vals, idx = joint.topk(16, dim=1)
                w = (vals - vals.amax(dim=1, keepdim=True)).softmax(dim=1)
                pts = geometric_median(gal_coords_t[idx], w).cpu().numpy()
                votes = (w[:, :, None] * F.one_hot(gal_bor_t[idx], len(BOROUGHS)).float()).sum(1)
                pred_b = (0.5 * q_bor + 0.5 * votes).argmax(dim=1).cpu().numpy()
                bayes_res[f"bayes_a{alpha:g}_b{beta:g}"] = score_predictions(
                    pred_b, pts, coords[query], borough[query]
                )

            gmed_w = q_probs.pow(1.35)
            gmed_w = gmed_w / gmed_w.sum(dim=1, keepdim=True)
            v_g, i_g = gmed_w.topk(64, dim=1)
            v_g = v_g / v_g.sum(dim=1, keepdim=True)
            pts_geo = geometric_median(cell_coords[i_g], v_g).cpu().numpy()
            geo_only = score_predictions(
                q_bor.argmax(dim=1).cpu().numpy(), pts_geo, coords[query], borough[query]
            )

            all_scores = {
                **{f"raw_{k}": v for k, v in raw_res.items() if k != "recall"},
                **{f"csls_{k}": v for k, v in csls_res.items() if k != "recall"},
                **bayes_res,
                "geo_only": geo_only,
            }
            best_k = max(all_scores, key=lambda k: all_scores[k]["final"])
            entry["raw_recall"] = raw_res["recall"]
            entry["csls_recall"] = csls_res["recall"]
            entry["best_method"] = best_k
            entry["best_metrics"] = all_scores[best_k]
            entry["all_methods"] = all_scores
            print(
                f"[RET ep {epoch}/{args.epochs} {ep_sec:.0f}s] "
                f"csls R@1={csls_res['recall']['r1_250m']:.1%} "
                f"R@5={csls_res['recall']['r5_250m']:.1%} "
                f"R@20={csls_res['recall']['r20_250m']:.1%} | "
                f"best={best_k} final={all_scores[best_k]['final']:.5f} "
                f"mean={all_scores[best_k]['mean_km']:.3f}km "
                f"p50={all_scores[best_k]['p50_km']:.2f} "
                f"u250={all_scores[best_k]['under_250m']:.1%} "
                f"o5k={all_scores[best_k]['over_5km']:.1%}",
                flush=True,
            )
            if all_scores[best_k]["final"] > best_final:
                best_final = all_scores[best_k]["final"]
                best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                best_oof = {
                    "query_ids": ids[query],
                    "gallery_ids": ids[gallery],
                    "cell_xy": cell_xy_np,
                    "cell_coords": cell_coords_np,
                    "gallery_cell": gal_cell_idx.cpu().numpy(),
                    "val_emb": q_emb.half().cpu().numpy(),
                    "gallery_emb": g_emb.half().cpu().numpy(),
                    "val_probs": q_probs.half().cpu().numpy(),
                    "val_borough": q_bor.half().cpu().numpy(),
                }
        history.append(entry)
        report = {
            "spec": asdict(spec),
            "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "elapsed_seconds": round(time.monotonic() - t0, 1),
            "best_final": best_final,
            "history": history,
        }
        (args.out / f"fold{args.fold}_retrieval_report.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )

    if best_oof is not None:
        np.savez_compressed(args.out / f"fold{args.fold}_oof.npz", **best_oof)
    if best_state is not None:
        torch.save(best_state, args.out / f"fold{args.fold}_best.pt")

    if args.predict_test and best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        test_ids = pd.read_csv(args.data / "sample_submission.csv")["sample_id"].to_numpy(
            dtype=np.int64
        )
        test_ds = EvalLocationDataset(args.data / "test", test_ids, spec)
        test_loader = DataLoader(
            test_ds, batch_size=24, shuffle=False, num_workers=args.workers, pin_memory=True
        )
        t_emb, t_probs, t_bor = extract_all(
            model, test_loader, len(test_ids), len(cell_xy_np), 1024, device
        )
        full_gal_ds = EvalLocationDataset(args.data / "train", ids, spec)
        full_gal_loader = DataLoader(
            full_gal_ds, batch_size=24, shuffle=False, num_workers=args.workers, pin_memory=True
        )
        fg_emb, _, _ = extract_all(model, full_gal_loader, len(ids), len(cell_xy_np), 1024, device)
        csls_test = gallery_csls_scores(t_emb, fg_emb, k_hub=10, hub_weight=0.5)
        full_cell_idx = pairwise_km_direct(torch.from_numpy(xy_all).to(device), cell_xy).argmin(1)
        joint = 1.0 * t_probs.clamp_min(1e-9).log()[:, full_cell_idx] + 16.0 * csls_test
        vals, idx = joint.topk(16, dim=1)
        w = (vals - vals.amax(dim=1, keepdim=True)).softmax(dim=1)
        full_coords_t = torch.as_tensor(coords, dtype=torch.float64, device=device)
        full_bor_t = torch.as_tensor(borough, dtype=torch.long, device=device)
        pts = geometric_median(full_coords_t[idx], w).cpu().numpy()
        votes = (w[:, :, None] * F.one_hot(full_bor_t[idx], len(BOROUGHS)).float()).sum(dim=1)
        pred_b = (0.5 * t_bor + 0.5 * votes).argmax(dim=1).cpu().numpy()
        write_submission(args.out / f"submission_ret_f{args.fold}.csv", test_ids, pred_b, *pts.T)
        np.savez_compressed(
            args.out / f"fold{args.fold}_test.npz",
            test_ids=test_ids,
            cell_xy=cell_xy_np,
            cell_coords=cell_coords_np,
            test_emb=t_emb.half().cpu().numpy(),
            full_gallery_emb=fg_emb.half().cpu().numpy(),
            test_probs=t_probs.half().cpu().numpy(),
            test_borough=t_bor.half().cpu().numpy(),
        )
        print(f"[RET TEST] wrote {len(test_ids)} test rows + embeddings", flush=True)


if __name__ == "__main__":
    main()
