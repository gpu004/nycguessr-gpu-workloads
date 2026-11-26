from __future__ import annotations

import argparse
import copy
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
    borough_breakdown,
    geometric_median,
    grouped_split,
    pairwise_km_direct,
    project_km_np,
    read_train_table,
    score_predictions,
)
from nycguessr_results import BOROUGHS, DIRECTIONS, haversine_km, write_submission

GRID_SEEDS = (42, 107, 211)


@dataclass(frozen=True)
class BackboneSpec:
    name: str
    kind: str
    repo: str
    size: int
    width: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    backbone_lr: float
    head_lr: float
    batch_size: int
    micro_batch: int


SPECS: dict[str, BackboneSpec] = {
    "convnext-384": BackboneSpec(
        name="convnext-384",
        kind="timm_conv",
        repo="convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_384",
        size=384,
        width=1536,
        mean=(0.48145466, 0.4578275, 0.40821073),
        std=(0.26862954, 0.26130258, 0.27577711),
        backbone_lr=6e-5,
        head_lr=8e-4,
        batch_size=32,
        micro_batch=16,
    ),
    "dinov2-392": BackboneSpec(
        name="dinov2-392",
        kind="hf_dino",
        repo="facebook/dinov2-with-registers-large",
        size=392,
        width=1024,
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        backbone_lr=3e-5,
        head_lr=6e-4,
        batch_size=32,
        micro_batch=8,
    ),
    "eva02-448": BackboneSpec(
        name="eva02-448",
        kind="timm_vit",
        repo="eva02_large_patch14_448.mim_m38m_ft_in22k_in1k",
        size=448,
        width=1024,
        mean=(0.48145466, 0.4578275, 0.40821073),
        std=(0.26862954, 0.26130258, 0.27577711),
        backbone_lr=2.5e-5,
        head_lr=6e-4,
        batch_size=32,
        micro_batch=8,
    ),
}


def fit_voronoi_grid(
    xy: np.ndarray, coords: np.ndarray, k: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    km = MiniBatchKMeans(
        n_clusters=min(k, len(xy)), random_state=seed, batch_size=2048, n_init=5, max_iter=200
    )
    labels = km.fit_predict(xy)
    uniq, inv = np.unique(labels, return_inverse=True)
    counts = np.bincount(inv).astype(np.float64)
    c_xy = np.zeros((len(uniq), 2), dtype=np.float64)
    c_ll = np.zeros((len(uniq), 2), dtype=np.float64)
    np.add.at(c_xy, inv, xy)
    np.add.at(c_ll, inv, coords)
    return (c_xy / counts[:, None]).astype(np.float32), (c_ll / counts[:, None]).astype(np.float64)


class FourViewGeoDataset(Dataset):
    def __init__(
        self,
        image_dir: Path,
        sample_ids: np.ndarray,
        xy: np.ndarray | None,
        borough: np.ndarray | None,
        spec: BackboneSpec,
        *,
        train: bool,
        crop_zoom: float = 1.0,
    ) -> None:
        self.image_dir = Path(image_dir)
        self.sample_ids = sample_ids
        self.xy = None if xy is None else xy.astype(np.float32)
        self.borough = None if borough is None else borough.astype(np.int64)
        self.train = train
        self.crop_zoom = crop_zoom
        if train:
            self.transform = v2.Compose(
                [
                    v2.RandomResizedCrop(
                        (spec.size, spec.size),
                        scale=(0.76, 1.0),
                        ratio=(0.95, 1.25),
                        antialias=True,
                    ),
                    v2.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.03),
                    v2.ToImage(),
                    v2.ToDtype(torch.float32, scale=True),
                    v2.Normalize(mean=spec.mean, std=spec.std),
                ]
            )
        else:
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

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        sid = int(self.sample_ids[index])
        views = []
        for direction in DIRECTIONS:
            path = self.image_dir / f"img_{sid:06d}_{direction}.jpg"
            with Image.open(path) as raw:
                img = raw.convert("RGB")
                w, h = img.size
                h_crop = int(h * CAR_HOOD_CROP_FRAC)
                if not self.train and self.crop_zoom < 0.999:
                    nw = int(w * self.crop_zoom)
                    nh = int(h_crop * self.crop_zoom)
                    left = (w - nw) // 2
                    top = (h_crop - nh) // 2
                    img = img.crop((left, top, left + nw, top + nh))
                else:
                    img = img.crop((0, 0, w, h_crop))
                views.append(self.transform(img))
        xy = np.zeros(2, dtype=np.float32) if self.xy is None else self.xy[index]
        bor = 0 if self.borough is None else int(self.borough[index])
        return (
            torch.stack(views, dim=0),
            torch.from_numpy(xy),
            torch.tensor(bor, dtype=torch.long),
            index,
        )


class PerceiverFusion(nn.Module):
    def __init__(self, dim: int, num_latents: int = 16, heads: int = 8) -> None:
        super().__init__()
        self.latents = nn.Parameter(torch.randn(1, num_latents, dim) * 0.02)
        self.layers = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "q_norm": nn.LayerNorm(dim),
                        "kv_norm": nn.LayerNorm(dim),
                        "cross": nn.MultiheadAttention(dim, heads, dropout=0.1, batch_first=True),
                        "s_norm": nn.LayerNorm(dim),
                        "self_attn": nn.MultiheadAttention(
                            dim, heads, dropout=0.1, batch_first=True
                        ),
                        "f_norm": nn.LayerNorm(dim),
                        "ffn": nn.Sequential(
                            nn.Linear(dim, dim * 4),
                            nn.GELU(),
                            nn.Dropout(0.1),
                            nn.Linear(dim * 4, dim),
                            nn.Dropout(0.1),
                        ),
                    }
                )
                for _ in range(2)
            ]
        )

    def forward(
        self, tokens: torch.Tensor, key_padding_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        q = self.latents.expand(len(tokens), -1, -1)
        for blk in self.layers:
            assert isinstance(blk, nn.ModuleDict)
            attn_out, _ = blk["cross"](
                blk["q_norm"](q),
                blk["kv_norm"](tokens),
                blk["kv_norm"](tokens),
                key_padding_mask=key_padding_mask,
                need_weights=False,
            )
            q = q + attn_out
            sq = blk["s_norm"](q)
            s_out, _ = blk["self_attn"](sq, sq, sq, need_weights=False)
            q = q + s_out
            q = q + blk["ffn"](blk["f_norm"](q))
        return q.mean(dim=1)


class MultiGridGeoNet(nn.Module):
    def __init__(
        self,
        spec: BackboneSpec,
        fine_counts: list[int],
        coarse_count: int,
        fusion_dim: int = 512,
    ) -> None:
        super().__init__()
        self.spec = spec
        if spec.kind in ("timm_conv", "timm_vit"):
            import timm

            self.backbone = timm.create_model(spec.repo, pretrained=True, num_classes=0)
            if hasattr(self.backbone, "set_grad_checkpointing"):
                self.backbone.set_grad_checkpointing(True)
        else:
            from transformers import AutoModel

            self.backbone = AutoModel.from_pretrained(spec.repo, attn_implementation="sdpa")
            self.backbone.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )

        self.patch_proj = nn.Sequential(
            nn.LayerNorm(spec.width),
            nn.Linear(spec.width, fusion_dim),
        )
        self.view_proj = nn.Sequential(
            nn.LayerNorm(spec.width),
            nn.Linear(spec.width, 192),
            nn.GELU(),
        )
        self.dir_emb = nn.Parameter(torch.randn(1, 4, 1, fusion_dim) * 0.02)
        self.perceiver = PerceiverFusion(fusion_dim, num_latents=16, heads=8)
        head_in = fusion_dim + 4 * 192
        self.head_norm = nn.Sequential(nn.LayerNorm(head_in), nn.Dropout(0.15))
        self.fine_heads = nn.ModuleList([nn.Linear(head_in, c) for c in fine_counts])
        self.coarse_head = nn.Linear(head_in, coarse_count)
        self.borough_head = nn.Linear(head_in, len(BOROUGHS))

    def _extract_view_tokens(self, flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.spec.kind == "timm_conv":
            fmap = self.backbone.forward_features(flat)
            pooled = fmap.mean(dim=(-2, -1))
            patches = fmap.flatten(2).transpose(1, 2)
            return pooled, patches
        if self.spec.kind == "timm_vit":
            seq = self.backbone.forward_features(flat)
            n_prefix = getattr(self.backbone, "num_prefix_tokens", 1)
            pooled = seq[:, 0]
            patches = seq[:, n_prefix:]
            return pooled, patches
        seq = self.backbone(pixel_values=flat).last_hidden_state
        grid = self.spec.size // 14
        return seq[:, 0], seq[:, -(grid * grid) :]

    def set_backbone_trainable(self, trainable: bool) -> None:
        for p in self.backbone.parameters():
            p.requires_grad_(trainable)

    def parameter_groups(self) -> list[dict]:
        b_ids = {id(p) for p in self.backbone.parameters()}
        head_params = [p for p in self.parameters() if id(p) not in b_ids]
        back_params = [p for p in self.backbone.parameters()]
        return [
            {"params": head_params, "lr": self.spec.head_lr, "weight_decay": 0.04},
            {"params": back_params, "lr": self.spec.backbone_lr, "weight_decay": 0.02},
        ]

    def forward(
        self, views: torch.Tensor, *, view_drop_prob: float = 0.0
    ) -> dict[str, torch.Tensor | list[torch.Tensor]]:
        bsz, n_views, c, h, w = views.shape
        pooled, patches = self._extract_view_tokens(views.reshape(bsz * n_views, c, h, w))
        n_tok = patches.shape[1]
        p_proj = self.patch_proj(patches.float()).reshape(bsz, n_views, n_tok, -1)
        p_proj = p_proj + self.dir_emb

        key_mask = None
        view_mask = torch.ones((bsz, n_views), device=views.device, dtype=torch.bool)
        if self.training and view_drop_prob > 0.0:
            keep = torch.rand((bsz, n_views), device=views.device) >= view_drop_prob
            all_drop = ~keep.any(dim=1)
            if all_drop.any():
                keep[
                    all_drop,
                    torch.randint(n_views, (int(all_drop.sum()),), device=views.device),
                ] = True
            view_mask = keep
            key_mask = (~keep)[:, :, None].expand(bsz, n_views, n_tok).reshape(bsz, -1)

        fused = self.perceiver(p_proj.reshape(bsz, n_views * n_tok, -1), key_padding_mask=key_mask)
        v_feat = self.view_proj(pooled.float()).reshape(bsz, n_views, -1)
        v_feat = v_feat * view_mask[:, :, None].to(v_feat.dtype)
        h_vec = self.head_norm(torch.cat((fused, v_feat.reshape(bsz, -1)), dim=1))
        return {
            "fines": [head(h_vec) for head in self.fine_heads],
            "coarse": self.coarse_head(h_vec),
            "borough": self.borough_head(h_vec),
        }


class WarmupEMA:
    def __init__(self, model: nn.Module, max_decay: float = 0.995) -> None:
        self.max_decay = max_decay
        self.steps = 0
        self.shadow: dict[str, torch.Tensor] = {
            k: v.detach().float().clone() for k, v in model.named_parameters() if v.requires_grad
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.steps += 1
        decay = min(self.max_decay, (1.0 + self.steps) / (10.0 + self.steps))
        for k, v in model.named_parameters():
            if not v.requires_grad:
                continue
            if k not in self.shadow:
                self.shadow[k] = v.detach().float().clone()
            else:
                self.shadow[k].mul_(decay).add_(v.detach().float(), alpha=1.0 - decay)

    @torch.no_grad()
    def apply_to(self, model: nn.Module) -> dict[str, torch.Tensor]:
        backup = {}
        for k, v in model.named_parameters():
            if k in self.shadow:
                backup[k] = v.detach().clone()
                v.data.copy_(self.shadow[k].to(dtype=v.dtype, device=v.device))
        return backup

    @torch.no_grad()
    def restore(self, model: nn.Module, backup: dict[str, torch.Tensor]) -> None:
        for k, v in model.named_parameters():
            if k in backup:
                v.data.copy_(backup[k])


@torch.inference_mode()
def predict_multigrid(
    model: MultiGridGeoNet,
    loader: DataLoader,
    total: int,
    fine_counts: list[int],
    device: torch.device,
) -> tuple[list[torch.Tensor], torch.Tensor]:
    model.eval()
    fine_logits = [torch.zeros((total, c), dtype=torch.float32, device=device) for c in fine_counts]
    bor_probs = torch.zeros((total, len(BOROUGHS)), dtype=torch.float32, device=device)
    for views, _, _, indices in loader:
        views = views.to(device, non_blocking=True)
        idx = indices.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(views, view_drop_prob=0.0)
        fines = out["fines"]
        assert isinstance(fines, list)
        for g_i, logits in enumerate(fines):
            fine_logits[g_i][idx] = logits.float()
        bor = out["borough"]
        assert isinstance(bor, torch.Tensor)
        bor_probs[idx] = bor.float().softmax(dim=1)
    return fine_logits, bor_probs


def decode_multigrid(
    fine_logits: list[torch.Tensor],
    bor_probs: torch.Tensor,
    fine_coords: list[torch.Tensor],
    *,
    temp: float = 0.85,
    top_k: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    pts_list, w_list = [], []
    n_grids = len(fine_logits)
    for logits, coords_t in zip(fine_logits, fine_coords, strict=True):
        probs = (logits / temp).softmax(dim=1)
        vals, idx = probs.topk(min(top_k, probs.shape[1]), dim=1)
        vals = vals / vals.sum(dim=1, keepdim=True)
        pts_list.append(coords_t[idx])
        w_list.append(vals / n_grids)
    pts = geometric_median(torch.cat(pts_list, dim=1), torch.cat(w_list, dim=1)).cpu().numpy()
    pred_b = bor_probs.argmax(dim=1).cpu().numpy()
    return pred_b, pts


def eval_multigrid(
    fine_logits: list[torch.Tensor],
    bor_probs: torch.Tensor,
    fine_coords: list[torch.Tensor],
    true_coords: np.ndarray,
    true_bor: np.ndarray,
) -> tuple[str, dict[str, dict[str, float]], np.ndarray]:
    suite: dict[str, dict[str, float]] = {}
    errs: dict[str, np.ndarray] = {}
    for temp in (0.65, 0.80, 1.00):
        pred_b, pts = decode_multigrid(fine_logits, bor_probs, fine_coords, temp=temp, top_k=32)
        key = f"mg_t{temp:g}"
        suite[key] = score_predictions(pred_b, pts, true_coords, true_bor)
        errs[key] = haversine_km(true_coords[:, 0], true_coords[:, 1], pts[:, 0], pts[:, 1])
    pred_b0, pts0 = decode_multigrid(
        [fine_logits[0]], bor_probs, [fine_coords[0]], temp=0.80, top_k=64
    )
    suite["single_grid0_t0.8"] = score_predictions(pred_b0, pts0, true_coords, true_bor)
    errs["single_grid0_t0.8"] = haversine_km(
        true_coords[:, 0], true_coords[:, 1], pts0[:, 0], pts0[:, 1]
    )
    best_k = max(suite, key=lambda k: suite[k]["final"])
    return best_k, suite, errs[best_k]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--backbone", choices=tuple(SPECS), default="convnext-384")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--probe-epochs", type=int, default=1)
    parser.add_argument("--n-cells", type=int, default=1024)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--predict-test", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed + args.fold)
    np.random.seed(args.seed + args.fold)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    spec = SPECS[args.backbone]

    ids, coords, borough = read_train_table(args.data / "train.csv")
    gallery, query = grouped_split(ids, coords, borough, args.fold)
    xy_all = project_km_np(coords)
    gal_xy, gal_coords = xy_all[gallery], coords[gallery]

    fine_xy_list: list[torch.Tensor] = []
    fine_coords_list: list[torch.Tensor] = []
    fine_xy_np: list[np.ndarray] = []
    fine_ll_np: list[np.ndarray] = []
    for g_seed in GRID_SEEDS:
        c_xy, c_ll = fit_voronoi_grid(gal_xy, gal_coords, args.n_cells, seed=g_seed)
        fine_xy_np.append(c_xy)
        fine_ll_np.append(c_ll)
        fine_xy_list.append(torch.from_numpy(c_xy).to(device))
        fine_coords_list.append(torch.from_numpy(c_ll).to(device))
    coarse_xy_np, _ = fit_voronoi_grid(gal_xy, gal_coords, 256, seed=99)
    coarse_xy = torch.from_numpy(coarse_xy_np).to(device)
    fine_counts = [len(c) for c in fine_xy_np]

    args.out.mkdir(parents=True, exist_ok=True)
    print(
        f"[MultiGrid] backbone={spec.name} fold={args.fold} train={len(gallery)} val={len(query)} "
        f"grids={fine_counts} query_sha256={array_sha256(ids[query])[:16]}",
        flush=True,
    )

    train_ds = FourViewGeoDataset(
        args.data / "train", ids[gallery], gal_xy, borough[gallery], spec, train=True
    )
    val_ds = FourViewGeoDataset(
        args.data / "train", ids[query], xy_all[query], borough[query], spec, train=False
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=spec.micro_batch,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=spec.micro_batch * 2,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
    )

    model = MultiGridGeoNet(spec, fine_counts, len(coarse_xy_np)).to(device)
    model.set_backbone_trainable(True)
    optimizer = torch.optim.AdamW(model.parameter_groups(), betas=(0.9, 0.999))
    grad_accum = max(1, spec.batch_size // spec.micro_batch)
    steps_per_epoch = max(1, len(train_loader) // grad_accum)
    total_steps = steps_per_epoch * args.epochs
    probe_steps = steps_per_epoch * args.probe_epochs
    warmup_steps = min(150, max(15, steps_per_epoch // 2))

    def make_lr(start_step: int):
        def fn(step: int) -> float:
            if step < start_step:
                return 0.0
            rel = step - start_step
            dur = max(1, total_steps - start_step)
            warm = min(1.0, (rel + 1) / warmup_steps)
            cos = 0.5 * (1.0 + math.cos(math.pi * min(rel, dur) / dur))
            return warm * max(0.02, cos)

        return fn

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, [make_lr(0), make_lr(probe_steps)])

    ema: WarmupEMA | None = None
    best_final = -1.0
    best_temp = 0.80
    best_state: dict[str, torch.Tensor] | None = None
    best_oof: dict[str, np.ndarray] | None = None
    history: list[dict] = []
    t0 = time.monotonic()

    for epoch in range(1, args.epochs + 1):
        if epoch == args.probe_epochs + 1 and ema is None:
            ema = WarmupEMA(model, max_decay=0.995)
        model.train()
        ep_t = time.monotonic()
        running_loss, running_eh = [], []
        optimizer.zero_grad(set_to_none=True)
        for micro_idx, (views, xy_b, bor_b, _) in enumerate(train_loader):
            views = views.to(device, non_blocking=True)
            xy_b = xy_b.to(device, non_blocking=True)
            bor_b = bor_b.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(views, view_drop_prob=0.10)
            fines = out["fines"]
            coarse = out["coarse"]
            bor_l = out["borough"]
            assert isinstance(fines, list)
            assert isinstance(coarse, torch.Tensor)
            assert isinstance(bor_l, torch.Tensor)

            loss_fine_sum = views.new_zeros((), dtype=torch.float32)
            eh_sum = views.new_zeros((), dtype=torch.float32)
            coord_sum = views.new_zeros((), dtype=torch.float32)
            for logits, g_xy in zip(fines, fine_xy_list, strict=True):
                d = pairwise_km_direct(xy_b, g_xy)
                q = (-d / 0.30).softmax(dim=1)
                p = logits.float().softmax(dim=1)
                loss_fine_sum = loss_fine_sum + F.cross_entropy(logits.float(), q)
                eh_sum = eh_sum + (p * d).sum(dim=1).mean()
                pred_xy = p @ g_xy
                coord_sum = (
                    coord_sum + torch.sqrt((pred_xy - xy_b).square().sum(dim=-1) + 1e-4).mean()
                )
            n_g = float(len(fines))
            d_c = pairwise_km_direct(xy_b, coarse_xy)
            q_c = (-d_c / 0.90).softmax(dim=1)
            loss_c = F.cross_entropy(coarse.float(), q_c)
            loss_b = F.cross_entropy(bor_l.float(), bor_b, label_smoothing=0.05)
            loss = (
                (loss_fine_sum / n_g)
                + 0.35 * (eh_sum / n_g)
                + 0.35 * (coord_sum / n_g)
                + 0.4 * loss_c
                + 0.3 * loss_b
            )
            (loss / grad_accum).backward()
            running_loss.append(float(loss.detach()))
            running_eh.append(float((eh_sum / n_g).detach()))
            if (micro_idx + 1) % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                if ema is not None:
                    ema.update(model)

        ep_sec = time.monotonic() - ep_t
        entry: dict = {
            "epoch": epoch,
            "seconds": round(ep_sec, 1),
            "loss": float(np.mean(running_loss)),
            "train_eh_km": float(np.mean(running_eh)),
        }

        if epoch in (2, 4, 6, 8, 10, 12, args.epochs) or epoch == args.epochs:
            raw_fl, raw_bor = predict_multigrid(model, val_loader, len(query), fine_counts, device)
            raw_k, raw_suite, raw_err = eval_multigrid(
                raw_fl, raw_bor, fine_coords_list, coords[query], borough[query]
            )
            chosen_tag, chosen_k, chosen_suite, chosen_err = "raw", raw_k, raw_suite, raw_err
            chosen_fl, chosen_bor = raw_fl, raw_bor
            chosen_is_ema = False

            if ema is not None and epoch >= 4:
                backup = ema.apply_to(model)
                ema_fl, ema_bor = predict_multigrid(
                    model, val_loader, len(query), fine_counts, device
                )
                ema.restore(model, backup)
                ema_k, ema_suite, ema_err = eval_multigrid(
                    ema_fl, ema_bor, fine_coords_list, coords[query], borough[query]
                )
                entry["val_ema_best"] = ema_suite[ema_k]
                if ema_suite[ema_k]["final"] > raw_suite[raw_k]["final"]:
                    chosen_tag, chosen_k, chosen_suite, chosen_err = (
                        "ema",
                        ema_k,
                        ema_suite,
                        ema_err,
                    )
                    chosen_fl, chosen_bor = ema_fl, ema_bor
                    chosen_is_ema = True

            entry["val_raw_best"] = raw_suite[raw_k]
            entry["chosen_weights"] = chosen_tag
            entry["best_decoder"] = chosen_k
            entry["val"] = chosen_suite
            entry["borough_breakdown"] = borough_breakdown(chosen_err, borough[query])
            bm = chosen_suite[chosen_k]
            print(
                f"[MG ep {epoch:2d}/{args.epochs} {ep_sec:.0f}s] ({chosen_tag}) "
                f"{chosen_k} final={bm['final']:.5f} mean={bm['mean_km']:.3f}km "
                f"p50={bm['p50_km']:.2f} p90={bm['p90_km']:.2f} u250={bm['under_250m']:.1%} "
                f"o5k={bm['over_5km']:.1%} f1={bm['macro_f1']:.4f} "
                f"(single0={chosen_suite['single_grid0_t0.8']['final']:.5f})",
                flush=True,
            )
            if bm["final"] > best_final:
                best_final = bm["final"]
                if chosen_k.startswith("mg_t"):
                    best_temp = float(chosen_k.split("mg_t")[1])
                if chosen_is_ema and ema is not None:
                    b2 = ema.apply_to(model)
                    best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                    ema.restore(model, b2)
                else:
                    best_state = copy.deepcopy(
                        {k: v.detach().cpu() for k, v in model.state_dict().items()}
                    )
                best_oof = {
                    "query_ids": ids[query],
                    "gallery_ids": ids[gallery],
                    "val_borough": chosen_bor.half().cpu().numpy(),
                    "best_errors_km": chosen_err,
                    **{f"fine_coords_{i}": fine_ll_np[i] for i in range(len(GRID_SEEDS))},
                    **{
                        f"val_logits_{i}": chosen_fl[i].half().cpu().numpy()
                        for i in range(len(GRID_SEEDS))
                    },
                }

        history.append(entry)
        report = {
            "spec": asdict(spec),
            "fold": args.fold,
            "epochs": args.epochs,
            "best_final": best_final,
            "best_temp": best_temp,
            "elapsed_seconds": round(time.monotonic() - t0, 1),
            "query_ids_sha256": array_sha256(ids[query]),
            "history": history,
        }
        (args.out / f"fold{args.fold}_multigrid_report.json").write_text(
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
        t_fl_acc = [
            torch.zeros((len(test_ids), c), dtype=torch.float32, device=device) for c in fine_counts
        ]
        t_bor_acc = torch.zeros((len(test_ids), len(BOROUGHS)), dtype=torch.float32, device=device)
        for zoom in (1.0, 0.92):
            tds = FourViewGeoDataset(
                args.data / "test", test_ids, None, None, spec, train=False, crop_zoom=zoom
            )
            tloader = DataLoader(
                tds,
                batch_size=spec.micro_batch * 2,
                shuffle=False,
                num_workers=args.workers,
                pin_memory=True,
            )
            fl, bor = predict_multigrid(model, tloader, len(test_ids), fine_counts, device)
            for i in range(len(fine_counts)):
                t_fl_acc[i] += fl[i] * 0.5
            t_bor_acc += bor * 0.5
        pred_b, pts = decode_multigrid(
            t_fl_acc, t_bor_acc, fine_coords_list, temp=best_temp, top_k=32
        )
        write_submission(
            args.out / f"submission_mg_{spec.name}_f{args.fold}.csv", test_ids, pred_b, *pts.T
        )
        np.savez_compressed(
            args.out / f"fold{args.fold}_test.npz",
            test_ids=test_ids,
            test_borough=t_bor_acc.half().cpu().numpy(),
            **{f"fine_coords_{i}": fine_ll_np[i] for i in range(len(GRID_SEEDS))},
            **{
                f"test_logits_{i}": t_fl_acc[i].half().cpu().numpy() for i in range(len(GRID_SEEDS))
            },
        )
        print(f"[MG TEST] wrote 2x-TTA test predictions for {len(test_ids)} rows", flush=True)


if __name__ == "__main__":
    main()
