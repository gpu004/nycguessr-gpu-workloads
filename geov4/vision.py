from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from torchvision.transforms import v2

from geov4.common import (
    GeoV4Head,
    array_sha256,
    borough_breakdown,
    build_hierarchy,
    evaluate_suite,
    geov4_loss,
    grouped_split,
    pairwise_km_direct,
    project_km_np,
    read_train_table,
)
from nycguessr_results import DIRECTIONS

CAR_HOOD_CROP_FRAC = 0.875


@dataclass(frozen=True)
class VisionSpec:
    name: str
    repo: str
    kind: str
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
    micro_batch: int


SPECS: dict[str, VisionSpec] = {
    "siglip2-384": VisionSpec(
        name="siglip2-384",
        repo="google/siglip2-so400m-patch16-384",
        kind="siglip",
        size=384,
        width=1152,
        depth=27,
        patch=16,
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
        unfreeze_blocks=20,
        backbone_lr=4e-5,
        head_lr=6e-4,
        layer_decay=0.90,
        micro_batch=2,
    ),
    "siglip2-512": VisionSpec(
        name="siglip2-512",
        repo="google/siglip2-so400m-patch16-512",
        kind="siglip",
        size=512,
        width=1152,
        depth=27,
        patch=16,
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
        unfreeze_blocks=24,
        backbone_lr=7e-5,
        head_lr=6e-4,
        layer_decay=0.92,
        micro_batch=8,
    ),
    "dinov2-392": VisionSpec(
        name="dinov2-392",
        repo="facebook/dinov2-with-registers-large",
        kind="dinov2",
        size=392,
        width=1024,
        depth=24,
        patch=14,
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        unfreeze_blocks=18,
        backbone_lr=2.5e-5,
        head_lr=5e-4,
        layer_decay=0.90,
        micro_batch=2,
    ),
    "dinov2-518": VisionSpec(
        name="dinov2-518",
        repo="facebook/dinov2-with-registers-large",
        kind="dinov2",
        size=518,
        width=1024,
        depth=24,
        patch=14,
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        unfreeze_blocks=24,
        backbone_lr=3e-5,
        head_lr=5e-4,
        layer_decay=0.92,
        micro_batch=8,
    ),
    "dinov2-giant-392": VisionSpec(
        name="dinov2-giant-392",
        repo="facebook/dinov2-with-registers-giant",
        kind="dinov2",
        size=392,
        width=1536,
        depth=40,
        patch=14,
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        unfreeze_blocks=28,
        backbone_lr=2e-5,
        head_lr=5e-4,
        layer_decay=0.92,
        micro_batch=8,
    ),
    "convnext-large-384": VisionSpec(
        name="convnext-large-384",
        repo="facebook/convnext-large-384-22k-1k",
        kind="convnext",
        size=384,
        width=1536,
        depth=4,
        patch=32,
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        unfreeze_blocks=4,
        backbone_lr=6e-5,
        head_lr=6e-4,
        layer_decay=0.75,
        micro_batch=16,
    ),
}


class FourViewDataset(Dataset):
    def __init__(
        self,
        image_dir: Path,
        sample_ids: np.ndarray,
        xy: np.ndarray,
        borough: np.ndarray,
        spec: VisionSpec,
        *,
        train: bool,
    ) -> None:
        self.image_dir = Path(image_dir)
        self.sample_ids = sample_ids
        self.xy = xy.astype(np.float32)
        self.borough = borough.astype(np.int64)
        self.spec = spec
        self.train = train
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
                img = img.crop((0, 0, w, int(h * CAR_HOOD_CROP_FRAC)))
                views.append(self.transform(img))
        stacked = torch.stack(views, dim=0)
        return (
            stacked,
            torch.from_numpy(self.xy[index]),
            torch.tensor(self.borough[index], dtype=torch.long),
            index,
        )


class PerceiverBlock(nn.Module):
    def __init__(self, dim: int, heads: int = 8, dropout: float = 0.1) -> None:
        super().__init__()
        self.q_norm = nn.LayerNorm(dim)
        self.kv_norm = nn.LayerNorm(dim)
        self.cross = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.self_norm = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        queries: torch.Tensor,
        tokens: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q = self.q_norm(queries)
        kv = self.kv_norm(tokens)
        attn_out, _ = self.cross(q, kv, kv, key_padding_mask=key_padding_mask, need_weights=False)
        queries = queries + attn_out
        sq = self.self_norm(queries)
        self_out, _ = self.self_attn(sq, sq, sq, need_weights=False)
        queries = queries + self_out
        queries = queries + self.ffn(self.ffn_norm(queries))
        return queries


class GeoV4VisionNet(nn.Module):
    def __init__(
        self,
        spec: VisionSpec,
        n_fine: int,
        n_med: int,
        n_coarse: int,
        fusion_dim: int = 512,
        num_latents: int = 16,
    ) -> None:
        super().__init__()
        self.spec = spec
        self.backbone = self._load_backbone(spec)
        grid = spec.size // spec.patch
        self.grid = grid
        self.patch_proj = nn.Sequential(
            nn.LayerNorm(spec.width),
            nn.Linear(spec.width, fusion_dim),
        )
        self.view_proj = nn.Sequential(
            nn.LayerNorm(spec.width),
            nn.Linear(spec.width, 128),
            nn.GELU(),
        )
        self.dir_emb = nn.Parameter(torch.randn(1, 4, 1, 1, fusion_dim) * 0.02)
        self.row_emb = nn.Parameter(torch.randn(1, 1, grid, 1, fusion_dim) * 0.02)
        self.col_emb = nn.Parameter(torch.randn(1, 1, 1, grid, fusion_dim) * 0.02)
        self.latents = nn.Parameter(torch.randn(1, num_latents, fusion_dim) * 0.02)
        self.perceiver = nn.ModuleList([PerceiverBlock(fusion_dim, heads=8) for _ in range(2)])
        self.head = GeoV4Head(fusion_dim + 4 * 128, n_fine, n_med, n_coarse)

    @staticmethod
    def _load_backbone(spec: VisionSpec) -> nn.Module:
        from transformers import AutoModel, SiglipVisionModel

        if spec.kind == "siglip":
            model = SiglipVisionModel.from_pretrained(spec.repo, attn_implementation="sdpa")
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            return model
        if spec.kind == "convnext":
            return AutoModel.from_pretrained(spec.repo)
        model = AutoModel.from_pretrained(spec.repo, attn_implementation="sdpa")
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        return model

    def _siglip_trunk(self) -> nn.Module:
        return getattr(self.backbone, "vision_model", self.backbone)

    def encoder_layers(self) -> list[nn.Module]:
        if self.spec.kind == "siglip":
            return list(self._siglip_trunk().encoder.layers)
        if self.spec.kind == "convnext":
            return list(self.backbone.encoder.stages)
        return list(self.backbone.encoder.layer)

    def final_norms(self) -> list[nn.Parameter]:
        if self.spec.kind == "siglip":
            trunk = self._siglip_trunk()
            params = list(trunk.post_layernorm.parameters())
            if hasattr(trunk, "head") and trunk.head is not None:
                params.extend(trunk.head.parameters())
            return params
        return list(self.backbone.layernorm.parameters())

    def set_backbone_trainable(self, unfreeze_blocks: int) -> None:
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        if unfreeze_blocks <= 0:
            return
        for p in self.final_norms():
            p.requires_grad_(True)
        layers = self.encoder_layers()
        for layer in layers[max(0, len(layers) - unfreeze_blocks) :]:
            for p in layer.parameters():
                p.requires_grad_(True)

    def parameter_groups(self) -> list[dict]:
        backbone_ids = {id(p) for p in self.backbone.parameters()}
        head_params = [p for p in self.parameters() if id(p) not in backbone_ids]
        groups: list[dict] = [
            {"params": head_params, "lr": self.spec.head_lr, "weight_decay": 0.05}
        ]
        layers = self.encoder_layers()
        n_layers = len(layers)
        norm_params = self.final_norms()
        if norm_params:
            groups.append(
                {"params": norm_params, "lr": self.spec.backbone_lr, "weight_decay": 0.01}
            )
        for offset in range(min(self.spec.unfreeze_blocks, n_layers)):
            layer = layers[n_layers - 1 - offset]
            lr = self.spec.backbone_lr * (self.spec.layer_decay**offset)
            groups.append({"params": list(layer.parameters()), "lr": lr, "weight_decay": 0.01})
        return groups

    def extract_tokens(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.spec.kind == "siglip":
            out = self.backbone(pixel_values=images)
            patches = out.last_hidden_state
            pooled = out.pooler_output if out.pooler_output is not None else patches.mean(dim=1)
            return pooled, patches
        if self.spec.kind == "convnext":
            out = self.backbone(pixel_values=images)
            fmap = out.last_hidden_state
            patches = fmap.flatten(2).transpose(1, 2)
            pooled = out.pooler_output if out.pooler_output is not None else patches.mean(dim=1)
            return pooled, patches
        out = self.backbone(pixel_values=images)
        seq = out.last_hidden_state
        n_patches = self.grid * self.grid
        pooled = seq[:, 0]
        patches = seq[:, -n_patches:]
        return pooled, patches

    def forward(
        self,
        views: torch.Tensor,
        *,
        view_drop_prob: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        bsz, n_views, c, h, w = views.shape
        flat = views.reshape(bsz * n_views, c, h, w)
        pooled, patches = self.extract_tokens(flat)
        patches = self.patch_proj(patches).reshape(bsz, n_views, self.grid, self.grid, -1)
        patches = patches + self.dir_emb + self.row_emb + self.col_emb

        key_mask = None
        view_mask = torch.ones((bsz, n_views), device=views.device, dtype=torch.bool)
        if self.training and view_drop_prob > 0.0:
            keep = torch.rand((bsz, n_views), device=views.device) >= view_drop_prob
            all_dropped = ~keep.any(dim=1)
            if all_dropped.any():
                keep[
                    all_dropped,
                    torch.randint(n_views, (int(all_dropped.sum()),), device=views.device),
                ] = True
            view_mask = keep
            key_mask = (
                (~keep)[:, :, None].expand(bsz, n_views, self.grid * self.grid).reshape(bsz, -1)
            )

        tokens = patches.reshape(bsz, n_views * self.grid * self.grid, -1)
        q = self.latents.expand(bsz, -1, -1)
        for block in self.perceiver:
            q = block(q, tokens, key_padding_mask=key_mask)
        fused_perceiver = q.mean(dim=1)

        v_feat = self.view_proj(pooled).reshape(bsz, n_views, -1)
        v_feat = v_feat * view_mask[:, :, None].to(v_feat.dtype)
        combined = torch.cat((fused_perceiver, v_feat.reshape(bsz, -1)), dim=1)
        return self.head(combined)


class GalleryMemoryBank:
    def __init__(
        self,
        gallery_xy: np.ndarray,
        dim: int,
        device: torch.device,
        *,
        tau: float = 0.07,
        sigma_km: float = 0.25,
        momentum: float = 0.5,
    ) -> None:
        self.n = len(gallery_xy)
        self.xy = torch.as_tensor(gallery_xy, dtype=torch.float32, device=device)
        self.bank = torch.zeros((self.n, dim), dtype=torch.float32, device=device)
        self.ready = torch.zeros(self.n, dtype=torch.bool, device=device)
        self.tau = tau
        self.sigma_km = sigma_km
        self.momentum = momentum

    def loss_and_update(
        self, emb: torch.Tensor, xy_b: torch.Tensor, idx_b: torch.Tensor
    ) -> torch.Tensor:
        emb_f = F.normalize(emb.float(), dim=-1)
        if int(self.ready.sum().item()) >= 64:
            sim = (emb_f @ self.bank.T) / self.tau
            mask = (~self.ready)[None, :].expand(len(idx_b), -1).clone()
            mask.scatter_(1, idx_b[:, None], True)
            d_km = pairwise_km_direct(xy_b.float(), self.xy)
            q = F.softmax((-d_km / self.sigma_km).masked_fill(mask, -1e9), dim=1)
            loss = -(q * F.log_softmax(sim.masked_fill(mask, -1e9), dim=1)).sum(dim=1).mean()
        else:
            loss = emb_f.new_zeros(())
        with torch.no_grad():
            det = emb_f.detach()
            already = self.ready[idx_b]
            updated = torch.where(
                already[:, None],
                F.normalize(self.momentum * self.bank[idx_b] + (1.0 - self.momentum) * det, dim=-1),
                det,
            )
            self.bank[idx_b] = updated
            self.ready[idx_b] = True
        return loss


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.997) -> None:
        self.decay = decay
        self.shadow: dict[str, torch.Tensor] = {
            k: v.detach().float().clone() for k, v in model.named_parameters() if v.requires_grad
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for k, v in model.named_parameters():
            if not v.requires_grad:
                continue
            if k not in self.shadow:
                self.shadow[k] = v.detach().float().clone()
            else:
                self.shadow[k].mul_(self.decay).add_(v.detach().float(), alpha=1.0 - self.decay)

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
def predict_split(
    model: nn.Module,
    loader: DataLoader,
    total_rows: int,
    n_fine: int,
    device: torch.device,
    dtype: torch.dtype = torch.float16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    model.eval()
    probs = torch.zeros((total_rows, n_fine), dtype=torch.float32, device=device)
    bor = torch.zeros((total_rows, 5), dtype=torch.float32, device=device)
    offset = torch.zeros((total_rows, 2), dtype=torch.float32, device=device)
    emb = torch.zeros((total_rows, 512), dtype=torch.float32, device=device)
    seen = torch.zeros(total_rows, dtype=torch.float32, device=device)
    for views, _, _, indices in loader:
        views = views.to(device, non_blocking=True)
        idx = indices.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=dtype):
            out = model(views, view_drop_prob=0.0)
        probs[idx] = out["fine"].float().softmax(dim=1)
        bor[idx] = out["borough"].float().softmax(dim=1)
        offset[idx] = out["offset_km"].float()
        emb[idx] = out["emb"].float()
        seen[idx] = 1.0
    if dist.is_available() and dist.is_initialized():
        for t in (probs, bor, offset, emb, seen):
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
    denom = seen.clamp_min(1.0)[:, None]
    probs /= denom
    bor /= denom
    offset /= denom
    emb = F.normalize(emb / denom, dim=-1)
    return probs, bor, offset, emb


def setup_distributed() -> tuple[int, int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        return rank, world, local_rank, torch.device("cuda", local_rank)
    return 0, 1, 0, torch.device("cuda", 0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--backbone", choices=tuple(SPECS), default="siglip2-384")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--probe-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-every", type=int, default=3)
    parser.add_argument("--eval-gallery-final", action="store_true", default=True)
    parser.add_argument("--micro-batch", type=int, default=0)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--n-fine", type=int, default=2048)
    parser.add_argument("--bank-weight", type=float, default=0.0)
    parser.add_argument("--bank-tau", type=float, default=0.07)
    parser.add_argument("--bank-sigma-km", type=float, default=0.25)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rank, world, local_rank, device = setup_distributed()
    is_main = rank == 0
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    use_scaler = dtype == torch.float16
    torch.manual_seed(args.seed + args.fold + rank)
    np.random.seed(args.seed + args.fold + rank)
    torch.set_float32_matmul_precision("high")

    spec = SPECS[args.backbone]
    micro_batch = args.micro_batch if args.micro_batch > 0 else spec.micro_batch
    ids, coords, borough = read_train_table(args.data / "train.csv")
    gallery, query = grouped_split(ids, coords, borough, args.fold)
    xy_all = project_km_np(coords)
    if args.smoke:
        gallery = gallery[:128]
        query = query[:64]
        args.epochs = 2
        args.eval_every = 1
    n_med = max(64, args.n_fine // 4)
    n_coarse = max(32, args.n_fine // 16)
    hierarchy = build_hierarchy(
        xy_all[gallery],
        coords[gallery],
        n_coarse=n_coarse,
        n_med=n_med,
        n_fine=args.n_fine,
        seed=args.seed,
    ).to(device)

    if is_main:
        args.out.mkdir(parents=True, exist_ok=True)
        print(
            f"[GeoV4-Vision] backbone={spec.name} fold={args.fold} world={world} "
            f"train={len(gallery)} val={len(query)} fine_cells={len(hierarchy.fine_xy)} "
            f"query_sha256={array_sha256(ids[query])[:16]}",
            flush=True,
        )

    train_ds = FourViewDataset(
        args.data / "train", ids[gallery], xy_all[gallery], borough[gallery], spec, train=True
    )
    val_ds = FourViewDataset(
        args.data / "train", ids[query], xy_all[query], borough[query], spec, train=False
    )
    gal_eval_ds = FourViewDataset(
        args.data / "train", ids[gallery], xy_all[gallery], borough[gallery], spec, train=False
    )

    train_sampler = (
        DistributedSampler(train_ds, num_replicas=world, rank=rank, shuffle=True, drop_last=True)
        if world > 1
        else None
    )
    val_sampler = (
        DistributedSampler(val_ds, num_replicas=world, rank=rank, shuffle=False, drop_last=False)
        if world > 1
        else None
    )
    gal_sampler = (
        DistributedSampler(
            gal_eval_ds, num_replicas=world, rank=rank, shuffle=False, drop_last=False
        )
        if world > 1
        else None
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=micro_batch,
        sampler=train_sampler,
        shuffle=(train_sampler is None),
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=micro_batch * 2,
        sampler=val_sampler,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
    )
    gal_loader = DataLoader(
        gal_eval_ds,
        batch_size=micro_batch * 2,
        sampler=gal_sampler,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
    )

    raw_model = GeoV4VisionNet(
        spec,
        len(hierarchy.fine_xy),
        len(hierarchy.med_xy),
        len(hierarchy.coarse_xy),
    ).to(device)
    raw_model.set_backbone_trainable(spec.unfreeze_blocks)
    groups = raw_model.parameter_groups()
    optimizer = torch.optim.AdamW(groups, betas=(0.9, 0.999))
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    grad_accum = max(1, args.batch_size // (micro_batch * world))
    steps_per_epoch = max(1, len(train_loader) // grad_accum)
    total_steps = steps_per_epoch * args.epochs
    probe_steps = steps_per_epoch * args.probe_epochs
    warmup_steps = min(150, max(10, steps_per_epoch // 2))

    def make_lr_lambda(start_step: int):
        def lr_fn(step: int) -> float:
            if step < start_step:
                return 0.0
            rel = step - start_step
            dur = max(1, total_steps - start_step)
            warm = min(1.0, (rel + 1) / warmup_steps)
            cos = 0.5 * (1.0 + math.cos(math.pi * min(rel, dur) / dur))
            return warm * max(0.02, cos)

        return lr_fn

    lambdas = [make_lr_lambda(0)] + [make_lr_lambda(probe_steps)] * (len(groups) - 1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambdas)

    ddp_model: nn.Module = (
        DistributedDataParallel(
            raw_model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=False,
        )
        if world > 1
        else raw_model
    )
    ema = ModelEMA(raw_model, decay=0.997)
    bank = (
        GalleryMemoryBank(
            xy_all[gallery],
            dim=512,
            device=device,
            tau=args.bank_tau,
            sigma_km=args.bank_sigma_km,
        )
        if args.bank_weight > 0.0
        else None
    )
    best_final = -1.0
    best_epoch = 0
    best_val_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    history: list[dict] = []
    global_step = 0
    t0 = time.monotonic()

    for epoch in range(1, args.epochs + 1):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        ddp_model.train()
        ep_start = time.monotonic()
        running: list[dict[str, float]] = []
        optimizer.zero_grad(set_to_none=True)

        for micro_idx, (views, xy_b, bor_b, idx_b) in enumerate(train_loader):
            views = views.to(device, non_blocking=True)
            xy_b = xy_b.to(device, non_blocking=True)
            bor_b = bor_b.to(device, non_blocking=True)
            idx_b = idx_b.to(device, non_blocking=True)
            sync_step = (micro_idx + 1) % grad_accum == 0
            ctx = (
                ddp_model.no_sync()
                if (world > 1 and not sync_step and isinstance(ddp_model, DistributedDataParallel))
                else torch.enable_grad()
            )
            with ctx:
                with torch.autocast("cuda", dtype=dtype):
                    out = ddp_model(views, view_drop_prob=0.10)
                loss, parts = geov4_loss(out, xy_b, bor_b, hierarchy, use_metric=sync_step)
                if bank is not None:
                    b_loss = bank.loss_and_update(out["emb"], xy_b, idx_b)
                    loss = loss + args.bank_weight * b_loss
                    parts["bank"] = float(b_loss.detach().item())
                scaled_loss = loss / grad_accum
                scaler.scale(scaled_loss).backward()
            running.append(parts)

            if sync_step:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in raw_model.parameters() if p.requires_grad], 1.0
                )
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                if epoch > args.probe_epochs:
                    ema.update(raw_model)
                global_step += 1
                if is_main and global_step % 50 == 0:
                    recent = running[-50 * grad_accum :]
                    avg_tot = float(np.mean([r["total"] for r in recent]))
                    avg_eh = float(np.mean([r["eh_km"] for r in recent]))
                    avg_co = float(np.mean([r["coord_km"] for r in recent]))
                    print(
                        f"ep {epoch}/{args.epochs} step {global_step}/{total_steps} "
                        f"loss={avg_tot:.3f} eh={avg_eh:.2f}km coord={avg_co:.2f}km "
                        f"elapsed={time.monotonic() - ep_start:.0f}s",
                        flush=True,
                    )

        ep_sec = time.monotonic() - ep_start
        ep_entry: dict = {
            "epoch": epoch,
            "seconds": round(ep_sec, 1),
            "loss": float(np.mean([r["total"] for r in running])),
            "train_eh_km": float(np.mean([r["eh_km"] for r in running])),
            "train_coord_km": float(np.mean([r["coord_km"] for r in running])),
        }

        should_eval = epoch == 1 or epoch == args.epochs or epoch % args.eval_every == 0
        if should_eval:
            use_ema = epoch > args.probe_epochs + 1
            backup = ema.apply_to(raw_model) if use_ema else None
            val_probs, val_bor, val_off, val_emb = predict_split(
                raw_model, val_loader, len(val_ds), len(hierarchy.fine_xy), device, dtype
            )
            if backup is not None:
                ema.restore(raw_model, backup)

            if is_main:
                suite, errs = evaluate_suite(
                    val_probs,
                    val_bor,
                    val_off,
                    val_emb,
                    coords[query],
                    borough[query],
                    hierarchy,
                )
                best_key = max(suite, key=lambda k: suite[k]["final"])
                ep_entry["val"] = suite
                ep_entry["best_decoder"] = best_key
                ep_entry["best_final"] = suite[best_key]["final"]
                ep_entry["best_mean_km"] = suite[best_key]["mean_km"]
                ep_entry["borough_breakdown"] = borough_breakdown(errs[best_key], borough[query])
                print(
                    f"[VAL ep {epoch}] best={best_key} final={suite[best_key]['final']:.5f} "
                    f"mean_km={suite[best_key]['mean_km']:.3f} p90={suite[best_key]['p90_km']:.2f} "
                    f"over5={suite[best_key]['over_5km'] * 100:.1f}% "
                    f"f1={suite[best_key]['macro_f1']:.4f}",
                    flush=True,
                )
                if suite[best_key]["final"] > best_final:
                    best_final = suite[best_key]["final"]
                    best_epoch = epoch
                    best_val_tensors = (
                        val_probs.detach().clone(),
                        val_bor.detach().clone(),
                        val_off.detach().clone(),
                        val_emb.detach().clone(),
                    )
                    np.savez_compressed(
                        args.out / f"fold{args.fold}_oof.npz",
                        query_ids=ids[query],
                        gallery_ids=ids[gallery],
                        fine_coords=hierarchy.fine_coords.cpu().numpy(),
                        fine_xy=hierarchy.fine_xy.cpu().numpy(),
                        gallery_fine=hierarchy.gallery_fine.cpu().numpy(),
                        val_probs=val_probs.half().cpu().numpy(),
                        val_borough=val_bor.half().cpu().numpy(),
                        val_offset_km=val_off.cpu().numpy(),
                        val_emb=val_emb.half().cpu().numpy(),
                        best_errors_km=errs[best_key],
                    )
                    backup2 = ema.apply_to(raw_model) if use_ema else None
                    torch.save(
                        copy.deepcopy(raw_model.state_dict()),
                        args.out / f"fold{args.fold}_best.pt",
                    )
                    if backup2 is not None:
                        ema.restore(raw_model, backup2)

        if is_main:
            history.append(ep_entry)
            report = {
                "spec": asdict(spec),
                "fold": args.fold,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "world_size": world,
                "smoke": args.smoke,
                "elapsed_seconds": round(time.monotonic() - t0, 1),
                "query_ids_sha256": array_sha256(ids[query]),
                "best_epoch": best_epoch,
                "best_final": best_final,
                "history": history,
            }
            (args.out / f"fold{args.fold}_report.json").write_text(
                json.dumps(report, indent=2) + "\n"
            )

    best_ckpt = args.out / f"fold{args.fold}_best.pt"
    if args.eval_gallery_final and best_ckpt.exists():
        state = torch.load(best_ckpt, map_location=device, weights_only=True)
        raw_model.load_state_dict(state, strict=True)
        _, _, _, gal_emb = predict_split(
            raw_model, gal_loader, len(gal_eval_ds), len(hierarchy.fine_xy), device, dtype
        )
        if is_main and best_val_tensors is not None:
            val_probs, val_bor, val_off, val_emb = best_val_tensors
            suite, errs = evaluate_suite(
                val_probs,
                val_bor,
                val_off,
                val_emb,
                coords[query],
                borough[query],
                hierarchy,
                gallery_emb=gal_emb,
                gallery_coords=coords[gallery],
            )
            best_key = max(suite, key=lambda k: suite[k]["final"])
            best_final = max(best_final, suite[best_key]["final"])
            print(
                f"[BEST+GALLERY ep {best_epoch}] best={best_key} "
                f"final={suite[best_key]['final']:.5f} mean_km={suite[best_key]['mean_km']:.3f} "
                f"p90={suite[best_key]['p90_km']:.2f} f1={suite[best_key]['macro_f1']:.4f}",
                flush=True,
            )
            np.savez_compressed(
                args.out / f"fold{args.fold}_oof.npz",
                query_ids=ids[query],
                gallery_ids=ids[gallery],
                fine_coords=hierarchy.fine_coords.cpu().numpy(),
                fine_xy=hierarchy.fine_xy.cpu().numpy(),
                gallery_fine=hierarchy.gallery_fine.cpu().numpy(),
                val_probs=val_probs.half().cpu().numpy(),
                val_borough=val_bor.half().cpu().numpy(),
                val_offset_km=val_off.cpu().numpy(),
                val_emb=val_emb.half().cpu().numpy(),
                gallery_emb=gal_emb.half().cpu().numpy(),
                best_errors_km=errs[best_key],
            )
            report = {
                "spec": asdict(spec),
                "fold": args.fold,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "world_size": world,
                "smoke": args.smoke,
                "elapsed_seconds": round(time.monotonic() - t0, 1),
                "query_ids_sha256": array_sha256(ids[query]),
                "best_epoch": best_epoch,
                "best_final": best_final,
                "best_decoder": best_key,
                "best_with_gallery": suite,
                "best_borough_breakdown": borough_breakdown(errs[best_key], borough[query]),
                "history": history,
            }
            (args.out / f"fold{args.fold}_report.json").write_text(
                json.dumps(report, indent=2) + "\n"
            )

    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
