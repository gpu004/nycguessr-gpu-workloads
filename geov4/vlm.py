from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from geov4.common import (
    GeoV4Head,
    array_sha256,
    borough_breakdown,
    build_hierarchy,
    decode_bayesian_gallery,
    decode_geometric_median,
    evaluate_suite,
    geov4_loss,
    grouped_split,
    project_km_np,
    read_train_table,
)
from nycguessr_results import DIRECTIONS, write_submission

DEFAULT_MODEL_REPO = "Qwen/Qwen2.5-VL-7B-Instruct"
CAR_HOOD_CROP_FRAC = 0.875

PROMPT_INTRO = (
    "You are an expert New York City geolocator. Examine all four 90-degree Street View "
    "compass views from one NYC location (read street signs, storefronts, architecture, "
    "skyline direction, and road layout)."
)
PROMPT_OUTRO = "Identify the exact NYC neighborhood, borough, and GPS coordinates:"


def compute_dtype() -> torch.dtype:
    return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 32, alpha: float = 64.0, dropout: float = 0.05):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.scaling = alpha / r
        self.drop = nn.Dropout(dropout)
        self.lora_a = nn.Parameter(torch.empty((r, base.in_features), dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.zeros((base.out_features, r), dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        x_f = self.drop(x).to(self.lora_a.dtype)
        delta = F.linear(F.linear(x_f, self.lora_a), self.lora_b) * self.scaling
        return base_out + delta.to(base_out.dtype)


def inject_lora(
    module: nn.Module,
    target_suffixes: tuple[str, ...],
    *,
    r: int = 32,
    alpha: float = 64.0,
    min_block_idx: int = 0,
    block_prefix: str = "",
) -> int:
    replaced = 0
    for full_name, child in list(module.named_modules()):
        if not isinstance(child, nn.Linear):
            continue
        if not any(full_name.endswith("." + s) or full_name == s for s in target_suffixes):
            continue
        if block_prefix and block_prefix in full_name:
            after = full_name.split(block_prefix, 1)[1]
            idx_str = after.split(".", 1)[0]
            if idx_str.isdigit() and int(idx_str) < min_block_idx:
                continue
        parent_name, _, attr = full_name.rpartition(".")
        parent = module.get_submodule(parent_name) if parent_name else module
        setattr(parent, attr, LoRALinear(child, r=r, alpha=alpha))
        replaced += 1
    return replaced


class FourViewVLMDataset(Dataset):
    def __init__(
        self,
        image_dir: Path,
        sample_ids: np.ndarray,
        xy: np.ndarray | None,
        borough: np.ndarray | None,
        *,
        view_w: int,
        view_h: int,
        train: bool,
    ) -> None:
        self.image_dir = Path(image_dir)
        self.sample_ids = sample_ids
        self.xy = None if xy is None else xy.astype(np.float32)
        self.borough = None if borough is None else borough.astype(np.int64)
        self.view_w = view_w
        self.view_h = view_h
        self.train = train

    def __len__(self) -> int:
        return len(self.sample_ids)

    def _augment_pil(self, img: Image.Image) -> Image.Image:
        from PIL import ImageEnhance

        w, h = img.size
        scale = float(np.random.uniform(0.84, 1.0))
        nw, nh = max(64, int(w * scale)), max(64, int(h * scale))
        left = int(np.random.randint(0, max(1, w - nw + 1)))
        top = int(np.random.randint(0, max(1, h - nh + 1)))
        img = img.crop((left, top, left + nw, top + nh))
        img = img.resize((self.view_w, self.view_h), Image.Resampling.BICUBIC)
        img = ImageEnhance.Brightness(img).enhance(float(np.random.uniform(0.85, 1.15)))
        img = ImageEnhance.Contrast(img).enhance(float(np.random.uniform(0.85, 1.15)))
        img = ImageEnhance.Color(img).enhance(float(np.random.uniform(0.85, 1.15)))
        return img

    def __getitem__(self, index: int) -> tuple[list[Image.Image], np.ndarray, int, int]:
        sid = int(self.sample_ids[index])
        images: list[Image.Image] = []
        for direction in DIRECTIONS:
            path = self.image_dir / f"img_{sid:06d}_{direction}.jpg"
            with Image.open(path) as raw:
                img = raw.convert("RGB")
                w, h = img.size
                img = img.crop((0, 0, w, int(h * CAR_HOOD_CROP_FRAC)))
                if self.train:
                    img = self._augment_pil(img)
                else:
                    img = img.resize((self.view_w, self.view_h), Image.Resampling.BICUBIC)
                images.append(img)
        xy = np.zeros(2, dtype=np.float32) if self.xy is None else self.xy[index]
        bor = 0 if self.borough is None else int(self.borough[index])
        return images, xy, bor, index


class VLMCollator:
    def __init__(self, processor) -> None:
        self.processor = processor
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": PROMPT_INTRO + "\nNorth:"},
                    {"type": "image"},
                    {"type": "text", "text": "\nEast:"},
                    {"type": "image"},
                    {"type": "text", "text": "\nSouth:"},
                    {"type": "image"},
                    {"type": "text", "text": "\nWest:"},
                    {"type": "image"},
                    {"type": "text", "text": "\n" + PROMPT_OUTRO},
                ],
            }
        ]
        self.prompt = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    def __call__(self, batch):
        flat_images = []
        texts = []
        xys = []
        boroughs = []
        indices = []
        for imgs, xy, bor, idx in batch:
            flat_images.extend(imgs)
            texts.append(self.prompt)
            xys.append(xy)
            boroughs.append(bor)
            indices.append(idx)
        inputs = self.processor(
            text=texts,
            images=flat_images,
            padding=True,
            return_tensors="pt",
        )
        return (
            inputs,
            torch.tensor(np.asarray(xys), dtype=torch.float32),
            torch.tensor(boroughs, dtype=torch.long),
            torch.tensor(indices, dtype=torch.long),
        )


class GeoV4VLMNet(nn.Module):
    def __init__(
        self,
        model_repo: str,
        n_fine: int,
        n_med: int,
        n_coarse: int,
        *,
        dtype: torch.dtype,
        lora_r: int = 32,
        lora_alpha: float = 64.0,
        vis_lora_blocks: int = 12,
    ) -> None:
        super().__init__()
        from transformers import AutoModelForImageTextToText

        full = AutoModelForImageTextToText.from_pretrained(
            model_repo,
            dtype=dtype,
            attn_implementation="sdpa",
        )
        full.config.use_cache = False
        if hasattr(full, "enable_input_require_grads"):
            full.enable_input_require_grads()
        self.vlm = full.model
        del full
        for p in self.vlm.parameters():
            p.requires_grad_(False)

        if hasattr(self.vlm, "language_model") and hasattr(
            self.vlm.language_model, "gradient_checkpointing_enable"
        ):
            self.vlm.language_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        elif hasattr(self.vlm, "gradient_checkpointing_enable"):
            self.vlm.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )

        llm_target = (
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        )
        n_llm = inject_lora(self.vlm, llm_target, r=lora_r, alpha=lora_alpha)
        n_vis = 0
        if hasattr(self.vlm, "visual"):
            if hasattr(self.vlm.visual, "merger"):
                n_vis += inject_lora(self.vlm.visual.merger, ("0", "2"), r=16, alpha=32.0)
            if vis_lora_blocks > 0 and hasattr(self.vlm.visual, "blocks"):
                total_vis = len(self.vlm.visual.blocks)
                min_idx = max(0, total_vis - vis_lora_blocks)
                n_vis += inject_lora(
                    self.vlm.visual,
                    ("qkv", "proj"),
                    r=16,
                    alpha=32.0,
                    min_block_idx=min_idx,
                    block_prefix="blocks.",
                )

        hidden = int(self.vlm.config.text_config.hidden_size)
        self.image_token_id = int(self.vlm.config.image_token_id)
        self.combine = nn.Sequential(
            nn.LayerNorm(hidden * 2),
            nn.Linear(hidden * 2, 1024),
            nn.GELU(),
        )
        self.head = GeoV4Head(1024, n_fine, n_med, n_coarse)
        self.lora_summary = {"llm_lora_layers": n_llm, "vis_lora_layers": n_vis}

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        out = self.vlm(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            use_cache=False,
        )
        hidden = out.last_hidden_state.float()
        last_pos = attention_mask.long().sum(dim=1) - 1
        h_last = hidden[torch.arange(len(hidden), device=hidden.device), last_pos]
        vis_mask = (input_ids == self.image_token_id).float()
        vis_denom = vis_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        h_vis = (hidden * vis_mask[:, :, None]).sum(dim=1) / vis_denom
        fused = self.combine(torch.cat((h_last, h_vis), dim=1))
        return self.head(fused)


@torch.inference_mode()
def predict_vlm(
    model: GeoV4VLMNet,
    loader: DataLoader,
    total_rows: int,
    n_fine: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    model.eval()
    probs = torch.zeros((total_rows, n_fine), dtype=torch.float32, device=device)
    bor = torch.zeros((total_rows, 5), dtype=torch.float32, device=device)
    offset = torch.zeros((total_rows, 2), dtype=torch.float32, device=device)
    emb = torch.zeros((total_rows, 512), dtype=torch.float32, device=device)
    seen = torch.zeros(total_rows, dtype=torch.float32, device=device)
    for inputs, _, _, indices in loader:
        inputs = {k: v.to(device, non_blocking=True) for k, v in inputs.items()}
        idx = indices.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=dtype):
            out = model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                pixel_values=inputs["pixel_values"],
                image_grid_thw=inputs["image_grid_thw"],
            )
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
    parser.add_argument("--model-repo", default=DEFAULT_MODEL_REPO)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--micro-batch", type=int, default=4)
    parser.add_argument("--eval-batch", type=int, default=8)
    parser.add_argument("--view-w", type=int, default=448)
    parser.add_argument("--view-h", type=int, default=392)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--vis-lora-blocks", type=int, default=12)
    parser.add_argument("--lora-lr", type=float, default=1.5e-4)
    parser.add_argument("--head-lr", type=float, default=5e-4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--predict-test", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rank, world, local_rank, device = setup_distributed()
    is_main = rank == 0
    dtype = compute_dtype()
    use_scaler = dtype == torch.float16
    torch.manual_seed(args.seed + args.fold + rank)
    np.random.seed(args.seed + args.fold + rank)
    torch.set_float32_matmul_precision("high")

    ids, coords, borough = read_train_table(args.data / "train.csv")
    gallery, query = grouped_split(ids, coords, borough, args.fold)
    xy_all = project_km_np(coords)
    if args.smoke:
        gallery = gallery[:64]
        query = query[:32]
        args.epochs = 1
        args.batch_size = 8
    hierarchy = build_hierarchy(xy_all[gallery], coords[gallery], seed=args.seed).to(device)

    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(args.model_repo)
    collator = VLMCollator(processor)

    raw_model = GeoV4VLMNet(
        args.model_repo,
        len(hierarchy.fine_xy),
        len(hierarchy.med_xy),
        len(hierarchy.coarse_xy),
        dtype=dtype,
        lora_r=args.lora_r,
        lora_alpha=float(args.lora_r * 2),
        vis_lora_blocks=args.vis_lora_blocks,
    ).to(device)

    trainable_count = sum(p.numel() for p in raw_model.parameters() if p.requires_grad)
    if is_main:
        args.out.mkdir(parents=True, exist_ok=True)
        print(
            f"[GeoV4-VLM] model={args.model_repo} dtype={dtype} fold={args.fold} world={world} "
            f"view={args.view_w}x{args.view_h} train={len(gallery)} val={len(query)} "
            f"trainable={trainable_count:,} lora={raw_model.lora_summary} "
            f"query_sha256={array_sha256(ids[query])[:16]}",
            flush=True,
        )

    train_ds = FourViewVLMDataset(
        args.data / "train",
        ids[gallery],
        xy_all[gallery],
        borough[gallery],
        view_w=args.view_w,
        view_h=args.view_h,
        train=True,
    )
    val_ds = FourViewVLMDataset(
        args.data / "train",
        ids[query],
        xy_all[query],
        borough[query],
        view_w=args.view_w,
        view_h=args.view_h,
        train=False,
    )
    gal_ds = FourViewVLMDataset(
        args.data / "train",
        ids[gallery],
        xy_all[gallery],
        borough[gallery],
        view_w=args.view_w,
        view_h=args.view_h,
        train=False,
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
        DistributedSampler(gal_ds, num_replicas=world, rank=rank, shuffle=False, drop_last=False)
        if world > 1
        else None
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.micro_batch,
        sampler=train_sampler,
        shuffle=(train_sampler is None),
        num_workers=args.workers,
        collate_fn=collator,
        pin_memory=True,
        persistent_workers=args.workers > 0,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.eval_batch,
        sampler=val_sampler,
        shuffle=False,
        num_workers=args.workers,
        collate_fn=collator,
        pin_memory=True,
    )
    gal_loader = DataLoader(
        gal_ds,
        batch_size=args.eval_batch,
        sampler=gal_sampler,
        shuffle=False,
        num_workers=args.workers,
        collate_fn=collator,
        pin_memory=True,
    )

    head_ids = {id(p) for p in raw_model.combine.parameters()} | {
        id(p) for p in raw_model.head.parameters()
    }
    head_params = [p for p in raw_model.parameters() if p.requires_grad and id(p) in head_ids]
    lora_params = [p for p in raw_model.parameters() if p.requires_grad and id(p) not in head_ids]
    optimizer = torch.optim.AdamW(
        [
            {"params": head_params, "lr": args.head_lr, "weight_decay": 0.05},
            {"params": lora_params, "lr": args.lora_lr, "weight_decay": 0.01},
        ],
        betas=(0.9, 0.999),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    grad_accum = max(1, args.batch_size // (args.micro_batch * world))
    steps_per_epoch = max(1, len(train_loader) // grad_accum)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = min(120, max(5, steps_per_epoch // 3))

    def lr_fn(step: int) -> float:
        warm = min(1.0, (step + 1) / warmup_steps)
        cos = 0.5 * (1.0 + math.cos(math.pi * min(step, total_steps) / max(1, total_steps)))
        return warm * max(0.05, cos)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_fn)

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

    best_final = -1.0
    best_epoch = 0
    best_decoder_name = "gmed_p1.35"
    best_val_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    history: list[dict] = []
    global_step = 0
    t0 = time.monotonic()
    use_metric_train = args.micro_batch * world >= 4

    for epoch in range(1, args.epochs + 1):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        ddp_model.train()
        ep_start = time.monotonic()
        running: list[dict[str, float]] = []
        optimizer.zero_grad(set_to_none=True)

        for micro_idx, (inputs, xy_b, bor_b, _) in enumerate(train_loader):
            inputs = {k: v.to(device, non_blocking=True) for k, v in inputs.items()}
            xy_b = xy_b.to(device, non_blocking=True)
            bor_b = bor_b.to(device, non_blocking=True)
            sync_step = (micro_idx + 1) % grad_accum == 0
            ctx = (
                ddp_model.no_sync()
                if (world > 1 and not sync_step and isinstance(ddp_model, DistributedDataParallel))
                else torch.enable_grad()
            )
            with ctx:
                with torch.autocast("cuda", dtype=dtype):
                    out = ddp_model(
                        input_ids=inputs["input_ids"],
                        attention_mask=inputs["attention_mask"],
                        pixel_values=inputs["pixel_values"],
                        image_grid_thw=inputs["image_grid_thw"],
                    )
                loss, parts = geov4_loss(
                    out, xy_b, bor_b, hierarchy, use_metric=(use_metric_train and sync_step)
                )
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
                global_step += 1
                if is_main and global_step % 25 == 0:
                    recent = running[-25 * grad_accum :]
                    avg_tot = float(np.mean([r["total"] for r in recent]))
                    avg_eh = float(np.mean([r["eh_km"] for r in recent]))
                    avg_co = float(np.mean([r["coord_km"] for r in recent]))
                    print(
                        f"ep {epoch}/{args.epochs} step {global_step}/{total_steps} "
                        f"loss={avg_tot:.3f} eh={avg_eh:.2f}km coord={avg_co:.2f}km "
                        f"vram={torch.cuda.max_memory_allocated() / 1e9:.1f}GB "
                        f"elapsed={time.monotonic() - ep_start:.0f}s",
                        flush=True,
                    )

        ep_sec = time.monotonic() - ep_start
        val_probs, val_bor, val_off, val_emb = predict_vlm(
            raw_model, val_loader, len(val_ds), len(hierarchy.fine_xy), device, dtype
        )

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
            ep_entry = {
                "epoch": epoch,
                "seconds": round(ep_sec, 1),
                "loss": float(np.mean([r["total"] for r in running])),
                "train_eh_km": float(np.mean([r["eh_km"] for r in running])),
                "train_coord_km": float(np.mean([r["coord_km"] for r in running])),
                "val": suite,
                "best_decoder": best_key,
                "best_final": suite[best_key]["final"],
                "best_mean_km": suite[best_key]["mean_km"],
                "borough_breakdown": borough_breakdown(errs[best_key], borough[query]),
            }
            history.append(ep_entry)
            print(
                f"[VLM VAL ep {epoch}] best={best_key} final={suite[best_key]['final']:.5f} "
                f"mean_km={suite[best_key]['mean_km']:.3f} p90={suite[best_key]['p90_km']:.2f} "
                f"over5={suite[best_key]['over_5km'] * 100:.1f}% "
                f"f1={suite[best_key]['macro_f1']:.4f}",
                flush=True,
            )
            if suite[best_key]["final"] > best_final:
                best_final = suite[best_key]["final"]
                best_epoch = epoch
                best_decoder_name = best_key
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
                trainable_names = {n for n, p in raw_model.named_parameters() if p.requires_grad}
                trainable_state = {
                    k: v.detach().cpu()
                    for k, v in raw_model.state_dict().items()
                    if k in trainable_names
                }
                torch.save(trainable_state, args.out / f"fold{args.fold}_lora_best.pt")

            report = {
                "model": args.model_repo,
                "dtype": str(dtype),
                "fold": args.fold,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "world_size": world,
                "view_size": [args.view_w, args.view_h],
                "lora_summary": raw_model.lora_summary,
                "trainable_parameters": trainable_count,
                "smoke": args.smoke,
                "elapsed_seconds": round(time.monotonic() - t0, 1),
                "query_ids_sha256": array_sha256(ids[query]),
                "best_epoch": best_epoch,
                "best_final": best_final,
                "best_decoder": best_decoder_name,
                "history": history,
            }
            (args.out / f"fold{args.fold}_report.json").write_text(
                json.dumps(report, indent=2) + "\n"
            )

    best_ckpt = args.out / f"fold{args.fold}_lora_best.pt"
    if best_ckpt.exists():
        state = torch.load(best_ckpt, map_location=device, weights_only=True)
        raw_model.load_state_dict(state, strict=False)

    _, _, _, gal_emb = predict_vlm(
        raw_model, gal_loader, len(gal_ds), len(hierarchy.fine_xy), device, dtype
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
        best_decoder_name = best_key
        print(
            f"[VLM BEST+GALLERY ep {best_epoch}] best={best_key} "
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
            "model": args.model_repo,
            "dtype": str(dtype),
            "fold": args.fold,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "world_size": world,
            "view_size": [args.view_w, args.view_h],
            "lora_summary": raw_model.lora_summary,
            "trainable_parameters": trainable_count,
            "smoke": args.smoke,
            "elapsed_seconds": round(time.monotonic() - t0, 1),
            "query_ids_sha256": array_sha256(ids[query]),
            "best_epoch": best_epoch,
            "best_final": best_final,
            "best_decoder": best_decoder_name,
            "best_with_gallery": suite,
            "best_borough_breakdown": borough_breakdown(errs[best_key], borough[query]),
            "history": history,
        }
        (args.out / f"fold{args.fold}_report.json").write_text(json.dumps(report, indent=2) + "\n")

    if args.predict_test and not args.smoke:
        test_ids = pd.read_csv(args.data / "sample_submission.csv")["sample_id"].to_numpy(
            dtype=np.int64
        )
        test_ds = FourViewVLMDataset(
            args.data / "test",
            test_ids,
            None,
            None,
            view_w=args.view_w,
            view_h=args.view_h,
            train=False,
        )
        test_sampler = (
            DistributedSampler(
                test_ds, num_replicas=world, rank=rank, shuffle=False, drop_last=False
            )
            if world > 1
            else None
        )
        test_loader = DataLoader(
            test_ds,
            batch_size=args.eval_batch,
            sampler=test_sampler,
            shuffle=False,
            num_workers=args.workers,
            collate_fn=collator,
            pin_memory=True,
        )
        test_probs, test_bor, test_off, test_emb = predict_vlm(
            raw_model, test_loader, len(test_ds), len(hierarchy.fine_xy), device, dtype
        )
        if is_main:
            pred_b = test_bor.argmax(dim=1).cpu().numpy()
            pts_gmed = decode_geometric_median(
                test_probs, hierarchy.fine_coords, power=1.35, top_k=64
            )
            write_submission(
                args.out / f"submission_vlm_f{args.fold}_gmed.csv", test_ids, pred_b, *pts_gmed.T
            )
            if gal_emb is not None:
                gal_coords_t = torch.as_tensor(coords[gallery], dtype=torch.float64, device=device)
                pts_bayes = decode_bayesian_gallery(
                    test_probs,
                    test_emb,
                    gal_emb,
                    hierarchy.gallery_fine,
                    gal_coords_t,
                    alpha=1.0,
                    beta=12.0,
                    top_k=32,
                )
                write_submission(
                    args.out / f"submission_vlm_f{args.fold}_bayes.csv",
                    test_ids,
                    pred_b,
                    *pts_bayes.T,
                )
            np.savez_compressed(
                args.out / f"fold{args.fold}_test.npz",
                test_ids=test_ids,
                fine_coords=hierarchy.fine_coords.cpu().numpy(),
                fine_xy=hierarchy.fine_xy.cpu().numpy(),
                test_probs=test_probs.half().cpu().numpy(),
                test_borough=test_bor.half().cpu().numpy(),
                test_offset_km=test_off.cpu().numpy(),
                test_emb=test_emb.half().cpu().numpy(),
            )
            print(f"[VLM TEST] saved test posteriors and CSVs for {len(test_ids)} rows", flush=True)

    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
