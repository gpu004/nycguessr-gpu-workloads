from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

from geov4.common import (
    decode_bayesian_gallery,
    decode_geometric_median,
    project_km_np,
    read_train_table,
)
from geov4.vision import CAR_HOOD_CROP_FRAC, SPECS, GeoV4VisionNet
from nycguessr_results import DIRECTIONS, write_submission

TTA_CROPS: tuple[tuple[float, float, float, float], ...] = (
    (0.0, 0.0, 1.0, CAR_HOOD_CROP_FRAC),
    (0.04, 0.02, 0.96, 0.84),
    (0.0, 0.0, 1.0, 0.95),
)


class TestFourViewDataset(Dataset):
    def __init__(
        self,
        image_dir: Path,
        sample_ids: np.ndarray,
        spec,
        crop_box: tuple[float, float, float, float] = (0.0, 0.0, 1.0, CAR_HOOD_CROP_FRAC),
    ) -> None:
        self.image_dir = Path(image_dir)
        self.sample_ids = sample_ids
        self.crop_box = crop_box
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

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        sid = int(self.sample_ids[index])
        x0, y0, x1, y1 = self.crop_box
        views = []
        for direction in DIRECTIONS:
            path = self.image_dir / f"img_{sid:06d}_{direction}.jpg"
            with Image.open(path) as raw:
                img = raw.convert("RGB")
                w, h = img.size
                img = img.crop((int(w * x0), int(h * y0), int(w * x1), int(h * y1)))
                views.append(self.transform(img))
        return torch.stack(views, dim=0), index


@torch.inference_mode()
def encode_vision_split(
    model: GeoV4VisionNet,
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
    for views, indices in loader:
        views = views.to(device, non_blocking=True)
        idx = indices.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=dtype):
            out = model(views, view_drop_prob=0.0)
        probs[idx] = out["fine"].float().softmax(dim=1)
        bor[idx] = out["borough"].float().softmax(dim=1)
        offset[idx] = out["offset_km"].float()
        emb[idx] = F.normalize(out["emb"].float(), dim=-1)
    return probs, bor, offset, emb


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--oof", type=Path, required=True)
    parser.add_argument("--backbone", choices=tuple(SPECS), default="siglip2-384")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=12.0)
    parser.add_argument("--power", type=float, default=1.35)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--tta", action="store_true", default=True)
    parser.add_argument("--no-tta", dest="tta", action="store_false")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = (
        torch.bfloat16
        if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
        else torch.float16
    )
    spec = SPECS[args.backbone]
    train_ids, train_coords, _ = read_train_table(args.data / "train.csv")
    test_ids = pd.read_csv(args.data / "sample_submission.csv")["sample_id"].to_numpy(
        dtype=np.int64
    )

    with np.load(args.oof, allow_pickle=False) as oof:
        fine_coords = oof["fine_coords"]
        fine_xy = oof["fine_xy"]

    n_fine = len(fine_coords)
    state = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    n_med = int(state["head.med.weight"].shape[0])
    n_coarse = int(state["head.coarse.weight"].shape[0])
    model = GeoV4VisionNet(spec, n_fine, n_med, n_coarse).to(device)
    model.load_state_dict(state, strict=True)
    model.eval()

    crops = TTA_CROPS if args.tta else TTA_CROPS[:1]
    log_p_sum = torch.zeros((len(test_ids), n_fine), dtype=torch.float32, device=device)
    log_b_sum = torch.zeros((len(test_ids), 5), dtype=torch.float32, device=device)
    off_sum = torch.zeros((len(test_ids), 2), dtype=torch.float32, device=device)
    emb_sum = torch.zeros((len(test_ids), 512), dtype=torch.float32, device=device)
    for crop_box in crops:
        test_ds = TestFourViewDataset(args.data / "test", test_ids, spec, crop_box=crop_box)
        test_loader = DataLoader(
            test_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.workers,
            pin_memory=True,
        )
        p_c, b_c, o_c, e_c = encode_vision_split(
            model, test_loader, len(test_ids), n_fine, device, dtype
        )
        log_p_sum += p_c.clamp_min(1e-9).log()
        log_b_sum += b_c.clamp_min(1e-9).log()
        off_sum += o_c
        emb_sum += e_c
    log_p_mean = log_p_sum / len(crops)
    test_probs = (log_p_mean - log_p_mean.amax(dim=1, keepdim=True)).softmax(dim=1)
    log_b_mean = log_b_sum / len(crops)
    test_bor = (log_b_mean - log_b_mean.amax(dim=1, keepdim=True)).softmax(dim=1)
    test_off = off_sum / len(crops)
    test_emb = F.normalize(emb_sum / len(crops), dim=-1)

    train_ds = TestFourViewDataset(args.data / "train", train_ids, spec)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
    )
    _, _, _, gallery_emb = encode_vision_split(
        model, train_loader, len(train_ids), n_fine, device, dtype
    )

    train_xy = torch.as_tensor(project_km_np(train_coords), device=device)
    fine_xy_t = torch.as_tensor(fine_xy, dtype=torch.float32, device=device)
    gallery_fine = torch.empty(len(train_ids), dtype=torch.long, device=device)
    for start in range(0, len(train_ids), 512):
        end = min(start + 512, len(train_ids))
        d = torch.linalg.vector_norm(train_xy[start:end, None, :] - fine_xy_t[None, :, :], dim=-1)
        gallery_fine[start:end] = d.argmin(dim=1)

    fine_coords_t = torch.as_tensor(fine_coords, dtype=torch.float64, device=device)
    gal_coords_t = torch.as_tensor(train_coords, dtype=torch.float64, device=device)
    pred_b = test_bor.argmax(dim=1).cpu().numpy()

    pts_gmed = decode_geometric_median(test_probs, fine_coords_t, power=args.power, top_k=64)
    pts_bayes = decode_bayesian_gallery(
        test_probs,
        test_emb,
        gallery_emb,
        gallery_fine,
        gal_coords_t,
        alpha=args.alpha,
        beta=args.beta,
        top_k=32,
    )

    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out / "test_posteriors.npz",
        test_ids=test_ids,
        fine_coords=fine_coords,
        fine_xy=fine_xy,
        test_probs=test_probs.half().cpu().numpy(),
        test_borough=test_bor.half().cpu().numpy(),
        test_offset_km=test_off.cpu().numpy(),
        test_emb=test_emb.half().cpu().numpy(),
        gallery_emb=gallery_emb.half().cpu().numpy(),
        gallery_fine=gallery_fine.cpu().numpy(),
    )
    write_submission(args.out / "submission_gmed.csv", test_ids, pred_b, *pts_gmed.T)
    write_submission(args.out / "submission_bayes.csv", test_ids, pred_b, *pts_bayes.T)
    summary = {
        "backbone": args.backbone,
        "test_rows": len(test_ids),
        "train_gallery_rows": len(train_ids),
        "alpha": args.alpha,
        "beta": args.beta,
        "power": args.power,
    }
    (args.out / "infer_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
