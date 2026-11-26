from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from fastlab.common import (
    CAR_HOOD_CROP_FRAC,
    borough_breakdown,
    grouped_split,
    read_train_table,
    score_predictions,
)
from nycguessr_results import BOROUGH_TO_IDX, BOROUGHS, DIRECTIONS, haversine_km

SYSTEM_PROMPT = (
    "You are an expert New York City Street View geolocator. Examine the four 90-degree "
    "compass views (North, East, South, West) from one NYC location. Read every visible "
    "street sign, avenue number, bus route, storefront, subway entrance, bridge, skyline "
    "direction, and architectural clue. Output ONLY a single JSON object with keys: "
    f'"borough" (one of {", ".join(BOROUGHS)}), '
    '"neighborhood" (short string), "lat" (float), "lon" (float).'
)

LAT_RE = re.compile(r'"lat"\s*:\s*(-?\d+(?:\.\d+)?)')
LON_RE = re.compile(r'"lon"\s*:\s*(-?\d+(?:\.\d+)?)')
BOR_RE = re.compile(r'"borough"\s*:\s*"([^"]+)"', re.IGNORECASE)
PARSE_ERRORS = (json.JSONDecodeError, KeyError, TypeError, ValueError)


def parse_vlm_json(text: str) -> tuple[int, float, float, bool]:
    bor_idx = 3
    lat, lon = 40.728, -73.860
    parsed_ok = False
    try:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            obj = json.loads(text[start : end + 1])
            b_raw = str(obj.get("borough", "")).strip()
            for name in BOROUGHS:
                if name.lower() in b_raw.lower():
                    bor_idx = BOROUGH_TO_IDX[name]
                    break
            lat_v = float(obj["lat"])
            lon_v = float(obj["lon"])
            if 40.45 <= lat_v <= 40.95 and -74.30 <= lon_v <= -73.65:
                lat, lon = lat_v, lon_v
                parsed_ok = True
                return bor_idx, lat, lon, parsed_ok
    except PARSE_ERRORS:
        pass
    bm = BOR_RE.search(text)
    if bm:
        for name in BOROUGHS:
            if name.lower() in bm.group(1).lower():
                bor_idx = BOROUGH_TO_IDX[name]
                break
    lm = LAT_RE.search(text)
    nm = LON_RE.search(text)
    if lm and nm:
        lat_v, lon_v = float(lm.group(1)), float(nm.group(1))
        if 40.45 <= lat_v <= 40.95 and -74.30 <= lon_v <= -73.65:
            lat, lon = lat_v, lon_v
            parsed_ok = True
    return bor_idx, lat, lon, parsed_ok


def stratified_subset(query_idx: np.ndarray, borough: np.ndarray, per_borough: int) -> np.ndarray:
    rng = np.random.default_rng(42)
    chosen = []
    for b_idx in range(len(BOROUGHS)):
        rows = query_idx[borough[query_idx] == b_idx]
        take = min(per_borough, len(rows))
        chosen.append(rng.choice(rows, size=take, replace=False))
    return np.concatenate(chosen)


def load_views(image_dir: Path, sid: int, view_w: int, view_h: int) -> list[Image.Image]:
    imgs = []
    for direction in DIRECTIONS:
        path = image_dir / f"img_{sid:06d}_{direction}.jpg"
        with Image.open(path) as raw:
            img = raw.convert("RGB")
            w, h = img.size
            img = img.crop((0, 0, w, int(h * CAR_HOOD_CROP_FRAC)))
            imgs.append(img.resize((view_w, view_h), Image.Resampling.BICUBIC))
    return imgs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model-repo", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--per-borough", type=int, default=30)
    parser.add_argument("--view-w", type=int, default=448)
    parser.add_argument("--view-h", type=int, default=392)
    parser.add_argument("--batch-size", type=int, default=6)
    args = parser.parse_args()

    from transformers import AutoModelForImageTextToText, AutoProcessor

    t0 = time.monotonic()
    ids, coords, borough = read_train_table(args.data / "train.csv")
    _, query = grouped_split(ids, coords, borough, args.fold)
    subset = stratified_subset(query, borough, args.per_borough)

    processor = AutoProcessor.from_pretrained(args.model_repo)
    processor.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_repo,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="cuda",
    )
    model.eval()

    messages = [
        {
            "role": "system",
            "content": [{"type": "text", "text": SYSTEM_PROMPT}],
        },
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "North:"},
                {"type": "image"},
                {"type": "text", "text": "\nEast:"},
                {"type": "image"},
                {"type": "text", "text": "\nSouth:"},
                {"type": "image"},
                {"type": "text", "text": "\nWest:"},
                {"type": "image"},
                {"type": "text", "text": "\nReturn JSON only."},
            ],
        },
    ]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    pred_b = np.zeros(len(subset), dtype=np.int64)
    pred_coords = np.zeros((len(subset), 2), dtype=np.float64)
    parsed_flags = []
    samples = []

    for start in range(0, len(subset), args.batch_size):
        end = min(start + args.batch_size, len(subset))
        batch_rows = subset[start:end]
        flat_images = []
        for row in batch_rows:
            flat_images.extend(
                load_views(args.data / "train", int(ids[row]), args.view_w, args.view_h)
            )
        inputs = processor(
            text=[prompt] * len(batch_rows),
            images=flat_images,
            padding=True,
            return_tensors="pt",
        ).to("cuda")
        with torch.inference_mode():
            gen = model.generate(**inputs, max_new_tokens=96, do_sample=False)
        prompt_len = inputs["input_ids"].shape[1]
        decoded = processor.batch_decode(gen[:, prompt_len:], skip_special_tokens=True)
        for offset, (row, text) in enumerate(zip(batch_rows, decoded, strict=True)):
            b_idx, lat, lon, ok = parse_vlm_json(text)
            pred_b[start + offset] = b_idx
            pred_coords[start + offset] = (lat, lon)
            parsed_flags.append(ok)
            err = float(haversine_km(coords[row, 0], coords[row, 1], lat, lon))
            samples.append(
                {
                    "sample_id": int(ids[row]),
                    "true_borough": BOROUGHS[int(borough[row])],
                    "pred_borough": BOROUGHS[b_idx],
                    "err_km": round(err, 3),
                    "parsed": ok,
                    "raw": text.strip()[:220],
                }
            )
        if (start // args.batch_size) % 5 == 0 or end == len(subset):
            print(
                f"[VLM-ZS] {end}/{len(subset)} elapsed={time.monotonic() - t0:.1f}s "
                f"parsed={sum(parsed_flags)}/{len(parsed_flags)}",
                flush=True,
            )

    true_coords = coords[subset]
    true_borough = borough[subset]
    metrics = score_predictions(pred_b, pred_coords, true_coords, true_borough)
    errors = haversine_km(
        true_coords[:, 0], true_coords[:, 1], pred_coords[:, 0], pred_coords[:, 1]
    )
    report = {
        "model": args.model_repo,
        "fold": args.fold,
        "n_queries": len(subset),
        "parsed_rate": float(np.mean(parsed_flags)),
        "elapsed_seconds": round(time.monotonic() - t0, 1),
        "metrics": metrics,
        "borough_breakdown": borough_breakdown(errors, true_borough),
        "sample_outputs": samples[:20],
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "vlm_zeroshot_report.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(
        args.out / "vlm_zeroshot_preds.npz",
        query_ids=ids[subset],
        pred_borough=pred_b,
        pred_coords=pred_coords,
        errors_km=errors,
    )
    print(
        f"[VLM-ZS DONE] final={metrics['final']:.5f} mean_km={metrics['mean_km']:.3f} "
        f"p50={metrics['p50_km']:.2f} p90={metrics['p90_km']:.2f} "
        f"u250={metrics['under_250m']:.1%} o5k={metrics['over_5km']:.1%} "
        f"f1={metrics['macro_f1']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
