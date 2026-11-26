from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import modal

from retrieval.core.stores import GEOV4, INPUTS, volumes

geov4_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("unzip")
    .pip_install(
        "torch==2.6.0",
        "torchvision==0.21.0",
        "transformers>=4.51.0",
        "accelerate>=1.5.0",
        "scikit-learn==1.9.1",
        "pandas>=2.2.0",
        "numpy>=2.0.0",
        "pillow>=11.0.0",
        "huggingface_hub>=0.29.0",
    )
    .add_local_python_source("nycguessr_results", "geov4", "retrieval")
)

app = modal.App("nycguessr-geov4-modal", image=geov4_image)
MOUNTS = volumes(read=(INPUTS,), write=(GEOV4,))


def _extract_data_local() -> Path:
    dest = Path("/tmp/nyc_data")
    if (dest / "train.csv").exists() and (dest / "train").is_dir():
        return dest
    dest.mkdir(parents=True, exist_ok=True)
    archive = Path("/tmp/raw.zip")
    shutil.copyfile(INPUTS / "raw.zip", archive)
    subprocess.run(["unzip", "-qo", str(archive), "-d", str(dest)], check=True)
    archive.unlink(missing_ok=True)
    return dest


@app.function(
    volumes=MOUNTS,
    gpu="H100",
    cpu=8,
    memory=65536,
    timeout=8 * 60 * 60,
)
def run_vlm(
    run_id: str,
    fold: int = 0,
    epochs: int = 4,
    model_repo: str = "Qwen/Qwen2.5-VL-7B-Instruct",
    view_w: int = 448,
    view_h: int = 392,
    micro_batch: int = 4,
    eval_batch: int = 8,
    lora_r: int = 32,
    vis_lora_blocks: int = 12,
    predict_test: bool = True,
    smoke: bool = False,
) -> str:
    out = GEOV4.run(run_id)
    out.mkdir(parents=True, exist_ok=True)
    data = _extract_data_local()
    cmd = [
        sys.executable,
        "-m",
        "geov4.vlm",
        "--data",
        str(data),
        "--out",
        str(out),
        "--model-repo",
        model_repo,
        "--fold",
        str(fold),
        "--epochs",
        str(epochs),
        "--micro-batch",
        str(micro_batch),
        "--eval-batch",
        str(eval_batch),
        "--view-w",
        str(view_w),
        "--view-h",
        str(view_h),
        "--lora-r",
        str(lora_r),
        "--vis-lora-blocks",
        str(vis_lora_blocks),
        "--workers",
        "6",
    ]
    if predict_test:
        cmd.append("--predict-test")
    if smoke:
        cmd.append("--smoke")
    subprocess.run(cmd, check=True)
    GEOV4.volume.commit()
    return str(out)


@app.function(
    volumes=MOUNTS,
    gpu="H100",
    cpu=8,
    memory=65536,
    timeout=6 * 60 * 60,
)
def run_vision(
    run_id: str,
    backbone: str = "siglip2-512",
    fold: int = 0,
    epochs: int = 12,
    probe_epochs: int = 1,
    eval_every: int = 2,
    micro_batch: int = 8,
    workers: int = 6,
    n_fine: int = 2048,
    bank_weight: float = 0.0,
    predict_test: bool = True,
    smoke: bool = False,
) -> str:
    out = GEOV4.run(run_id)
    out.mkdir(parents=True, exist_ok=True)
    data = _extract_data_local()
    cmd = [
        sys.executable,
        "-m",
        "geov4.vision",
        "--data",
        str(data),
        "--out",
        str(out),
        "--backbone",
        backbone,
        "--fold",
        str(fold),
        "--epochs",
        str(epochs),
        "--probe-epochs",
        str(probe_epochs),
        "--eval-every",
        str(eval_every),
        "--micro-batch",
        str(micro_batch),
        "--workers",
        str(workers),
        "--n-fine",
        str(n_fine),
        "--bank-weight",
        str(bank_weight),
    ]
    if smoke:
        cmd.append("--smoke")
    subprocess.run(cmd, check=True)
    if predict_test and not smoke:
        infer_cmd = [
            sys.executable,
            "-m",
            "geov4.infer",
            "--data",
            str(data),
            "--ckpt",
            str(out / f"fold{fold}_best.pt"),
            "--oof",
            str(out / f"fold{fold}_oof.npz"),
            "--backbone",
            backbone,
            "--out",
            str(out / "test_infer"),
            "--batch-size",
            str(max(8, micro_batch * 2)),
            "--workers",
            str(workers),
        ]
        subprocess.run(infer_cmd, check=True)
    GEOV4.volume.commit()
    return str(out)


@app.function(
    volumes=MOUNTS,
    gpu="H100",
    cpu=8,
    memory=65536,
    timeout=60 * 60,
)
def run_infer(
    run_id: str,
    backbone: str,
    fold: int = 0,
    batch_size: int = 16,
    workers: int = 6,
) -> str:
    out = GEOV4.run(run_id)
    data = _extract_data_local()
    infer_cmd = [
        sys.executable,
        "-m",
        "geov4.infer",
        "--data",
        str(data),
        "--ckpt",
        str(out / f"fold{fold}_best.pt"),
        "--oof",
        str(out / f"fold{fold}_oof.npz"),
        "--backbone",
        backbone,
        "--out",
        str(out / "test_infer"),
        "--batch-size",
        str(batch_size),
        "--workers",
        str(workers),
    ]
    subprocess.run(infer_cmd, check=True)
    GEOV4.volume.commit()
    return str(out / "test_infer")


@app.function(
    volumes=MOUNTS,
    gpu="H100",
    cpu=4,
    memory=32768,
    timeout=30 * 60,
)
def run_lattice_eval(
    out_name: str,
    run_ids: str,
    names: str,
    weights: str = "",
    fold: int = 0,
) -> str:
    data = INPUTS / "data"
    oofs = [str(GEOV4.run(r.strip()) / f"fold{fold}_oof.npz") for r in run_ids.split(",")]
    name_list = [n.strip() for n in names.split(",")]
    out = GEOV4.run("ensembles") / f"{out_name}.json"
    cmd = [
        sys.executable,
        "-m",
        "geov4.lattice",
        "eval",
        "--data",
        str(data),
        "--oofs",
        *oofs,
        "--names",
        *name_list,
        "--out",
        str(out),
    ]
    if weights.strip():
        cmd.extend(["--weights", *[w.strip() for w in weights.split(",")]])
    subprocess.run(cmd, check=True)
    GEOV4.volume.commit()
    return str(out)


@app.function(
    volumes=MOUNTS,
    gpu="H100",
    cpu=4,
    memory=32768,
    timeout=30 * 60,
)
def run_lattice_test(
    out_name: str,
    test_paths: str,
    weights: str = "",
    beta: float = 0.0,
    gamma: float = 0.0,
    power: float = 1.35,
    density_correct: bool = True,
) -> str:
    data = INPUTS / "data"
    paths = [str(GEOV4.root / p.strip().lstrip("/")) for p in test_paths.split(",")]
    out = GEOV4.run("submissions") / f"{out_name}.csv"
    cmd = [
        sys.executable,
        "-m",
        "geov4.lattice",
        "test",
        "--data",
        str(data),
        "--tests",
        *paths,
        "--beta",
        str(beta),
        "--gamma",
        str(gamma),
        "--power",
        str(power),
        "--out",
        str(out),
    ]
    if not density_correct:
        cmd.append("--no-density-correct")
    if weights.strip():
        cmd.extend(["--weights", *[w.strip() for w in weights.split(",")]])
    subprocess.run(cmd, check=True)
    GEOV4.volume.commit()
    return str(out)
