from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import modal

from retrieval.core.stores import FASTLAB, INPUTS, volumes

fastlab_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("unzip")
    .pip_install(
        "torch==2.6.0",
        "torchvision==0.21.0",
        "transformers>=4.51.0",
        "accelerate>=1.5.0",
        "timm>=1.0.15",
        "scikit-learn==1.9.1",
        "pandas>=2.2.0",
        "numpy>=2.0.0",
        "pillow>=11.0.0",
        "huggingface_hub>=0.29.0",
    )
    .add_local_python_source("nycguessr_results", "fastlab", "retrieval")
)

app = modal.App("nycguessr-fastlab", image=fastlab_image)
MOUNTS = volumes(read=(INPUTS,), write=(FASTLAB,))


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
    timeout=45 * 60,
)
def run_vlm_zeroshot(
    run_id: str,
    per_borough: int = 30,
    view_w: int = 448,
    view_h: int = 392,
) -> str:
    out = FASTLAB.run(run_id)
    out.mkdir(parents=True, exist_ok=True)
    data = _extract_data_local()
    cmd = [
        sys.executable,
        "-m",
        "fastlab.vlm_zeroshot",
        "--data",
        str(data),
        "--out",
        str(out),
        "--per-borough",
        str(per_borough),
        "--view-w",
        str(view_w),
        "--view-h",
        str(view_h),
    ]
    subprocess.run(cmd, check=True)
    FASTLAB.volume.commit()
    return str(out)


@app.function(
    volumes=MOUNTS,
    gpu="H100",
    cpu=10,
    memory=65536,
    timeout=2 * 60 * 60,
)
def run_retrieval(
    run_id: str,
    backbone: str = "dinov2-392",
    fold: int = 0,
    proxy_frac: float = 0.35,
    epochs: int = 8,
    pairs_per_batch: int = 16,
    xbm_size: int = 4096,
    geo_weight: float = 0.5,
    predict_test: bool = False,
) -> str:
    out = FASTLAB.run(run_id)
    out.mkdir(parents=True, exist_ok=True)
    data = _extract_data_local()
    cmd = [
        sys.executable,
        "-m",
        "fastlab.retrieval_xbm",
        "--data",
        str(data),
        "--out",
        str(out),
        "--backbone",
        backbone,
        "--fold",
        str(fold),
        "--proxy-frac",
        str(proxy_frac),
        "--epochs",
        str(epochs),
        "--pairs-per-batch",
        str(pairs_per_batch),
        "--xbm-size",
        str(xbm_size),
        "--geo-weight",
        str(geo_weight),
        "--workers",
        "8",
    ]
    if predict_test:
        cmd.append("--predict-test")
    subprocess.run(cmd, check=True)
    FASTLAB.volume.commit()
    return str(out)


@app.function(
    volumes=MOUNTS,
    gpu="H100",
    cpu=10,
    memory=65536,
    timeout=45 * 60,
)
def run_tier0(
    run_id: str,
    backbones: str = "convnext-384,eva02-448",
    fold: int = 0,
) -> str:
    out = FASTLAB.run(run_id)
    out.mkdir(parents=True, exist_ok=True)
    data = _extract_data_local()
    cmd = [
        sys.executable,
        "-m",
        "fastlab.tier0_ablate",
        "--data",
        str(data),
        "--out",
        str(out),
        "--backbones",
        backbones,
        "--fold",
        str(fold),
    ]
    subprocess.run(cmd, check=True)
    FASTLAB.volume.commit()
    return str(out)


@app.function(
    volumes=MOUNTS,
    gpu="H100",
    cpu=10,
    memory=65536,
    timeout=2 * 60 * 60,
)
def run_multigrid(
    run_id: str,
    backbone: str = "convnext-384",
    fold: int = 0,
    epochs: int = 14,
    n_cells: int = 1024,
    predict_test: bool = True,
) -> str:
    out = FASTLAB.run(run_id)
    out.mkdir(parents=True, exist_ok=True)
    data = _extract_data_local()
    cmd = [
        sys.executable,
        "-m",
        "fastlab.multigrid_geocell",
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
        "--n-cells",
        str(n_cells),
        "--workers",
        "8",
    ]
    if predict_test:
        cmd.append("--predict-test")
    subprocess.run(cmd, check=True)
    FASTLAB.volume.commit()
    return str(out)
