from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path

import modal

from nycguessr_results import DIRECTIONS
from retrieval.core.datasets import PlaceDS
from retrieval.core.images import image, place_image
from retrieval.core.stores import EMBEDDINGS, INPUTS, volumes

DATA_DIR = Path("/tmp/nycguessr-place-images")
app = modal.App("nycguessr-experiment8-embeddings", image=place_image)


@dataclass(frozen=True)
class Encoder:
    repository: str
    revision: str
    weights: str
    size: int
    dim: int

    @property
    def metadata(self):
        return (self.repository, self.revision, self.weights, self.size, self.dim, DIRECTIONS)


ENCODERS = {
    "boq": Encoder(
        "amaralibey/Bag-of-Queries",
        "1a4965ea7dfd9bd0dd846adf7a0e430f68101d12",
        "dinov2_12288.pth",
        224,
        12288,
    ),
    "sela": Encoder(
        "Lu-Feng/SelaVPRplusplus",
        "56bd921cbd3d53e9c5f91d0aafff147f95fb362a",
        "SelaVPRplusplus_large.pth",
        224,
        4096,
    ),
    "image": Encoder(
        "Lu-Feng/ImAge",
        "5d5e2d8cad11fe7ba699fdbd1f6b0a3c69dade18",
        "ImAge_Merged.pth",
        322,
        6144,
    ),
    "geospot": Encoder(
        "sdan/geospot-base",
        "32f164c81d62bc880d7f8c4fc3092a0d36eac1a2",
        "model.safetensors",
        512,
        512,
    ),
}

with image.imports():
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn.functional as F
    import torchvision.transforms as transforms


def load_features(path, ids, encoder):
    stored = torch.load(path, map_location="cpu", weights_only=True)
    if stored["metadata"] != encoder.metadata or not np.array_equal(stored["ids"].numpy(), ids):
        raise ValueError(f"Encoder metadata or sample order differs in {path}")
    features = stored["features"].cuda()
    if features.shape != (len(ids), len(DIRECTIONS), encoder.dim):
        raise ValueError(f"Encoder shape differs in {path}")
    features = features.float()
    if not features.isfinite().all() or (features.norm(dim=-1) == 0).any():
        raise ValueError(f"Invalid descriptors in {path}")
    return F.normalize(features, dim=-1)


def load_sela():
    encoder = ENCODERS["sela"]
    return torch.hub.load(
        f"{encoder.repository}:{encoder.revision}",
        "SelaVPRplusplus",
        backbone="dinov2-large",
        aggregation="gem",
        hashing=False,
        rerank=False,
        trust_repo=True,
        skip_validation=True,
    ).module


def load_geospot(encoder):
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    from transformers import SiglipConfig, SiglipVisionModel

    backbone = "google/siglip2-so400m-patch16-512"
    revision = "ceea1cba8130d8271436da4828633198c176a775"
    config = SiglipConfig.from_pretrained(backbone, revision=revision)
    model = SiglipVisionModel(config.vision_config)
    projection = torch.nn.Sequential(
        torch.nn.Linear(1152, 1152),
        torch.nn.ReLU(),
        torch.nn.Linear(1152, encoder.dim),
    )
    path = hf_hub_download(encoder.repository, encoder.weights, revision=encoder.revision)
    with safe_open(path, framework="pt", device="cpu") as weights:
        for module, prefix in (
            (model.vision_model, "image_encoder.backbone."),
            (projection, "image_encoder.mlp."),
        ):
            module.load_state_dict(
                {name: weights.get_tensor(prefix + name) for name in module.state_dict()}
            )
    return model, projection.cuda().eval()


@app.function(
    volumes=volumes(read=(INPUTS,), write=(EMBEDDINGS,)),
    gpu=["A100", "L40S", "A10G"],
    cpu=8,
    memory=24576,
    timeout=50 * 60,
)
def encode(run_id: str, encoder_name: str, split: str = "train", size: int = 0) -> str:
    if not run_id.replace("-", "").isalnum() or split not in ("train", "test"):
        raise ValueError("Use an alphanumeric run ID and a train or test split")
    encoder = ENCODERS[encoder_name]
    if size:
        if encoder_name != "sela" or size not in (224, 322):
            raise ValueError("The resolution override supports Sela at 224 or 322 pixels")
        encoder = replace(encoder, size=size)
    path = EMBEDDINGS / f"{run_id}-{encoder_name}-{split}.pt"
    if path.exists():
        raise FileExistsError(path)
    DATA_DIR.mkdir(exist_ok=True)
    archive = DATA_DIR / "raw.zip"
    shutil.copy2(INPUTS / "raw.zip", archive)
    subprocess.check_call(["unzip", "-qo", str(archive), f"{split}/*", "-d", str(DATA_DIR)])
    source_csv = "train.csv" if split == "train" else "sample_submission.csv"
    frame = pd.read_csv(INPUTS / "data" / source_csv)
    ids = frame["sample_id"].to_numpy()
    torch.hub.set_dir("/tmp/place-hub")
    repo = f"{encoder.repository}:{encoder.revision}"
    projection = None
    if encoder_name == "boq":
        torch.hub.load(
            "facebookresearch/dinov2", "dinov2_vitb14", trust_repo=True, skip_validation=True
        )
        model = torch.hub.load(
            repo,
            "get_trained_boq",
            backbone_name="dinov2",
            output_dim=encoder.dim,
            trust_repo=True,
            skip_validation=True,
        )
    elif encoder_name == "sela":
        model = load_sela()
    elif encoder_name == "image":
        model = torch.hub.load(
            repo, "ImAge", training_set="Merged", trust_repo=True, skip_validation=True
        ).module
    else:
        model, projection = load_geospot(encoder)
    model = model.cuda().eval()
    mean = (0.5, 0.5, 0.5) if projection is not None else (0.485, 0.456, 0.406)
    std = (0.5, 0.5, 0.5) if projection is not None else (0.229, 0.224, 0.225)
    transform = transforms.Compose(
        [
            transforms.Resize((encoder.size, encoder.size), antialias=True),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    loader = torch.utils.data.DataLoader(
        PlaceDS(frame, DATA_DIR / split, transform),
        batch_size=8 if projection is not None else 24,
        num_workers=8,
        pin_memory=True,
    )
    print(
        f"{encoder_name} {split}: {len(ids)} samples on {torch.cuda.get_device_name()}", flush=True
    )
    vectors = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for step, (images, _) in enumerate(loader):
            value = model(images.flatten(0, 1).cuda(non_blocking=True))
            value = value[0] if encoder_name == "boq" else value
            if projection is not None:
                value = projection(value.pooler_output)
            vectors.append(F.normalize(value.float()).half().cpu())
            if step % 50 == 0:
                print(f"{encoder_name} {split}: batch {step + 1}/{len(loader)}", flush=True)
    features = torch.cat(vectors).reshape(len(ids), len(DIRECTIONS), encoder.dim)
    temp = path.with_suffix(".partial")
    torch.save({"metadata": encoder.metadata, "ids": torch.tensor(ids), "features": features}, temp)
    temp.rename(path)
    EMBEDDINGS.volume.commit()
    return str(path)
