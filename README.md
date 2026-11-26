# NYCGuessr GPU Workloads

Representative PyTorch training, LoRA fine-tuning, and batch embedding extraction scripts I run on cloud GPUs (primarily for a street-level visual geolocation task: ~80k Street View JPEGs, 4 compass views per location).

> Note: Dataset files and trained weights are not included; these scripts show the exact models, training loops, batching, and container/GPU specs used in practice.

## Workload & Hardware Profile

| Dimension | Typical Usage |
| --- | --- |
| **Workload type** | PyTorch 2.6 computer vision & VLM fine-tuning (`bf16`/`fp16` AMP), contrastive metric learning, and batch feature extraction |
| **Dataset scale** | ~11.9k train locations (47.5k JPEGs) + ~7.9k test locations (31.6k JPEGs), 4× high-res compass views per sample |
| **GPU shape** | Mostly **single-GPU** (1× H100 80GB, A100, L40S, or A10G) or **2× GPU DDP** (2× T4). No multi-node InfiniBand needed |
| **VRAM sweet spot** | **40–80 GB** (16 GB forces micro-batch 2 on 4-view 384–518px ViT-Large; 80 GB fits 7B VLM LoRA & high-res ViTs comfortably) |
| **Host CPU / RAM / IO** | **8–10 vCPUs, 64 GB RAM**, fast local NVMe scratch (unzipping ~80k JPEGs + `DataLoader` workers) and persistent storage for multi-GB tensor caches |
| **Run pattern** | Bursty, ephemeral batch jobs (**15 min – 6 hours** each), often 2–5 folds/ablations in parallel; not 24/7 inference serving |

## Scripts Included

### 1. End-to-End 4-View Vision Backbone Fine-Tuning (`geov4/`)
- **[`geov4/vision.py`](geov4/vision.py)** — End-to-end 4-view ViT fine-tuning for `facebook/dinov2-with-registers-large` (392px / 518px) and `google/siglip2-so400m-patch16-{384,512}`. Uses cross-view attention pooling, hierarchical geocell + expected-Haversine + metric loss, layer-wise LR decay, `bf16`/`fp16` AMP, and single-GPU or 2×GPU `DistributedDataParallel`.
- **[`geov4/infer.py`](geov4/infer.py)** — Batched 3-crop test-time augmentation (TTA) inference and embedding extraction for checkpoints trained with `geov4/vision.py`.
- **[`geov4/vlm.py`](geov4/vlm.py)** — 4-view LoRA fine-tuning (`r=32`) of `Qwen/Qwen2.5-VL-7B-Instruct` on `448×392` images in `bf16` (1× H100 80GB, micro-batch 4, gradient accumulation).
- **[`geov4/modal_runner.py`](geov4/modal_runner.py)** — Modal container and GPU definitions (`gpu="H100"`, `cpu=8`, `memory=65536`, timeouts up to 6–8h, PyTorch 2.6 image, persistent volumes).
- **[`geov4/common.py`](geov4/common.py)** — Shared hierarchical geocell head, losses, coordinate projections, and geometric-median decoders.

### 2. Multi-Backbone Geocell, Contrastive Retrieval & VLM Eval (`fastlab/`)
- **[`fastlab/multigrid_geocell.py`](fastlab/multigrid_geocell.py)** — Multi-grid Voronoi geocell fine-tuning across diverse backbones: `convnext_large_mlp` (384px), `dinov2-with-registers-large` (392px), and `eva02_large_patch14_448` (448px).
- **[`fastlab/retrieval_xbm.py`](fastlab/retrieval_xbm.py)** — Contrastive place-recognition fine-tuning on `DINOv2-Large` (392px / 518px) with PK location-pair sampling and Cross-Batch Memory (XBM, queue size 4096).
- **[`fastlab/vlm_zeroshot.py`](fastlab/vlm_zeroshot.py)** — Zero-shot 4-view `Qwen2.5-VL-7B-Instruct` inference benchmark.
- **[`fastlab/modal_app.py`](fastlab/modal_app.py)** — Modal GPU job wrappers (`gpu="H100"`, `cpu=8-10`, `memory=65536`, 45m–2h timeouts).
- **[`fastlab/common.py`](fastlab/common.py)** — Shared CSLS retrieval scoring, splits, and evaluation utilities.

### 3. Multi-Backbone Feature Extraction (`retrieval/`)
- **[`retrieval/encoders.py`](retrieval/encoders.py)** — Batched frozen feature extraction across visual place-recognition backbones (`BoQ` / `dinov2_12288`, `SelaVPR++` / `dinov2-large`, `ImAge`, `GeoSpot` / `siglip2-so400m-512`), writing FP16/FP32 descriptor caches on `A100`/`L40S`/`A10G`.
- **[`retrieval/core/datasets.py`](retrieval/core/datasets.py)**, **[`retrieval/core/images.py`](retrieval/core/images.py)**, **[`retrieval/core/stores.py`](retrieval/core/stores.py)** — Shared 4-view dataset, container images, and read-only / read-write volume mounts.
- **[`nycguessr_results.py`](nycguessr_results.py)** — Shared borough constants, Haversine distance, and evaluation metric helpers.
