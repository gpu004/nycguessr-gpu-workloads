from __future__ import annotations

import modal

base_image = (
    modal.Image.debian_slim(python_version="3.15")
    .apt_install("git", "libgl1", "libglib2.0-0", "unzip")
    .pip_install(
        "torch==2.15.0",
        "torchvision==0.29.2",
        "pandas==3.1.1",
        "pillow==13.0.0",
        "tqdm==4.70.1",
        "numpy==2.5.4",
        "scikit-learn==1.9.1",
        "huggingface_hub==0.36.2",
        "safetensors==0.8.0",
    )
)
image = base_image.add_local_python_source("modal_megaloc", "nycguessr_results", "retrieval")
place_image = base_image.pip_install(
    "faiss-cpu==1.16.0", "transformers==4.57.6"
).add_local_python_source("modal_megaloc", "nycguessr_results", "retrieval")
