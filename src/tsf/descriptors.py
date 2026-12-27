"""Frozen ImageNet ResNet-18 penultimate descriptors (methodology.md §1, OB-10).

torchvision resnet18, weights ResNet18_Weights.IMAGENET1K_V1, eval mode, the weights' own
transform (resize 256, bilinear, antialias -> centre crop 224 -> ImageNet mean/std), fc replaced by
identity, so the output is the 512-d global-average-pooled layer. Images are decoded with Pillow and
converted to RGB (PAD-UFES-20 holds RGBA PNGs). CPU, deterministic algorithms, a fixed thread count.
"""
from __future__ import annotations

import hashlib
import io
from pathlib import Path

import numpy as np


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


class Extractor:
    def __init__(self, threads: int = 4):
        import torch
        import torchvision
        from torchvision.models import ResNet18_Weights
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(True)
        self.torch = torch
        self.weights = ResNet18_Weights.IMAGENET1K_V1
        m = torchvision.models.resnet18(weights=self.weights)
        m.fc = torch.nn.Identity()
        self.model = m.eval()
        self.transform = self.weights.transforms()
        self.threads = threads
        hub = Path(torch.hub.get_dir()) / "checkpoints"
        files = sorted(hub.glob("resnet18-*.pth"))
        self.weights_file = str(files[0]) if files else None
        self.weights_sha256 = sha256_file(files[0]) if files else None
        self.versions = {"torch": torch.__version__, "torchvision": torchvision.__version__}

    def describe(self) -> dict:
        return {"model": "torchvision.models.resnet18", "weights": "ResNet18_Weights.IMAGENET1K_V1",
                "weights_file": self.weights_file, "weights_sha256": self.weights_sha256,
                "transform": repr(self.transform), "layer": "global average pool (fc = Identity), 512-d",
                "threads": self.threads, "deterministic_algorithms": True, **self.versions}

    def batch(self, images_bytes: list[bytes]) -> np.ndarray:
        from PIL import Image
        torch = self.torch
        xs = [self.transform(Image.open(io.BytesIO(b)).convert("RGB")) for b in images_bytes]
        with torch.no_grad():
            out = self.model(torch.stack(xs))
        a = out.numpy().astype(np.float32)
        if not np.all(np.isfinite(a)):
            raise ValueError("non-finite descriptor")
        return a
