"""Evaluation image sets stored under DATA_ROOT (/dpl), and image <-> tensor helpers.

Each set records its expected image count, so a partial download fails loudly instead of silently
shifting averages. See docs/datasets.md for provenance.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ..paths import DATA_ROOT


@dataclass(frozen=True)
class ImageSet:
    subdir: str  # relative to DATA_ROOT
    pattern: str  # glob inside subdir
    count: int  # expected number of images
    description: str = ""
    select: Callable[[Path], bool] | None = None  # extra filter on top of the glob


IMAGE_SETS: dict[str, ImageSet] = {
    "kodak": ImageSet("kodak", "kodim*.png", 24, "Kodak PhotoCD, 768x512 (some portrait)"),
    "clic2020-pro-valid": ImageSet(
        "clic/professional/valid", "*.png", 41, "CLIC 2020 professional validation"
    ),
    "clic2020-pro-test": ImageSet(
        "clic/professional/test", "*.png", 250, "CLIC 2020 professional test"
    ),
    "clic2020-mobile-valid": ImageSet(
        "clic/mobile/valid", "*.png", 61, "CLIC 2020 mobile validation"
    ),
    "div2k-valid": ImageSet(
        "div2k",
        "*.png",
        100,
        "DIV2K HR validation (0801-0900)",
        select=lambda p: 801 <= int(p.stem) <= 900,
    ),
    # training data only (never evaluated on): scripts/data/make_train_corpus.py, E0030
    "ovf-train-768": ImageSet(
        "ovf-train-768",
        "*.png",
        64,
        "Training corpus for shared DD heads: 32 DIV2K train + 32 CLIC pro train, 768x512",
    ),
}


def list_images(name: str) -> list[Path]:
    """Sorted image paths of a registered set; raises if the count is not the expected one."""
    spec = IMAGE_SETS[name]
    root = DATA_ROOT / spec.subdir
    paths = sorted(p for p in root.glob(spec.pattern) if spec.select is None or spec.select(p))
    if len(paths) != spec.count:
        raise RuntimeError(f"{name}: expected {spec.count} images in {root}, found {len(paths)}")
    return paths


def load_image(path: str | Path, device: str | torch.device = "cpu") -> torch.Tensor:
    """Read an 8-bit image as RGB float in [0, 1], shape [1, 3, H, W]."""
    with Image.open(path) as img:
        if img.mode not in ("RGB", "RGBA", "L", "P"):
            raise ValueError(f"{path}: unsupported image mode {img.mode} (expected 8-bit)")
        arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    x = torch.from_numpy(arr.copy()).permute(2, 0, 1).float().div_(255.0)
    return x.unsqueeze(0).to(device)


def save_image(x: torch.Tensor, path: str | Path) -> None:
    """Write a [1, 3, H, W] or [3, H, W] tensor in [0, 1] as an 8-bit PNG (values rounded)."""
    x = x.detach().squeeze(0).clamp(0, 1).mul(255).round().to(torch.uint8)
    Image.fromarray(x.permute(1, 2, 0).cpu().numpy()).save(path)
