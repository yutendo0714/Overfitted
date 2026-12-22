#!/usr/bin/env python
"""E0030: a training corpus of Kodak-size images for the shared DD heads (E0028: more images help,
their size does not), written to /dpl/ovf-train-768 (overfitted.data set "ovf-train-768").

    python scripts/data/make_train_corpus.py [--n_per_source 32] [--out /dpl/ovf-train-768]

From each source (DIV2K train 0001-0800, CLIC 2020 professional train), n_per_source images are
drawn at random (seed 0); the first half is downsampled whole (centre crop to 3:2, Lanczos to
768x512), the second half is cropped at its own resolution (a random 768x512 window). Portrait
images give 512x768. Images smaller than 768x512 are skipped. manifest.csv records the source,
the mode and the crop box of every output.
"""

import argparse
import csv
import random
from pathlib import Path

from PIL import Image

from overfitted.paths import DATA_ROOT

W, H = 768, 512


def sources() -> dict[str, list[Path]]:
    div2k = sorted(p for p in (DATA_ROOT / "div2k").glob("*.png") if int(p.stem) <= 800)
    clic = sorted((DATA_ROOT / "clic" / "professional" / "train").glob("*.png"))
    return {"div2k": div2k, "clic": clic}


def target(size: tuple[int, int]) -> tuple[int, int]:
    w, h = size
    return (W, H) if w >= h else (H, W)


def downsample(img: Image.Image) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """The whole image at the target size: centre crop to its aspect ratio, then Lanczos."""
    tw, th = target(img.size)
    w, h = img.size
    if w * th > h * tw:  # too wide
        cw, ch = round(h * tw / th), h
    else:
        cw, ch = w, round(w * th / tw)
    x0, y0 = (w - cw) // 2, (h - ch) // 2
    box = (x0, y0, x0 + cw, y0 + ch)
    return img.crop(box).resize((tw, th), Image.Resampling.LANCZOS), box


def crop(img: Image.Image, rng: random.Random) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """A window of the target size at the image's own resolution."""
    tw, th = target(img.size)
    w, h = img.size
    x0, y0 = rng.randint(0, w - tw), rng.randint(0, h - th)
    box = (x0, y0, x0 + tw, y0 + th)
    return img.crop(box), box


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--n_per_source", type=int, default=32)
    ap.add_argument("--out", type=Path, default=DATA_ROOT / "ovf-train-768")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, paths in sources().items():
        rng = random.Random(args.seed)
        usable = []
        for p in paths:
            with Image.open(p) as im:
                if min(im.size) >= H and max(im.size) >= W:
                    usable.append(p)
        chosen = rng.sample(usable, args.n_per_source)
        for i, p in enumerate(chosen):
            with Image.open(p) as im:
                img = im.convert("RGB")
            mode = "ds" if i < args.n_per_source // 2 else "crop"
            out, box = downsample(img) if mode == "ds" else crop(img, rng)
            dst = args.out / f"{name}-{p.stem}-{mode}.png"
            out.save(dst)
            rows.append(
                {
                    "file": dst.name,
                    "source": str(p),
                    "mode": mode,
                    "box": " ".join(map(str, box)),
                    "size": f"{out.size[0]}x{out.size[1]}",
                }
            )
            print(f"{dst.name} {out.size} from {img.size} ({mode})", flush=True)
    with open(args.out / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} images in {args.out}")


if __name__ == "__main__":
    main()
