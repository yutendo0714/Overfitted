#!/usr/bin/env python
"""Environment and workflow smoke test (experiment E0000).

Checks PyTorch/CUDA, dataset access, metrics, and run bookkeeping (output dir + wandb run linked to
docs/experiments/E0000_*.md) by overfitting a toy latent-grid + conv decoder to one image. The toy
model is only a stand-in for the real per-image optimization loop; its numbers mean nothing.

    scripts/tmux/run.sh E0000-smoke python scripts/smoke_test.py [key=value overrides...]
"""

import argparse
import platform
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from overfitted.config import load_config
from overfitted.data import list_images, load_image, save_image
from overfitted.metrics import ms_ssim, psnr, to_8bit
from overfitted.paths import CONFIG_ROOT
from overfitted.utils.runs import start_run
from overfitted.utils.seed import seed_everything


class ToyOverfittedDecoder(nn.Module):
    """Learnable low-resolution latent, bilinear upsampling, small conv synthesis."""

    def __init__(self, height: int, width: int, channels: int, downscale: int, hidden: int):
        super().__init__()
        self.size = (height, width)
        self.latent = nn.Parameter(
            0.1 * torch.randn(1, channels, height // downscale, width // downscale)
        )
        self.synthesis = nn.Sequential(
            nn.Conv2d(channels, hidden, 1),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, 3, 3, padding=1),
        )

    def forward(self) -> torch.Tensor:
        z = F.interpolate(self.latent, size=self.size, mode="bilinear", align_corners=False)
        return self.synthesis(z)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(CONFIG_ROOT / "smoke.yaml"))
    ap.add_argument("overrides", nargs="*", help="dotlist overrides, e.g. train.steps=200")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)
    seed_everything(cfg.seed)

    assert torch.cuda.is_available(), "CUDA is not available"
    device = torch.device("cuda")
    print(
        f"python {platform.python_version()} | torch {torch.__version__} | "
        f"CUDA {torch.version.cuda} | {torch.cuda.get_device_name(0)}"
    )

    path = list_images(cfg.data.image_set)[cfg.data.index]
    x = load_image(path, device)
    _, _, h, w = x.shape
    print(f"image {path} ({w}x{h})")

    run = start_run(
        cfg.exp_id, f"{cfg.data.image_set}/{path.stem}", cfg, job_type="smoke", tags=["setup"]
    )
    model = ToyOverfittedDecoder(
        h, w, cfg.model.channels, cfg.model.downscale, cfg.model.hidden
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.train.lr)

    t0 = time.time()
    for step in range(cfg.train.steps + 1):
        loss = F.mse_loss(model(), x)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % cfg.log_every == 0:
            run.log(
                {"train/mse": loss.item(), "train/psnr": -10 * torch.log10(loss).item()}, step=step
            )
    torch.cuda.synchronize()
    elapsed = time.time() - t0

    with torch.no_grad():
        x_hat = to_8bit(model())
    summary = {
        "psnr_rgb": psnr(x_hat, x).item(),
        "ms_ssim": ms_ssim(x_hat, x).item(),
        "n_params": sum(p.numel() for p in model.parameters()),
        "train_time_s": round(elapsed, 2),
        "iters_per_s": round(cfg.train.steps / elapsed, 1),
        "max_gpu_mem_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1),
    }
    save_image(x_hat, run.out_dir / "recon.png")
    print({k: round(v, 4) if isinstance(v, float) else v for k, v in summary.items()})
    print(f"outputs: {run.out_dir}")
    print(f"wandb:   {run.wandb_run.url}")
    run.finish(summary)


if __name__ == "__main__":
    main()
