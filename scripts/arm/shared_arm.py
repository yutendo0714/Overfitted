#!/usr/bin/env python
"""E0044: a shared ARM (trained across images, fixed in the decoder, nothing sent) in place of
Cool-chic's per-image ARM and IFCE, on fixed latents.

From every state (a finished Cool-chic encode): the quantized latents of every grid (hyperlatent
grids included: the ARM codes them too), the ARM's inputs as Cool-chic builds them (the causal
spatial context; on the grids with an IFCE, the already decoded coarser grids upsampled to the
same position) and the bits of the state's own float ARM (results_encoder.tsv's latent_bpp).

Shared ARM: Cool-chic's structure (IFCE: one linear layer per grid with an IFCE into
output_feature_ifce values; ARM: an MLP of the spatial context and those values, residual hidden
layers, a linear stabiliser; mu and scale = exp(clamp(x - 4, -5, 5))), of width cfg "hidden"
(the HOP ARM: its input size, 20), optionally with a one-hot of the grid as an input. Trained on
train_per_state random symbols of every training state, then read on every symbol of the test
states. Rows (one per test state, model and mode):

  shared    the shared ARM as trained
  finetune  (control) the shared ARM fine-tuned on the test state's own symbols (in-sample,
            nothing charged): what per-image adaptation from the shared start could reach
  scratch   (control) the same structure fitted from scratch on the test state's own symbols
            (in-sample): whether this training reaches the state's own ARM
  (the controls run for the models with controls: true, on the test states of the lambdas in
  cfg "controls_lmbda", default all)

  d_latent_pct  latent bits vs the state's own ARM [%] (negative = fewer bits)
  d_total_pct   the whole encoder rate when the ARM and IFCE parameters are not sent [%]:
                (bits - own bits - ARM/IFCE parameter bits) / whole rate. For finetune and
                scratch the parameters would have to be sent: d_total_pct is a bound only.

    python scripts/arm/shared_arm.py configs/arm/E0044_shared-arm.yaml
"""

import argparse
import copy
import glob
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from einops import rearrange

from overfitted.config import load_config
from overfitted.coolchic import import_coolchic
from overfitted.coolchic.state import AC_MAX_VAL
from overfitted.paths import PROJECT_ROOT, workdir_meta
from overfitted.utils.runs import start_run

LOG_SCALE_MIN, LOG_SCALE_MAX, LOG_SHIFT = -5.0, 5.0, -4.0


def workdirs(patterns: list[str]) -> list[str]:
    out = []
    for pattern in patterns:
        found = sorted(glob.glob(str(PROJECT_ROOT / pattern)))
        done = [w for w in found if glob.glob(f"{w}/*results_decoder.tsv")]
        if not done and not any(ch in pattern for ch in "*?["):
            raise FileNotFoundError(f"not a finished state: {pattern}")
        out += done
    return out


@torch.no_grad()
def arm_inputs(wd: str) -> dict:
    """Symbols of a state with the inputs of Cool-chic's ARM and the own ARM's bits (CPU)."""
    import_coolchic()
    from coolchic.component.core.upsampling import fixed_upsampling
    from coolchic.component.frame import load_frame_encoder

    fe = load_frame_encoder(str(Path(wd) / "0000-frame_encoder.pt"))
    fe.set_to_eval()
    fe.to_device("cpu")
    cc = fe.coolchic_enc["residue"]
    p = cc.param
    latents = cc.get_quantize_latent(
        quantizer_noise_type="none", quantizer_type="hardround", AC_MAX_VAL=AC_MAX_VAL
    )
    own_rate, _, _ = cc.get_rate_latent(latents)
    ctx, y = cc.get_spatial_context_flat_latent(latents)
    _, ups = fixed_upsampling(latents, mode="nearest")
    n_ifce_in = [int(c) for c in p.input_features_ifce]
    c_max = max(n_ifce_in) if p.flag_ifce else 0
    grid, coarse = [], []
    for idx, lat in enumerate(latents):
        if lat.numel() == 0:
            continue
        n = lat.numel()
        grid.append(torch.full((n,), idx, dtype=torch.int64))
        c = torch.zeros(n, max(c_max, 1))
        if p.flag_ifce and n_ifce_in[idx] > 0:
            # Cool-chic applies the IFCE (a linear layer per position) on the stack of the decoded
            # grids at the previous grid's resolution, then upsamples its output (nearest, x2):
            # the same as the layer on the nearest-upsampled stack.
            dec = ups[len(cc.latent_grids) - 1 - idx]
            h, w = lat.shape[-2:]
            dec = nn.functional.interpolate(dec, scale_factor=2.0, mode="nearest")[:, :, :h, :w]
            c[:, : n_ifce_in[idx]] = rearrange(dec, "1 c h w -> (h w) c")
        coarse.append(c)
    tsv = pd.read_csv(Path(wd) / "0000-results_encoder.tsv", sep=r"\s+")
    n_px = float(tsv.n_pixels.iloc[0])
    par = [
        "residue_arm_weight_rate_bpp",
        "residue_arm_bias_rate_bpp",
        "residue_ifce_weight_rate_bpp",
        "residue_ifce_bias_rate_bpp",
    ]
    return {
        "y": y.float().contiguous(),
        "ctx": ctx.float().contiguous(),
        "coarse": torch.cat(coarse).contiguous(),
        "grid": torch.cat(grid),
        "own_bits": own_rate.float(),
        "n_grids": len(latents),
        "n_ifce_in": n_ifce_in,
        "ifce_out": int(p.output_feature_ifce) if p.flag_ifce else 0,
        "n_ctx": int(ctx.shape[1]),
        "meta": workdir_meta(wd)
        | {
            "n_pixels": n_px,
            "total_bits": float(tsv.rate_bpp.iloc[0]) * n_px,
            "latent_bits_tsv": float(tsv.latent_bpp.iloc[0]) * n_px,
            "arm_param_bits": float(sum(tsv[c].iloc[0] for c in par)) * n_px,
        },
    }


class Lin(nn.Module):
    """Cool-chic's ArmLinear: W x + b (+ x when residual; residual weights start at zero)."""

    def __init__(self, n_in: int, n_out: int, residual: bool = False):
        super().__init__()
        self.residual = residual
        self.weight = nn.Parameter(torch.zeros(n_out, n_in))
        self.bias = nn.Parameter(torch.zeros(n_out))
        if not residual:
            nn.init.normal_(self.weight, std=1.0 / n_out**2)

    def forward(self, x):
        y = nn.functional.linear(x, self.weight, self.bias)
        return y + x if self.residual else y


class SharedArm(nn.Module):
    def __init__(
        self,
        n_ctx: int,
        n_ifce_in: list[int],
        ifce_out: int,
        hidden: int,
        layers: int,
        n_grids: int,
        grid_onehot: bool,
    ):
        super().__init__()
        self.ifce_grids = [g for g, c in enumerate(n_ifce_in) if c > 0]
        self.ifce = nn.ModuleList([Lin(n_ifce_in[g], ifce_out) for g in self.ifce_grids])
        self.n_ifce_in = n_ifce_in
        self.ifce_out, self.n_grids, self.grid_onehot = ifce_out, n_grids, grid_onehot
        n_in = n_ctx + ifce_out + (n_grids if grid_onehot else 0)
        mods, d = [], n_in
        for _ in range(layers):
            mods.append(Lin(d, hidden, residual=d == hidden))
            d = hidden
        self.hidden = nn.ModuleList(mods)
        self.out = Lin(d, 2)
        self.stab = Lin(n_in, 2)
        # start at a scale of about 1 (Cool-chic: exp(-4)); with Cool-chic's start, most symbols
        # of a fixed latent sit at the 2^-16 floor without a gradient (a fit from scratch on
        # kodim01's latents: +5.8% vs +4.1% over its own ARM after 3000 steps)
        with torch.no_grad():
            self.stab.bias[1] = -LOG_SHIFT

    def forward(self, ctx, coarse, grid):
        parts = [ctx]
        if self.ifce_out:
            feat = ctx.new_zeros(ctx.shape[0], self.ifce_out)
            for lin, g in zip(self.ifce, self.ifce_grids, strict=True):
                m = grid == g
                if m.any():
                    feat[m] = lin(coarse[m, : self.n_ifce_in[g]])
            parts.append(feat)
        if self.grid_onehot:
            parts.append(nn.functional.one_hot(grid, self.n_grids).to(ctx.dtype))
        x = torch.cat(parts, dim=1)
        h = x
        for layer in self.hidden:
            h = torch.relu(layer(h))
        o = self.out(h) + self.stab(x)
        scale = torch.exp(torch.clamp(o[:, 1] + LOG_SHIFT, LOG_SCALE_MIN, LOG_SCALE_MAX))
        return o[:, 0], scale

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def macs_per_symbol(self) -> dict:
        """MACs of one symbol on a grid with an IFCE and on one without."""
        n_in = self.stab.weight.shape[1]
        arm = sum(m.weight.numel() for m in self.hidden) + self.out.weight.numel() + 2 * n_in
        ifce = max((m.weight.numel() for m in self.ifce), default=0)
        return {"with_ifce": arm + ifce, "without_ifce": arm}


def laplace_bits(y, mu, scale):
    def cdf(x):
        s = x - mu
        return 0.5 - 0.5 * s.sign() * torch.expm1(-s.abs() / scale)

    p = torch.clamp_min(cdf(y + 0.5) - cdf(y - 0.5), 2**-16)
    return -torch.log2(p)


def bits_of(model, d: dict, device: str, chunk: int = 1 << 20) -> torch.Tensor:
    out = []
    with torch.no_grad():
        for i in range(0, d["y"].numel(), chunk):
            s = slice(i, i + chunk)
            mu, sc = model(
                d["ctx"][s].to(device), d["coarse"][s].to(device), d["grid"][s].to(device)
            )
            out.append(laplace_bits(d["y"][s].to(device), mu, sc).cpu())
    return torch.cat(out)


def fit(model, d: dict, steps: int, lr: float, batch: int, device: str, seed: int) -> list[float]:
    """Adam with a cosine learning rate on the mean bits of random batches of d's symbols."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda k: 0.5 * (1 + math.cos(math.pi * k / steps)) * 0.999 + 0.001
    )
    y, ctx, coarse, grid = (d[k].to(device) for k in ("y", "ctx", "coarse", "grid"))
    n, hist = y.numel(), []
    for _ in range(steps):
        idx = torch.randint(n, (min(batch, n),), generator=g).to(device)
        mu, sc = model(ctx[idx], coarse[idx], grid[idx])
        loss = laplace_bits(y[idx], mu, sc).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        hist.append(float(loss))
    return hist


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)
    from omegaconf import OmegaConf

    c = OmegaConf.to_container(cfg, resolve=True)
    device = c.get("device", "cuda")
    torch.set_num_threads(int(c.get("threads", 8)))
    train_dirs, test_dirs = workdirs(c["train_states"]), workdirs(c["test_states"])
    overlap = {workdir_meta(w)["stem"] for w in train_dirs} & {
        workdir_meta(w)["stem"] for w in test_dirs
    }
    if overlap:
        raise ValueError(f"images in both the training and test states: {sorted(overlap)}")
    print(f"{len(train_dirs)} training states, {len(test_dirs)} test states", flush=True)
    run = start_run(c["exp_id"], c["name"], c, job_type="analysis", tags=["arm", "shared"])
    t0 = time.time()
    pool, n_state = [], int(c["train_per_state"])
    for i, wd in enumerate(train_dirs):
        d = arm_inputs(wd)
        g = torch.Generator().manual_seed(int(c["seed"]) + i)
        idx = torch.randperm(d["y"].numel(), generator=g)[:n_state]
        pool.append({k: d[k][idx] for k in ("y", "ctx", "coarse", "grid", "own_bits")})
        shape = {k: d[k] for k in ("n_grids", "n_ifce_in", "ifce_out", "n_ctx")}
    train = {k: torch.cat([p[k] for p in pool]) for k in pool[0]}
    del pool
    own_train = float(train["own_bits"].mean())
    print(
        f"pooled {train['y'].numel()} symbols of {len(train_dirs)} states "
        f"(own ARM {own_train:.4f} bit/symbol) {time.time() - t0:.0f}s",
        flush=True,
    )
    models = {}
    for spec in c["models"]:
        torch.manual_seed(int(c["seed"]))
        m = SharedArm(
            shape["n_ctx"],
            shape["n_ifce_in"],
            shape["ifce_out"],
            int(spec["hidden"]),
            int(spec.get("layers", 2)),
            shape["n_grids"],
            bool(spec.get("grid_onehot", False)),
        ).to(device)
        t1 = time.time()
        hist = fit(
            m,
            train,
            int(c["train_steps"]),
            float(c["train_lr"]),
            int(c["batch"]),
            device,
            int(c["seed"]),
        )
        m.eval()
        tr = float(bits_of(m, train, device).mean())
        print(
            f"  {spec['name']:>10}: {m.n_params()} params, {m.macs_per_symbol()} MAC/symbol, "
            f"train {tr:.4f} bit/symbol ({100 * (tr / own_train - 1):+.2f}% vs own) "
            f"loss {hist[0]:.4f}->{hist[-1]:.4f} {time.time() - t1:.0f}s",
            flush=True,
        )
        every = max(1, len(hist) // 200)
        for j in range(0, len(hist), every):
            run.wandb_run.log({f"train/{spec['name']}": hist[j], "train_step": j})
        torch.save(
            {"spec": spec, "shape": shape, "state_dict": m.state_dict()},
            run.out_dir / f"{spec['name']}.pt",
        )
        models[spec["name"]] = (spec, m)
    del train
    rows = []
    out = run.out_dir / "rows.csv"
    for k, wd in enumerate(test_dirs):
        ts = time.time()
        d = arm_inputs(wd)
        meta = d["meta"]
        if d["n_grids"] != shape["n_grids"] or list(d["n_ifce_in"]) != list(shape["n_ifce_in"]):
            # e.g. a 2K image: 12 latent grids, IFCE inputs 11/10/9 (Kodak: 10 grids, 9/8/7);
            # the shared ARM's IFCE and grid one-hot do not fit
            print(
                f"[{k + 1}/{len(test_dirs)}] {meta['stem']} {meta['tag']}: skipped, "
                f"{d['n_grids']} grids, IFCE inputs {d['n_ifce_in']} (trained on "
                f"{shape['n_grids']}, {shape['n_ifce_in']})",
                flush=True,
            )
            continue
        own = float(d["own_bits"].sum())
        base = meta | {"n_symbols": d["y"].numel(), "own_bits": own}

        def row(name, mode, b, n_params, _base=base, _own=own, _meta=meta):
            return _base | {
                "model": name,
                "mode": mode,
                "bits": b,
                "n_params": n_params,
                "d_latent_pct": 100 * (b / _own - 1),
                "d_total_pct": 100 * (b - _own - _meta["arm_param_bits"]) / _meta["total_bits"],
            }

        for name, (spec, m) in models.items():
            b = float(bits_of(m, d, device).sum())
            rows.append(row(name, "shared", b, m.n_params()))
            ctl = spec.get("controls", False) and (
                not c.get("controls_lmbda")
                or any(np.isclose(meta["lmbda"], float(x)) for x in c["controls_lmbda"])
            )
            if int(c.get("finetune_steps", 0)) and ctl:
                ft = copy.deepcopy(m).train()
                fit(
                    ft,
                    d,
                    int(c["finetune_steps"]),
                    float(c["finetune_lr"]),
                    int(c["batch"]),
                    device,
                    int(c["seed"]),
                )
                rows.append(
                    row(name, "finetune", float(bits_of(ft.eval(), d, device).sum()), ft.n_params())
                )
                del ft
            if int(c.get("scratch_steps", 0)) and ctl:
                torch.manual_seed(int(c["seed"]))
                sc = SharedArm(
                    shape["n_ctx"],
                    shape["n_ifce_in"],
                    shape["ifce_out"],
                    int(spec["hidden"]),
                    int(spec.get("layers", 2)),
                    shape["n_grids"],
                    bool(spec.get("grid_onehot")),
                ).to(device)
                fit(
                    sc,
                    d,
                    int(c["scratch_steps"]),
                    float(c["train_lr"]),
                    int(c["batch"]),
                    device,
                    int(c["seed"]),
                )
                rows.append(
                    row(name, "scratch", float(bits_of(sc.eval(), d, device).sum()), sc.n_params())
                )
                del sc
        print(
            f"[{k + 1}/{len(test_dirs)}] {meta['stem']} {meta['tag']}: own {own:.0f} bits "
            f"(tsv {meta['latent_bits_tsv']:.0f}), ARM+IFCE params {meta['arm_param_bits']:.0f}; "
            + ", ".join(
                f"{r['model']}/{r['mode']} {r['d_latent_pct']:+.2f}% ({r['d_total_pct']:+.2f}%)"
                for r in rows
                if r["stem"] == meta["stem"] and r["tag"] == meta["tag"]
            )
            + f" {time.time() - ts:.0f}s",
            flush=True,
        )
        pd.DataFrame(rows).to_csv(out, index=False)  # after every state: a crash keeps the rest
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    import wandb

    run.wandb_run.log({"rows": wandb.Table(dataframe=df)})
    pd.set_option("display.width", 200)
    print(
        df.pivot_table(
            index=["lmbda"],
            columns=["model", "mode"],
            values=["d_latent_pct", "d_total_pct"],
            aggfunc=np.mean,
        )
        .round(3)
        .to_string(),
        flush=True,
    )
    run.finish({"rows": str(out), "n_test": len(test_dirs)})


if __name__ == "__main__":
    main()
