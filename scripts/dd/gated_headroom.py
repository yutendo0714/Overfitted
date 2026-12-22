#!/usr/bin/env python
"""H-G (E0014): can a decoder-side gate tell when the dictionary is right?

    python scripts/dd/gated_headroom.py E0014 'outputs/E0001/kodak/*/lmbda-*' [--grids y0 y1]

E0003: the searched candidates hit ~20% of the non-zero symbols the ARM misses (1.5-2.5x random),
but a mixture with one alpha for all symbols must pay for the 80% misses and stays at ~-0.07%.
Here the mixture weight depends on decoder-side features of the candidate set:
    agree   number of the K candidates whose value equals the most common candidate value
    exact   the best key distance is 0 (template + coarse values identical)
    same    the most common candidate value equals round(mu) (the dictionary agrees with the ARM)
For each grid, bin the symbols by (agree in 1,2,3,4,5+) x exact x same (20 bins) and pick the best
alpha of every bin (the encoder chooses, 3 bits per bin signalled and counted). Compared with the
best single alpha (E0003's setting) on the same symbols. Candidates: coarse+tmpl search, r=32,
k=8, values raw or cres (centred residual), weights exp(-d/T), widths gamma * b. Fixed latents:
an upper bound of what the gate adds before any co-adaptation.
Writes outputs/<exp_id>/<name>/{grids,bins}.csv and logs them to wandb.
"""

import argparse
import glob
from pathlib import Path

import pandas as pd
import torch
import wandb

from overfitted.coolchic.state import extract_state
from overfitted.dd.headroom import gather_candidates, prepare
from overfitted.dd.mixture import laplace_bin
from overfitted.utils.runs import start_run

ALPHAS = [0.0, 0.01, 0.03, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]
RULE = {"name": "s32", "kind": "search", "key": "coarse+tmpl", "radius": 32, "k": 8}
BITS_PER_BIN = 3.0  # alpha index of a bin, signalled


def bits(p: torch.Tensor) -> torch.Tensor:
    return -torch.log2(p.clamp_min(2**-16))


@torch.no_grad()
def grid_rows(gi, value: str, T: float, gamma: float) -> tuple[dict, list[dict]] | None:
    c = gather_candidates(gi, RULE)
    if c is None:
        return None
    valid = c.valid.float()
    y = c.vals["y"]
    if value == "raw":
        centers = y
    else:  # cres
        centers = gi.mu[None] + (y - c.vals["mu"])
    w = torch.exp(-c.dist / T) * valid
    w = w / w.sum(0).clamp_min(1e-12)
    p_dict = (w * laplace_bin(gi.t[None], centers, gamma * gi.b[None])).sum(0)
    has = valid.sum(0) > 0
    # decoder-side gate features
    yv = torch.where(c.valid, y, torch.full_like(y, 1e9))
    eq = (yv[:, None] == yv[None, :]) & c.valid[:, None] & c.valid[None, :]  # [K, K, H, W]
    counts = eq.sum(1)  # [K, H, W]: how many candidates share candidate k's value
    agree, arg = counts.max(0)
    mode = torch.gather(y, 0, arg[None])[0]
    exact = c.dist[0] < 0.5  # integer features: 0 + the spatial tie-breaker (< 0.21)
    same = mode == torch.round(gi.mu)
    agree_bin = agree.clamp(1, 5) - 1  # 0..4
    bin_id = (agree_bin * 4 + exact.long() * 2 + same.long()).masked_fill(~has, -1)
    p_arm = gi.p_arm
    arm_bits = bits(p_arm)
    per_alpha = torch.stack([bits((1 - a) * p_arm + a * p_dict) for a in ALPHAS])  # [A, H, W]
    single = per_alpha.flatten(1).sum(1)
    out = {
        "n_symbols": gi.t.numel(),
        "arm_bits": float(arm_bits.sum()),
        "single_best_alpha": ALPHAS[int(single.argmin())],
        "single_bits": float(single.min()),
    }
    bins, gated = [], 0.0
    for b in range(-1, 20):
        m = bin_id == b
        n = int(m.sum())
        if n == 0:
            continue
        ba = per_alpha[:, m].sum(1)
        best = int(ba.argmin()) if b >= 0 else 0  # no candidate: ARM only
        gated += float(ba[best]) + (BITS_PER_BIN if b >= 0 else 0.0)
        nz = m & (gi.t != 0)
        wrong = nz & (torch.round(gi.mu) != gi.t)
        bins.append(
            {
                "bin": b,
                "agree": b // 4 + 1 if b >= 0 else 0,
                "exact": (b // 2) % 2 if b >= 0 else 0,
                "same": b % 2 if b >= 0 else 0,
                "n": n,
                "arm_bits": float(arm_bits[m].sum()),
                "best_alpha": ALPHAS[best],
                "best_bits": float(ba[best]),
                "mode_hit": float((mode[m] == gi.t[m]).float().mean()),
                "mode_hit_armwrong": float((mode[wrong] == gi.t[wrong]).float().mean())
                if wrong.any()
                else float("nan"),
                "n_armwrong": int(wrong.sum()),
            }
        )
    out["gated_bits"] = gated
    return out, bins


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("exp_id")
    ap.add_argument("states", nargs="+")
    ap.add_argument("--name", default="kodak-dev")
    ap.add_argument("--grids", nargs="*", default=["y0", "y1"])
    ap.add_argument("--values", nargs="*", default=["cres", "raw"])
    ap.add_argument("--T", type=float, default=4.0)
    ap.add_argument("--gamma", type=float, default=0.25)
    ap.add_argument("--max_gb", type=float, default=2.0)
    args = ap.parse_args()
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, args.max_gb * 2**30 / total))
    paths = sorted({p for g in args.states for p in glob.glob(g)})
    paths = [p for p in paths if glob.glob(f"{p}/*results_decoder.tsv")]
    cfg = {**vars(args), "alphas": ALPHAS, "rule": RULE, "bits_per_bin": BITS_PER_BIN}
    run = start_run(args.exp_id, args.name, cfg, job_type="analysis", tags=["dd", "gate"])
    grid_out, bin_out = [], []
    for wd in paths:
        st = extract_state(Path(wd))
        parts = Path(wd).parts
        meta = {"set": parts[-3], "stem": parts[-2], "lmbda": float(parts[-1].split("-", 1)[1])}
        latent_bits = st.latent_bits("float")
        for gi in prepare(st, "cuda", arm="float"):
            if gi.grid.name not in args.grids:
                continue
            for value in args.values:
                res = grid_rows(gi, value, args.T, args.gamma)
                if res is None:
                    continue
                g, bins = res
                row = {**meta, "grid": gi.grid.name, "value": value, "latent_bits": latent_bits}
                grid_out.append({**row, **g})
                bin_out += [{**row, **b} for b in bins]
                torch.cuda.empty_cache()
            last = grid_out[-1]
            print(
                f"{meta['stem']:>32} {parts[-1]:>13} {gi.grid.name} ({last['value']}) "
                f"single {100 * (last['single_bits'] / last['arm_bits'] - 1):+.3f}% "
                f"(a={last['single_best_alpha']}) gated "
                f"{100 * (last['gated_bits'] / last['arm_bits'] - 1):+.3f}% of the grid",
                flush=True,
            )
    gdf, bdf = pd.DataFrame(grid_out), pd.DataFrame(bin_out)
    gdf.to_csv(run.out_dir / "grids.csv", index=False)
    bdf.to_csv(run.out_dir / "bins.csv", index=False)
    # change of the whole latent rate (all grids) per state, from the chosen grids
    s = gdf.groupby(["stem", "lmbda", "value"]).agg(
        arm=("arm_bits", "sum"),
        single=("single_bits", "sum"),
        gated=("gated_bits", "sum"),
        latent=("latent_bits", "first"),
    )
    s["single_pct"] = 100 * (s.single - s.arm) / s.latent
    s["gated_pct"] = 100 * (s.gated - s.arm) / s.latent
    print(s[["single_pct", "gated_pct"]].groupby(["lmbda", "value"]).mean().round(3), flush=True)
    run.wandb_run.log({"grids": wandb.Table(dataframe=gdf), "bins": wandb.Table(dataframe=bdf)})
    summ = s.groupby("value")[["single_pct", "gated_pct"]].mean()
    run.finish({f"{v}/{c}": float(summ.loc[v, c]) for v in summ.index for c in summ.columns})


if __name__ == "__main__":
    main()
