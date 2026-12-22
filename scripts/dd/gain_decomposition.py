#!/usr/bin/env python
"""Where does a fixed-latent DD mixture gain or lose bits? (E0018 analysis)

For every state (finished cc_encode workdir), grid and alpha, the per-symbol saving
    g = bits_ARM - bits_mix,   P_mix = (1 - alpha) P_ARM + alpha P_dict
is summed over three classes of symbols:
    zero   y == 0 and round(mu) == 0     (the bulk: pays the dilution -log2(1 - alpha) at most)
    right  y != 0 and round(mu) == y
    wrong  round(mu) != y                (where the ARM spends its bits)
with, per class, the number of symbols, the ARM bits, the saving, and the share of symbols where
the dictionary puts more mass on y than the ARM (p_dict > p_arm). On the "wrong" symbols the
saving of one dictionary hit grows with the ARM's surprise -log2 p_arm (mean reported): a hit on
a symbol the ARM finds unlikely is worth more than one the ARM half expected.

    python scripts/dd/gain_decomposition.py 'outputs/E0013/div2k-valid/*/lmbda-*' \
        --out outputs/E0018/analysis/gain_decomposition.csv
"""

import argparse
import csv
import glob
from pathlib import Path

import torch

from overfitted.coolchic.state import extract_state
from overfitted.dd.headroom import centers, gather_candidates, prepare
from overfitted.dd.mixture import bits, dict_prob, mix_bits, normalize

RULES = {
    "s32-k8": {"name": "s32-k8", "kind": "search", "key": "coarse+tmpl", "radius": 32, "k": 8},
    "s128-k8": {"name": "s128-k8", "kind": "search", "key": "coarse+tmpl", "radius": 128, "k": 8},
    "rand8-r32": {"name": "rand8-r32", "kind": "random", "radius": 32, "k": 8},
}
CLASSES = ("zero", "right", "wrong")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("states", nargs="+", help="glob(s) of state workdirs")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rules", nargs="+", default=["s32-k8", "rand8-r32"], choices=list(RULES))
    ap.add_argument("--value", default="cres", choices=["raw", "cres", "nres"])
    ap.add_argument("--T", type=float, default=4.0, help="exp(-d/T) weights")
    ap.add_argument("--gamma", type=float, default=0.25, help="dictionary width gamma * b")
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.03, 0.1])
    ap.add_argument("--max_gb", type=float, default=4.0, help="cap of this process's GPU memory")
    args = ap.parse_args()
    device = "cuda"
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, args.max_gb * 2**30 / total))
    paths = sorted({p for g in args.states for p in glob.glob(g)})
    paths = [p for p in paths if glob.glob(f"{p}/*results_decoder.tsv")]  # finished only
    rows = []
    for path in paths:
        st = extract_state(Path(path))
        parts = Path(path).parts
        grids = prepare(st, device, arm="float")
        latent_bits = sum(float(bits(gi.p_arm).sum()) for gi in grids if not gi.grid.is_hyper)
        for gi in grids:
            b_arm = bits(gi.p_arm)
            mode = torch.round(gi.mu)
            cls = {
                "zero": (gi.t == 0) & (mode == 0),
                "right": (gi.t != 0) & (mode == gi.t),
                "wrong": mode != gi.t,
            }
            for name in args.rules:
                c = gather_candidates(gi, RULES[name])
                if c is None:
                    continue
                w, has = normalize(torch.exp(-c.dist / args.T), c.valid)
                p_dict = dict_prob(gi.t, centers(gi, c, args.value), gi.b[None] * args.gamma, w)
                better = (p_dict > gi.p_arm) & has
                del c, w
                for a in args.alphas:
                    gain = b_arm - mix_bits(gi.p_arm, p_dict, a, has)
                    row = {
                        "set": parts[-3],
                        "stem": parts[-2],
                        "lmbda_tag": parts[-1],
                        "grid": gi.grid.name,
                        "is_hyper": gi.grid.is_hyper,
                        "rule": name,
                        "value": args.value,
                        "T": args.T,
                        "gamma": args.gamma,
                        "alpha": a,
                        "n_symbols": gi.t.numel(),
                        "latent_bits": latent_bits,
                        "grid_bits": float(b_arm.sum()),
                        "gain_bits": float(gain.sum()),
                        "gain_pos_bits": float(gain.clamp_min(0).sum()),
                    }
                    for k in CLASSES:
                        m = cls[k]
                        n = int(m.sum())
                        row[f"n_{k}"] = n
                        row[f"bits_{k}"] = float(b_arm[m].sum())
                        row[f"gain_{k}"] = float(gain[m].sum())
                        row[f"better_{k}"] = float(better[m].float().mean()) if n else float("nan")
                        row[f"surprise_{k}"] = float(b_arm[m].mean()) if n else float("nan")
                        hit = m & better
                        row[f"gain_per_better_{k}"] = (
                            float(gain[hit].mean()) if bool(hit.any()) else float("nan")
                        )
                    rows.append(row)
                    print(
                        f"{row['stem']:>10} {row['grid']:>3} {name:>9} a={a:<5g} "
                        f"gain={100 * row['gain_bits'] / latent_bits:+.3f}% "
                        + " ".join(
                            f"{k}:n={row[f'n_{k}'] / row['n_symbols']:.3f}"
                            f",bits={row[f'bits_{k}'] / latent_bits:.3f}"
                            f",g={100 * row[f'gain_{k}'] / latent_bits:+.3f}%"
                            f",better={row[f'better_{k}']:.3f}"
                            f",surp={row[f'surprise_{k}']:.2f}"
                            for k in CLASSES
                        ),
                        flush=True,
                    )
                del p_dict, better
                torch.cuda.empty_cache()
        del grids
        torch.cuda.empty_cache()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
