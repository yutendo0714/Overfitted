#!/usr/bin/env python
"""What did a shared DD head learn? Binned outputs of an E0022 / E0024 head on one state.

    python scripts/dd/head_rules.py outputs/E0022/universal/heads/s32_mixr-fc32.pt \
        outputs/E0001/kodak/kodim08/lmbda-0.001 [more states...] [--max_gb 2]

For every state, the symbols of the main grids are collected with the head's own candidate rule,
and the head's outputs are averaged in bins of one feature at a time:
    alpha (trust in the dictionary), g (dictionary width / b), and for mixr heads the refinement
    of the ARM component: d (shift of mu, in units of b) and s (log scale factor of b).
Also the bits saved per symbol (ARM - head) in the same bins: where the gain comes from.
"""

import argparse
from pathlib import Path

import pandas as pd
import torch

from overfitted.coolchic.state import extract_state
from overfitted.dd import learned_gate as lg
from overfitted.dd.headroom import prepare
from overfitted.dd.mixture import bits

BINS = {  # feature -> bin edges on the raw (unscaled) feature value
    "agree": [0, 0.25, 0.5, 0.75, 0.95, 1.01],
    "spread": [0, 0.05, 0.25, 0.5, 1.0, 4.1],  # (spread of (c - mu) / b) / 2
    "log_dist": [0, 0.01, 0.3, 0.5, 0.7, 1.0, 3.0],  # log1p(key distance) / 4
    "mean_off": [-2.1, -0.5, -0.25, -0.05, 0.05, 0.25, 0.5, 2.1],  # mean (c - mu) / b / 2
    "log2_b": [-2.1, -0.75, -0.5, -0.25, 0.0, 0.25, 2.1],  # log2(b) / 4
    "same": [-0.5, 0.5, 1.5],
}


def outputs(model, s: lg.Symbols, chunk: int = 2**20) -> dict[str, torch.Tensor]:
    with torch.no_grad():
        raw = torch.cat([model._raw(s.x[i : i + chunk]) for i in range(0, s.n, chunk)])
    out = {"alpha": torch.sigmoid(raw[:, 0]), "g": model.g0 * torch.exp(raw[:, 1].clamp(-4, 4))}
    out["alpha"] = torch.where(s.has, out["alpha"], torch.zeros_like(out["alpha"]))
    if raw.shape[1] > 2:
        out["d"] = raw[:, 2].clamp(-8, 8)
        out["s"] = raw[:, 3].clamp(-4, 4)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("head", type=Path)
    ap.add_argument("states", nargs="+")
    ap.add_argument("--max_gb", type=float, default=2.0)
    ap.add_argument("--out", type=Path, help="write the binned table (CSV) here")
    args = ap.parse_args()
    device = "cuda"
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, args.max_gb * 2**30 / total))
    ck = torch.load(args.head, map_location=device, weights_only=False)
    spec, ref, hc = ck["spec"], ck["ref"], ck["cfg"]
    model = lg.make_head(spec, ck["n_in"], alpha0=hc["alpha0"], g0=hc["gamma0"]).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    rows = []
    for wd in args.states:
        st = extract_state(Path(wd))
        stem = wd.rstrip("/").split("/")[-2]
        grids = [gi for gi in prepare(st, device, arm="float") if not gi.grid.is_hyper]
        s = lg.collect(
            grids, dict(ref["rule"]), value=hc["value"], T=float(hc["T"]), level_by=hc["level_by"]
        )
        feats = s.x  # FEATURES_DICT order (scaled as the head sees them)
        sh, _ = lg.head_symbols(s, spec, lg.FEATURES_DICT)
        out = outputs(model, sh)
        with torch.no_grad():
            mix = torch.cat([model.bits(sh, slice(i, i + 2**20)) for i in range(0, sh.n, 2**20)])
        saved = bits(s.p_arm) - mix
        del mix
        n_all, saved_all = s.n, float(saved.sum())
        pct = 100 * saved_all / float(bits(s.p_arm).sum())
        print(f"\n== {stem}: {n_all} symbols, saved {pct:.3f}%")
        for name, edges in BINS.items():
            col = feats[:, lg.FEATURES_DICT.index(name)]
            mask_has = s.has if name not in ("log2_b",) else torch.ones_like(s.has)
            e = torch.tensor(edges, device=device)
            b = torch.bucketize(col.contiguous(), e, right=True) - 1
            for i in range(len(edges) - 1):
                m = (b == i) & mask_has
                n = int(m.sum())
                if n == 0:
                    continue
                r = {"state": stem, "feature": name, "lo": edges[i], "hi": edges[i + 1]}
                r["share"] = n / n_all
                for k, v in out.items():
                    r[k] = float(v[m].mean())
                r["saved_share"] = float(saved[m].sum()) / saved_all
                r["saved_per_sym"] = float(saved[m].mean())
                rows.append(r)
        df = pd.DataFrame([r for r in rows if r["state"] == stem])
        with pd.option_context("display.width", 200, "display.max_rows", 200):
            print(df.drop(columns="state").round(3).to_string(index=False))
        del s, sh, out, saved, grids, feats, col, b, m
        torch.cuda.empty_cache()
    if args.out:
        pd.DataFrame(rows).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
