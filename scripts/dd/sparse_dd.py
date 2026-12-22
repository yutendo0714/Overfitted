#!/usr/bin/env python
"""E0034: a sparse DD. The candidate search and the shared head run only on the symbols that a
cheap decoder-side rule selects; the other symbols keep the plain ARM. How much of the head's
gain remains, for which fraction of the symbols (that is, of the DD's decoder cost)?

    python scripts/dd/sparse_dd.py configs/dd/E0034_sparse-dd.yaml [key=value ...]

cfg: exp_id, name, heads (paths of universal_head.py checkpoints, or {name, path}), states
(patterns of test states), device, fractions (kept fractions for the ranked rules), seed, and
optionally b_thresholds: fixed thresholds tau on log2(b) (rule "b>tau": what a decoder would
use; the kept fraction then differs between images; "tmpl&b>tau": also skip the all-zero
templates).

Per state and head, the bits saved by the head over the ARM are computed per symbol (main grids,
the head's own candidates, value, T and feedback, as in universal_head.py). The symbols are then
kept by rules that the decoder can evaluate before it decodes the symbol:
  b          the largest ARM widths b first (the head's alpha grows with b, E0022)
  tmpl       skip the positions whose four causal neighbours (the template key) are all zero
  tmpl+b     the template rule, then the largest b among the rest
  random     a random subset (control: the gain kept is about the fraction kept)
  oracle     the symbols with the largest saved bits first (upper bound, not decodable)
For the ranked rules the kept fractions are cfg "fractions"; the tmpl rule keeps what it keeps.
Not modelled: the feedback features are computed from the full search (a sparse decoder would
compute them from the searched positions only).
One row per (state, head, rule, fraction) to outputs/<exp_id>/<name>/rows.csv.
"""

import argparse
import glob
import time
from pathlib import Path

import pandas as pd
import torch

from overfitted.config import load_config
from overfitted.coolchic.state import extract_state
from overfitted.dd import learned_gate as lg
from overfitted.dd.headroom import _template, prepare
from overfitted.dd.mixture import bits
from overfitted.paths import PROJECT_ROOT, workdir_meta
from overfitted.utils.runs import start_run


def workdirs(patterns: list[str]) -> list[str]:
    out = []
    for pattern in patterns:
        found = sorted(glob.glob(str(PROJECT_ROOT / pattern)))
        out += [w for w in found if glob.glob(f"{w}/*results_decoder.tsv")]
    return out


def load_head(path: str, device: str):
    ck = torch.load(PROJECT_ROOT / path, map_location=device, weights_only=False)
    spec, ref, hc = ck["spec"], ck["ref"], ck["cfg"]
    model = lg.make_head(spec, ck["n_in"], alpha0=hc["alpha0"], g0=hc["gamma0"]).to(device)
    model.load_state_dict(ck["state_dict"])
    return spec, ref, hc, model.eval()


def names_of(ref: dict) -> tuple[str, ...]:
    """Columns of the collected x (universal_head.all_names, dictionary rules)."""
    fb = [n for n in lg.FEEDBACK if n in ref.get("feedback", [])]
    return (*lg.FEATURES_DICT, *fb)


def kept_gain(saved: torch.Tensor, order: torch.Tensor, frac: float) -> float:
    """Share of the total saved bits kept when the first frac of `order` is kept."""
    n = max(1, round(frac * saved.numel()))
    return float(saved[order[:n]].sum() / saved.sum())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)
    from omegaconf import OmegaConf

    c = OmegaConf.to_container(cfg, resolve=True)
    device = c.get("device", "cpu")
    states = workdirs(c["states"])
    fracs = [float(f) for f in c["fractions"]]
    run = start_run(c["exp_id"], c["name"], c, job_type="analysis", tags=["dd", "sparse"])
    gen = torch.Generator().manual_seed(int(c.get("seed", 0)))
    rows = []
    heads = {}  # a path (named by its stem) or {name, path} (E0036: several seeds of a head)
    for h in c["heads"]:
        name, path = (Path(h).stem, h) if isinstance(h, str) else (h["name"], h["path"])
        if name in heads:
            raise ValueError(f"two heads named {name!r}: give them names ({{name, path}})")
        heads[name] = load_head(path, device)
    for wd in states:
        t0 = time.time()
        meta = workdir_meta(wd)
        st = extract_state(Path(wd))
        grids = [gi for gi in prepare(st, device, arm="float") if not gi.grid.is_hyper]
        # template all zero, in the symbol order of learned_gate.collect (grid by grid, raster)
        tz = torch.cat([(_template(gi) == 0).all(0).flatten() for gi in grids])
        collected = {}  # the heads of the same references and settings share their symbols
        for hname, (spec, ref, hc, model) in heads.items():
            how = dict(
                value=hc["value"],
                T=float(hc["T"]),
                level_by=hc["level_by"],
                feedback=list(ref.get("feedback", [])),
                feedback_radius=int(ref.get("feedback_radius", 8)),
                cand_extra=bool(ref.get("cand_extra", False)),
                feedback_gate=ref.get("feedback_gate"),
            )
            key = repr((sorted(dict(ref["rule"]).items()), sorted(how.items())))
            if key not in collected:
                collected[key] = lg.collect(grids, dict(ref["rule"]), **how)
            s = collected[key]
            sh, _ = lg.head_symbols(s, spec, names_of(ref))
            with torch.no_grad():
                mix = torch.cat(
                    [model.bits(sh, slice(i, i + 2**20)) for i in range(0, sh.n, 2**20)]
                )
            arm = bits(s.p_arm)
            saved = (arm - mix).double()
            total = float(saved.sum())
            base = {
                "set": meta["set"],
                "stem": meta["stem"],
                "tag": meta["tag"],
                "lmbda": meta["lmbda"],
                "head": hname,
                "n_symbols": s.n,
                "arm_bits": float(arm.sum()),
                "saved_bits": total,
                "saved_pct": 100 * total / float(arm.sum()),
            }
            orders = {
                "b": torch.argsort(s.b, descending=True),
                "random": torch.randperm(s.n, generator=gen).to(s.b.device),
                "oracle": torch.argsort(saved, descending=True),
            }
            nz = torch.nonzero(~tz).flatten()
            orders["tmpl+b"] = torch.cat(
                [nz[torch.argsort(s.b[nz], descending=True)], torch.nonzero(tz).flatten()]
            )
            for rule, order in orders.items():
                for f in fracs:
                    rows.append(
                        base | {"rule": rule, "kept": f, "gain_kept": kept_gain(saved, order, f)}
                    )
            for tau in c.get("b_thresholds") or []:
                over = torch.log2(s.b) > float(tau)
                for rule, keep in (
                    (f"b>{float(tau):g}", over),
                    (f"tmpl&b>{float(tau):g}", over & ~tz),
                ):
                    rows.append(
                        base
                        | {
                            "rule": rule,
                            "kept": float(keep.double().mean()),
                            "gain_kept": float(saved[keep].sum()) / total,
                        }
                    )
            f_tz = float((~tz).double().mean())
            rows.append(
                base
                | {
                    "rule": "tmpl",
                    "kept": f_tz,
                    "gain_kept": float(saved[~tz].sum()) / total,
                }
            )
            del s, sh, mix, arm, saved, orders
        del collected
        print(
            f"{meta['stem']} {meta['tag']}: {len(heads)} heads,"
            f" template all zero {float(tz.double().mean()):.3f} {time.time() - t0:.0f}s",
            flush=True,
        )
        del grids, tz
    df = pd.DataFrame(rows)
    out = run.out_dir / "rows.csv"
    df.to_csv(out, index=False)
    import wandb

    run.wandb_run.log({"rows": wandb.Table(dataframe=df)})
    big = {"0828", "0845", "0892", "vita-vilcina-3055"}
    df["group"] = [
        "kodak6" if s.startswith("kodim") else ("big4" if s in big else "other2") for s in df.stem
    ]
    piv = (
        df[df.rule.isin(["b", "random", "oracle", "tmpl+b"])]
        .groupby(["head", "group", "rule", "kept"])["gain_kept"]
        .mean()
        .unstack("kept")
    )
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(piv.round(3).to_string(), flush=True)
        fixed = df[~df.rule.isin(["b", "random", "oracle", "tmpl+b"])]
        print(
            fixed.groupby(["head", "group", "rule"])[["kept", "gain_kept"]].mean().round(3),
            flush=True,
        )
    run.finish({"rows": str(out), "n_states": len(states)})


if __name__ == "__main__":
    main()
