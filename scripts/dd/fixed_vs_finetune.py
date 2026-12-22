#!/usr/bin/env python
"""How well does the fixed-latent gain of a shared head predict its fine-tuned gain? (E0023)

    python scripts/dd/fixed_vs_finetune.py \
        --fixed outputs/E0022/universal/rows.csv outputs/E0022/lambda-transfer/rows.csv \
        --finetune outputs/E0023/results.csv outputs/E0013/results.csv outputs/E0006/results.csv \
        --map s32-univ=s32/mixr-fc32/univ s32-univ-bias=s32/mixr-fc32/univ+bias \
              rand8-univ=rand8/mixr-fc32/univ

The fixed-latent analysis (scripts/dd/universal_head.py) reports the change of the main-latent
bits [%]; the fine-tune (scripts/coolchic/finetune_batch.py) the change of the RD cost J [pt]. The
two are related by the share of the main-latent rate in J at the start state,
share = lambda * main bits / n_pixels / J. If the fine-tune kept the fixed-latent gain exactly
(no co-adaptation), its float dJf - j0p would be fixed_pct * share. Prints, per state, the
prediction, the observation and their ratio, and the ratio of sums per variant.
"""

import argparse

import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument(
        "--fixed", nargs="+", required=True, help="rows.csv of universal_head.py (first wins)"
    )
    ap.add_argument("--finetune", nargs="+", required=True, help="results.csv of fine-tunes")
    ap.add_argument(
        "--map", nargs="+", required=True, help="variant=refs/head/mode of the fixed-latent rows"
    )
    ap.add_argument("--ref", default="j0p")
    args = ap.parse_args()

    rows = pd.concat([pd.read_csv(p, dtype={"stem": str}) for p in args.fixed], ignore_index=True)
    rows = rows.drop_duplicates(subset=["stem", "lmbda", "refs", "head", "mode"], keep="first")
    states = rows.drop_duplicates(["stem", "lmbda"]).set_index(["stem", "lmbda"])
    ft = pd.concat([pd.read_csv(p, dtype={"stem": str}) for p in args.finetune], ignore_index=True)
    ft = ft[ft["variant"].notna() & ft["start_float_arm_J"].notna()]
    ft = ft.drop_duplicates(subset=["stem", "lmbda", "variant", "seed"], keep="last")
    end_f = ft["end_float_dd_J"].where(ft["end_float_dd_J"].notna(), ft["end_float_arm_J"])
    ft = ft.assign(dJf=100.0 * (end_f / ft["start_float_arm_J"] - 1.0))
    j0 = ft.groupby(["stem", "lmbda"])["start_float_arm_J"].first()
    ref = ft[ft["variant"] == args.ref].groupby(["stem", "lmbda"])["dJf"].mean()

    out = []
    for item in args.map:
        variant, spec = item.split("=", 1)
        refs, head, mode = spec.split("/")
        fx = rows[(rows["refs"] == refs) & (rows["head"] == head) & (rows["mode"] == mode)]
        fx = fx.set_index(["stem", "lmbda"])["d_net_pct"]
        obs = ft[ft["variant"] == variant].groupby(["stem", "lmbda"])["dJf"].mean() - ref
        for key in obs.dropna().index:
            if key not in fx.index or key not in states.index:
                continue
            st = states.loc[key]
            # J of the fine-tune tables is in units of 1e-3 (finetune.py)
            share = key[1] * st["arm_bits"] / st["n_pixels"] / (j0[key] * 1e-3)
            out.append(
                {
                    "variant": variant,
                    "stem": key[0],
                    "lmbda": key[1],
                    "fixed_pct": fx[key],
                    "share": share,
                    "pred_pt": fx[key] * share,
                    "obs_pt": obs[key],
                }
            )
    df = pd.DataFrame(out)
    df["ratio"] = df["obs_pt"] / df["pred_pt"]
    print(df.round(3).to_string(index=False))
    for v, g in df.groupby("variant", sort=False):
        print(
            f"{v}: n={len(g)} sum obs / sum pred = {g['obs_pt'].sum() / g['pred_pt'].sum():.3f}"
            f" (obs {g['obs_pt'].mean():+.3f} pt, pred {g['pred_pt'].mean():+.3f} pt per state)"
        )


if __name__ == "__main__":
    main()
