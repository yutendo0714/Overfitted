#!/usr/bin/env python
"""What the ARM + IFCE of encoded images send (E0048): per module, the q-step and exp-Golomb count
Cool-chic chose, the share of nonzero parameters after quantization, and their mean |value|. For a
delta-ARM encode (delta_arm.json with a path next to the frame encoder, not init_only) the
parameters are the difference from the shared ARM; otherwise (init_only: only started from the
shared ARM) they are the ARM itself.

    python scripts/arm/delta_stats.py outputs/E0048/kodak/kodim23/*/rep0/lmbda-0.02 \
        outputs/E0001/kodak/kodim23/lmbda-0.02 [--modules arm ifce synthesis upsampling]

--modules (default arm ifce) adds the synthesis and the upsampling (E0052's L1, E0054's
quantization-aware training). bits: the exp-Golomb code length of the sent integers.
"""

import argparse
import json
from pathlib import Path

import torch

from overfitted.coolchic import import_coolchic


def stats(workdir: Path, modules: tuple[str, ...] = ("arm", "ifce")) -> list[dict]:
    from coolchic.component.frame import load_frame_encoder

    from overfitted.coolchic.nn_rate import expgolomb_bits

    fe = load_frame_encoder(str(workdir / "0000-frame_encoder.pt"))
    cc = fe.coolchic_enc["residue"]
    meta = workdir / "delta_arm.json"
    delta = json.loads(meta.read_text()) if meta.exists() else {}
    rows = []
    for module in modules:
        m = getattr(cc, module)
        q = getattr(cc.nn_q_step, module)
        g = getattr(cc.nn_expgol_cnt, module)
        for kind in ("weight", "bias"):
            # as the bitstream gathers them (the fixed output transform of the synthesis too)
            ps = [p.detach().flatten() for p in m.get_param(which=kind).values()]
            if not ps:
                continue
            v = torch.cat(ps)
            rows.append(
                {
                    "workdir": str(workdir),
                    "sent": (
                        "difference"
                        if delta.get("path") and not delta.get("init_only")
                        else "absolute"
                    ),
                    "l1_bits": float(delta.get("l1_bits", 0.0)),
                    "module": module,
                    "kind": kind,
                    "n": v.numel(),
                    "q_step": float(getattr(q, kind)),
                    "expgol": int(getattr(g, kind)),
                    "nonzero": float((v != 0).float().mean()),
                    "mean_abs": float(v.abs().mean()),
                    "bits": int(
                        expgolomb_bits(v / float(getattr(q, kind)), int(getattr(g, kind))).sum()
                    ),
                }
            )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("workdirs", nargs="+", type=Path)
    ap.add_argument("--modules", nargs="+", default=["arm", "ifce"])
    args = ap.parse_args()
    import_coolchic()
    print(
        f"{'module':10s} {'kind':6s} {'n':>5s} {'q':>8s} {'k':>2s} {'nonzero':>7s} {'|p|':>7s} "
        f"{'bits':>6s}"
    )
    for wd in args.workdirs:
        if not (wd / "0000-frame_encoder.pt").is_file():
            print(f"{wd}: not finished, skipped")
            continue
        rows = stats(wd, tuple(args.modules))
        total = sum(r["bits"] for r in rows)
        print(f"{wd} ({rows[0]['sent']}, l1_bits {rows[0]['l1_bits']:g}, {total} bits)")
        for r in rows:
            print(
                f"{r['module']:10s} {r['kind']:6s} {r['n']:5d} {r['q_step']:8.5f} {r['expgol']:2d} "
                f"{r['nonzero']:7.3f} {r['mean_abs']:7.4f} {r['bits']:6d}"
            )


if __name__ == "__main__":
    main()
