#!/usr/bin/env python
"""What the ARM + IFCE of encoded images send (E0048): per module, the q-step and exp-Golomb count
Cool-chic chose, the share of nonzero parameters after quantization, and their mean |value|. For a
delta-ARM encode (delta_arm.json with a path next to the frame encoder, not init_only) the
parameters are the difference from the shared ARM; otherwise (init_only: only started from the
shared ARM) they are the ARM itself.

    python scripts/arm/delta_stats.py outputs/E0048/kodak/kodim23/*/rep0/lmbda-0.02 \
        outputs/E0001/kodak/kodim23/lmbda-0.02
"""

import argparse
import json
from pathlib import Path

import torch

from overfitted.coolchic import import_coolchic


def stats(workdir: Path) -> list[dict]:
    from coolchic.component.frame import load_frame_encoder

    fe = load_frame_encoder(str(workdir / "0000-frame_encoder.pt"))
    cc = fe.coolchic_enc["residue"]
    meta = workdir / "delta_arm.json"
    delta = json.loads(meta.read_text()) if meta.exists() else {}
    rows = []
    for module in ("arm", "ifce"):
        m = getattr(cc, module)
        q = getattr(cc.nn_q_step, module)
        g = getattr(cc.nn_expgol_cnt, module)
        for kind in ("weight", "bias"):
            ps = [p.detach().flatten() for n, p in m.named_parameters() if n.endswith(kind)]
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
                }
            )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("workdirs", nargs="+", type=Path)
    args = ap.parse_args()
    import_coolchic()
    print(f"{'module':6s} {'kind':6s} {'n':>5s} {'q':>8s} {'k':>2s} {'nonzero':>7s} {'|p|':>7s}")
    for wd in args.workdirs:
        if not (wd / "0000-frame_encoder.pt").is_file():
            print(f"{wd}: not finished, skipped")
            continue
        rows = stats(wd)
        print(f"{wd} ({rows[0]['sent']}, l1_bits {rows[0]['l1_bits']:g})")
        for r in rows:
            print(
                f"{r['module']:6s} {r['kind']:6s} {r['n']:5d} {r['q_step']:8.5f} {r['expgol']:2d} "
                f"{r['nonzero']:7.3f} {r['mean_abs']:7.4f}"
            )


if __name__ == "__main__":
    main()
