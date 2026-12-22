#!/usr/bin/env python
"""Write a Cool-chic ARM + IFCE as a shared-ARM checkpoint (the format of scripts/arm/shared_arm.py,
read by overfitted.coolchic.shared_arm_patch), for the controls of E0045:

  own   the ARM + IFCE of an encoded image (a state such as outputs/E0001/kodak/kodim01/
        lmbda-0.02), frozen in a new encode of the same image (oracle: the decoder already knows the
        ARM this image ended with) or of another image (transplant: one image's trained ARM);
  init  Cool-chic's own initialisation of the ARM + IFCE, seeded (a random, untrained ARM).

    python scripts/arm/export_arm.py own outputs/E0001/kodak/kodim01/lmbda-0.02 out.pt
    python scripts/arm/export_arm.py init outputs/E0001/kodak/kodim01/lmbda-0.02 out.pt --seed 0

The state only gives the structure for `init`. Names and shapes follow --like (default: E0044's
hop model, Cool-chic's HOP ARM); a mismatch is an error.
"""

import argparse
from pathlib import Path

import torch

from overfitted.coolchic import import_coolchic, shared_arm_patch
from overfitted.paths import PROJECT_ROOT


def export(kind: str, state: Path, out: Path, like: Path, seed: int = 0) -> dict:
    import_coolchic()
    from coolchic.component.frame import load_frame_encoder

    ref = torch.load(like, map_location="cpu", weights_only=False)
    fe = load_frame_encoder(str(state / "0000-frame_encoder.pt"))
    fe.to_device("cpu")
    cc = fe.coolchic_enc["residue"]
    if kind == "init":
        torch.manual_seed(seed)
        for module in (cc.arm, cc.ifce):
            for m in module.modules():
                if type(m).__name__ == "ArmLinear":
                    m.initialize_parameters()
    arm_sd = {k: v.detach().clone() for k, v in cc.arm.state_dict().items()}
    sd = {}
    for src, dst in shared_arm_patch._mapping(ref["state_dict"]).items():
        sd[src] = arm_sd[dst]
    ifce_grids = [g for g, c in enumerate(ref["shape"]["n_ifce_in"]) if c > 0]
    for k, g in enumerate(ifce_grids):
        lin = cc.ifce.arms[cc.ifce.index_to_arm[g]].mlp[0]
        sd[f"ifce.{k}.weight"] = lin.weight.detach().clone()
        sd[f"ifce.{k}.bias"] = lin.bias.detach().clone()
    if set(sd) != set(ref["state_dict"]):
        raise ValueError(f"keys differ from {like}: {sorted(set(sd) ^ set(ref['state_dict']))}")
    for k, v in sd.items():
        if v.shape != ref["state_dict"][k].shape:
            raise ValueError(f"{k}: {tuple(v.shape)} vs {tuple(ref['state_dict'][k].shape)}")
    spec = {**ref["spec"], "name": out.stem, "kind": kind, "source": str(state)}
    if kind == "init":
        spec["seed"] = seed
    ck = {"spec": spec, "shape": ref["shape"], "state_dict": sd}
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ck, out)
    return ck


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("kind", choices=["own", "init"])
    ap.add_argument("state", type=Path, help="Cool-chic workdir with 0000-frame_encoder.pt")
    ap.add_argument("out", type=Path)
    ap.add_argument("--like", type=Path, default=Path("outputs/E0044/fixed-latent/hop.pt"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    def rel(p: Path) -> Path:
        return p if p.is_absolute() else PROJECT_ROOT / p

    ck = export(a.kind, rel(a.state), rel(a.out), rel(a.like), a.seed)
    n = sum(v.numel() for v in ck["state_dict"].values())
    print(f"{a.out}: {a.kind} from {a.state}, {n} parameters")


if __name__ == "__main__":
    main()
