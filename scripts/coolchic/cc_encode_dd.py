#!/usr/bin/env python
"""cc_encode.py with a Dynamic Dictionary mixture in the latent rate (joint RD optimisation)
and / or a shared ARM (E0045).

    cd third_party/Cool-Chic && python /path/to/cc_encode_dd.py --dd '{"alpha": 0.1, ...}' \
        [--shared-arm outputs/E0044/fixed-latent/hop.pt] [--arm-switch '{"itr": 3000}'] \
        <usual cc_encode.py arguments>

See src/overfitted/coolchic/dd_patch.py for the DD settings. With --dd '{}' or alpha 0 this is
plain cc_encode.py (same code path, useful as the control). --shared-arm: the residue ARM and
IFCE are a frozen shared model, not counted in the network rate
(src/overfitted/coolchic/shared_arm_patch.py). --arm-switch (E0047): the ARM trains as usual and
is switched to the shared one (or, with "keep": true and no --shared-arm, frozen as it is) after a
main training phase, followed by an extra phase (shared_arm_patch.enable's switch).
--delta-arm '{"path": ..., "init_only": false, "l1_bits": 0}' (E0048): the ARM is sent as a
difference from a shared ARM (path null: no shared ARM), optionally with an L1 rate proxy on what
is sent (src/overfitted/coolchic/delta_arm_patch.py; encoder side only: add --nobitstream).
"""

import json
import runpy
import sys
from pathlib import Path

from overfitted.coolchic import COOLCHIC_ROOT, dd_patch, import_coolchic
from overfitted.paths import PROJECT_ROOT


def _lmbda(argv: list[str]) -> float | None:
    """The encode's --lmbda (cc_encode.py's default is 1e-3)."""
    for i, a in enumerate(argv):
        if a.startswith("--lmbda="):
            return float(a.split("=", 1)[1])
        if a == "--lmbda" and i + 1 < len(argv):
            return float(argv[i + 1])
    return 1e-3


def main() -> None:
    argv = sys.argv[1:]
    dd = {}
    if "--dd" in argv:
        i = argv.index("--dd")
        dd = json.loads(argv[i + 1])
        argv = argv[:i] + argv[i + 2 :]
    shared_arm = None
    if "--shared-arm" in argv:
        i = argv.index("--shared-arm")
        shared_arm = argv[i + 1]
        argv = argv[:i] + argv[i + 2 :]
    switch = None
    if "--arm-switch" in argv:
        i = argv.index("--arm-switch")
        switch = json.loads(argv[i + 1])
        argv = argv[:i] + argv[i + 2 :]
    delta = None
    if "--delta-arm" in argv:
        i = argv.index("--delta-arm")
        delta = json.loads(argv[i + 1])
        argv = argv[:i] + argv[i + 2 :]
    import_coolchic()
    if delta:
        from overfitted.coolchic import delta_arm_patch

        dpath = delta.get("path")
        if dpath is not None:
            dpath = Path(dpath)
            dpath = dpath if dpath.is_absolute() else PROJECT_ROOT / dpath
        delta_arm_patch.enable(
            dpath,
            init_only=bool(delta.get("init_only")),
            l1_bits=float(delta.get("l1_bits", 0.0)),
            lmbda=_lmbda(argv),
        )
        print(f"[cc_encode_dd] ARM as a difference from a shared ARM: {delta}", flush=True)
        workdir = next((a.split("=", 1)[1] for a in argv if a.startswith("--workdir=")), None)
        if workdir:
            Path(workdir).mkdir(parents=True, exist_ok=True)
            (Path(workdir) / "delta_arm.json").write_text(json.dumps(delta, sort_keys=True))
    if shared_arm or switch:
        from overfitted.coolchic import shared_arm_patch

        path = None
        if shared_arm:
            path = Path(shared_arm)
            path = path if path.is_absolute() else PROJECT_ROOT / path
        shared_arm_patch.enable(path, switch=switch)
        print(
            f"[cc_encode_dd] shared ARM (frozen, not sent): {shared_arm or 'own (keep)'}"
            f"{f', switch {switch}' if switch else ', from the start'}",
            flush=True,
        )
    if dd and float(dd.get("alpha", 0)) > 0:
        dd_patch.enable(dd)
        print(f"[cc_encode_dd] Dynamic Dictionary rate enabled: {dd}", flush=True)
        if dd.get("rule", "window") in ("search", "random") or dd.get("no_compile"):
            import torch

            torch.compile = lambda model=None, *a, **k: model  # search is not compile friendly
            print("[cc_encode_dd] torch.compile disabled", flush=True)
    else:
        print("[cc_encode_dd] DD disabled (plain Cool-chic)", flush=True)
    sys.argv = [str(COOLCHIC_ROOT / "cc_encode.py"), *argv]
    runpy.run_path(str(COOLCHIC_ROOT / "cc_encode.py"), run_name="__main__")
    workdir = next((a.split("=", 1)[1] for a in argv if a.startswith("--workdir=")), None)
    if workdir and dd_patch.dump(Path(workdir) / "dd_params.json"):
        print(f"[cc_encode_dd] learnt DD parameters written to {workdir}dd_params.json", flush=True)


if __name__ == "__main__":
    main()
