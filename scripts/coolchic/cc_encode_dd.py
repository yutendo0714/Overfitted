#!/usr/bin/env python
"""cc_encode.py with a Dynamic Dictionary mixture in the latent rate (joint RD optimisation)
and / or a shared ARM (E0045).

    cd third_party/Cool-Chic && python /path/to/cc_encode_dd.py --dd '{"alpha": 0.1, ...}' \
        [--shared-arm outputs/E0044/fixed-latent/hop.pt] <usual cc_encode.py arguments>

See src/overfitted/coolchic/dd_patch.py for the DD settings. With --dd '{}' or alpha 0 this is
plain cc_encode.py (same code path, useful as the control). --shared-arm: the residue ARM and
IFCE are a frozen shared model, not counted in the network rate
(src/overfitted/coolchic/shared_arm_patch.py).
"""

import json
import runpy
import sys
from pathlib import Path

from overfitted.coolchic import COOLCHIC_ROOT, dd_patch, import_coolchic
from overfitted.paths import PROJECT_ROOT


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
    import_coolchic()
    if shared_arm:
        from overfitted.coolchic import shared_arm_patch

        path = Path(shared_arm)
        shared_arm_patch.enable(path if path.is_absolute() else PROJECT_ROOT / path)
        print(f"[cc_encode_dd] shared ARM (frozen, not sent): {shared_arm}", flush=True)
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
