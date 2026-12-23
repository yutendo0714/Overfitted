#!/usr/bin/env python
"""cc_encode_dd.py with a decodable delta ARM and the exact network rate (E0051).

    cd third_party/Cool-Chic && python /path/to/cc_encode_delta.py \\
        --delta-codec '{"exact_rate": true}' \\
        --dd '{}' --delta-arm '{"path": "outputs/E0044/fixed-latent/hop.pt", "l1_bits": 64}' \\
        <usual cc_encode.py arguments, with the bitstream>

The rest of the arguments go to cc_encode_dd.py. Right after it enables delta_arm_patch, the
quantization and the bitstream are patched to send the ARM + IFCE as integers relative to the
shared ARM on the sent q-step grid (src/overfitted/coolchic/delta_codec.py): the bitstream
decodes with scripts/coolchic/cc_decode_delta.py and the same shared ARM. exact_rate (default
true): the network rate in the q-step search, RDOQ and the results is the bitstream's code length.
Without --delta-arm (or with init_only) only the exact rate is installed: the control.
--syn-l1 '{"bits": 16}' (E0052): the same L1 rate proxy on the synthesis
(src/overfitted/coolchic/syn_l1_patch.py). --qat '{"shift": 1}' (E0054; optional "modules", a
subset of ["arm", "ifce", "synthesis"], "start", the share of the --n_itr iterations after
which the noise begins, and "mode", "noise" or "ste"): uniform noise of HOP's q-step times
2^shift on the sent networks in training, or rounding to it straight-through
(src/overfitted/coolchic/nn_qat_patch.py). The settings are written to
<workdir>/delta_codec.json.
"""

import json
import runpy
import sys
from pathlib import Path

from overfitted.coolchic import import_coolchic

DD_ENTRY = Path(__file__).with_name("cc_encode_dd.py")


def _lmbda(argv: list[str]) -> float:
    """The encode's --lmbda (cc_encode.py's default is 1e-3), as cc_encode_dd.py reads it."""
    for i, a in enumerate(argv):
        if a.startswith("--lmbda="):
            return float(a.split("=", 1)[1])
        if a == "--lmbda" and i + 1 < len(argv):
            return float(argv[i + 1])
    return 1e-3


def _n_itr(argv: list[str]) -> int | None:
    """The encode's --n_itr, if given."""
    for i, a in enumerate(argv):
        if a.startswith("--n_itr="):
            return int(a.split("=", 1)[1])
        if a == "--n_itr" and i + 1 < len(argv):
            return int(argv[i + 1])
    return None


def main() -> None:
    argv = sys.argv[1:]
    codec = {}
    if "--delta-codec" in argv:
        i = argv.index("--delta-codec")
        codec = json.loads(argv[i + 1])
        argv = argv[:i] + argv[i + 2 :]
    unknown = set(codec) - {"exact_rate"}
    if unknown:
        raise ValueError(f"unknown --delta-codec keys {sorted(unknown)}")
    exact = bool(codec.get("exact_rate", True))
    syn_l1 = None
    if "--syn-l1" in argv:
        i = argv.index("--syn-l1")
        syn_l1 = json.loads(argv[i + 1])
        argv = argv[:i] + argv[i + 2 :]
        if set(syn_l1) != {"bits"}:
            raise ValueError(f"--syn-l1 takes {{'bits': ...}}, got {syn_l1}")
    qat = None
    if "--qat" in argv:
        i = argv.index("--qat")
        qat = json.loads(argv[i + 1])
        argv = argv[:i] + argv[i + 2 :]
        if "shift" not in qat or set(qat) - {"shift", "modules", "start", "mode"}:
            raise ValueError(f"--qat takes {{'shift', 'modules', 'start', 'mode'}}, got {qat}")

    import_coolchic()
    from overfitted.coolchic import delta_arm_patch, delta_codec

    delta = None
    if "--delta-arm" in argv:
        delta = json.loads(argv[argv.index("--delta-arm") + 1])
    if delta and delta.get("path") is not None and not delta.get("init_only"):
        enable = delta_arm_patch.enable

        def enable_then_codec(path, *args, **kwargs):
            enable(path, *args, **kwargs)
            delta_codec.install(path, exact_rate=exact)
            print(f"[cc_encode_delta] decodable delta ARM ({path}), exact rate {exact}", flush=True)

        delta_arm_patch.enable = enable_then_codec
    else:
        delta_codec.install(None, exact_rate=exact)
        print(f"[cc_encode_delta] no shared ARM to code against: exact rate {exact}", flush=True)
    if syn_l1:
        from overfitted.coolchic import syn_l1_patch

        syn_l1_patch.enable(float(syn_l1["bits"]), _lmbda(argv))
        print(f"[cc_encode_delta] L1 on the synthesis: {syn_l1}", flush=True)
    if qat:
        from overfitted.coolchic import nn_qat_patch

        kw = {"modules": tuple(qat["modules"])} if "modules" in qat else {}
        if qat.get("start"):
            kw.update(start=float(qat["start"]), n_itr=_n_itr(argv))
        if "mode" in qat:
            kw["mode"] = str(qat["mode"])
        q = nn_qat_patch.enable(_lmbda(argv), float(qat["shift"]), **kw)
        print(f"[cc_encode_delta] quantization-aware training: {qat}, steps {q}", flush=True)
    if "--nobitstream" in argv:
        print("[cc_encode_delta] warning: --nobitstream, nothing is decoded", flush=True)

    workdir = next((a.split("=", 1)[1] for a in argv if a.startswith("--workdir=")), None)
    if workdir:
        Path(workdir).mkdir(parents=True, exist_ok=True)
        (Path(workdir) / "delta_codec.json").write_text(
            json.dumps({"exact_rate": exact, "syn_l1": syn_l1, "qat": qat}, sort_keys=True)
        )
    sys.argv = [str(DD_ENTRY), *argv]
    runpy.run_path(str(DD_ENTRY), run_name="__main__")


if __name__ == "__main__":
    main()
