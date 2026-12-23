#!/usr/bin/env python
"""cc_decode.py for a bitstream of cc_encode_delta.py (E0051): the decoder holds the shared ARM.

    python scripts/coolchic/cc_decode_delta.py --shared outputs/E0044/fixed-latent/hop.pt \\
        -i bitstream.cool -o decoded.ppm

decode_network adds round(s / q) to the decoded ARM / IFCE integers (s: the shared weights, q: the
sent q-steps; src/overfitted/coolchic/delta_codec.py). Everything else is cc_decode.py.
"""

import runpy
import sys
from pathlib import Path

from overfitted.coolchic import COOLCHIC_ROOT, import_coolchic
from overfitted.paths import PROJECT_ROOT


def main() -> None:
    argv = sys.argv[1:]
    if "--shared" not in argv:
        raise SystemExit("--shared <shared ARM .pt> is required")
    i = argv.index("--shared")
    shared = Path(argv[i + 1])
    shared = shared if shared.is_absolute() else PROJECT_ROOT / shared
    argv = argv[:i] + argv[i + 2 :]
    import_coolchic()
    from overfitted.coolchic import delta_codec

    delta_codec.install_decoder(shared)
    sys.argv = [str(COOLCHIC_ROOT / "cc_decode.py"), *argv]
    runpy.run_path(str(COOLCHIC_ROOT / "cc_decode.py"), run_name="__main__")


if __name__ == "__main__":
    main()
