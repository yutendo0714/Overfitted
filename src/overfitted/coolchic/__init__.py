"""Glue code around the reference Cool-chic implementation in third_party/Cool-Chic.

Cool-chic is not installed as a package: `import_coolchic()` puts its root on sys.path so that
`import coolchic...` works, and `encode.py` drives its command-line encoder (cc_encode.py).
"""

import sys
from pathlib import Path

from ..paths import PROJECT_ROOT

COOLCHIC_ROOT = PROJECT_ROOT / "third_party" / "Cool-Chic"
COOLCHIC_COMMIT = "a6fe38a414dd098b39c41636bd6e423626402f7e"  # v5.0.1+, see third_party/README.md


def import_coolchic() -> Path:
    """Make `import coolchic` work and return the Cool-chic root."""
    if not (COOLCHIC_ROOT / "coolchic").is_dir():
        raise FileNotFoundError(
            f"{COOLCHIC_ROOT} is missing; run scripts/setup/fetch_third_party.sh"
        )
    root = str(COOLCHIC_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    return COOLCHIC_ROOT
