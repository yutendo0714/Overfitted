"""Canonical filesystem locations; override with environment variables (scripts/activate.sh)."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("OVF_DATA_ROOT", "/dpl"))
OUTPUT_ROOT = Path(os.environ.get("OVF_OUTPUT_ROOT", PROJECT_ROOT / "outputs"))
DOCS_ROOT = PROJECT_ROOT / "docs"
CONFIG_ROOT = PROJECT_ROOT / "configs"


def workdir_meta(workdir: str | Path) -> dict:
    """Set, image stem, tag and lambda of a Cool-chic work directory.

    Layouts: <exp>/<set>/<stem>/lmbda-<l> (E0001, E0013, E0030) and
    <exp>/<set>/<stem>/<variant>/rep<r>/lmbda-<l> (encode_batch variants: E0033, E0040).
    The stem is read from the decoded image (0000-decoded-<stem>.png) when there is one, so the
    variant and repetition directories are not taken for the image; tag is the path below it.
    """
    parts = Path(workdir).parts
    i = len(parts) - 2
    pngs = sorted(Path(workdir).glob("*-decoded-*.png"))
    if pngs:
        stem = pngs[0].stem.split("-decoded-", 1)[1]
        if stem in parts:
            i = len(parts) - 1 - parts[::-1].index(stem)
    tag = "/".join(parts[i + 1 :])
    last = parts[-1]
    lmbda = float(last.split("-", 1)[1]) if last.startswith("lmbda-") else float("nan")
    return {"set": parts[i - 1], "stem": parts[i], "tag": tag, "lmbda": lmbda}
