"""Canonical filesystem locations; override with environment variables (scripts/activate.sh)."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("OVF_DATA_ROOT", "/dpl"))
OUTPUT_ROOT = Path(os.environ.get("OVF_OUTPUT_ROOT", PROJECT_ROOT / "outputs"))
DOCS_ROOT = PROJECT_ROOT / "docs"
CONFIG_ROOT = PROJECT_ROOT / "configs"
