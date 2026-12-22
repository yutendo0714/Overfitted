"""scripts/coolchic/encode_batch.py: per-job shared ARM paths (E0045)."""

import sys

from overfitted.paths import PROJECT_ROOT

sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "coolchic"))
from encode_batch import shared_arm_path  # noqa: E402


def test_shared_arm_path_names_image_and_lambda():
    t = "outputs/E0045/arms/own-{image}-lmbda-{lmbda}.pt"
    assert shared_arm_path(t, "kodim01", 0.02) == "outputs/E0045/arms/own-kodim01-lmbda-0.02.pt"
    assert shared_arm_path(t, "kodim23", 1e-4) == "outputs/E0045/arms/own-kodim23-lmbda-0.0001.pt"
    assert shared_arm_path("outputs/E0044/fixed-latent/hop.pt", "x", 1e-3).endswith("hop.pt")
    assert shared_arm_path(None, "kodim01", 0.02) is None
