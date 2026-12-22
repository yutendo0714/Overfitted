import pytest

from overfitted.data import IMAGE_SETS, list_images, load_image
from overfitted.paths import DATA_ROOT

pytestmark = pytest.mark.skipif(not DATA_ROOT.exists(), reason=f"{DATA_ROOT} not available")


@pytest.mark.parametrize("name", sorted(IMAGE_SETS))
def test_image_set_complete(name):
    assert len(list_images(name)) == IMAGE_SETS[name].count


def test_load_kodak_range_and_shape():
    x = load_image(list_images("kodak")[0])
    assert x.shape == (1, 3, 512, 768)
    assert 0.0 <= x.min().item() and x.max().item() <= 1.0
