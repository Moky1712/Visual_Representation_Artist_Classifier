import shutil

import numpy as np
import pytest
from PIL import Image

ARTISTS = ["Claude_Monet", "Piet_Mondrian", "Vincent_van_Gogh", "Albrecht_Dürer"]
IMAGES_PER_ARTIST = 14


def fake_painting(artist_idx, seed):
    rng = np.random.default_rng(seed)
    h, w = rng.integers(90, 160, size=2)
    base = np.zeros((h, w, 3))
    base[..., artist_idx % 3] = 0.7
    stripes = np.sin(np.arange(w) * (artist_idx + 1) * 0.4)[None, :, None]
    image = np.clip(base + 0.25 * stripes + 0.1 * rng.standard_normal((h, w, 3)), 0, 1)
    return Image.fromarray((image * 255).astype(np.uint8))


@pytest.fixture(scope="session")
def raw_dataset(tmp_path_factory):
    """A tiny stand-in for the Kaggle folder, including its duplicated Dürer folder."""
    root = tmp_path_factory.mktemp("raw")
    for a, artist in enumerate(ARTISTS):
        folder = root / artist
        folder.mkdir()
        for i in range(IMAGES_PER_ARTIST):
            fake_painting(a, seed=a * 100 + i).save(folder / f"{artist}_{i}.jpg")

    mojibake = "Albrecht_Dürer".encode("utf-8").decode("cp437")
    shutil.copytree(root / "Albrecht_Dürer", root / mojibake)
    return root
