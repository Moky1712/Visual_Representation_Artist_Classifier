from collections import Counter

from PIL import Image

from artnet import data

from .conftest import ARTISTS, IMAGES_PER_ARTIST


def test_clean_artist_name_repairs_mojibake():
    assert data.clean_artist_name("Albrecht_Du╠êrer") == "Albrecht_Durer"
    assert data.clean_artist_name("Albrecht_Dürer") == "Albrecht_Durer"
    assert data.clean_artist_name("Pierre-Auguste_Renoir") == "Pierre-Auguste_Renoir"


def test_scan_removes_duplicate_folder(raw_dataset):
    samples, removed = data.scan_dataset(raw_dataset)
    assert removed == IMAGES_PER_ARTIST
    assert len(samples) == len(ARTISTS) * IMAGES_PER_ARTIST
    assert Counter(a for _, a in samples)["Albrecht_Durer"] == IMAGES_PER_ARTIST


def test_cache_keeps_aspect_ratio(raw_dataset, tmp_path):
    cached = data.build_cache(raw_dataset, tmp_path, short_side=64)
    for path, _ in cached[:10]:
        with Image.open(path) as img:
            assert min(img.size) <= 64
            assert img.size[0] != img.size[1] or min(img.size) < 64


def test_split_is_disjoint_and_stratified(raw_dataset, tmp_path):
    cached = data.build_cache(raw_dataset, tmp_path, short_side=64)
    rows = data.split_samples(cached, val_frac=0.2, test_frac=0.2, seed=0)
    by_split = {s: {p for p, _, sp in rows if sp == s} for s in ("train", "val", "test")}
    assert not by_split["train"] & by_split["val"]
    assert not by_split["train"] & by_split["test"]
    assert not by_split["val"] & by_split["test"]
    for split in ("train", "val", "test"):
        assert {a for _, a, s in rows if s == split} == {data.clean_artist_name(a) for a in ARTISTS}
