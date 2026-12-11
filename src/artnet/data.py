import csv
import hashlib
import os
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFile
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from torchvision import transforms

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def clean_artist_name(raw_name: str) -> str:
    """Turn a folder name into a plain-ASCII artist name.

    The Kaggle dataset ships one Dürer folder whose name was saved as
    UTF-8 bytes read back as cp437 ("Albrecht_Du╠êrer"). Re-encoding it
    recovers the real name, so both Dürer folders map to "Albrecht_Durer".
    """
    try:
        raw_name = raw_name.encode("cp437").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        pass
    ascii_name = unicodedata.normalize("NFKD", raw_name).encode("ascii", "ignore").decode("ascii")
    return ascii_name.replace(" ", "_")


def file_digest(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def scan_dataset(raw_dir: Path):
    """Return (path, artist) pairs with byte-identical duplicates removed.

    The dataset contains every Dürer painting twice. Keeping both copies puts
    the same painting in train and test, which inflates the measured accuracy.
    """
    candidates = []
    for folder in sorted(Path(raw_dir).iterdir()):
        if not folder.is_dir():
            continue
        artist = clean_artist_name(folder.name)
        for path in sorted(folder.iterdir()):
            if path.suffix.lower() in IMAGE_SUFFIXES:
                candidates.append((path, artist))

    with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as pool:
        digests = list(pool.map(lambda item: file_digest(item[0]), candidates))

    seen = set()
    samples = []
    for (path, artist), digest in zip(candidates, digests):
        if digest in seen:
            continue
        seen.add(digest)
        samples.append((path, artist))

    removed = len(candidates) - len(samples)
    return samples, removed


def resize_short_side(img: Image.Image, short_side: int) -> Image.Image:
    w, h = img.size
    scale = short_side / min(w, h)
    if scale >= 1:
        return img
    return img.resize((round(w * scale), round(h * scale)), Image.Resampling.LANCZOS)


def build_cache(raw_dir, cache_dir, short_side=384):
    """Copy the dataset into cache_dir, resized so the shorter side is `short_side`.

    Aspect ratio is preserved: squashing a painting to a square distorts
    brush strokes and composition, which are exactly the cues that identify
    an artist.
    Returns a list of (cached_path, artist).
    """
    raw_dir, cache_dir = Path(raw_dir), Path(cache_dir)
    samples, removed = scan_dataset(raw_dir)
    print(f"Found {len(samples)} unique images ({removed} duplicates removed)")

    def cache_one(item):
        src, artist = item
        dst = cache_dir / artist / f"{src.stem}.jpg"
        if not dst.exists():
            try:
                with Image.open(src) as img:
                    img = resize_short_side(img.convert("RGB"), short_side)
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    img.save(dst, "JPEG", quality=95)
            except Exception as err:
                print(f"Skipping unreadable image {src}: {err}")
                return None
        return str(dst), artist

    with ThreadPoolExecutor(max_workers=(os.cpu_count() or 4) * 2) as pool:
        cached = [r for r in pool.map(cache_one, samples) if r is not None]
    return cached


def split_samples(samples, val_frac=0.15, test_frac=0.15, seed=42):
    """Stratified train / val / test split.

    The validation set picks the best epoch; the test set is only used once at
    the end, so the reported number is not biased by checkpoint selection.
    """
    paths = [p for p, _ in samples]
    artists = [a for _, a in samples]
    train_p, rest_p, train_a, rest_a = train_test_split(
        paths, artists, test_size=val_frac + test_frac, stratify=artists, random_state=seed
    )
    val_p, test_p, val_a, test_a = train_test_split(
        rest_p, rest_a, test_size=test_frac / (val_frac + test_frac), stratify=rest_a, random_state=seed
    )
    rows = [(p, a, "train") for p, a in zip(train_p, train_a)]
    rows += [(p, a, "val") for p, a in zip(val_p, val_a)]
    rows += [(p, a, "test") for p, a in zip(test_p, test_a)]
    return rows


def save_split(rows, path):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "artist", "split"])
        writer.writerows(rows)


def load_split(path):
    with open(path, newline="") as f:
        return [(r["path"], r["artist"], r["split"]) for r in csv.DictReader(f)]


def subset(rows, split, artist_to_idx):
    chosen = [(p, artist_to_idx[a]) for p, a, s in rows if s == split]
    paths, labels = zip(*chosen)
    return list(paths), list(labels)


def class_weights(train_labels, num_classes, power=0.5):
    """Inverse-frequency class weights, softened by `power` and normalised to mean 1."""
    counts = np.bincount(train_labels, minlength=num_classes)
    weights = (len(train_labels) / (num_classes * np.maximum(counts, 1))) ** power
    return torch.tensor(weights / weights.mean(), dtype=torch.float32)


class ArtworkDataset(Dataset):
    def __init__(self, paths, labels, transform=None):
        self.paths = paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, self.labels[idx]


def train_transform(crop_size=224):
    # No hue jitter: colour palette is one of the strongest artist cues.
    return transforms.Compose([
        transforms.RandomResizedCrop(crop_size, scale=(0.2, 1.0), ratio=(3 / 4, 4 / 3)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomApply([transforms.ColorJitter(brightness=0.1, contrast=0.1)], p=0.3),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def eval_transform(crop_size=224, resize=288):
    # Random crops cover ~60% of the image on average, so paintings look larger
    # during training than after a plain resize. Resizing to 288 instead of 256
    # at test time roughly matches that apparent scale (the "FixRes" effect).
    return transforms.Compose([
        transforms.Resize(resize),
        transforms.CenterCrop(crop_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def tta_transform(crop_size=224, resize=288):
    """Five crops (corners + centre); flips are added at prediction time."""
    to_tensor = transforms.Compose([transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    return transforms.Compose([
        transforms.Resize(resize),
        transforms.FiveCrop(crop_size),
        transforms.Lambda(lambda crops: torch.stack([to_tensor(c) for c in crops])),
    ])


def denormalize(images: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(IMAGENET_MEAN, device=images.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=images.device).view(1, 3, 1, 1)
    return (images * std + mean).clamp(0, 1)
