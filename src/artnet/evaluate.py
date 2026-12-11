import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader

from . import data
from .utils import load_run, save_json


@torch.no_grad()
def predict(model, loader, device, tta=False):
    """Return (class probabilities, labels) for every image in the loader.

    With tta=True the loader must yield five crops per image; each crop and
    its mirror image are scored and the ten probability vectors averaged.
    """
    model.eval()
    all_probs, all_labels = [], []
    for images, labels in loader:
        images = images.to(device)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            if tta:
                batch, crops = images.shape[:2]
                flat = images.flatten(0, 1)
                probs = model(flat).float().softmax(1) + model(flat.flip(3)).float().softmax(1)
                probs = probs.view(batch, crops, -1).mean(1) / 2
            else:
                probs = model(images).float().softmax(1)
        all_probs.append(probs.cpu())
        all_labels.append(labels)
    return torch.cat(all_probs).numpy(), torch.cat(all_labels).numpy()


def compute_metrics(probs, labels):
    preds = probs.argmax(1)
    k = min(5, probs.shape[1])
    top5 = np.any(np.argsort(-probs, axis=1)[:, :k] == labels[:, None], axis=1).mean()
    return {
        "top1": float((preds == labels).mean()),
        "top5": float(top5),
        "balanced_acc": float(balanced_accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro")),
    }


def plot_confusion(cm, classes, path):
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(16, 14))
    im = ax.imshow(norm, cmap="viridis", vmin=0, vmax=1)
    names = [c.replace("_", " ") for c in classes]
    ax.set_xticks(range(len(classes)), names, rotation=90, fontsize=7)
    ax.set_yticks(range(len(classes)), names, fontsize=7)
    ax.set_xlabel("Predicted artist")
    ax.set_ylabel("True artist")
    ax.set_title("Test-set confusion matrix (each row sums to 1)")
    fig.colorbar(im, ax=ax, fraction=0.03, label="Fraction of the true artist's paintings")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def most_confused(cm, classes, top=15):
    off_diag = cm.copy()
    np.fill_diagonal(off_diag, 0)
    pairs = np.dstack(np.unravel_index(np.argsort(-off_diag, axis=None), cm.shape))[0][:top]
    return [(classes[t], classes[p], int(off_diag[t, p])) for t, p in pairs if off_diag[t, p] > 0]


def evaluate(run_dir, split="test", tta=True, batch_size=32, num_workers=4):
    run_dir = Path(run_dir)
    model, classes, config = load_run(run_dir)
    device = next(model.parameters()).device
    artist_to_idx = {a: i for i, a in enumerate(classes)}

    rows = data.load_split(run_dir / "split.csv")
    paths, labels = data.subset(rows, split, artist_to_idx)
    if tta:
        transform = data.tta_transform(config["crop_size"], config["eval_resize"])
    else:
        transform = data.eval_transform(config["crop_size"], config["eval_resize"])
    loader = DataLoader(data.ArtworkDataset(paths, labels, transform), batch_size, num_workers=num_workers)

    probs, labels = predict(model, loader, device, tta=tta)
    metrics = compute_metrics(probs, labels)
    preds = probs.argmax(1)
    cm = confusion_matrix(labels, preds, labels=range(len(classes)))

    out_dir = run_dir / f"eval_{split}"
    out_dir.mkdir(exist_ok=True)
    save_json(metrics, out_dir / "metrics.json")
    plot_confusion(cm, classes, out_dir / "confusion_matrix.png")

    report = classification_report(labels, preds, labels=range(len(classes)), target_names=classes,
                                   output_dict=True, zero_division=0)
    with open(out_dir / "per_artist.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["artist", "precision", "recall", "f1", "n_test_images"])
        for name in classes:
            r = report[name]
            writer.writerow([name, f"{r['precision']:.3f}", f"{r['recall']:.3f}", f"{r['f1-score']:.3f}", int(r["support"])])

    print(f"{split} set ({len(labels)} images, TTA={'on' if tta else 'off'})")
    for key, value in metrics.items():
        print(f"  {key:13s} {value:.2%}")
    print("Most frequent confusions (true -> predicted, count):")
    for true, pred, count in most_confused(cm, classes):
        print(f"  {true} -> {pred}: {count}")
    return metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate a trained ArtNet run.")
    parser.add_argument("--run", required=True, help="Run folder created by artnet.train")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--no-tta", action="store_true", help="Score a single centre crop instead of 10 crops")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args(argv)
    evaluate(args.run, args.split, not args.no_tta, args.batch_size, args.num_workers)


if __name__ == "__main__":
    main()
