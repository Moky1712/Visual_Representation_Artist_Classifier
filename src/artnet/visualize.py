"""Explain what the trained network uses to recognise each artist.

For every artist this builds one "card" with three rows:

1. What the artist's paintings look like: two training paintings and their
   real colour palette (k-means over pixels).
2. What the network has learned, rendered with Lucent feature visualisation:
   the brushwork channel and motif channel that contribute most to this
   artist's prediction, and the artist class itself. These images are shown
   exactly as rendered, with no recolouring.
3. Evidence from real paintings: the validation patches that excite those two
   channels most (from any artist, so you can see whether a channel is truly
   specific), and a Grad-CAM heat map of where the model looks in a test
   painting.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from lucent.optvis import objectives, param, render, transform
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from . import data
from .utils import load_run

TEXTURE_LAYER = "texture_block"
MOTIF_LAYER = "motif_block"
CAM_LAYER = "motif_block"

# Approximate effective receptive field (in input pixels) of one unit in each
# layer, used to cut out the painting patch a unit is responding to.
PATCH_SIZE = {TEXTURE_LAYER: 48, MOTIF_LAYER: 128}


def run_with_hooks(model, images, layer_names):
    """Run the model and return (logits, {layer: activation})."""
    modules = dict(model.named_modules())
    acts = {}
    hooks = [modules[name].register_forward_hook(lambda m, i, o, name=name: acts.__setitem__(name, o))
             for name in layer_names]
    try:
        logits = model(images)
    finally:
        for h in hooks:
            h.remove()
    return logits, acts


def channel_attribution(model, loader, layer_name, num_classes, device):
    """Score how much each channel of a layer pushes the model towards each artist.

    For an image of artist c, the score of channel k is the sum over positions
    of activation x gradient of log p(c | image). That is the first-order
    estimate of how much log p(c) would drop if the channel were switched off.
    Averaging over artist c's images gives a (num_classes, channels) matrix.

    This measures what the classifier relies on, which is not the same as
    which channel fires most: a channel can be strongly active on an artist's
    paintings and still carry no evidence for that artist over the others.
    """
    model.eval()
    totals, counts = None, torch.zeros(num_classes)
    for images, labels in tqdm(loader, desc=f"Attributing {layer_name}", leave=False):
        images, labels = images.to(device).requires_grad_(), labels.to(device)
        logits, acts = run_with_hooks(model, images, [layer_name])
        act = acts[layer_name]
        log_probs = F.log_softmax(logits.float(), dim=1)
        target = log_probs.gather(1, labels[:, None]).sum()
        grad = torch.autograd.grad(target, act)[0]
        scores = (act * grad).sum(dim=(2, 3)).detach().cpu()

        if totals is None:
            totals = torch.zeros(num_classes, scores.shape[1])
        totals.index_add_(0, labels.cpu(), scores)
        counts += torch.bincount(labels.cpu(), minlength=num_classes)
    return (totals / counts.clamp(min=1)[:, None]).numpy()


@torch.no_grad()
def activation_maxima(model, loader, layer_names, device):
    """For every image and channel, the peak activation and where it occurs."""
    model.eval()
    peaks = {name: [] for name in layer_names}
    where = {name: [] for name in layer_names}
    for images, _ in tqdm(loader, desc="Recording activation peaks", leave=False):
        _, acts = run_with_hooks(model, images.to(device), layer_names)
        for name in layer_names:
            flat = acts[name].flatten(2)
            value, index = flat.max(dim=2)
            peaks[name].append(value.cpu())
            where[name].append(index.cpu())
    shapes = {name: acts[name].shape[2:] for name in layer_names}
    return ({n: torch.cat(v).numpy() for n, v in peaks.items()},
            {n: torch.cat(v).numpy() for n, v in where.items()},
            shapes)


def crop_patch(image, flat_index, map_shape, patch_px):
    """Cut the input patch centred on a feature-map position."""
    h, w = image.shape[:2]
    fy, fx = np.unravel_index(flat_index, map_shape)
    cy, cx = int((fy + 0.5) * h / map_shape[0]), int((fx + 0.5) * w / map_shape[1])
    y0 = int(np.clip(cy - patch_px // 2, 0, h - patch_px))
    x0 = int(np.clip(cx - patch_px // 2, 0, w - patch_px))
    return image[y0:y0 + patch_px, x0:x0 + patch_px]


def montage(tiles, cols=3, gap=2):
    rows = int(np.ceil(len(tiles) / cols))
    th, tw = tiles[0].shape[:2]
    canvas = np.ones((rows * th + (rows - 1) * gap, cols * tw + (cols - 1) * gap, 3))
    for i, tile in enumerate(tiles):
        r, c = divmod(i, cols)
        canvas[r * (th + gap):r * (th + gap) + th, c * (tw + gap):c * (tw + gap) + tw] = tile
    return canvas


def exemplar_patches(dataset, peaks, where, map_shape, channel, patch_px, n=6):
    """The n validation patches, from any artist, that excite a channel most."""
    top = np.argsort(-peaks[:, channel])[:n]
    tiles, labels = [], []
    for i in top:
        image, label = dataset[i]
        image = data.denormalize(image[None])[0].permute(1, 2, 0).numpy()
        tiles.append(crop_patch(image, where[i, channel], map_shape, patch_px))
        labels.append(label)
    return montage(tiles), labels


def artist_palette(paths, n_colors=6, max_images=30, seed=0):
    """Dominant colours of an artist's paintings, with the share of pixels each covers."""
    rng = np.random.default_rng(seed)
    pixels = []
    for path in rng.permutation(paths)[:max_images]:
        with Image.open(path) as img:
            small = np.asarray(img.convert("RGB").resize((64, 64))) / 255.0
        pixels.append(small.reshape(-1, 3))
    pixels = np.concatenate(pixels)
    km = KMeans(n_clusters=n_colors, n_init=4, random_state=seed).fit(pixels)
    share = np.bincount(km.labels_, minlength=n_colors) / len(pixels)
    order = np.argsort(-share)
    return km.cluster_centers_[order], share[order]


def palette_strip(colors, shares, width=300, height=60):
    strip = np.zeros((height, width, 3))
    edges = np.round(np.concatenate([[0], np.cumsum(shares)]) * width).astype(int)
    for color, x0, x1 in zip(colors, edges[:-1], edges[1:]):
        strip[:, x0:x1] = color
    return strip


def grad_cam(model, image, target_class, layer_name=CAM_LAYER):
    """Heat map (same size as the image) of where evidence for target_class comes from."""
    model.eval()
    logits, acts = run_with_hooks(model, image[None], [layer_name])
    act = acts[layer_name]
    grad = torch.autograd.grad(logits[0, target_class], act)[0]
    weights = grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * act).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=image.shape[1:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam / cam.max().clamp(min=1e-8)
    return cam.detach().cpu().numpy(), logits.softmax(1)[0].detach().cpu().numpy()


@objectives.wrap_objective()
def class_log_prob(layer, n_class):
    """Maximise log p(class) rather than the raw logit.

    Pushing a raw logit up can be done by boosting features that raise every
    artist's score; log-probability only improves by looking *more like this
    artist than the others*.
    """
    def inner(model):
        return -F.log_softmax(model(layer), dim=1)[:, n_class].mean()
    return inner


def render_feature(model, objective, image_size, steps):
    # Jitter, scale and rotation robustness plus a decorrelated Fourier
    # parameterisation suppress high-frequency stripe artefacts.
    tfms = [transform.pad(16, mode="constant", constant_value=0.5), transform.jitter(16)] + transform.standard_transforms
    images = render.render_vis(
        model, objective,
        param_f=lambda: param.image(image_size, fft=True, decorrelate=True),
        transforms=tfms, thresholds=(steps,), preprocess=True,
        progress=False, show_image=False, verbose=False,
    )
    return images[-1][0]


def show(ax, image, title, cmap=None):
    ax.imshow(image, cmap=cmap)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def pretty(name):
    return name.replace("_", " ")


def draw_card(artist, panels, path):
    fig, axes = plt.subplots(3, 3, figsize=(12, 12.5))
    for ax, (image, title) in zip(axes.flat, panels):
        show(ax, image, title)
    fig.suptitle(pretty(artist), fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_class_atlas(images, classes, path, cols=10):
    rows = int(np.ceil(len(classes) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2, rows * 2.25))
    for ax in axes.flat:
        ax.axis("off")
    for ax, (idx, image) in zip(axes.flat, images.items()):
        show(ax, image, pretty(classes[idx]))
    fig.suptitle("What ArtNet imagines for each artist (maximising log p(artist))", fontsize=14)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


@torch.no_grad()
def plot_embedding(model, loader, classes, device, path, seed=0):
    """t-SNE of the 256-d latent space; artists the model separates form clusters."""
    model.eval()
    latents, labels = [], []
    for images, y in loader:
        latents.append(model.extract_latent(images.to(device)).cpu())
        labels.append(y)
    latents, labels = torch.cat(latents).numpy(), torch.cat(labels).numpy()
    perplexity = min(30, len(latents) - 1)
    xy = TSNE(n_components=2, perplexity=perplexity, init="pca", random_state=seed).fit_transform(latents)

    fig, ax = plt.subplots(figsize=(14, 12))
    colors = plt.cm.gist_ncar(np.linspace(0, 0.95, len(classes)))
    for c, name in enumerate(classes):
        pts = xy[labels == c]
        if len(pts) == 0:
            continue
        ax.scatter(pts[:, 0], pts[:, 1], s=8, color=colors[c], alpha=0.7)
        cx, cy = np.median(pts, axis=0)
        ax.text(cx, cy, pretty(name), fontsize=7, ha="center",
                bbox={"boxstyle": "round,pad=0.15", "fc": "white", "alpha": 0.7, "lw": 0})
    ax.set_title("t-SNE of ArtNet's latent space (validation + test paintings)")
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def visualize(run_dir, steps=256, artists=None, num_workers=4, batch_size=32):
    run_dir = Path(run_dir)
    model, classes, config = load_run(run_dir)
    device = next(model.parameters()).device
    for p in model.parameters():
        p.requires_grad_(False)

    artist_to_idx = {a: i for i, a in enumerate(classes)}
    rows = data.load_split(run_dir / "split.csv")
    eval_tf = data.eval_transform(config["crop_size"], config["eval_resize"])

    val_paths, val_labels = data.subset(rows, "val", artist_to_idx)
    val_ds = data.ArtworkDataset(val_paths, val_labels, eval_tf)
    val_loader = DataLoader(val_ds, batch_size, num_workers=num_workers)

    test_paths, test_labels = data.subset(rows, "test", artist_to_idx)
    test_ds = data.ArtworkDataset(test_paths, test_labels, eval_tf)
    train_paths, train_labels = data.subset(rows, "train", artist_to_idx)

    out_dir = run_dir / "visualizations"
    (out_dir / "cards").mkdir(parents=True, exist_ok=True)

    with torch.enable_grad():
        attribution = {layer: channel_attribution(model, val_loader, layer, len(classes), device)
                       for layer in (TEXTURE_LAYER, MOTIF_LAYER)}
    np.savez(out_dir / "channel_attribution.npz", **attribution)
    peaks, where, shapes = activation_maxima(model, val_loader, [TEXTURE_LAYER, MOTIF_LAYER], device)

    plot_embedding(model, DataLoader(torch.utils.data.ConcatDataset([val_ds, test_ds]), batch_size,
                                     num_workers=num_workers), classes, device, out_dir / "latent_tsne.png")

    chosen = artists or classes
    class_images = {}
    for name in tqdm(chosen, desc="Artist cards"):
        c = artist_to_idx[name]
        own_train = [p for p, y in zip(train_paths, train_labels) if y == c]
        own_test = [i for i, y in enumerate(test_labels) if y == c]

        panels = []
        for path in own_train[:2]:
            with Image.open(path) as img:
                panels.append((np.asarray(img.convert("RGB")), "Training painting"))
        while len(panels) < 2:
            panels.append((np.ones((8, 8, 3)), ""))
        colors, shares = artist_palette(own_train)
        panels.append((palette_strip(colors, shares), "Real palette (k-means, width = pixel share)"))

        texture_ch = int(np.argmax(attribution[TEXTURE_LAYER][c]))
        motif_ch = int(np.argmax(attribution[MOTIF_LAYER][c]))
        with torch.enable_grad():
            tex_img = render_feature(model, objectives.channel(TEXTURE_LAYER, texture_ch), config["crop_size"], steps)
            motif_img = render_feature(model, objectives.neuron(MOTIF_LAYER, motif_ch), config["crop_size"], steps)
            class_img = render_feature(model, class_log_prob("classifier", c), config["crop_size"], steps)
        class_images[c] = class_img
        panels += [
            (tex_img, f"Brushwork: {TEXTURE_LAYER} ch {texture_ch}\n(top channel for this artist)"),
            (motif_img, f"Motif: {MOTIF_LAYER} ch {motif_ch}\n(top channel, centre unit)"),
            (class_img, "Whole artist class\n(maximise log p(artist))"),
        ]

        for layer, ch in ((TEXTURE_LAYER, texture_ch), (MOTIF_LAYER, motif_ch)):
            tiles, labels = exemplar_patches(val_ds, peaks[layer], where[layer], shapes[layer], ch, PATCH_SIZE[layer])
            own = sum(label == c for label in labels)
            panels.append((tiles, f"Real patches that excite ch {ch} most\n{own} of {len(labels)} are by {pretty(name)}"))

        if own_test:
            image, _ = test_ds[own_test[0]]
            with torch.enable_grad():
                cam, probs = grad_cam(model, image.to(device).clone().requires_grad_(), c)
            shown = data.denormalize(image[None])[0].permute(1, 2, 0).numpy()
            overlay = 0.55 * shown + 0.45 * plt.cm.inferno(cam)[..., :3]
            guess = classes[int(probs.argmax())]
            panels.append((overlay, f"Grad-CAM on a test painting\np({pretty(name)}) = {probs[c]:.2f}, top guess: {pretty(guess)}"))
        else:
            panels.append((np.ones((8, 8, 3)), "No test painting"))

        draw_card(name, panels, out_dir / "cards" / f"{c:02d}_{name}.png")

    plot_class_atlas(class_images, classes, out_dir / "class_atlas.png")
    print(f"Saved visualisations to {out_dir}")
    return out_dir


def main(argv=None):
    parser = argparse.ArgumentParser(description="Feature visualisation and attribution for a trained ArtNet run.")
    parser.add_argument("--run", required=True, help="Run folder created by artnet.train")
    parser.add_argument("--steps", type=int, default=256, help="Optimisation steps per Lucent render")
    parser.add_argument("--artists", nargs="*", help="Only draw cards for these artists (folder names)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args(argv)
    visualize(args.run, args.steps, args.artists, args.num_workers, args.batch_size)


if __name__ == "__main__":
    main()
