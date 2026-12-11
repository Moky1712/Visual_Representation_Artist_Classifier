# ArtNet: identifying painters with a CNN trained from scratch

ArtNet looks at a painting and predicts which of 50 artists painted it. It uses no pretrained weights: every filter is learned from the ~8,400 paintings in the Kaggle dataset [Best Artworks of All Time](https://www.kaggle.com/datasets/ikarus777/best-artworks-of-all-time).

The repo trains the classifier, evaluates it on a held-out test set, and builds one visual "card" per artist that shows what the network has learned to look for.

## Quick start

```bash
pip install -e ".[dev]"

python -m artnet.train --data-dir /path/to/best-artworks-of-all-time/images/images --out-dir runs/artnet
python -m artnet.evaluate --run runs/artnet
python -m artnet.visualize --run runs/artnet
```

Each step reads and writes the same run folder, so they can be run separately or in different sessions. Every training option is a command-line flag (`python -m artnet.train --help`). On Kaggle, use [`notebooks/kaggle_quickstart.ipynb`](notebooks/kaggle_quickstart.ipynb), which runs the same three steps in a few cells.

Tests run on CPU in about 10 seconds using small synthetic images:

```bash
pytest
```

## How it fits together

```
raw Kaggle folders
      │  data.build_cache: clean names, drop duplicates, resize
      ▼
image cache ──► data.split_samples ──► split.csv (train / val / test)
                                            │
            ┌───────────────────────────────┼──────────────────────────┐
            ▼                               ▼                          ▼
      artnet.train                   artnet.evaluate             artnet.visualize
  learns on train, picks the     scores the test set once     explains the model using
  best epoch on val, saves       with test-time augmentation  val and test paintings
  best.pt
```

```
src/artnet/
  data.py        scanning, de-duplication, caching, splits, transforms, Dataset
  model.py       the ArtNet architecture
  train.py       TrainConfig, CutMix, the training loop
  evaluate.py    prediction, metrics, confusion matrix, per-artist report
  visualize.py   channel attribution, feature renders, exemplar patches, Grad-CAM, t-SNE
  utils.py       seeding, device choice, loading a finished run
tests/           unit tests and one end-to-end train → evaluate → visualize run
notebooks/       Kaggle quickstart, plus the original exploratory notebook for reference
```

## Data (`data.py`)

**Scanning.** `scan_dataset` walks one folder per artist and turns each folder name into a plain-ASCII artist name with `clean_artist_name`. One Dürer folder in the dataset has a name saved with the wrong text encoding (`Albrecht_Du╠êrer`); re-encoding it recovers `Albrecht_Dürer`, so both Dürer folders map to the same class. That second folder holds exact copies of the first, so every file is hashed and byte-identical images are kept only once. Without this, the same painting could appear in both training and test data.

**Caching.** `build_cache` writes a resized JPEG copy of every painting, shrinking the shorter side to 384 px (`--cache-short-side`) and keeping the original proportions. Stretching paintings into squares would distort brush strokes and composition, which are the very cues that identify an artist. The cache is built once and reused: files that already exist are skipped.

**Splitting.** `split_samples` makes a stratified 70 / 15 / 15 split, so every artist appears in each part in proportion. The roles are kept strictly apart:

- **train**: the only images the model learns from;
- **val**: used after each epoch to choose the best checkpoint;
- **test**: scored once, by `artnet.evaluate`, so the final number is not biased by checkpoint selection.

The split is saved to `split.csv` in the run folder, and evaluation and visualisation read it back from there, so all three steps always agree on which image belongs where.

**Class weights.** The dataset is very unbalanced (877 van Gogh paintings, 24 Pollocks). `class_weights` gives rarer artists a larger weight in the loss, proportional to the square root of inverse frequency. The square root keeps the tiniest classes from dominating training.

**Transforms.**

| Transform | Used for | What it does |
|---|---|---|
| `train_transform` | training | random crop covering 20-100% of the painting, resized to 224; horizontal flip; occasional mild brightness/contrast change |
| `eval_transform` | validation | resize the short side to 288, centre crop 224 |
| `tta_transform` | test | resize to 288, take five 224 crops (four corners and centre) |

Hue and saturation are never changed during training, because an artist's palette is one of the strongest signals of who painted something. Evaluation resizes to 288 rather than 256 because random training crops show paintings magnified by roughly 1.3x on average; the larger resize makes test images appear at the same scale the network trained on.

## Model (`model.py`)

ArtNet is a convolutional network with five named stages, each working at a coarser scale than the last. For a 224x224 input:

| Stage | Output size | Channels | Roughly responds to |
|---|---|---|---|
| `stem` | 112x112 | 64 | edges, colour contrasts |
| `texture_block` | 56x56 | 128 | brushwork, canvas texture |
| `rhythm_block` | 28x28 | 256 | stroke rhythm and direction |
| `motif_block` | 14x14 | 384 | motifs: faces, trees, swirls, drapery |
| `semantic_block` | 7x7 | 512 | layout and overall style |

**Multi-scale blocks.** Each stage is built from `MultiScaleBlock`s. A block runs three branches in parallel and concatenates them:

- a **1x1** convolution, which sees one position at a time (local colour);
- a **3x3** convolution, for fine strokes;
- a **dilated 3x3** convolution, which covers a 5x5 neighbourhood at 3x3 cost, for larger shapes.

A 3x3 convolution fuses the branches, and the result is added to a shortcut connection (residual learning) before a final ReLU. The fusion's last BatchNorm is initialised to zero, so every block starts out passing its input straight through; this makes the deep network easy to train from random weights.

**Downsampling.** Spatial size is halved with average pooling between stages rather than with strided convolutions. Strided convolutions leave checkerboard patterns in the gradients, and those patterns show up in feature visualisations.

**Head.** After the last stage, `MeanStdPool` computes, for every channel, both the spatial mean (is this feature present?) and the spatial standard deviation (how unevenly is it spread?). The standard deviation summarises texture statistics, which carry a lot of an artist's style. The 1,024 pooled values go through dropout, a linear layer to a 256-dimensional **latent** vector with BatchNorm, a ReLU, and a final linear **classifier** that gives one score (logit) per artist.

`forward(x)` returns only the logits, which is what the Lucent visualisation library expects. `extract_latent(x)` returns the 256-d vector used for the t-SNE map. The model has 8.6M parameters and costs about 3.6 GMACs per 224x224 image.

## Training (`train.py`)

All settings live in the `TrainConfig` dataclass; each field is also a command-line flag (`lr` becomes `--lr`, and so on).

Each training step:

1. loads a batch of 64 randomly cropped paintings;
2. with probability 0.5, applies **CutMix**: a random rectangle from another painting in the batch is pasted in, and the loss is split between the two artists in proportion to the pasted area. Unlike Mixup, which blends two whole paintings pixel by pixel, CutMix leaves every local patch a genuine piece of one real painting, so brush textures stay realistic;
3. computes the class-weighted cross-entropy loss with label smoothing of 0.1;
4. back-propagates with mixed precision (on a GPU), clips the gradient norm to 2.0, and takes an **AdamW** step;
5. advances the **one-cycle** learning-rate schedule: a warm-up over the first 10% of training to a peak of 2e-3, then a cosine decay towards zero;
6. updates an **exponential moving average (EMA)** of the weights, with decay 0.999.

Weight decay (0.05) applies to convolution and linear weights only, not to biases or BatchNorm parameters.

After every epoch the EMA weights are scored on the validation set. EMA weights are a smoothed version of the raw ones and usually generalise better on small datasets. The checkpoint with the best **balanced accuracy** (the average of per-artist recall) is saved as `best.pt`. Balanced accuracy is used instead of plain accuracy so the model cannot score well by getting only the large classes right. If more than one GPU is visible, training uses `nn.DataParallel` automatically.

## Evaluation (`evaluate.py`)

`artnet.evaluate` loads `best.pt` and scores the test split. By default it uses **test-time augmentation**: each painting is cut into five crops, each crop is also mirrored, and the ten predicted probability distributions are averaged. `--no-tta` scores a single centre crop instead.

It reports four metrics:

- **top-1 accuracy**: the first guess is right;
- **top-5 accuracy**: the right artist is among the five most likely;
- **balanced accuracy**: per-artist recall averaged over artists;
- **macro F1**: per-artist F1 averaged over artists.

It also saves a per-artist precision/recall/F1 table, a confusion matrix normalised so each row sums to 1, and prints the most frequent mix-ups (which artists get mistaken for which).

## Visualisation (`visualize.py`)

`artnet.visualize` explains the trained network in three steps.

**1. Choosing channels by attribution.** For each layer of interest (`texture_block` and `motif_block`), `channel_attribution` passes the validation paintings through the network and, for each painting, measures

> activation × gradient of log p(true artist | painting)

summed over all positions in the feature map. This is a first-order estimate of how much the artist's probability would fall if that channel were switched off. Averaging over each artist's paintings gives a matrix of scores (artists × channels), and the highest-scoring channel for each artist is the one visualised. This measures what the classifier actually relies on, which can differ from what is merely most active: a channel can fire strongly on an artist's paintings and still give no evidence for that artist over the others. Channels can be shared between artists if the network really does reuse them. The scores are saved as `channel_attribution.npz`.

**2. Rendering features with Lucent.** `render_feature` starts from noise and adjusts an image, step by step, to maximise an objective:

- the chosen `texture_block` channel, averaged over the whole image (brushwork);
- the chosen `motif_block` channel at the centre position (a single motif);
- **log p(artist)** for the class as a whole. Log-probability is used instead of the raw score because the raw score can be raised by features that lift every artist's score; log-probability only rises when the image looks more like this artist than the others.

The image is parameterised in a decorrelated Fourier space and randomly padded, shifted, scaled and rotated at each step. These standard Lucent techniques stop the optimisation from exploiting pixel-level noise and suppress stripe artefacts. Renders are shown exactly as produced, with no recolouring.

**3. Grounding the renders in real paintings.**

- `activation_maxima` records, for every validation image and channel, the peak activation and where it occurred. `exemplar_patches` then cuts out the six real patches that excite a channel most, taken from *any* artist. Counting how many come from the artist in question shows whether the channel is truly specific to them.
- `grad_cam` produces a heat map of where in a test painting the evidence for the artist comes from, based on `motif_block` gradients.
- `artist_palette` clusters pixels from the artist's training paintings with k-means into six dominant colours, drawn as a strip whose segment widths show each colour's share of pixels.

Each artist gets a card (`visualizations/cards/NN_Artist.png`) laid out as a 3x3 grid:

| | | |
|---|---|---|
| training painting | training painting | real colour palette |
| brushwork channel render | motif unit render | whole-artist render |
| top patches for the brushwork channel | top patches for the motif unit | Grad-CAM on a test painting |

Two overview images are also saved: `class_atlas.png`, with all 50 whole-artist renders on one page, and `latent_tsne.png`, a t-SNE map of the 256-d latent vectors of validation and test paintings. Artists the model separates well form tight, isolated clusters there; artists it confuses overlap.

`--artists` restricts the cards to a few artists, and `--steps` sets the number of optimisation steps per render (default 256).

## Run folder

Everything a run produces lives in one folder:

```
runs/artnet/
  config.json          all TrainConfig values, plus model settings
  classes.json         artist names in class-index order
  split.csv            path, artist and split for every image
  history.csv          per-epoch training loss and validation metrics
  best.pt  last.pt     EMA weights of the best and the final epoch
  eval_test/
    metrics.json  per_artist.csv  confusion_matrix.png
  visualizations/
    cards/NN_Artist.png  class_atlas.png  latent_tsne.png  channel_attribution.npz
```

`utils.load_run(run_dir)` rebuilds the model from `config.json` and `classes.json` and loads `best.pt`, which is how the evaluation and visualisation steps pick up where training left off:

```python
from artnet.utils import load_run

model, classes, config = load_run("runs/artnet")
```

## Tests

- `tests/test_data.py`: name cleaning, duplicate removal, aspect-ratio-preserving cache, disjoint and stratified splits.
- `tests/test_model.py`: output shapes, smaller input sizes, Lucent-hookable layer names, identity start of residual blocks, CutMix.
- `tests/test_pipeline.py`: a full two-epoch run on synthetic paintings through training, evaluation and visualisation.

`tests/conftest.py` builds the synthetic dataset, including a garbled duplicate Dürer folder like the real one.

## Results

Not yet measured on the full dataset; the code has been tested on CPU with synthetic images only. Training for the default 100 epochs needs a GPU (a Kaggle T4 works). After running `artnet.evaluate`, the numbers are in `eval_test/metrics.json`.

## License

MIT. The dataset has its own license on Kaggle.
