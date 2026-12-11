# ArtNet: identifying painters with a CNN trained from scratch

ArtNet looks at a painting and predicts which of 50 artists painted it. It uses no pretrained weights: every filter is learned from the ~8,400 paintings in the Kaggle dataset [Best Artworks of All Time](https://www.kaggle.com/datasets/ikarus777/best-artworks-of-all-time).

The repo also explains *how* the network decides, with one card per artist that puts feature visualisations next to real evidence from the paintings.

## Quick start

```bash
pip install -e ".[dev]"

python -m artnet.train --data-dir /path/to/best-artworks-of-all-time/images/images --out-dir runs/artnet
python -m artnet.evaluate --run runs/artnet          # test-set metrics, confusion matrix, per-artist report
python -m artnet.visualize --run runs/artnet         # artist cards, class atlas, t-SNE of the latent space
```

Every training option has a command-line flag (`python -m artnet.train --help`). On Kaggle, use [`notebooks/kaggle_quickstart.ipynb`](notebooks/kaggle_quickstart.ipynb).

Run the tests (CPU only, about 10 seconds, synthetic images):

```bash
pytest
```

## Repository layout

```
src/artnet/
  data.py        dataset scanning, de-duplication, caching, splits, transforms
  model.py       ArtNet architecture
  train.py       training loop (CutMix, EMA, AMP, one-cycle schedule)
  evaluate.py    test-set metrics with test-time augmentation, confusion matrix
  visualize.py   channel attribution, Lucent renders, exemplar patches, Grad-CAM, t-SNE
  utils.py       seeding, run loading
tests/           unit tests and an end-to-end train -> evaluate -> visualise run
notebooks/
  kaggle_quickstart.ipynb      the whole pipeline in five cells
  original_kaggle_notebook.ipynb   the notebook this repo was built from, kept for reference
```

A training run writes everything into its run folder:

```
runs/artnet/
  config.json  classes.json  split.csv  history.csv  best.pt  last.pt
  eval_test/        metrics.json  per_artist.csv  confusion_matrix.png
  visualizations/   cards/NN_Artist.png  class_atlas.png  latent_tsne.png  channel_attribution.npz
```

## What changed from the original notebook, and why

The original notebook reached 50.7% validation accuracy. That number is optimistic for two reasons described below, so it is not directly comparable with what this version reports.

### Data: two bugs that inflated the score

**Every Dürer painting was counted twice.** The dataset ships two Dürer folders: `Albrecht_Dürer` and `Albrecht_Du╠êrer`, the same 328 paintings under a name that was saved with the wrong text encoding. The notebook merged both folders into one class, so there were 656 Dürer images. After the 80/20 split, about 85% of Dürer validation images had an identical copy in the training set (reproduced with the notebook's own split and seed), so the model was partly being graded on paintings it had memorised. That is why the cache step reported 8,774 images when the dataset has 8,446 paintings. `data.scan_dataset` now drops byte-identical files, and `clean_artist_name` repairs the broken folder name instead of special-casing it.

**The validation set was also the test set.** The best epoch was chosen by validation accuracy, and that same accuracy was reported as the result. Picking the maximum of 45 noisy numbers biases it upwards. The data is now split 70 / 15 / 15: validation chooses the checkpoint, and the test set is scored once at the end by `artnet.evaluate`.

Smaller fix: cached file names used Python's `hash()`, which changes between interpreter sessions, so the image cache was never reused. Names are now stable.

### Data: preserving what identifies a painter

- **No more squashing.** Every painting was resized to exactly 256x256, which stretches or squeezes it depending on its shape. A tall El Greco and a wide Bruegel were both distorted, along with their brush strokes. The cache now resizes the shorter side to 384 px and keeps the aspect ratio. The extra resolution also gives random crops real brushwork detail to learn from.
- **No hue jitter.** The original augmentation shifted hue, which changes a painter's palette. Colour is one of the strongest cues for artists like Kandinsky, Matisse or Klimt, so only mild brightness/contrast jitter remains.
- **CutMix instead of Mixup.** Mixup blends two paintings pixel by pixel and produces brush textures that belong to neither artist. CutMix pastes a rectangle from one painting into another, so every local patch is still real.
- **Test-time scale matching.** Random crops show the network paintings at about 1.3x the size of a full resize. Evaluation now resizes to 288 instead of 256 so paintings appear at the same scale they were trained at.

### Model

The architecture keeps the original idea of multi-scale, Inception-style blocks with average-pool downsampling (no strided convolutions, so feature visualisations stay free of checkerboard artefacts) and the same named stages for Lucent. Changes:

- **Residual shortcuts.** The original blocks had no skip connections, chosen to keep visualisation gradients "clean". The training log shows the cost: training accuracy was only 55% at the end, so the model was underfitting, not overfitting. Residual connections make a deeper network trainable from scratch, and Lucent handles them without trouble. Each block's last BatchNorm starts at zero so the block begins as an identity mapping, which stabilises early training.
- **More depth where it matters**: two blocks in the 28x28 and 14x14 stages (8.6M parameters, up from 5.6M).
- **Mean + standard-deviation pooling.** The classifier now sees each channel's spatial standard deviation as well as its mean. The spread of feature responses is a compact summary of texture statistics, the same quantity style-transfer methods match to copy an artist's style.
- **256-d latent** instead of 128.

### Training

- **EMA weights.** An exponential moving average of the weights is validated and saved. It is smoother than the raw weights and generalises better on small datasets.
- **Longer schedule** (100 epochs instead of 45): validation accuracy climbed steadily until the learning rate annealed to zero, and training accuracy ended at only 55%, so the model had more to learn.
- **Weight decay**: 0.05 on conv/linear weights only. AdamW applies decay as `lr x wd`, so the original 2e-4 was very weak, and it was also applied to BatchNorm parameters.
- **Fewer stacked regularisers.** The original combined Mixup, label smoothing, dropout, random erasing, heavy colour jitter and class weighting on a model that was already underfitting. Random erasing and Mixup are gone, and class weights are softened (square root of inverse frequency).
- **Checkpoints chosen by balanced accuracy** (mean per-artist recall). With 877 van Gogh paintings and 24 Pollocks, plain accuracy rewards getting the big classes right and ignoring the small ones.
- Gradient clipping, `channels_last` memory format, and AMP only when a GPU is present, so the code also runs on CPU.

### Evaluation

`artnet.evaluate` reports top-1, top-5, balanced accuracy and macro-F1 on the test set, using 10-crop test-time augmentation (four corners and centre, each also mirrored). It saves a per-artist precision/recall table, a normalised confusion matrix and the most frequent confusions (for example, which Impressionists are mistaken for each other). The original notebook had none of these.

### Feature visualisation: showing what the network actually learned

This is the part that changed most. The original atlas had three problems:

1. **The renders were recoloured with each artist's average palette** after they were generated (`apply_artist_palette`, blending up to 65%). The colours in those images came from the dataset statistics, not from the network, so they made the network look more "Monet-like" than it was.
2. **Channels were chosen by average activation, then forced to be unique per artist** with a Hungarian assignment. A channel that is very active on an artist's paintings is not necessarily one the classifier uses to recognise them, and the uniqueness constraint gave later artists channels that hardly mattered to them.
3. **There was no link back to real paintings**, so there was no way to tell whether a render was meaningful or an artefact.

Now each artist gets a card with three rows:

| Row | Panels | Why |
|---|---|---|
| The artist | two training paintings, real colour palette (k-means, width = share of pixels) | the palette is shown as data next to the renders, never painted onto them |
| What the network learned | Lucent renders of the top brushwork channel (`texture_block`), the top motif unit (`motif_block`) and the whole artist class | shown exactly as rendered |
| Evidence | the six real validation patches that excite each channel most, with how many come from this artist; Grad-CAM on a test painting with the model's prediction | shows whether a channel is genuinely specific to the artist, and where the model looks |

Channels are now chosen by **attribution**: for each painting by an artist, activation x gradient of log p(artist), summed over positions and averaged over that artist's paintings. This estimates how much the artist's probability would drop without that channel. Channels may be shared between artists when the network really does share them; the exemplar row makes that visible.

The class render maximises **log p(artist)** instead of the raw logit. A raw logit can be raised with features that increase every artist's score; log-probability only improves when the image looks more like this artist than the others.

The renders use stronger jitter, scaling and rotation robustness to reduce the stripe/moiré artefacts visible in the original atlas.

Also new: `class_atlas.png` (all 50 class renders on one page) and `latent_tsne.png`, a t-SNE map of the 256-d embedding for validation and test paintings. The original defined `extract_latent` but never used it.

## Results

Not yet re-measured. This repo was restructured and tested on CPU with synthetic images; the full 100-epoch training needs a GPU and the Kaggle dataset. After you run it, expect the test accuracy to be the honest number. Because the Dürer duplicates are gone and the test set is never used for checkpoint selection, it should not be compared directly with the original 50.7%. To measure the effect of the model and training changes alone, rerun the original notebook with the de-duplicated data and the same 70/15/15 split.

The new model costs about 3.6 GMACs per 224x224 image against 3.1 for the original, so an epoch takes roughly 15-20% longer and the 100-epoch default takes about 2.5 times as long as the original 45-epoch run. Use `--epochs 45` for a like-for-like time budget.

## Ideas for further gains

- Train at higher resolution (`--crop-size 288 --eval-resize 352`): brushwork is fine detail.
- Classify several random crops per painting and average them, at training as well as test time.
- Self-supervised pretraining on the same paintings (e.g. SimCLR or DINO) still counts as "no external pretraining" and typically helps a lot on datasets this small.
- Average several seeds or checkpoints.

## License

MIT. The dataset has its own license on Kaggle.
