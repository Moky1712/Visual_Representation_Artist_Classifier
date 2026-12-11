import torch
import torch.nn as nn


class ConvBNReLU(nn.Sequential):
    def __init__(self, in_ch, out_ch, kernel_size=3, dilation=1):
        padding = dilation * (kernel_size // 2)
        super().__init__(
            nn.Conv2d(in_ch, out_ch, kernel_size, padding=padding, dilation=dilation, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(),
        )


class MultiScaleBlock(nn.Module):
    """Inception-style block with a residual shortcut.

    Three parallel branches look at the input at different scales:
      - 1x1:          local colour
      - 3x3:          fine strokes
      - dilated 3x3:  a 5x5 neighbourhood (larger motifs) at 3x3 cost
    Their outputs are concatenated, fused with a 3x3 conv and added to the
    shortcut. The final ReLU is its own module (`out_relu`) so Lucent and the
    attribution code can hook a clean, non-negative activation.
    """

    def __init__(self, in_ch, out_ch):
        super().__init__()
        assert out_ch % 4 == 0, "out_ch must be divisible by 4"
        b = out_ch // 4
        self.branch_1x1 = ConvBNReLU(in_ch, b, kernel_size=1)
        self.branch_3x3 = nn.Sequential(ConvBNReLU(in_ch, b, kernel_size=1), ConvBNReLU(b, 2 * b))
        self.branch_dilated = nn.Sequential(ConvBNReLU(in_ch, b, kernel_size=1), ConvBNReLU(b, b, dilation=2))

        self.fuse = nn.Sequential(nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch))
        # Start each block close to the identity so the deep net trains from scratch without warm-up tricks.
        nn.init.zeros_(self.fuse[1].weight)

        if in_ch == out_ch:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, bias=False), nn.BatchNorm2d(out_ch))
        self.out_relu = nn.ReLU()

    def forward(self, x):
        branches = torch.cat([self.branch_1x1(x), self.branch_3x3(x), self.branch_dilated(x)], dim=1)
        return self.out_relu(self.fuse(branches) + self.shortcut(x))


def make_stage(in_ch, out_ch, depth):
    blocks = [MultiScaleBlock(in_ch, out_ch)] + [MultiScaleBlock(out_ch, out_ch) for _ in range(depth - 1)]
    return nn.Sequential(*blocks)


class MeanStdPool(nn.Module):
    """Concatenate the spatial mean and standard deviation of every channel.

    Mean pooling alone tells the classifier *which* features are present.
    The standard deviation adds *how unevenly* they are spread, a cheap
    summary of texture statistics that is known to carry artistic style
    (it is what style-transfer methods such as AdaIN match).
    """

    def forward(self, x):
        flat = x.flatten(2).float()
        return torch.cat([flat.mean(dim=2), flat.std(dim=2)], dim=1)


class ArtNet(nn.Module):
    """A CNN trained from scratch (no pretrained weights) to identify painters.

    All downsampling is done with average pooling instead of strided
    convolutions, which keeps the gradients used for feature visualisation
    free of checkerboard artefacts.

    Named stages, with spatial size for a 224x224 input:
        stem            112x112   64 ch
        texture_block    56x56   128 ch   brushwork, canvas texture
        rhythm_block     28x28   256 ch   stroke rhythm, edges
        motif_block      14x14   384 ch   motifs: faces, trees, swirls
        semantic_block    7x7    512 ch   layout, overall style
        latent                    256 d   embedding used for t-SNE
        classifier               n_cls    logits

    forward() returns logits only, as Lucent expects.
    """

    def __init__(self, num_classes=50, widths=(128, 256, 384, 512), depths=(1, 2, 2, 1), latent_dim=256, dropout=0.3):
        super().__init__()
        self.stem = nn.Sequential(ConvBNReLU(3, 32), ConvBNReLU(32, 64), nn.AvgPool2d(2))

        self.pool1 = nn.AvgPool2d(2)
        self.texture_block = make_stage(64, widths[0], depths[0])
        self.pool2 = nn.AvgPool2d(2)
        self.rhythm_block = make_stage(widths[0], widths[1], depths[1])
        self.pool3 = nn.AvgPool2d(2)
        self.motif_block = make_stage(widths[1], widths[2], depths[2])
        self.pool4 = nn.AvgPool2d(2)
        self.semantic_block = make_stage(widths[2], widths[3], depths[3])

        self.style_pool = MeanStdPool()
        self.dropout = nn.Dropout(dropout)
        self.latent = nn.Sequential(nn.Linear(2 * widths[3], latent_dim), nn.BatchNorm1d(latent_dim))
        self.latent_relu = nn.ReLU()
        self.classifier = nn.Linear(latent_dim, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def features(self, x):
        x = self.stem(x)
        x = self.texture_block(self.pool1(x))
        x = self.rhythm_block(self.pool2(x))
        x = self.motif_block(self.pool3(x))
        x = self.semantic_block(self.pool4(x))
        return self.style_pool(x)

    def extract_latent(self, x):
        return self.latent(self.features(x))

    def forward(self, x):
        z = self.latent(self.dropout(self.features(x)))
        return self.classifier(self.latent_relu(z))


def build_model(num_classes, **kwargs):
    return ArtNet(num_classes=num_classes, **kwargs)
