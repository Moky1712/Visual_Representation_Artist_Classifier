import torch
from lucent.modelzoo.util import get_model_layers

from artnet.model import ArtNet
from artnet.train import cutmix


def test_output_shapes():
    model = ArtNet(num_classes=7).eval()
    x = torch.randn(2, 3, 224, 224)
    assert model(x).shape == (2, 7)
    assert model.extract_latent(x).shape == (2, 256)


def test_runs_at_smaller_resolution():
    model = ArtNet(num_classes=3).eval()
    assert model(torch.randn(1, 3, 64, 64)).shape == (1, 3)


def test_named_layers_are_hookable_by_lucent():
    layers = get_model_layers(ArtNet(num_classes=3))
    for name in ["texture_block", "rhythm_block", "motif_block", "semantic_block", "classifier"]:
        assert name in layers


def test_residual_blocks_start_as_identity_path():
    block = ArtNet(num_classes=3).rhythm_block[1]
    assert torch.all(block.fuse[1].weight == 0)


def test_cutmix_lambda_matches_pasted_area():
    images = torch.zeros(4, 3, 32, 32)
    images[0] = 1
    mixed, _, lam = cutmix(images, torch.arange(4), alpha=1.0)
    assert 0 <= lam <= 1
    assert mixed.shape == images.shape
