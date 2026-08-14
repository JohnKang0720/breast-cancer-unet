import torch

from unet import data
from unet.model import UNet, dice, dice_bce_loss


def test_unet_output_shape():
    assert UNet()(torch.randn(2, 1, 256, 256)).shape == (2, 1, 256, 256)


def test_dice_perfect_and_empty():
    ones = torch.ones(1, 1, 8, 8)
    assert dice(ones, ones).item() > 0.99
    assert dice(torch.zeros(1, 1, 8, 8), ones).item() < 0.2


def test_loss_is_positive_scalar():
    loss = dice_bce_loss(torch.randn(2, 1, 16, 16), (torch.rand(2, 1, 16, 16) > 0.5).float())
    assert loss.dim() == 0 and loss.item() > 0


def test_dataset_pairs_and_shapes():
    items = data.pairs()
    assert len(items) == 210
    x, y = data.load(*items[0])
    assert x.shape == (1, 256, 256) and set(y.unique().tolist()) <= {0.0, 1.0}
