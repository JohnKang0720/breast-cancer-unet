"""A compact U-Net, plus Dice/IoU and the combined loss."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, base=16):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.d1, self.d2 = block(1, base), block(base, base * 2)
        self.d3, self.d4 = block(base * 2, base * 4), block(base * 4, base * 8)
        self.bottleneck = block(base * 8, base * 16)
        self.up4, self.u4 = nn.ConvTranspose2d(base * 16, base * 8, 2, 2), block(base * 16, base * 8)
        self.up3, self.u3 = nn.ConvTranspose2d(base * 8, base * 4, 2, 2), block(base * 8, base * 4)
        self.up2, self.u2 = nn.ConvTranspose2d(base * 4, base * 2, 2, 2), block(base * 4, base * 2)
        self.up1, self.u1 = nn.ConvTranspose2d(base * 2, base, 2, 2), block(base * 2, base)
        self.out = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        c1 = self.d1(x)
        c2 = self.d2(self.pool(c1))
        c3 = self.d3(self.pool(c2))
        c4 = self.d4(self.pool(c3))
        x = self.bottleneck(self.pool(c4))
        x = self.u4(torch.cat([self.up4(x), c4], 1))
        x = self.u3(torch.cat([self.up3(x), c3], 1))
        x = self.u2(torch.cat([self.up2(x), c2], 1))
        x = self.u1(torch.cat([self.up1(x), c1], 1))
        return self.out(x)


def dice(pred, target, eps=1.0):
    pred = (pred > 0.5).float()
    inter = (pred * target).sum((1, 2, 3))
    return ((2 * inter + eps) / (pred.sum((1, 2, 3)) + target.sum((1, 2, 3)) + eps))


def iou(pred, target, eps=1.0):
    pred = (pred > 0.5).float()
    inter = (pred * target).sum((1, 2, 3))
    union = pred.sum((1, 2, 3)) + target.sum((1, 2, 3)) - inter
    return ((inter + eps) / (union + eps))


def dice_bce_loss(logits, target):
    pred = torch.sigmoid(logits)
    inter = (pred * target).sum((1, 2, 3))
    soft_dice = 1 - ((2 * inter + 1) / (pred.sum((1, 2, 3)) + target.sum((1, 2, 3)) + 1)).mean()
    return F.binary_cross_entropy_with_logits(logits, target) + soft_dice
