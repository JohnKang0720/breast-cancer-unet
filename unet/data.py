"""Breast-ultrasound image/mask pairs, with paired augmentation."""
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.transforms.functional import adjust_brightness, hflip, rotate, vflip

REPO = Path(__file__).resolve().parent.parent
IMAGES, MASKS = REPO / "no_mask", REPO / "mask"
SIZE = 256


def pairs():
    out = []
    for img in sorted(IMAGES.glob("*.png")):
        mask = MASKS / f"{img.stem}_mask.png"
        if mask.exists():
            out.append((img, mask))
    return out


def load(img_path, mask_path):
    img = Image.open(img_path).convert("L").resize((SIZE, SIZE))
    mask = Image.open(mask_path).convert("L").resize((SIZE, SIZE))
    x = torch.from_numpy(np.array(img, np.float32) / 255).unsqueeze(0)
    y = (torch.from_numpy(np.array(mask, np.float32)) > 127).float().unsqueeze(0)
    return x, y


def split(items, val_frac=0.2, seed=0):
    items = items[:]
    random.Random(seed).shuffle(items)
    k = int(len(items) * (1 - val_frac))
    return items[:k], items[k:]


class Ultrasound(torch.utils.data.Dataset):
    def __init__(self, items, augment=False):
        self.items, self.augment = items, augment

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        x, y = load(*self.items[i])
        if self.augment:
            if random.random() < 0.5:
                x, y = hflip(x), hflip(y)
            if random.random() < 0.5:
                x, y = vflip(x), vflip(y)
            if random.random() < 0.5:
                angle = random.uniform(-15, 15)
                x, y = rotate(x, angle), rotate(y, angle)
            if random.random() < 0.5:
                x = adjust_brightness(x, random.uniform(0.8, 1.2))
        return x, y
