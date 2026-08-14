"""Train the U-Net, score Dice/IoU, export ONNX and the in-browser demo."""
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from unet import data, viz
from unet.model import UNet, dice, dice_bce_loss, iou

REPO = Path(__file__).resolve().parent.parent
MODELS, FIG, DOCS = REPO / "models", REPO / "figures", REPO / "docs"
EPOCHS, BATCH = 40, 8


def val_dice(model, loader):
    model.eval()
    scores = []
    with torch.no_grad():
        for x, y in loader:
            scores.append(dice(torch.sigmoid(model(x)), y))
    return torch.cat(scores).mean().item()


def per_image(model, items):
    model.eval()
    ds, iu = [], []
    with torch.no_grad():
        for img, mask in items:
            x, y = data.load(img, mask)
            pred = torch.sigmoid(model(x.unsqueeze(0)))
            ds.append(dice(pred, y.unsqueeze(0)).item())
            iu.append(iou(pred, y.unsqueeze(0)).item())
    return np.array(ds), np.array(iu)


def main():
    train_items, test_items = data.split(data.pairs(), val_frac=0.2)
    loader = DataLoader(data.Ultrasound(train_items, augment=True), batch_size=BATCH, shuffle=True)
    test_loader = DataLoader(data.Ultrasound(test_items), batch_size=BATCH)
    print(f"{len(train_items)} train · {len(test_items)} test images", flush=True)

    model = UNet()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=15, gamma=0.5)
    for epoch in range(EPOCHS):
        model.train()
        for x, y in loader:
            opt.zero_grad()
            dice_bce_loss(model(x), y).backward()
            opt.step()
        sched.step()
        print(f"epoch {epoch + 1}/{EPOCHS}  test Dice {val_dice(model, test_loader):.3f}", flush=True)

    dices, ious = per_image(model, test_items)
    metrics = {"dice": float(dices.mean()), "iou": float(ious.mean()), "n_test": len(test_items)}
    MODELS.mkdir(exist_ok=True)
    torch.save(model.state_dict(), MODELS / "unet.pt")
    (MODELS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"Test Dice {metrics['dice']:.3f} · IoU {metrics['iou']:.3f}", flush=True)

    export_onnx(model)
    export_demo(model, test_items, dices, metrics)


def export_onnx(model):
    model.eval()
    (DOCS).mkdir(exist_ok=True)
    torch.onnx.export(model, torch.randn(1, 1, 256, 256), DOCS / "unet.onnx",
                      input_names=["input"], output_names=["logits"], opset_version=12)
    print(f"Exported ONNX -> docs/unet.onnx ({(DOCS / 'unet.onnx').stat().st_size / 1e6:.1f} MB)", flush=True)


def export_demo(model, test_items, dices, metrics, n=4):
    order = np.argsort(-dices)
    picks = [test_items[i] for i in np.r_[order[:2], order[len(order) // 2], order[-1]][:n]]
    samples = []
    for img_path, mask_path in picks:
        x, y = data.load(img_path, mask_path)
        pred = (torch.sigmoid(model(x.unsqueeze(0))) > 0.5).float()
        d = dice(pred, y.unsqueeze(0)).item()
        samples.append((x[0].numpy(), y[0].numpy(), pred[0, 0].numpy(), d))
    viz.overlays(samples, FIG / "predictions.png")
    viz.dice_distribution(dices, FIG / "dice_distribution.png")

    (DOCS / "samples").mkdir(parents=True, exist_ok=True)
    names = []
    for img_path, _ in picks:
        Image.open(img_path).convert("L").resize((256, 256)).save(DOCS / "samples" / img_path.name)
        names.append(img_path.name)
    (DOCS / "data.json").write_text(json.dumps({"dice": metrics["dice"], "iou": metrics["iou"], "samples": names}))
    print(f"Exported demo -> docs/", flush=True)


if __name__ == "__main__":
    main()
