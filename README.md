# 🩻 Breast Ultrasound Tumor Segmentation

A U-Net that outlines tumor regions in breast-ultrasound scans, trained with a Dice + BCE
loss and evaluated with the Dice coefficient and IoU. The demo runs the model **entirely
in your browser**.

**▶ [Live demo](https://johnkang0720.github.io/breast-cancer-unet/)** — upload a scan (or click a sample) and the U-Net segments it client-side via ONNX Runtime Web.

> Research project, not a medical device.

---

## What it does

Pixel-level segmentation: for every pixel, is it tumor or not. The model is a compact
**U-Net** — an encoder that captures context, a decoder that restores resolution, and skip
connections that carry back the fine detail the encoder throws away. Training uses a
**Dice + BCE** loss (BCE for stable gradients, Dice because the tumor is a small fraction
of the image), plus flips/rotations/brightness augmentation to stretch the 210-image set.

## Results

Held-out test split (Dice + IoU):

| Dice | IoU |
|---|---|
| 0.62 | 0.51 |

On the malignant-only BUSI subset (210 images, no pretraining) — a genuinely hard target
where tumors are small and boundaries are fuzzy.

![Predictions](figures/predictions.png)

![Dice distribution](figures/dice_distribution.png)

## Run it

```bash
pip install -r requirements.txt
python scripts/train.py    # trains, scores Dice/IoU, exports figures + ONNX + the demo
streamlit run app.py       # upload a scan locally
pytest -q
```

The 210 ultrasound/mask pairs live in `no_mask/` and `mask/` (BUSI malignant subset).

## Layout

```
unet/
  model.py   # the U-Net, plus Dice / IoU / Dice-BCE loss
  data.py    # image-mask pairs, split, paired augmentation
  viz.py     # prediction overlays + the Dice histogram
scripts/     # train.py (trains, evaluates, exports ONNX + demo)
app.py · docs/ · tests/
```
