"""Segment a breast-ultrasound image — run with: streamlit run app.py"""
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image

from unet.data import SIZE
from unet.model import UNet

REPO = Path(__file__).resolve().parent
st.set_page_config(page_title="Tumor Segmentation", page_icon="🩻", layout="centered")


@st.cache_resource
def load():
    model = UNet()
    model.load_state_dict(torch.load(REPO / "models" / "unet.pt", map_location="cpu"))
    return model.eval()


model = load()
st.title("🩻 Breast Ultrasound Tumor Segmentation")
st.caption("A U-Net I trained on breast-ultrasound scans. Upload an image to see the predicted "
           "tumor region. Research demo — not for clinical use.")

upload = st.file_uploader("Ultrasound image", type=["png", "jpg", "jpeg"])
if upload:
    image = Image.open(upload).convert("L").resize((SIZE, SIZE))
    x = torch.from_numpy(np.array(image, np.float32) / 255)[None, None]
    with torch.no_grad():
        mask = (torch.sigmoid(model(x))[0, 0] > 0.5).numpy()

    overlay = np.stack([np.array(image)] * 3, -1).astype(np.float32)
    overlay[mask] = overlay[mask] * 0.4 + np.array([220, 40, 40]) * 0.6

    c1, c2 = st.columns(2)
    c1.image(image, caption="input", width="stretch")
    c2.image(overlay.astype("uint8"), caption="predicted tumor", width="stretch")
    st.metric("Tumor area", f"{100 * mask.mean():.1f}% of image")
