from pathlib import Path

import numpy as np
import streamlit as st
import torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image, ImageOps

MODEL_PATH = Path(__file__).with_name("apple_model.pth")

# ---------- model (same code as the notebook) ----------
class Mish(nn.Module):
    def forward(self, x): return x * torch.tanh(F.softplus(x))
class CBM(nn.Module):
    def __init__(self, c1, c2, k=1, s=1):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, k // 2, bias=False); self.bn = nn.BatchNorm2d(c2); self.act = Mish()
    def forward(self, x): return self.act(self.bn(self.conv(x)))
class ResUnit(nn.Module):
    def __init__(self, c): super().__init__(); self.c1, self.c2 = CBM(c, c, 1), CBM(c, c, 3)
    def forward(self, x): return x + self.c2(self.c1(x))
class CSPResBlock(nn.Module):
    def __init__(self, c1, c2, n):
        super().__init__(); h = c2 // 2
        self.down = CBM(c1, c2, 3, 2); self.part1 = CBM(c2, h, 1); self.part2 = CBM(c2, h, 1)
        self.res = nn.Sequential(*[ResUnit(h) for _ in range(n)]); self.post = CBM(h, h, 1); self.fuse = CBM(2 * h, c2, 1)
    def forward(self, x):
        x = self.down(x)
        return self.fuse(torch.cat([self.post(self.res(self.part1(x))), self.part2(x)], 1))
class DenseBlock(nn.Module):
    def __init__(self, c, layers=4):
        super().__init__(); g = max(c // 4, 8)
        self.layers = nn.ModuleList([CBM(c + i * g, g, 3) for i in range(layers)]); self.transition = CBM(c + layers * g, c, 1)
    def forward(self, x):
        feats = [x]
        for H in self.layers: feats.append(H(torch.cat(feats, 1)))      # X_n = H_n([X_0..X_{n-1}])
        return self.transition(torch.cat(feats, 1))
class DenseCSPDarknet53(nn.Module):
    def __init__(self, width=0.25, dense=True, depths=(1, 2, 4, 4, 2)):
        super().__init__(); ch = lambda c: max(8, int(c * width))
        io = [(32, 64), (64, 128), (128, 256), (256, 512), (512, 1024)]
        self.stem = CBM(3, ch(32), 3, 1)
        self.stages = nn.Sequential(*[nn.Sequential(CSPResBlock(ch(a), ch(b), n), *( [DenseBlock(ch(b))] if dense else [] )) for (a, b), n in zip(io, depths)])
        self.out_ch = ch(1024)
    def forward(self, x): return self.stages(self.stem(x))              # last feature map (C5)
class SPP(nn.Module):
    def __init__(self, c):
        super().__init__(); h = c // 2
        self.pre = nn.Sequential(CBM(c, h, 1), CBM(h, c, 3), CBM(c, h, 1))
        self.pools = nn.ModuleList([nn.MaxPool2d(k, 1, k // 2) for k in (5, 9, 13)])
        self.post = nn.Sequential(CBM(4 * h, h, 1), CBM(h, c, 3), CBM(c, h, 1)); self.out_ch = h
    def forward(self, x):
        x = self.pre(x); return self.post(torch.cat([x] + [p(x) for p in self.pools], 1))

class DenseCSPClassifier(nn.Module):
    def __init__(self, nc, width=0.25, dense=True, depths=(1, 2, 4, 4, 2)):
        super().__init__()
        self.backbone = DenseCSPDarknet53(width, dense, depths)
        self.spp = SPP(self.backbone.out_ch)
        self.drop = nn.Dropout(0.2)
        self.fc = nn.Linear(self.spp.out_ch, nc)
    def forward(self, x):
        f = self.spp(self.backbone(x))
        return self.fc(self.drop(f.mean((2, 3))))

# ---------- inference ----------
@st.cache_resource
def load_model():
    ck = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    model = DenseCSPClassifier(len(ck["classes"]), **ck["config"])
    model.load_state_dict(ck["state_dict"])
    return model.eval(), ck

@torch.no_grad()
def predict(model, img, size):
    a = np.array(img.convert("RGB").resize((size, size)))
    x = torch.from_numpy(a).permute(2, 0, 1).float() / 255
    return model(((x - .5) / .5)[None]).softmax(1)[0].tolist()

# ---------- UI ----------
st.set_page_config(page_title="Apple Leaf Disease Classifier", page_icon="🍏")
st.title("🍏 Apple Leaf Disease Classifier")

if not MODEL_PATH.exists():
    st.error("apple_model.pth not found. Put it in the same folder as app.py.")
    st.stop()

model, ck = load_model()
st.caption("Upload a photo of ONE apple leaf on a plain background.")

file = st.file_uploader("Leaf image", type=["jpg", "jpeg", "png"])
if file:
    img = ImageOps.exif_transpose(Image.open(file))   # fix phone photo rotation
    st.image(img, width=320)
    probs = predict(model, img, ck["img_size"])
    names = [c.split("___")[1].replace("_", " ") for c in ck["classes"]]
    best = int(np.argmax(probs))
    st.subheader(f"{names[best]} ({probs[best]:.1%})")
    for p, n in sorted(zip(probs, names), reverse=True):
        st.progress(p, text=f"{n}: {p:.1%}")
    st.info("The model knows only these 4 classes, so any other image still gets one of them.")
