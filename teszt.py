"""Demo: repedések keresése saját fotókon a betanított modellel.

Futtatás: python teszt.py foto1.jpg [foto2.jpg, további képek]
Minden képhez kiírja az eredményt, és elment egy <név>_eredmeny.png képet,
amelyen az eredeti fotó mellett a kijelölt repedések látszanak.
"""
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parent
R = json.loads((ROOT / "eredmenyek" / "results.json").read_text(encoding="utf-8"))
THR = R.get("kuszob_validacion", 0.5)
IMG = 128
TF = transforms.Compose([transforms.Resize((IMG, IMG)), transforms.ToTensor(),
                         transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

m = models.mobilenet_v3_small()
m.classifier[2] = nn.Dropout(0.3)
m.classifier[3] = nn.Linear(m.classifier[3].in_features, 2)
m.load_state_dict(torch.load(ROOT / "eredmenyek" / "models" / "mnv3_finetune.pt", map_location="cpu"))
m.eval()


def heatmap(img, win=128, stride=32):
    """Csúszó ablak a fotón: minden 128x128-as részletre repedés-valószínűség."""
    w, h = img.size
    acc, cnt = np.zeros((h, w)), np.zeros((h, w))
    crops, pos = [], []
    for y in range(0, max(1, h - win + 1), stride):
        for x in range(0, max(1, w - win + 1), stride):
            crops.append(TF(img.crop((x, y, x + win, y + win))))
            pos.append((x, y))
    with torch.no_grad():
        p = torch.cat([F.softmax(m(torch.stack(crops[i:i + 128])), 1)[:, 1]
                       for i in range(0, len(crops), 128)]).numpy()
    for (x, y), q in zip(pos, p):
        acc[y:y + win, x:x + win] += q
        cnt[y:y + win, x:x + win] += 1
    return acc / np.maximum(cnt, 1)


for f in sys.argv[1:]:
    img = Image.open(f).convert("RGB")
    if min(img.size) < 300:  # kis, közeli kép: egészben osztályozzuk
        with torch.no_grad():
            v = float(F.softmax(m(TF(img)[None]), 1)[0, 1])
        hm = np.full((img.height, img.width), v)
    else:  # nagy fotó: kicsinyítés, majd csúszó ablakos hőtérkép
        img.thumbnail((640, 640))
        hm = heatmap(img)
        v = float(hm.max())
    terulet = float((hm >= THR).mean())
    print(f"\n{f}\n  -> {'REPEDÉS VAN' if v >= THR else 'nem találtam repedést'} "
          f"(legnagyobb valószínűség: {v:.0%}, gyanús terület: {terulet:.0%})")
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    ax[0].imshow(img); ax[0].set_title("eredeti")
    ax[1].imshow(img); ax[1].imshow(np.ma.masked_less(hm, THR), cmap="autumn_r", alpha=0.55, vmin=THR, vmax=1)
    ax[1].set_title("REPEDÉS VAN" if v >= THR else "nem találtam repedést")
    for a in ax:
        a.axis("off")
    out = Path(f).with_name(Path(f).stem + "_eredmeny.png")
    fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig)
    print(f"  eredmény kép: {out}")
    if os.name == "nt" and not os.environ.get("NO_OPEN"):
        os.startfile(out)
