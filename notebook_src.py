# %% [markdown]
# # Betonrepedés-detektor
# Mély tanulás projektfeladat. A notebook a teljes folyamatot elvégzi: adatgyűjtés,
# tisztítás, felosztás, tanítás, kiértékelés, hibaelemzés, értelmezhetőség, alkalmazás.
#
# **Futtatás:** Futtatókörnyezet → Futtatókörnyezet típusának módosítása → T4 GPU,
# majd Futtatókörnyezet → Összes futtatása. A végén letöltődik a `eredmenyek.zip`.

# %%
# 0. Beállítások
import os, json, time, random, hashlib, glob, shutil, zipfile
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from PIL import Image
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, precision_recall_curve,
                             confusion_matrix, average_precision_score)
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE

SEED = 42
def set_seed(s=SEED):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
set_seed()
DEV = "cuda" if torch.cuda.is_available() else "cpu"
print("eszköz:", DEV, torch.cuda.get_device_name(0) if DEV == "cuda" else "")
W = Path("/content/work"); RAW = W / "raw"; PATCH = W / "patches"
# Az eredmények egyenesen a Google Drive-ra kerülnek, így a Colab lekapcsolása után is megmaradnak
from google.colab import drive
drive.mount("/content/drive")
OUT = Path("/content/drive/MyDrive/betonrepedes_eredmenyek"); FIG = OUT / "figures"; MOD = OUT / "models"; LOG = OUT / "logs"
for p in (RAW, PATCH, FIG, MOD, LOG): p.mkdir(parents=True, exist_ok=True)
CLASSES = ["ep", "repedes"]; CLASSES_HU = ["ép", "repedés"]
IMG = 160; N_LAB_PER_CLASS = 5000   # a 20000-20000 képből ennyit használunk osztályonként

# %%
# 1. Adatgyűjtés
# Labor: Özgenel (2018) Concrete Crack Images for Classification, Mendeley Data, CC BY 4.0.
#   40000 db 227x227 kép, a METU egyetem épületeiről, 458 nagy felbontású fotóból vágva.
# Valós: DeepCrack (Liu és mtsai, 2019), GitHub: yhlleo/DeepCrack. 537 valós helyszíni
#   fotó (járda, beton, aszfalt) pixelpontos repedésmaszkkal. Kutatási célra elérhető.
MENDELEY = "https://data.mendeley.com/public-files/datasets/5y9wdsg2zt/files/8a70d8a5-bce9-4291-bab9-b48cfb3e87c3/file_downloaded"
DEEPCRACK = "https://github.com/yhlleo/DeepCrack/raw/master/dataset/DeepCrack.zip"
os.system("apt-get -qq install -y unrar > /dev/null")
if not (RAW / "ccic").exists():
    os.system(f'wget -q -O {RAW}/ccic.rar "{MENDELEY}"')
    (RAW / "ccic").mkdir()
    os.system(f"unrar x -idq {RAW}/ccic.rar {RAW}/ccic/")
if not (RAW / "deepcrack").exists():
    os.system(f'wget -q -O {RAW}/deepcrack.zip "{DEEPCRACK}"')
    with zipfile.ZipFile(RAW / "deepcrack.zip") as z: z.extractall(RAW / "deepcrack")
pos = sorted(glob.glob(f"{RAW}/ccic/**/Positive/*.jpg", recursive=True))
neg = sorted(glob.glob(f"{RAW}/ccic/**/Negative/*.jpg", recursive=True))
print("labor: repedés", len(pos), "ép", len(neg))
dc = [p for p in glob.glob(f"{RAW}/deepcrack/**/*", recursive=True) if p.lower().endswith((".jpg", ".png"))]
dc_img = {Path(p).stem: p for p in dc if "img" in Path(p).parent.name.lower()}
dc_lab = {Path(p).stem: p for p in dc if "lab" in Path(p).parent.name.lower() or "gt" in Path(p).parent.name.lower()}
pairs = [(k, dc_img[k], dc_lab[k]) for k in dc_img if k in dc_lab]
print("DeepCrack mappák:", sorted({Path(p).parent.name for p in dc}), "| kép-maszk párok:", len(pairs))
assert len(pos) > 1000 and len(pairs) > 100, "a letöltés vagy a kicsomagolás nem sikerült"

# %%
# 2. A valós képekből foltok (patch) a maszk alapján
# 128x128-as foltokra vágjuk a fotókat. Címke: repedés, ha a folt pixeleinek legalább
# 1 százaléka repedés a maszkon; ép, ha egyetlen repedéspixel sincs. A kettő közötti,
# bizonytalan foltokat (csak a széle érinti a repedést) kihagyjuk, hogy ne legyen címkezaj.
P, POS_MIN = 128, 0.01
rows = []
(PATCH / "field").mkdir(exist_ok=True)
for k, ip, lp in pairs:
    im = Image.open(ip).convert("RGB"); m = np.array(Image.open(lp).convert("L").resize(im.size)) > 127
    for y in range(0, im.height - P + 1, P):
        for x in range(0, im.width - P + 1, P):
            r = m[y:y + P, x:x + P].mean()
            lab = "repedes" if r >= POS_MIN else ("ep" if r == 0 else None)
            if lab is None: continue
            f = PATCH / "field" / f"{k}_{y}_{x}.jpg"
            im.crop((x, y, x + P, y + P)).save(f, quality=95)
            rows.append(dict(file=str(f), label=lab, domain="valos", group=k, crack_ratio=r))
field = pd.DataFrame(rows)
print("valós foltok:", field.label.value_counts().to_dict())
# kiegyensúlyozás: ugyanannyi ép, mint repedéses folt
n = field.label.value_counts().min()
field = pd.concat([g.sample(n, random_state=SEED) for _, g in field.groupby("label")]).reset_index(drop=True)
rng = np.random.default_rng(SEED)
lab_df = pd.DataFrame(
    [dict(file=p, label="repedes", domain="labor", group=Path(p).stem) for p in rng.choice(pos, N_LAB_PER_CLASS, replace=False)] +
    [dict(file=p, label="ep", domain="labor", group=Path(p).stem) for p in rng.choice(neg, N_LAB_PER_CLASS, replace=False)])
lab_df["crack_ratio"] = np.nan
df = pd.concat([lab_df, field], ignore_index=True)
print(df.groupby(["domain", "label"]).size())

# %%
# 3. Adattisztítás: sérült fájlok, pontos duplikációk, kiugró fényesség
def info(f):
    try:
        im = Image.open(f); im.verify(); im = Image.open(f).convert("L")
        return True, hashlib.md5(open(f, "rb").read()).hexdigest(), float(np.asarray(im).mean()), float(np.asarray(im).std())
    except Exception:
        return False, None, None, None
df["ok"], df["md5"], df["brightness"], df["contrast"] = zip(*[info(f) for f in df.file])
rep = {"osszes": len(df), "serult": int((~df.ok).sum())}
df = df[df.ok]
dup = df.duplicated("md5"); rep["pontos_duplikacio"] = int(dup.sum()); df = df[~dup]
flat = df.contrast < 2; rep["egyszinu_kep"] = int(flat.sum()); df = df[~flat].reset_index(drop=True)
print(rep)

# %%
# 4. Felosztás: 70/15/15
# Labor: rétegzett véletlen felosztás. FONTOS KORLÁT: a 40000 kép 458 fotóból készült, de a
# forrásfotó azonosítója nincs megadva, így szomszédos foltok kerülhetnek tanítóba és tesztbe.
# Emiatt a labor teszt eredménye optimista. Valós: csoportos felosztás forrásfotó szerint,
# itt egy fotó minden foltja ugyanabba a halmazba kerül, nincs szivárgás.
df["split"] = ""
L = df[df.domain == "labor"]
tr, te = train_test_split(L.index, test_size=0.15, stratify=L.label, random_state=SEED)
tr, va = train_test_split(tr, test_size=0.15 / 0.85, stratify=L.loc[tr].label, random_state=SEED)
df.loc[tr, "split"], df.loc[va, "split"], df.loc[te, "split"] = "train", "val", "test"
V = df[df.domain == "valos"]
g1 = GroupShuffleSplit(1, test_size=0.15, random_state=SEED); a, b = next(g1.split(V, groups=V.group))
rest, te = V.index[a], V.index[b]
g2 = GroupShuffleSplit(1, test_size=0.15 / 0.85, random_state=SEED); a, b = next(g2.split(df.loc[rest], groups=df.loc[rest].group))
df.loc[rest[a], "split"], df.loc[rest[b], "split"], df.loc[te, "split"] = "train", "val", "test"
assert df[df.domain == "valos"].groupby("group").split.nunique().max() == 1
rep["felosztas"] = {f"{d}/{s}": int(n) for (d, s), n in df.groupby(["domain", "split"]).size().items()}
rep["szivargas_ellenorzes_valos"] = "rendben"
json.dump(rep, open(OUT / "data_report.json", "w"), ensure_ascii=False, indent=1)
df.drop(columns=["ok"]).to_csv(OUT / "splits.csv", index=False)
print(df.pivot_table(index=["domain", "split"], columns="label", values="file", aggfunc="count"))

# EDA ábrák: mintaképek és fényesség
fig, ax = plt.subplots(4, 6, figsize=(12, 8.5))
for r, (dom, lab) in enumerate([("labor", "repedes"), ("labor", "ep"), ("valos", "repedes"), ("valos", "ep")]):
    s = df[(df.domain == dom) & (df.label == lab)].sample(6, random_state=r)
    for c, f in enumerate(s.file):
        ax[r, c].imshow(Image.open(f)); ax[r, c].axis("off")
    ax[r, 0].set_title(f"{dom}, {CLASSES_HU[CLASSES.index(lab)]}", loc="left", fontsize=10)
fig.suptitle("Mintaképek: felül labor (Özgenel), alul valós helyszín (DeepCrack)"); fig.tight_layout()
fig.savefig(FIG / "01_mintakepek.png", dpi=120); plt.show()
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
for dom, col in [("labor", "#c77d2e"), ("valos", "#2f6f8f")]:
    ax[0].hist(df[df.domain == dom].brightness, 40, alpha=.6, density=True, label=dom, color=col)
    ax[1].hist(df[df.domain == dom].contrast, 40, alpha=.6, density=True, label=dom, color=col)
ax[0].set_title("fényesség"); ax[1].set_title("kontraszt (szórás)"); ax[0].legend()
fig.tight_layout(); fig.savefig(FIG / "02_fenyesseg_kontraszt.png", dpi=130); plt.show()
fig, ax = plt.subplots(figsize=(6, 3.5))
field[field.label == "repedes"].crack_ratio.mul(100).hist(bins=40, ax=ax)
ax.set_xlabel("repedéspixelek aránya a foltban (%)"); ax.set_title("Mennyire vékonyak a valós repedések")
fig.tight_layout(); fig.savefig(FIG / "03_repedes_arany.png", dpi=130); plt.show()

# %%
# 5. Adatbetöltés, augmentation, modellek
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
TF_TR = transforms.Compose([transforms.RandomResizedCrop(IMG, scale=(0.6, 1)), transforms.RandomHorizontalFlip(),
                            transforms.RandomVerticalFlip(), transforms.RandomRotation(90),
                            transforms.ColorJitter(.4, .4, .3, .03), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
TF_EV = transforms.Compose([transforms.Resize((IMG, IMG)), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

class DS(Dataset):
    def __init__(s, d, tf): s.f, s.y, s.tf = list(d.file), [CLASSES.index(l) for l in d.label], tf
    def __len__(s): return len(s.f)
    def __getitem__(s, i): return s.tf(Image.open(s.f[i]).convert("RGB")), s.y[i]

def loader(d, tf, shuffle=False, bs=64):
    return DataLoader(DS(d, tf), bs, shuffle=shuffle, num_workers=2, pin_memory=True)

class SimpleCNN(nn.Module):
    """4 blokk: 3x3 konvolúció, batch norm, ReLU, max pooling; global average pooling, dropout, lineáris fej."""
    def __init__(s, n=2, dr=0.3):
        super().__init__(); L, c = [], 3
        for o in (32, 64, 128, 256):
            L += [nn.Conv2d(c, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True), nn.MaxPool2d(2)]; c = o
        s.features = nn.Sequential(*L)
        s.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dr), nn.Linear(256, n))
        for m in s.modules():
            if isinstance(m, nn.Conv2d): nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
    def forward(s, x): return s.head(s.features(x))

def build(arch, mode, dr=0.3):
    """Modell és a Grad-CAM célrétege. mode: full, frozen (feature extraction), partial (utolsó blokk is tanul)."""
    if arch == "cnn":
        m = SimpleCNN(dr=dr); return m, m.features[-2]
    if arch == "mnv3":
        m = models.mobilenet_v3_small(weights="IMAGENET1K_V1")
        m.classifier[2] = nn.Dropout(dr); m.classifier[3] = nn.Linear(m.classifier[3].in_features, 2)
        head, tgt, last = m.classifier, m.features[-1], m.features[-3:]
    elif arch == "resnet18":
        m = models.resnet18(weights="IMAGENET1K_V1"); m.fc = nn.Sequential(nn.Dropout(dr), nn.Linear(512, 2))
        head, tgt, last = m.fc, m.layer4, m.layer4
    else:  # efficientnet_b0
        m = models.efficientnet_b0(weights="IMAGENET1K_V1"); m.classifier[0] = nn.Dropout(dr)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, 2)
        head, tgt, last = m.classifier, m.features[-1], m.features[-2:]
    if mode in ("frozen", "partial"):
        for p in m.parameters(): p.requires_grad = False
        for p in head.parameters(): p.requires_grad = True
        if mode == "partial":
            for p in last.parameters(): p.requires_grad = True
    return m, tgt

EXP = {
    "cnn_adam":        dict(arch="cnn", mode="full", opt="adam", lr=1e-3, ep=20, aug=True),
    "cnn_sgd":         dict(arch="cnn", mode="full", opt="sgd", lr=1e-2, ep=20, aug=True),
    "cnn_noaug":       dict(arch="cnn", mode="full", opt="adam", lr=1e-3, ep=20, aug=False),
    "mnv3_frozen":     dict(arch="mnv3", mode="frozen", opt="adam", lr=1e-3, ep=10, aug=True),
    "resnet18_frozen": dict(arch="resnet18", mode="frozen", opt="adam", lr=1e-3, ep=10, aug=True),
    "resnet18_partial":dict(arch="resnet18", mode="partial", opt="adam", lr=3e-4, ep=10, aug=True),
    "mnv3_finetune":   dict(arch="mnv3", mode="full", opt="adam", lr=3e-4, ep=12, aug=True),
    "effb0_finetune":  dict(arch="effb0", mode="full", opt="adam", lr=3e-4, ep=12, aug=True),
    "effb0_finetune_laboronly": dict(arch="effb0", mode="full", opt="adam", lr=3e-4, ep=12, aug=True, domains=["labor"]),
}
COMMON = dict(bs=64, wd=1e-4, dr=0.3, patience=4, ls=0.05)

# %%
# 6. Tanítás és kiértékelés
def predict(m, dl):
    m.eval(); P, Y = [], []
    with torch.no_grad():
        for x, y in dl: P.append(F.softmax(m(x.to(DEV)), 1)[:, 1].cpu().numpy()); Y.append(y.numpy())
    return np.concatenate(P), np.concatenate(Y)

def metr(p, y, thr=0.5):
    pr = (p >= thr).astype(int)
    return {k: round(float(v), 4) for k, v in dict(
        accuracy=accuracy_score(y, pr), precision=precision_score(y, pr, zero_division=0),
        recall=recall_score(y, pr, zero_division=0), f1=f1_score(y, pr, zero_division=0),
        roc_auc=roc_auc_score(y, p), pr_auc=average_precision_score(y, p)).items()}

def train(name, cfg):
    set_seed(); cfg = {**COMMON, **cfg}; doms = cfg.get("domains", ["labor", "valos"])
    trd = df[(df.split == "train") & df.domain.isin(doms)]; vad = df[(df.split == "val") & df.domain.isin(doms)]
    dtr, dva = loader(trd, TF_TR if cfg["aug"] else TF_EV, True, cfg["bs"]), loader(vad, TF_EV)
    m, _ = build(cfg["arch"], cfg["mode"], cfg["dr"]); m.to(DEV)
    ps = [p for p in m.parameters() if p.requires_grad]
    opt = (torch.optim.AdamW(ps, cfg["lr"], weight_decay=cfg["wd"]) if cfg["opt"] == "adam"
           else torch.optim.SGD(ps, cfg["lr"], momentum=0.9, weight_decay=cfg["wd"]))
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["ep"])
    lossf = nn.CrossEntropyLoss(label_smoothing=cfg["ls"])
    H, best, bad = [], -1, 0
    print(f"\n=== {name}: {len(trd)} tanító kép, {sum(p.numel() for p in ps)} tanítható paraméter")
    for e in range(cfg["ep"]):
        t0 = time.time(); m.train()
        if cfg["mode"] == "frozen":
            for mm in m.modules():
                if isinstance(mm, nn.BatchNorm2d): mm.eval()
        tl = tc = tn = 0
        for x, y in dtr:
            x, y = x.to(DEV), y.to(DEV); opt.zero_grad(); o = m(x); l = lossf(o, y); l.backward(); opt.step()
            tl += l.item() * len(y); tc += (o.argmax(1) == y).sum().item(); tn += len(y)
        sch.step(); p, yv = predict(m, dva)
        vl = F.binary_cross_entropy(torch.tensor(p).clamp(1e-6, 1 - 1e-6), torch.tensor(yv).float()).item()
        vm = metr(p, yv)
        h = dict(epoch=e + 1, train_loss=tl / tn, train_acc=tc / tn, val_loss=vl, val_acc=vm["accuracy"],
                 val_f1=vm["f1"], sec=round(time.time() - t0, 1)); H.append(h); print(h)
        if vm["f1"] > best: best, bad = vm["f1"], 0; torch.save(m.state_dict(), MOD / f"{name}.pt")
        else:
            bad += 1
            if bad >= cfg["patience"]: print("early stopping"); break
    json.dump(dict(config=cfg, history=H), open(LOG / f"{name}_history.json", "w"), indent=1)

def load(name):
    cfg = {**COMMON, **EXP[name]}; m, t = build(cfg["arch"], cfg["mode"], cfg["dr"])
    m.load_state_dict(torch.load(MOD / f"{name}.pt", map_location=DEV)); return m.to(DEV).eval(), t

# klasszikus baseline: élsűrűség és textúra jellemzők + logisztikus regresszió
def hand_feats(d):
    from scipy import ndimage
    X = []
    for f in d.file:
        g = np.asarray(Image.open(f).convert("L").resize((128, 128)), dtype=np.float32) / 255
        sx, sy = ndimage.sobel(g, 0), ndimage.sobel(g, 1); mag = np.hypot(sx, sy)
        X.append([g.mean(), g.std(), mag.mean(), mag.std(), (mag > .5).mean(), (mag > 1).mean(),
                  np.percentile(g, 5), np.percentile(g, 50), (g < g.mean() - 2 * g.std()).mean()])
    return np.array(X)

R = {"modellek": {}}
yl = lambda d: np.array([CLASSES.index(l) for l in d.label])
trd, vad = df[df.split == "train"], df[df.split == "val"]
clf = LogisticRegression(max_iter=2000).fit(hand_feats(trd), yl(trd))
R["modellek"]["baseline_el_textura"] = {"val": metr(clf.predict_proba(hand_feats(vad))[:, 1], yl(vad))}
for dom in ("labor", "valos"):
    t = df[(df.split == "test") & (df.domain == dom)]
    R["modellek"]["baseline_el_textura"][dom] = metr(clf.predict_proba(hand_feats(t))[:, 1], yl(t))
print("baseline:", R["modellek"]["baseline_el_textura"])

for name, cfg in EXP.items():
    train(name, cfg); m, _ = load(name); doms = cfg.get("domains", ["labor", "valos"])
    r = {"tanithato_param": sum(p.numel() for p in build(cfg["arch"], cfg["mode"])[0].parameters() if p.requires_grad)}
    r["val"] = metr(*predict(m, loader(df[(df.split == "val") & df.domain.isin(doms)], TF_EV)))
    for dom in ("labor", "valos"):
        r[dom] = metr(*predict(m, loader(df[(df.split == "test") & (df.domain == dom)], TF_EV)))
    R["modellek"][name] = r; print(name, r)
    json.dump(R, open(OUT / "results.json", "w"), ensure_ascii=False, indent=1)

# %%
# 7. Legjobb modell, küszöbválasztás, görbék
cand = {n: r["val"]["f1"] for n, r in R["modellek"].items() if n in EXP and "domains" not in EXP[n]}
BEST = max(cand, key=cand.get); R["legjobb"] = BEST; print("legjobb (validációs F1):", BEST)
m, tgt = load(BEST)
pv, yv = predict(m, loader(df[df.split == "val"], TF_EV))
pr_, rc_, th_ = precision_recall_curve(yv, pv)
f1s = 2 * pr_ * rc_ / (pr_ + rc_ + 1e-9); THR = float(th_[np.argmax(f1s[:-1])])
R["kuszob_validacion"] = round(THR, 3)
R["legjobb_kuszobbel"] = {}
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
TEST = {}
for dom in ("labor", "valos"):
    t = df[(df.split == "test") & (df.domain == dom)].reset_index(drop=True)
    p, y = predict(m, loader(t, TF_EV)); TEST[dom] = (t, p, y)
    R["legjobb_kuszobbel"][dom] = metr(p, y, THR)
    fpr, tpr, _ = roc_curve(y, p); ax[0].plot(fpr, tpr, label=f"{dom} (AUC {roc_auc_score(y, p):.3f})")
    a, b, _ = precision_recall_curve(y, p); ax[1].plot(b, a, label=f"{dom} (AP {average_precision_score(y, p):.3f})")
ax[0].plot([0, 1], [0, 1], "k--", lw=.8); ax[0].set_xlabel("hamis riasztási arány (FPR)"); ax[0].set_ylabel("találati arány (TPR)")
ax[0].set_title("ROC görbe"); ax[1].set_xlabel("recall"); ax[1].set_ylabel("precision"); ax[1].set_title("Precision-recall görbe")
for a in ax: a.legend(); a.grid(alpha=.3)
fig.tight_layout(); fig.savefig(FIG / "05_roc_pr.png", dpi=140); plt.show()

fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
for n in EXP:
    h = json.load(open(LOG / f"{n}_history.json"))["history"]; e = [r["epoch"] for r in h]
    l, = ax[0].plot(e, [r["train_loss"] for r in h], "--", alpha=.6); ax[0].plot(e, [r["val_loss"] for r in h], color=l.get_color(), label=n)
    ax[1].plot(e, [r["val_f1"] for r in h], color=l.get_color(), label=n)
ax[0].set_title("Loss (szaggatott: tanító, folytonos: validációs)"); ax[1].set_title("Validációs F1"); ax[1].legend(fontsize=7)
for a in ax: a.set_xlabel("epoch"); a.grid(alpha=.3)
fig.tight_layout(); fig.savefig(FIG / "04_learning_curves.png", dpi=140); plt.show()

fig, ax = plt.subplots(1, 2, figsize=(9, 4))
for a, dom in zip(ax, ("labor", "valos")):
    t, p, y = TEST[dom]; cm = confusion_matrix(y, (p >= THR).astype(int))
    a.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2): a.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    a.set_xticks([0, 1], CLASSES_HU); a.set_yticks([0, 1], CLASSES_HU); a.set_xlabel("előrejelzett"); a.set_ylabel("valódi"); a.set_title(f"{dom} teszt")
fig.suptitle(f"Confusion matrix ({BEST}, küszöb {THR:.2f})"); fig.tight_layout(); fig.savefig(FIG / "06_confusion.png", dpi=140); plt.show()

# %%
# 8. Hibaelemzés
H = {}
t, p, y = TEST["valos"]; t["p"], t["y"] = p, y; t["pred"] = (p >= THR).astype(int); t["ok"] = t.pred == t.y
cr = t[t.y == 1].copy(); cr["vastagsag"] = pd.cut(cr.crack_ratio * 100, [0, 2, 4, 8, 100], labels=["1-2%", "2-4%", "4-8%", "8% felett"])
H["recall_repedes_aranya_szerint"] = cr.groupby("vastagsag", observed=True).ok.agg(["mean", "count"]).round(3).to_dict(orient="index")
t["fenyesseg"] = pd.cut(t.brightness, [0, 80, 120, 160, 255]).astype(str)
H["pontossag_fenyesseg_szerint"] = t.groupby("fenyesseg").ok.mean().round(3).to_dict()
H["hamis_riasztas_db"] = int(((t.pred == 1) & (t.y == 0)).sum()); H["kihagyott_repedes_db"] = int(((t.pred == 0) & (t.y == 1)).sum())
H["bizonyossag_helyes"] = round(float(np.where(t.pred == 1, t.p, 1 - t.p)[t.ok].mean()), 3)
H["bizonyossag_hibas"] = round(float(np.where(t.pred == 1, t.p, 1 - t.p)[~t.ok].mean()), 3)
R["hibaelemzes"] = H; print(json.dumps(H, ensure_ascii=False, indent=1))
t.to_csv(OUT / "test_predictions_valos.csv", index=False)
fp = t[(t.pred == 1) & (t.y == 0)].sort_values("p", ascending=False).head(6)
fn = t[(t.pred == 0) & (t.y == 1)].sort_values("p").head(6)
fig, ax = plt.subplots(2, 6, figsize=(13, 5))
for r, (d, title) in enumerate([(fp, "hamis riasztás"), (fn, "kihagyott repedés")]):
    for c in range(6):
        ax[r, c].axis("off")
        if c < len(d):
            row = d.iloc[c]; ax[r, c].imshow(Image.open(row.file)); ax[r, c].set_title(f"{title}\np={row.p:.2f}", fontsize=8)
fig.suptitle("A legrosszabb tévedések a valós teszten"); fig.tight_layout(); fig.savefig(FIG / "07_tevedesek.png", dpi=120); plt.show()

# %%
# 9. Értelmezhetőség: Grad-CAM, és a repedés helyének kijelölése teljes fotón
def gradcam(m, layer, x):
    A, G = {}, {}
    h1 = layer.register_forward_hook(lambda mm, i, o: A.__setitem__("a", o))
    h2 = layer.register_full_backward_hook(lambda mm, gi, go: G.__setitem__("g", go[0]))
    m.zero_grad(); o = m(x); o[0, 1].backward(); h1.remove(); h2.remove()
    cam = F.relu((G["g"].mean((2, 3), keepdim=True) * A["a"]).sum(1))[0]
    cam = F.interpolate(cam[None, None], x.shape[2:], mode="bilinear")[0, 0]
    return (cam / (cam.max() + 1e-8)).detach().cpu().numpy()
den = lambda x: np.clip(x.permute(1, 2, 0).cpu().numpy() * STD + MEAN, 0, 1)
smp = pd.concat([TEST["labor"][0][TEST["labor"][2] == 1].sample(3, random_state=1), t[t.y == 1].sample(5, random_state=1)])
fig, ax = plt.subplots(2, 8, figsize=(16, 4.4))
for k, f in enumerate(smp.file):
    x = TF_EV(Image.open(f).convert("RGB"))[None].to(DEV).requires_grad_(); cam = gradcam(m, tgt, x)
    ax[0, k].imshow(den(x[0].detach())); ax[1, k].imshow(den(x[0].detach())); ax[1, k].imshow(cam, cmap="jet", alpha=.45)
    ax[0, k].axis("off"); ax[1, k].axis("off"); ax[0, k].set_title("labor" if k < 3 else "valós", fontsize=9)
fig.suptitle("Grad-CAM: a repedésre figyel-e a modell"); fig.tight_layout(); fig.savefig(FIG / "08_gradcam.png", dpi=120); plt.show()

def heatmap(m, img, win=128, stride=32):
    """Csúszóablakos repedés-valószínűségi térkép egy teljes fotóra."""
    w, h = img.size; acc = np.zeros((h, w)); cnt = np.zeros((h, w)); crops, pos_ = [], []
    for y in range(0, max(1, h - win + 1), stride):
        for x in range(0, max(1, w - win + 1), stride):
            crops.append(TF_EV(img.crop((x, y, x + win, y + win)))); pos_.append((x, y))
    with torch.no_grad():
        pr = torch.cat([F.softmax(m(torch.stack(crops[i:i + 256]).to(DEV)), 1)[:, 1].cpu() for i in range(0, len(crops), 256)]).numpy()
    for (x, y), q in zip(pos_, pr): acc[y:y + win, x:x + win] += q; cnt[y:y + win, x:x + win] += 1
    return acc / np.maximum(cnt, 1)
test_imgs = sorted(set(t.group))[:4]; IOU = []
fig, ax = plt.subplots(3, 4, figsize=(15, 8))
for k, g in enumerate(test_imgs):
    _, ip, lp = next(pp for pp in pairs if pp[0] == g); img = Image.open(ip).convert("RGB")
    gt = np.array(Image.open(lp).convert("L").resize(img.size)) > 127; hm = heatmap(m, img)
    ax[0, k].imshow(img); ax[1, k].imshow(gt, cmap="gray"); ax[2, k].imshow(img); ax[2, k].imshow(hm, cmap="jet", alpha=.45, vmin=0, vmax=1)
    for a in ax[:, k]: a.axis("off")
    # durva lokalizációs mérőszám: a repedéspixelek hány százaléka esik a modell szerint gyanús (p>küszöb) területre
    IOU.append(float((hm[gt] >= THR).mean()) if gt.any() else np.nan)
ax[0, 0].set_title("eredeti", loc="left"); ax[1, 0].set_title("kézi maszk", loc="left"); ax[2, 0].set_title("modell hőtérképe", loc="left")
fig.tight_layout(); fig.savefig(FIG / "09_lokalizacio.png", dpi=110); plt.show()
R["lokalizacio_repedespixel_lefedettseg"] = round(float(np.nanmean(IOU)), 3)

feats = []; hk = tgt.register_forward_hook(lambda mm, i, o: feats.append(o.mean((2, 3)).detach().cpu().numpy()))
both = pd.concat([TEST["labor"][0].sample(400, random_state=0), t.sample(min(400, len(t)), random_state=0)])
predict(m, loader(both, TF_EV)); hk.remove()
emb = TSNE(2, random_state=SEED).fit_transform(np.concatenate(feats))
fig, ax = plt.subplots(figsize=(7, 6))
for dom, mk in (("labor", "o"), ("valos", "x")):
    for c, col in enumerate(["#2a9d8f", "#e76f51"]):
        s = ((both.domain == dom) & (both.label == CLASSES[c])).values
        ax.scatter(emb[s, 0], emb[s, 1], s=12, marker=mk, color=col, alpha=.7, label=f"{CLASSES_HU[c]} ({dom})")
ax.legend(); ax.set_title("t-SNE a modell belső jellemzőiről"); fig.tight_layout(); fig.savefig(FIG / "10_tsne.png", dpi=130); plt.show()

# %%
# 10. Mentés és letöltés
json.dump(R, open(OUT / "results.json", "w"), ensure_ascii=False, indent=1)
rows = [f"| {n} | {r.get('tanithato_param', '-')} | {r['val']['f1']} | {r['labor']['accuracy']} | {r['labor']['f1']} | "
        f"{r['valos']['accuracy']} | {r['valos']['f1']} | {r['valos']['roc_auc']} |" for n, r in R["modellek"].items()]
open(OUT / "summary.md", "w").write("\n".join([
    "# Eredmények", "", f"Legjobb modell (validációs F1): **{BEST}**, döntési küszöb a validáción: {THR:.3f}", "",
    "| Modell | Tanítható param. | Val F1 | Labor acc | Labor F1 | Valós acc | Valós F1 | Valós ROC AUC |",
    "| --- | --- | --- | --- | --- | --- | --- | --- |", *rows, "",
    "## Legjobb modell a választott küszöbbel", "```json", json.dumps(R["legjobb_kuszobbel"], indent=1), "```",
    "## Hibaelemzés", "```json", json.dumps(R["hibaelemzes"], ensure_ascii=False, indent=1), "```"]))
for f in MOD.glob("*.pt"):
    if f.stem != BEST: f.unlink()   # csak a legjobb modell kerül a zipbe
shutil.make_archive("/content/drive/MyDrive/betonrepedes_eredmenyek", "zip", OUT)
try:
    from google.colab import files; files.download("/content/drive/MyDrive/betonrepedes_eredmenyek.zip")
except Exception as e:
    print("letöltés kézzel: bal oldali Fájlok panel, eredmenyek.zip", e)

# %%
# 11. Alkalmazás: tölts fel egy fotót, és a modell kijelöli a repedéseket (Gradio)
os.system("pip -q install gradio")
import gradio as gr
def app(img):
    img = Image.fromarray(img).convert("RGB"); img.thumbnail((800, 800))
    hm = heatmap(m, img); over = np.asarray(img, dtype=np.float32) / 255
    over = np.clip(over * 0.6 + plt.cm.jet(hm)[..., :3] * 0.4 * (hm[..., None] > THR), 0, 1)
    v = float(hm.max())
    return over, f"{'REPEDÉS VAN' if v >= THR else 'Nem találtam repedést'} (legnagyobb valószínűség: {v:.0%})"
gr.Interface(app, gr.Image(label="Fotó a felületről"), [gr.Image(label="Kijelölt repedések"), gr.Textbox(label="Eredmény")],
             title="Betonrepedés-detektor").launch(share=True, debug=False)
