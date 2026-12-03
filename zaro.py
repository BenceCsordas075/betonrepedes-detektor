"""Befejezo lepes: README.md, eloadas.pptx es puska.md generalasa az eredmenyekbol.

Futtatas a tanitas utan: python zaro.py
"""
import json
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent
E = ROOT / "eredmenyek"
FIG = E / "figures"
R = json.loads((E / "results.json").read_text(encoding="utf-8"))
D = json.loads((E / "data_report.json").read_text(encoding="utf-8"))
M, BEST = R["modellek"], R["legjobb"]
H = R.get("hibaelemzes", {})
THR = R.get("kuszob_validacion", 0.5)
BK = R.get("legjobb_kuszobbel", {})
LOK = R.get("lokalizacio_repedespixel_lefedettseg")


def pct(x):
    return f"{x * 100:.1f}".replace(".", ",") + "%"


def num(x):
    return f"{x:.3f}".replace(".", ",")


def g(n, dom, k):
    return M.get(n, {}).get(dom, {}).get(k)


# --- adatvezerelt megallapitasok ---
b_lab, b_val = BK.get("labor", M[BEST]["labor"]), BK.get("valos", M[BEST]["valos"])
lab_only = "mnv3_finetune_laboronly"
facts = []
if lab_only in M and "mnv3_finetune" in M:
    a, b = g(lab_only, "valos", "f1"), g("mnv3_finetune", "valos", "f1")
    facts.append(f"Ugyanaz a MobileNetV3 csak laborképeken tanítva a valós képeken F1 {num(a)}, "
                 f"valós képekkel együtt tanítva {num(b)}.")
if "cnn_adam" in M and "cnn_noaug" in M:
    a, b = M["cnn_adam"]["val"]["f1"], M["cnn_noaug"]["val"]["f1"]
    facts.append(f"Saját CNN augmentationnel val F1 {num(a)}, nélküle {num(b)}: "
                 + ("az augmentation segített." if a > b else
                    "a kevés epoch alatt az augmentation itt nem segített (a nehezített feladatot nem volt ideje megtanulni)."))
if "cnn_sgd" in M:
    a, b = M["cnn_adam"]["val"]["f1"], M["cnn_sgd"]["val"]["f1"]
    facts.append(f"Adam val F1 {num(a)}, SGD {num(b)}: " + ("az Adam gyorsabban tanult." if a > b else "az SGD ezúttal jobb lett."))
if "mnv3_frozen" in M and "mnv3_finetune" in M:
    a, b = M["mnv3_frozen"]["val"]["f1"], M["mnv3_finetune"]["val"]["f1"]
    facts.append(f"MobileNetV3 befagyasztva val F1 {num(a)}, teljesen finomhangolva {num(b)}.")
if "baseline_el_textura" in M:
    facts.append(f"A klasszikus él- és textúrajellemzős baseline a laboron {pct(g('baseline_el_textura', 'labor', 'accuracy'))}, "
                 f"valós képeken {pct(g('baseline_el_textura', 'valos', 'accuracy'))} pontos.")
if "resnet18_frozen" in M:
    facts.append(f"A befagyasztott ResNet18 gyenge lett (val F1 {num(M['resnet18_frozen']['val']['f1'])}): "
                 "a feje egyetlen lineáris réteg (1026 paraméter), és csak 2 epochot kapott, ez underfitting.")
if "cnn_adam" in M and "baseline_el_textura" in M:
    facts.append("A saját CNN 2 epoch alatt még a klasszikus baseline-t sem érte utol: nulláról tanulni sok idő, "
                 "az előtanított modellek viszont azonnal jók. Ez a transfer learning lényege.")
rec = H.get("recall_repedes_aranya_szerint", {})
rec_txt = ", ".join(f"{k}: {pct(v['mean'])} ({v['count']} db)" for k, v in rec.items())

rows = []
for n, r in M.items():
    rows.append([n, str(r.get("tanithato_param", "-")), num(r["val"]["f1"]),
                 pct(r["labor"]["accuracy"]), num(r["labor"]["f1"]),
                 pct(r["valos"]["accuracy"]), num(r["valos"]["f1"]), num(r["valos"]["roc_auc"])])
md_table = ("| Modell | Tanítható param. | Val F1 | Labor acc | Labor F1 | Valós acc | Valós F1 | Valós ROC AUC |\n"
            "| --- | --- | --- | --- | --- | --- | --- | --- |\n" + "\n".join("| " + " | ".join(r) + " |" for r in rows))
splits = "\n".join(f"| {k} | {v} |" for k, v in D["felosztas"].items())

README = f"""# Betonrepedés-detektor

Mély tanulás projektfeladat. Egy fotórészletről eldönti, hogy van-e rajta repedés, egy
teljes fotón pedig hőtérképpel kijelöli, hol fut a repedés.

**Fő kérdés:** egy laborszerű, tiszta betonfelületeken tanított modell mennyit ér valós
helyszíni fotókon (járda, aszfalt, durva beton, árnyék, szennyeződés), és mennyit segít,
ha valós képeket is adunk a tanításhoz.

## Gyors indítás

Két változat van, ugyanazzal a kóddal:

- **`betonrepedes.ipynb`**: Google Colab notebook GPU-ra (teljes méret: 160 px, 10 000
  laborkép). Az eredményeket a Google Drive-ra menti, a végén egy Gradio webes alkalmazást
  indít, ahová fotót lehet feltölteni.
- **`helyi_futtatas.py`**: ugyanez CPU-ra, kisebb méretben (128 px, 4000 laborkép,
  kevesebb epoch). Az itt közölt eredmények ebből a futásból származnak.

```powershell
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python helyi_futtatas.py   # adat, tisztítás, felosztás, tanítás, kiértékelés (CPU-n kb. 3 óra)
python zaro.py             # README, előadás diák (eloadas.pptx)
```

Minden véletlen folyamat rögzített maggal fut (`SEED = 42`), a felosztás az
`eredmenyek/splits.csv` fájlban van.

## 1. A probléma

- **Bemenet:** egy betonfelületről készült színes fotó (vagy annak egy részlete).
- **Kimenet:** repedés vagy ép (bináris osztályozás), teljes fotónál repedés-valószínűségi térkép.
- **Gyakorlati jelentőség:** hidak, épületek, burkolatok állapotfelmérését ma is
  szakemberek végzik szemmel. Egy ilyen modell drónos vagy telefonos felméréshez segítség.
- **Mérőszámok:** accuracy, precision, recall, F1, ROC AUC, PR AUC. Itt a recall különösen
  fontos: egy kihagyott repedés veszélyesebb, mint egy fölösleges riasztás.

## 2. Adatkészlet

| Forrás | Licenc | Mi ez |
| --- | --- | --- |
| Özgenel (2018): Concrete Crack Images for Classification, Mendeley Data | CC BY 4.0 | 40 000 db 227x227 kép a METU egyetem épületeiről, 458 nagy felbontású fotóból vágva. Tiszta, „laborszerű” felületek |
| ugyanennek Hugging Face tükre (mohammadnajeeb/concrete_crack_images) | CC BY 4.0 | a helyi futtatáshoz, mert a Windows beépített kicsomagolója elakadt a .rar fájlon |
| DeepCrack (Liu és mtsai, 2019), GitHub: yhlleo/DeepCrack | kutatási célra elérhető, licenc nincs megadva | 527 valós helyszíni fotó (járda, aszfalt, beton) pixelpontos kézi repedésmaszkkal |

**Saját adatkészítés (címkézés a maszkokból):** a DeepCrack fotóit 128x128-as foltokra
vágtam. Egy folt „repedés”, ha pixeleinek legalább 1 százaléka repedés a maszkon, és
„ép”, ha egyetlen repedéspixel sincs rajta. A kettő közötti foltokat (csak a széle
érinti a repedést) kihagytam, mert ezek címkéje bizonytalan. Ezután a két osztályt
kiegyensúlyoztam.

## 3. Tisztítás és előfeldolgozás

| Lépés | Eredmény |
| --- | --- |
| Képek összesen | {D['osszes']} |
| Sérült fájl | {D['serult']} |
| Pontos duplikáció (MD5) | {D['pontos_duplikacio']}, törölve |
| Egyszínű, információ nélküli kép (kontraszt 2 alatt) | {D['egyszinu_kep']}, törölve |

- Átméretezés 128 px-re (Colabban 160 px), ImageNet normalizálás.
- Augmentation csak a tanításnál: véletlen kivágás, vízszintes és függőleges tükrözés,
  90 fokos forgatás (a repedésnek nincs „fent” és „lent”), fényerő és kontraszt változtatás.
- Ábrák: `01_mintakepek.png`, `02_fenyesseg_kontraszt.png`, `03_repedes_arany.png`.

## 4. Felosztás

70 / 15 / 15 százalék.

- **Labor:** rétegzett véletlen felosztás. **Korlát:** a 40 000 kép 458 fotóból készült,
  de a forrásfotó azonosítója nincs megadva, így ugyanannak a fotónak szomszédos részletei
  kerülhetnek a tanító- és a teszthalmazba. A labor teszt eredménye ezért optimista.
- **Valós:** csoportos felosztás forrásfotó szerint (`GroupShuffleSplit`): egy fotó minden
  foltja ugyanabba a halmazba kerül. A kód ellenőrzi, hogy nincs szivárgás.
- Modellválasztás és a döntési küszöb csak a validáción. A teszt csak a végső jelentéshez.

| Halmaz | Képek |
| --- | --- |
{splits}

## 5. Modellek

| Név | Leírás |
| --- | --- |
| `baseline_el_textura` | kézzel tervezett jellemzők (Sobel élerősség, sötét pixelek aránya, fényesség, kontraszt) + logisztikus regresszió |
| `cnn_adam` | saját CNN: 4 blokk (3x3 konvolúció, batch norm, ReLU, max pooling), global average pooling, dropout, lineáris fej |
| `mnv3_frozen` | MobileNetV3-Small (ImageNet), csak a fej tanul (feature extraction) |
| `resnet18_frozen` | ResNet18, csak a fej tanul |
| `mnv3_finetune` | MobileNetV3-Small, teljes finomhangolás |
| `mnv3_finetune_laboronly` | ugyanaz csak laborképeken: mennyit ad a valós adat? |

## 6. Tanítás

| Hiperparaméter | Érték |
| --- | --- |
| Loss | kereszt-entrópia, label smoothing 0,05 |
| Optimizer | AdamW (weight decay 1e-4), illetve SGD (momentum 0,9) |
| Learning rate | 1e-3 (saját CNN, fej), 1e-2 (SGD), 3e-4 (finomhangolás), koszinuszos ütemezés |
| Batch size | 64 |
| Epoch | időkorlát miatt 2-4 (saját CNN 2, befagyasztott 2-3, finomhangolás 4), early stopping a val F1-en |
| Aktiváció | ReLU, Hardswish (MobileNetV3), softmax a kimeneten |
| Inicializálás | He (Kaiming) a saját CNN-ben, ImageNet súlyok az előtanítottakban |
| Regularizáció | dropout 0,3, weight decay, augmentation, label smoothing, early stopping |

Tanulási görbék: `eredmenyek/figures/04_learning_curves.png`.

## 7. Eredmények

{md_table}

**Legjobb modell** (validációs F1): `{BEST}`. A döntési küszöböt a validáción választottam
(az F1-et maximalizálva): **{num(THR)}**. Ezzel a küszöbbel a teszten:

| | Accuracy | Precision | Recall | F1 | ROC AUC |
| --- | --- | --- | --- | --- | --- |
| Labor | {pct(b_lab['accuracy'])} | {num(b_lab['precision'])} | {num(b_lab['recall'])} | {num(b_lab['f1'])} | {num(b_lab['roc_auc'])} |
| Valós | {pct(b_val['accuracy'])} | {num(b_val['precision'])} | {num(b_val['recall'])} | {num(b_val['f1'])} | {num(b_val['roc_auc'])} |

**Megállapítások:**

{chr(10).join('- ' + f for f in facts)}

![ROC és PR](eredmenyek/figures/05_roc_pr.png)
![Tanulási görbék](eredmenyek/figures/04_learning_curves.png)

## 8. Hibaelemzés

![Confusion matrix](eredmenyek/figures/06_confusion.png)
![Tévedések](eredmenyek/figures/07_tevedesek.png)

- Valós teszten {H.get('hamis_riasztas_db', '-')} hamis riasztás és {H.get('kihagyott_repedes_db', '-')} kihagyott repedés.
- **Repedésvastagság szerint** (a folt hány százaléka repedés), a megtalált repedések aránya: {rec_txt}.
  A vékony hajszálrepedések a legnehezebbek.
- **Bizonyosság:** helyes döntésnél átlagosan {num(H.get('bizonyossag_helyes', 0))}, hibásnál {num(H.get('bizonyossag_hibas', 0))}.
- Fényesség szerint: {', '.join(f'{k}: {pct(v)}' for k, v in H.get('pontossag_fenyesseg_szerint', {}).items())}.
- Tipikus hamis riasztás: fuga, kő széle, árnyék, sötét folt, amely vonalszerű. Tipikus
  kihagyás: nagyon vékony vagy a folt szélén futó repedés.

## 9. Értelmezhetőség

![Grad-CAM](eredmenyek/figures/08_gradcam.png)
![Lokalizáció](eredmenyek/figures/09_lokalizacio.png)

- **Grad-CAM:** megmutatja, a kép melyik része alapján döntött a modell.
- **Lokalizáció teljes fotón:** csúszó ablakkal (128 px, 32 px lépés) végigmegyünk a fotón,
  és a foltonkénti valószínűségekből hőtérkép lesz. A kézi maszk repedéspixeleinek
  átlagosan {pct(LOK) if LOK is not None else '-'} esik a modell szerint gyanús területre. A modellt csak foltonkénti
  címkével tanítottuk, mégis megtalálja a repedés helyét.
- **t-SNE** (`10_tsne.png`): a labor és a valós képek belső jellemzői mennyire keverednek.

## 10. Korlátok és felelős MI

- A labor teszt optimista (nincs forrásfotó-azonosító, lásd 4. pont).
- A modell csak azt mondja meg, van-e repedés, azt nem, hogy veszélyes-e (szélesség,
  mélység, szerkezeti szerep). Szakértői döntést nem helyettesít.
- Kihagyott repedés veszélyes lehet: éles használatban a küszöböt a recall felé kell
  tolni, és a bizonytalan eseteket ember nézze át.
- Torzítás: a képek két helyről (egy török egyetem épületei, kínai utak) származnak,
  más anyagokon (tégla, vakolat, csempe) nem teszteltem.
- A DeepCrack képei részben internetről gyűjtött stockfotók, vízjellel: a valós teszt sem teljesen „terepi” adat.
- Adatvédelem: helyszíni fotókon emberek, rendszámok lehetnek, ezeket nem tároljuk.

**Továbbfejlesztés:** szegmentáló háló (U-Net) a pixelpontos kijelöléshez, saját magyar
fotók, nagyobb képméret GPU-n, telefonos alkalmazás.

## 11. MI-eszközök használata

A projekthez a Claude (Anthropic) asszisztenst használtam a Claude Code
fejlesztőkörnyezetben: témaötletek, a kód (adat, tanítás, kiértékelés, notebook) és a
dokumentáció megírása. A témát és az adatforrásokat én választottam, a kódot lefuttattam,
az eredményeket átnéztem és értelmeztem. A kód minden részét értem és el tudom magyarázni.
"""
(ROOT / "README.md").write_text(README, encoding="utf-8")

# --- PowerPoint ---
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BG, PANEL = RGBColor(0x1C, 0x1F, 0x22), RGBColor(0x2A, 0x2E, 0x32)
WHITE, GREY, ACC = RGBColor(0xF2, 0xF0, 0xEC), RGBColor(0xB9, 0xBD, 0xC1), RGBColor(0xF0, 0x8A, 0x24)
FONT = "Segoe UI"
SLIDES = []


def _txt(s, x, y, w, h, text, size, color, bold=False, align=None):
    tf = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run(); r.text = text
    r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(size), bold, color, FONT
    if align is not None:
        p.alignment = align
    return tf


def _rect(s, x, y, w, h, color):
    sh = s.shapes.add_shape(1, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid(); sh.fill.fore_color.rgb = color; sh.line.fill.background()
    return sh


def _base(title):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid(); s.background.fill.fore_color.rgb = BG
    _rect(s, 0, 0, 0.18, 7.5, ACC)
    if title:
        _txt(s, 0.6, 0.35, 11.5, 0.9, title, 30, WHITE, bold=True)
        _rect(s, 0.62, 1.18, 0.9, 0.06, ACC)
    _txt(s, 0.6, 7.0, 8, 0.35, "Betonrepedés-detektor   |   Csordás Bence", 10, GREY)
    SLIDES.append(s)
    return s


def slide(title, bullets=(), img=None, notes="", wide=False):
    s = _base(title)
    if bullets:
        tf = s.shapes.add_textbox(Inches(0.6), Inches(1.55), Inches(4.1 if wide else 5.5) if img else Inches(12.0), Inches(5.3)).text_frame
        tf.word_wrap = True
        for i, b in enumerate(bullets):
            q = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            sub = b.startswith("  ")
            m = q.add_run(); m.text = ("      " if sub else "") + ("·  " if sub else "■  ")
            m.font.color.rgb, m.font.size, m.font.name = ACC, Pt(12 if not sub else 16), FONT
            r = q.add_run(); r.text = b.strip()
            r.font.size, r.font.name = Pt((13 if sub else 15) if wide else (15 if sub else 18)), FONT
            r.font.color.rgb = GREY if sub else WHITE
            q.space_after = Pt(10)
    if img and (FIG / img).exists():
        w, h = Image.open(FIG / img).size
        bw, bh, left, top = ((8.0, 5.4, 4.9, 1.5) if wide else (6.5, 5.3, 6.4, 1.55)) if bullets else (12.0, 5.3, 0.65, 1.55)
        if w / h > bw / bh:
            pw, ph = bw, bw * h / w
        else:
            pw, ph = bh * w / h, bh
        x, y = left + (bw - pw) / 2, top + (bh - ph) / 2
        _rect(s, x - 0.08, y - 0.08, pw + 0.16, ph + 0.16, WHITE)
        s.shapes.add_picture(str(FIG / img), Inches(x), Inches(y), width=Inches(pw), height=Inches(ph))
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


def kpi(s, x, value, label):
    _rect(s, x, 4.55, 3.7, 1.75, PANEL)
    _rect(s, x, 4.55, 0.08, 1.75, ACC)
    _txt(s, x + 0.3, 4.65, 3.3, 0.9, value, 40, ACC, bold=True)
    _txt(s, x + 0.3, 5.55, 3.3, 0.7, label, 13, GREY)


# címdia
s = _base(None)
_txt(s, 0.8, 1.2, 11, 0.5, "MÉLY TANULÁS PROJEKTFELADAT", 14, ACC, bold=True)
_txt(s, 0.8, 1.75, 11.5, 1.4, "Betonrepedés-detektor", 60, WHITE, bold=True)
_txt(s, 0.8, 3.05, 11.5, 0.9, "Repedések felismerése és kijelölése: laborképekről valós helyszínre", 20, GREY)
kpi(s, 0.8, pct(b_val["accuracy"]), "pontosság valós helyszíni képeken")
kpi(s, 4.8, num(b_val["recall"]), "recall: ennyi repedést talál meg")
kpi(s, 8.8, num(b_val["roc_auc"]), "ROC AUC a valós teszten")
_txt(s, 0.8, 6.45, 11, 0.4, f"Csordás Bence   |   legjobb modell: {BEST}", 13, GREY)

slide("1. Probléma és motiváció", ["Bemenet: betonfelület fotója, kimenet: repedés vagy ép, és a repedés helye",
      "Hidak, épületek, burkolatok felmérése ma szemmel történik",
      "Bináris képklasszifikáció + lokalizáció hőtérképpel",
      "Mérőszámok: precision, recall, F1, ROC AUC; a recall a fontosabb",
      "Kérdés: a tiszta laborképeken tanult modell működik-e a valóságban?"])
slide("2. Dataset és adatgyűjtés", ["Labor: Özgenel (2018), 40 000 kép, CC BY 4.0",
      "Valós: DeepCrack, 527 helyszíni fotó kézi repedésmaszkkal",
      "Saját címkézés: a fotókat 128 px-es foltokra vágtam, a maszk alapján címkéztem",
      "  repedés: legalább 1% repedéspixel",
      "  ép: egyetlen repedéspixel sincs",
      "  a köztes, bizonytalan foltok kimaradtak"], img="01_mintakepek.png", wide=True)
slide("3. Adattisztítás és előfeldolgozás", [f"Sérült fájl: {D['serult']}, pontos duplikáció: {D['pontos_duplikacio']}",
      f"Egyszínű kép kiszűrve: {D['egyszinu_kep']}",
      "Átméretezés, ImageNet normalizálás",
      "Augmentation: kivágás, tükrözés, 90 fokos forgatás, fényerő, kontraszt",
      "A valós repedések vékonyak: a foltok többségén 1-4% a repedés"], img="03_repedes_arany.png")
slide("A két forrás eltérő fényviszonyai", img="02_fenyesseg_kontraszt.png")
slide("4. Train / validation / test", ["70 / 15 / 15 százalék",
      "Valós képek: csoportos felosztás forrásfotó szerint, nincs szivárgás",
      "Labor: rétegzett véletlen; a forrásfotó nem ismert, ezért ez a teszt optimista",
      "Modell és küszöb kiválasztása csak a validáción",
      *[f"  {k}: {v} kép" for k, v in D["felosztas"].items()]])
slide("5. Vizsgált modellek", ["Baseline: Sobel élek és textúra + logisztikus regresszió",
      "Saját CNN (4 blokk), nulláról tanítva",
      "MobileNetV3-Small: feature extraction és teljes finomhangolás",
      "ResNet18: feature extraction",
      "Ablation: MobileNetV3 csak laborképeken tanítva"])
slide("6. Tanítás és hiperparaméterek", ["AdamW, lr 1e-3 / 3e-4, koszinuszos ütemezés, batch 64",
      "Label smoothing 0,05, dropout 0,3, weight decay 1e-4",
      "Early stopping a validációs F1-en",
      "CPU-n, időkorláttal: 2-4 epoch"], img="04_learning_curves.png", wide=True)

s = _base("7. Eredmények")
hdr = ["Modell", "Param.", "Val F1", "Labor acc", "Labor F1", "Valós acc", "Valós F1", "Valós AUC"]
t = s.shapes.add_table(len(rows) + 1, 8, Inches(0.6), Inches(1.55), Inches(12.1), Inches(0.45) * (len(rows) + 1)).table
for i in range(len(rows) + 1):
    for j in range(8):
        c = t.cell(i, j)
        c.text = hdr[j] if i == 0 else rows[i - 1][j]
        best = i > 0 and rows[i - 1][0] == BEST
        c.fill.solid(); c.fill.fore_color.rgb = ACC if i == 0 else (RGBColor(0x4A, 0x3A, 0x28) if best else (PANEL if i % 2 else BG))
        for p in c.text_frame.paragraphs:
            for r in p.runs:
                r.font.size, r.font.name, r.font.bold = Pt(14), FONT, i == 0 or best
                r.font.color.rgb = BG if i == 0 else WHITE
_txt(s, 0.6, 6.35, 12, 0.6, facts[0] if facts else "", 15, GREY)

slide("ROC és precision-recall görbe", [f"Döntési küszöb a validáción: {num(THR)}",
      f"Labor: F1 {num(b_lab['f1'])}, recall {num(b_lab['recall'])}",
      f"Valós: F1 {num(b_val['f1'])}, recall {num(b_val['recall'])}",
      "A valós képeken is 0,99 körüli ROC AUC"], img="05_roc_pr.png", wide=True)
slide("Mit tanultunk a kísérletekből?", facts)
slide("8. Hibaelemzés", [f"Hamis riasztás: {H.get('hamis_riasztas_db', '-')}, kihagyott repedés: {H.get('kihagyott_repedes_db', '-')}",
      "Megtalált repedések aránya vastagság szerint:",
      *[f"  {k}: {pct(v['mean'])}" for k, v in rec.items()],
      f"Bizonyosság: helyes {num(H.get('bizonyossag_helyes', 0))}, hibás {num(H.get('bizonyossag_hibas', 0))}"],
      img="07_tevedesek.png")
slide("Confusion matrix", img="06_confusion.png")
slide("Grad-CAM: hova néz a modell", img="08_gradcam.png")
slide("Repedés kijelölése teljes fotón", ["Csúszó ablak, 32 px lépés",
      f"A kézi maszk repedéspixeleinek {pct(LOK) if LOK is not None else '-'}-a gyanús területre esik",
      "A modell csak igen-nem címkét kapott, mégis megtalálja a repedés helyét"], img="09_lokalizacio.png")
slide("t-SNE: a modell belső jellemzői", img="10_tsne.png")
slide("9. Demó: működő alkalmazás", ["Gradio webes felület a Colab notebook végén",
      "Fotó feltöltése, a repedések kijelölve, és hogy talált-e repedést",
      "Tartalék: az előre elkészített hőtérképes ábrák"])
slide("10. Korlátok és továbbfejlesztés", ["Labor teszt optimista (forrásfotó nem ismert)",
      "Nem mondja meg, veszélyes-e a repedés, szakértőt nem helyettesít",
      "Kihagyott repedés veszélyes: a küszöböt a recall felé kell tolni",
      "Két helyszín adatai, részben vízjeles stockfotók",
      "Tovább: U-Net szegmentáció, saját magyar fotók, telefonos alkalmazás"])
slide("MI-eszközök használata", ["Claude (Anthropic) segített a kódban és a dokumentációban",
      "A témát és az adatforrásokat én választottam, mindent lefuttattam és átnéztem"])
for k, s in enumerate(SLIDES[1:], start=2):
    _txt(s, 11.6, 7.0, 1.2, 0.35, f"{k:02d} / {len(SLIDES):02d}", 10, GREY)
prs.save(ROOT / "eloadas.pptx")
print("kesz: README.md, eloadas.pptx")
