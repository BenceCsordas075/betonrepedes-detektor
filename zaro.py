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
DARK, ACC = RGBColor(0x22, 0x26, 0x2B), RGBColor(0xC7, 0x7D, 0x2E)


def slide(title, bullets=(), img=None, notes=""):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    p = s.shapes.add_textbox(Inches(.5), Inches(.3), Inches(12.3), Inches(.9)).text_frame.paragraphs[0]
    p.text, p.font.size, p.font.bold, p.font.color.rgb = title, Pt(32), True, DARK
    bar = s.shapes.add_shape(1, Inches(.5), Inches(1.15), Inches(1.2), Inches(.08))
    bar.fill.solid(); bar.fill.fore_color.rgb = ACC; bar.line.fill.background()
    if bullets:
        tf = s.shapes.add_textbox(Inches(.5), Inches(1.5), Inches(5.6) if img else Inches(12.3), Inches(5.6)).text_frame
        tf.word_wrap = True
        for i, b in enumerate(bullets):
            q = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            q.text = ("    " if b.startswith("  ") else "• ") + b.strip()
            q.font.size = Pt(16 if b.startswith("  ") else 18); q.space_after = Pt(8)
    if img and (FIG / img).exists():
        w, h = Image.open(FIG / img).size
        if bullets:
            bw, bh = 6.7, 5.6
            left, top = 6.3, 1.5
        else:
            bw, bh = 12.3, 5.7
            left, top = .5, 1.5
        if w / h > bw / bh:
            s.shapes.add_picture(str(FIG / img), Inches(left), Inches(top), width=Inches(bw))
        else:
            s.shapes.add_picture(str(FIG / img), Inches(left + (bw - bh * w / h) / 2), Inches(top), height=Inches(bh))
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


slide("Betonrepedés-detektor", ["Mély tanulás projektfeladat", "Csordás Bence",
      f"Legjobb modell: {BEST}, valós helyszíni képeken F1 {num(b_val['f1'])}, ROC AUC {num(b_val['roc_auc'])}"])
slide("1. Probléma és motiváció", ["Bemenet: betonfelület fotója, kimenet: repedés vagy ép, és a repedés helye",
      "Hidak, épületek, burkolatok felmérése ma szemmel történik",
      "Bináris képklasszifikáció + lokalizáció hőtérképpel",
      "Mérőszámok: precision, recall, F1, ROC AUC; a recall a fontosabb",
      "Kérdés: a tiszta laborképeken tanult modell működik-e a valóságban?"])
slide("2. Dataset és adatgyűjtés", ["Labor: Özgenel (2018), 40 000 kép, CC BY 4.0",
      "Valós: DeepCrack, 527 helyszíni fotó kézi repedésmaszkkal",
      "Saját címkézés: a fotókat 128 px-es foltokra vágtam, a maszk alapján címkéztem",
      "  repedés: legalább 1% repedéspixel; ép: egy sincs; a köztes foltok kimaradtak"], img="01_mintakepek.png")
slide("3. Adattisztítás és előfeldolgozás", [f"Sérült fájl: {D['serult']}, pontos duplikáció: {D['pontos_duplikacio']}",
      f"Egyszínű kép kiszűrve: {D['egyszinu_kep']}",
      "Átméretezés, ImageNet normalizálás",
      "Augmentation: kivágás, tükrözés, 90 fokos forgatás, fényerő és kontraszt",
      "A valós repedések nagyon vékonyak: a foltok többségén 1-4% a repedés"], img="03_repedes_arany.png")
slide("A két forrás eltérő fényviszonyai", img="02_fenyesseg_kontraszt.png")
slide("4. Train / validation / test", ["70 / 15 / 15 százalék",
      "Valós képek: csoportos felosztás forrásfotó szerint, nincs szivárgás",
      "Labor: rétegzett véletlen; a forrásfotó nem ismert, ezért ez a teszt optimista",
      "Modell és küszöb kiválasztása csak a validáción",
      *[f"  {k}: {v}" for k, v in D["felosztas"].items()]])
slide("5. Vizsgált modellek", ["Baseline: Sobel élek és textúra + logisztikus regresszió",
      "Saját CNN (4 blokk), nulláról tanítva",
      "MobileNetV3-Small: feature extraction és teljes finomhangolás",
      "ResNet18: feature extraction",
      "Ablation: MobileNetV3 csak laborképeken"])
slide("6. Tanítás és hiperparaméterek", ["AdamW, lr 1e-3 / 3e-4, koszinuszos ütemezés, batch 64",
      "Label smoothing 0,05, dropout 0,3, weight decay 1e-4",
      "Early stopping 3 epoch türelemmel a validációs F1-en",
      *facts[1:3]], img="04_learning_curves.png")
s = slide("7. Eredmények")
t = s.shapes.add_table(len(rows) + 1, 8, Inches(.4), Inches(1.5), Inches(12.5), Inches(.38) * (len(rows) + 1)).table
for j, hd in enumerate(["Modell", "Param.", "Val F1", "Labor acc", "Labor F1", "Valós acc", "Valós F1", "Valós AUC"]):
    t.cell(0, j).text = hd
for i, r in enumerate(rows):
    for j, v in enumerate(r):
        t.cell(i + 1, j).text = v
for row in t.rows:
    for c in row.cells:
        for p in c.text_frame.paragraphs:
            p.font.size = Pt(13)
slide("ROC és precision-recall görbe", [f"Döntési küszöb a validáción: {num(THR)}",
      f"Labor: F1 {num(b_lab['f1'])}, recall {num(b_lab['recall'])}",
      f"Valós: F1 {num(b_val['f1'])}, recall {num(b_val['recall'])}",
      *facts[:1]], img="05_roc_pr.png")
slide("8. Hibaelemzés", [f"Hamis riasztás: {H.get('hamis_riasztas_db', '-')}, kihagyott repedés: {H.get('kihagyott_repedes_db', '-')}",
      "Megtalált repedések aránya vastagság szerint:",
      *[f"  {k}: {pct(v['mean'])}" for k, v in rec.items()],
      f"Bizonyosság: helyes {num(H.get('bizonyossag_helyes', 0))}, hibás {num(H.get('bizonyossag_hibas', 0))}"],
      img="07_tevedesek.png")
slide("Confusion matrix", img="06_confusion.png")
slide("Grad-CAM: hova néz a modell", img="08_gradcam.png")
slide("Repedés kijelölése teljes fotón", [f"Csúszó ablak, 32 px lépés",
      f"A kézi maszk repedéspixeleinek {pct(LOK) if LOK is not None else '-'}-a gyanús területre esik",
      "A modell csak igen-nem címkét kapott, mégis megtalálja a repedés helyét"], img="09_lokalizacio.png")
slide("t-SNE: a modell belső jellemzői", img="10_tsne.png")
slide("9. Demó: működő alkalmazás", ["Gradio webes felület a Colab notebook végén",
      "Fotó feltöltése, a repedések kijelölve, és hogy talált-e repedést",
      "Tartalék: az előre elkészített hőtérképes ábrák"])
slide("10. Korlátok és továbbfejlesztés", ["Labor teszt optimista (forrásfotó nem ismert)",
      "Nem mondja meg, veszélyes-e a repedés, szakértőt nem helyettesít",
      "Kihagyott repedés veszélyes: a küszöböt a recall felé kell tolni",
      "Két helyszín adatai: más anyagon (tégla, vakolat) nem teszteltem",
      "Tovább: U-Net szegmentáció, saját magyar fotók, telefonos alkalmazás"])
slide("MI-eszközök használata", ["Claude (Anthropic) segített a kódban és a dokumentációban",
      "A témát és az adatforrásokat én választottam, mindent lefuttattam és átnéztem"])
prs.save(ROOT / "eloadas.pptx")
print("kesz: README.md, eloadas.pptx")
