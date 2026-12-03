# Betonrepedés-detektor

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
| Képek összesen | 7000 |
| Sérült fájl | 0 |
| Pontos duplikáció (MD5) | 44, törölve |
| Egyszínű, információ nélküli kép (kontraszt 2 alatt) | 0, törölve |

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
| labor/test | 594 |
| labor/train | 2769 |
| labor/val | 594 |
| valos/test | 440 |
| valos/train | 2122 |
| valos/val | 437 |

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

| Modell | Tanítható param. | Val F1 | Labor acc | Labor F1 | Valós acc | Valós F1 | Valós ROC AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| baseline_el_textura | - | 0,911 | 96,5% | 0,964 | 83,2% | 0,825 | 0,909 |
| cnn_adam | 389410 | 0,850 | 95,3% | 0,950 | 74,3% | 0,714 | 0,852 |
| mnv3_frozen | 592898 | 0,968 | 99,3% | 0,993 | 92,5% | 0,924 | 0,987 |
| resnet18_frozen | 1026 | 0,736 | 67,8% | 0,756 | 53,2% | 0,675 | 0,934 |
| mnv3_finetune | 1519906 | 0,977 | 99,7% | 0,997 | 94,5% | 0,944 | 0,990 |
| mnv3_finetune_laboronly | 1519906 | 0,995 | 99,8% | 0,998 | 90,9% | 0,904 | 0,962 |

**Legjobb modell** (validációs F1): `mnv3_finetune`. A döntési küszöböt a validáción választottam
(az F1-et maximalizálva): **0,478**. Ezzel a küszöbbel a teszten:

| | Accuracy | Precision | Recall | F1 | ROC AUC |
| --- | --- | --- | --- | --- | --- |
| Labor | 99,7% | 0,993 | 1,000 | 0,997 | 1,000 |
| Valós | 94,5% | 0,940 | 0,949 | 0,944 | 0,990 |

**Megállapítások:**

- Ugyanaz a MobileNetV3 csak laborképeken tanítva a valós képeken F1 0,904, valós képekkel együtt tanítva 0,944.
- MobileNetV3 befagyasztva val F1 0,968, teljesen finomhangolva 0,977.
- A klasszikus él- és textúrajellemzős baseline a laboron 96,5%, valós képeken 83,2% pontos.
- A befagyasztott ResNet18 gyenge lett (val F1 0,736): a feje egyetlen lineáris réteg (1026 paraméter), és csak 2 epochot kapott, ez underfitting.
- A saját CNN 2 epoch alatt még a klasszikus baseline-t sem érte utol: nulláról tanulni sok idő, az előtanított modellek viszont azonnal jók. Ez a transfer learning lényege.

![ROC és PR](eredmenyek/figures/05_roc_pr.png)
![Tanulási görbék](eredmenyek/figures/04_learning_curves.png)

## 8. Hibaelemzés

![Confusion matrix](eredmenyek/figures/06_confusion.png)
![Tévedések](eredmenyek/figures/07_tevedesek.png)

- Valós teszten 13 hamis riasztás és 11 kihagyott repedés.
- **Repedésvastagság szerint** (a folt hány százaléka repedés), a megtalált repedések aránya: 1-2%: 77,4% (31 db), 2-4%: 96,3% (54 db), 4-8%: 98,1% (52 db), 8% felett: 98,7% (78 db).
  A vékony hajszálrepedések a legnehezebbek.
- **Bizonyosság:** helyes döntésnél átlagosan 0,864, hibásnál 0,660.
- Fényesség szerint: (0, 80]: 100,0%, (120, 160]: 93,5%, (160, 255]: 96,2%, (80, 120]: 93,7%.
- Tipikus hamis riasztás: fuga, kő széle, árnyék, sötét folt, amely vonalszerű. Tipikus
  kihagyás: nagyon vékony vagy a folt szélén futó repedés.

## 9. Értelmezhetőség

![Grad-CAM](eredmenyek/figures/08_gradcam.png)
![Lokalizáció](eredmenyek/figures/09_lokalizacio.png)

- **Grad-CAM:** megmutatja, a kép melyik része alapján döntött a modell.
- **Lokalizáció teljes fotón:** csúszó ablakkal (128 px, 32 px lépés) végigmegyünk a fotón,
  és a foltonkénti valószínűségekből hőtérkép lesz. A kézi maszk repedéspixeleinek
  átlagosan 100,0% esik a modell szerint gyanús területre. A modellt csak foltonkénti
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
