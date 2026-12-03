# Eredmények

Legjobb modell (validációs F1): **mnv3_finetune**, döntési küszöb a validáción: 0.478

| Modell | Tanítható param. | Val F1 | Labor acc | Labor F1 | Valós acc | Valós F1 | Valós ROC AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| baseline_el_textura | - | 0.9114 | 0.9646 | 0.9635 | 0.8318 | 0.8246 | 0.9094 |
| cnn_adam | 389410 | 0.8503 | 0.9529 | 0.9504 | 0.7432 | 0.7139 | 0.8522 |
| mnv3_frozen | 592898 | 0.9676 | 0.9933 | 0.9933 | 0.925 | 0.9245 | 0.9865 |
| resnet18_frozen | 1026 | 0.7361 | 0.6785 | 0.7561 | 0.5318 | 0.6751 | 0.9338 |
| mnv3_finetune | 1519906 | 0.9772 | 0.9966 | 0.9966 | 0.9455 | 0.9444 | 0.9897 |
| mnv3_finetune_laboronly | 1519906 | 0.9949 | 0.9983 | 0.9983 | 0.9091 | 0.9038 | 0.9617 |

## Legjobb modell a választott küszöbbel
```json
{
 "labor": {
  "accuracy": 0.9966,
  "precision": 0.9933,
  "recall": 1.0,
  "f1": 0.9966,
  "roc_auc": 1.0,
  "pr_auc": 1.0
 },
 "valos": {
  "accuracy": 0.9455,
  "precision": 0.9401,
  "recall": 0.9488,
  "f1": 0.9444,
  "roc_auc": 0.9897,
  "pr_auc": 0.99
 }
}
```
## Hibaelemzés
```json
{
 "recall_repedes_aranya_szerint": {
  "1-2%": {
   "mean": 0.774,
   "count": 31
  },
  "2-4%": {
   "mean": 0.963,
   "count": 54
  },
  "4-8%": {
   "mean": 0.981,
   "count": 52
  },
  "8% felett": {
   "mean": 0.987,
   "count": 78
  }
 },
 "pontossag_fenyesseg_szerint": {
  "(0, 80]": 1.0,
  "(120, 160]": 0.935,
  "(160, 255]": 0.962,
  "(80, 120]": 0.937
 },
 "hamis_riasztas_db": 13,
 "kihagyott_repedes_db": 11,
 "bizonyossag_helyes": 0.864,
 "bizonyossag_hibas": 0.66
}
```