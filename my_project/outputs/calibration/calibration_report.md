# Phase 2.1 — Calibration Humaine vs Juge Gemini (EgoBlind)

Échantillon annoté à l'aveugle : **50 / 50**.

## Métriques globales

| Métrique | Valeur |
|---|---:|
| Accord brut (Humain vs Gemini) | 90.0% (45/50) |
| Kappa de Cohen ($\kappa$) | 0.800 |
| Taux de faux positifs Gemini (`Gemini=yes`, `Humain=no`) | 4.5% (1/22) |
| Taux de faux négatifs Gemini (`Gemini=no`, `Humain=yes`) | 14.3% (4/28) |

## Matrice de confusion 2×2

| Humain \ Gemini | Gemini = yes | Gemini = no | Total |
|---|---:|---:|---:|
| **Humain = yes** | 24 | 4 | 28 |
| **Humain = no** | 1 | 21 | 22 |
| **Total** | 25 | 25 | 50 |

## Détail par catégorie EgoBlind

| Catégorie | N | Accord | $\kappa$ | FP Gemini | FN Gemini |
|---|---:|---:|---:|---:|---:|
| information reading | 5 | 100.0% | 1.000 | 0/2 (0%) | 0/3 (0%) |
| safety warnings | 15 | 86.7% | 0.732 | 1/7 (14%) | 1/8 (12%) |
| navigation | 28 | 89.3% | 0.788 | 0/12 (0%) | 3/16 (19%) |
| other resources | 1 | 100.0% | 1.000 | 0/0 (0%) | 0/1 (0%) |
| tool use | 1 | 100.0% | 1.000 | 0/1 (0%) | 0/0 (0%) |

## Détail par stratégie

| Stratégie | N | Accord | $\kappa$ | FP Gemini | FN Gemini |
|---|---:|---:|---:|---:|---:|
| hybrid | 17 | 94.1% | 0.876 | 0/6 (0%) | 1/11 (9%) |
| topk_spaced | 17 | 82.4% | 0.643 | 1/7 (14%) | 2/10 (20%) |
| uniform | 16 | 93.8% | 0.871 | 0/9 (0%) | 1/7 (14%) |
