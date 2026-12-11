# Modèle B : Pix2Pix + perte de contours de Sobel

Auteure : Fatima El Montassir (Personne 3).

## Ce que contient ce dossier
| Élément | Description |
|---|---|
| `cartes/` | 1 098 cartes de test synthétisées (256×256), une par image de test (`<id>.png`) |
| `poid 1/` | Cartes de validation (`cartes_val/`), `loss_log.txt` et paramètres pour `λ_e = 1` |
| `poid 5/` | Cartes de validation (`cartes_val/`), `loss_log.txt` et paramètres pour `λ_e = 5` |
| `loss_log.txt` | journal des pertes de l'entraînement (colonnes `G_GAN`, `G_L1`, `G_edge`, `D_real`, `D_fake`) |
| `parametres_modele_b.json` | réglages et temps d'entraînement (traçabilité) |

Les poids `latest_net_G.pth` (environ 208 Mo) ne sont pas dans le dépôt GitHub (trop lourds).

## Modèle
`L_G = L_GAN + 100 · L1 + λ_e · L_edge`, avec `L_edge` = moyenne de |Sobel(fake) − Sobel(real)|
(filtre de Sobel appliqué canal par canal). Code : `src/models/pix2pix_edge_model.py`
(`--model pix2pix_edge --lambda_edge 10`). Avec `λ_e = 0`, le modèle est identique à A.

## Réglages (identiques à A, seule la perte diffère)
U-Net 256 + PatchGAN 70×70, `batch_size 1`, `norm batch`, 100 + 100 époques, images 256×256,
mêmes partitions (987 / 109 / 1 098, graine 42). Entraînement sur Kaggle (GPU T4),
notebook `notebooks/03-entrainement-modele-b-kaggle.ipynb`.

## Choix de λ_e (sur la validation uniquement, 109 images)
| λ_e | F1 route (validation) |
|---|---|
| 1 | 0,601 |
| 5 | 0,592 |
| **10 (retenu)** | **0,610** |
| 50 | 0,553 |
| 100 | 0,587 |

λ_e = 10 est retenu comme meilleur compromis sur l'ensemble de la grille `{1, 5, 10, 50, 100}` (un seul entraînement par valeur). Les valeurs `1` et `5` améliorent déjà A (`0,582`) mais restent légèrement en dessous de `10`.

## Inférence
Les cartes de test sont générées avec `--preprocess resize --load_size 256 --crop_size 256`
(image entière redimensionnée, sans recadrage aléatoire), comme celles de A régénérées avec
`notebooks/04-inference-modele-a-resize-kaggle.ipynb`. Les cartes réelles correspondantes
(`*_real_B.png`) sont produites par le même `test.py` et servent de référence à `eval/evaluate.py`.

## Code repris
Dépôt Pix2Pix (Isola et al., `junyanz/pytorch-CycleGAN-and-pix2pix`) : la classe parente
`Pix2PixModel` et la méthode `backward_G`, à laquelle le terme de contours a été ajouté.
