# UrbanMap Gen : Traduction d'Images Aériennes en Cartes Routières
 
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-Academic%20Use-green.svg)]()
 
---
 
## 👥 Équipe de Projet & Contributions
 
| Membre                  | Rôle & Responsabilités     | Livrables Principaux                                                                     |
| :---------------------- | :------------------------- | :--------------------------------------------------------------------------------------- |
| **Ajabboune Rihab**     | _Données & Masques_        | Partitions fixées, audit pHash, HSV v1, 30 + 10 tuiles, squelettes de référence        |
| **Essadaq Aabla**       | _Modèle A, Baseline & Git_ | Méthode simple OpenCV, entraînement Modèle A (Pix2Pix standard), gestion du dépôt        |
| **El montassir Fatima** | _Modèle B & Évaluation_    | Perte de contours Sobel $\mathcal{L}_{edge}$ (modèle B), dossier `eval/` (IoU, F1, ruptures, connexions, bootstrap), tableau de comparaison |
| **Bouchtioui Aya**      | _Modèle C & Synthèse_      | Perte de continuité $\mathcal{L}_{cont}$ (clDice), figures/schémas, données générées     |
 
---
 
## 📌 Problématique & Objectifs
 
La traduction d'images aériennes en cartes stylisées via les réseaux antagonistes génératifs (GANs) produit souvent des résultats visuellement flatteurs, mais topologiquement défaillants pour les systèmes de guidage (GPS) :
 
1. **Ruptures de voies :** coupures de quelques pixels isolant des quartiers entiers.
2. **Hallucinations :** création de fausses routes inexistantes sur le terrain.
 
### Objectif scientifique
 
Concevoir, entraîner depuis zéro et comparer **4 approches complémentaires** afin d'extraire un réseau routier cohérent, continu et sans routes inventées :
 
![Schéma des 4 approches scientifiques](public/schema_approches.png)
 
---
 
## 📁 Architecture du Dépôt
 
```text
UrbanMap-AI/
├── README.md                          # Guide principal du projet
├── requirements.txt                   # Dépendances Python nécessaires
├── .gitignore                         # Fichiers exclus du versionnement Git
├── data_card.md                       # Fiche de données (Data Card officielle révisée)
├── parametres_preparation.json        # Traçabilité des hyperparamètres de préparation
├── precision_extraction_30_tuiles.csv # Audit HSV sur 30 masques corrigés
├── verification_doublons_seuils.csv  # Audit pHash à quatre seuils
├── annotation_independante_resultats.csv # Audit sur 10 tracés manuels
│
├── public/                            # Médias, schémas et illustrations du README
│   └── schema_approches.png           # Diagramme d'ensemble des 4 approches
│
├── notebooks/                         # Notebooks Jupyter exploratoires et interactifs
│   ├── 01-UrbanMap_P1_Preparation_Donnees.ipynb # Préparation des données, masquage HSV & métrologie (Rihab)
│   ├── 02_exploration_baseline.ipynb  # Décomposition pas à pas de la méthode classique (Aabla)
│   ├── 02-entrainement-modele-a-kaggle.ipynb # Calibration 256/512, Modèle A & audit val sur GPU Kaggle (Aabla)
│   ├── 03-entrainement-modele-b-kaggle.ipynb # Modèle B template (Pix2Pix + perte de contours) (Fatima)
│   ├── 03-modele-b-lambda-1-kaggle.ipynb  # Run Modèle B avec λ_e = 1 (Aabla)
│   ├── 03-modele-b-lambda-5-kaggle.ipynb  # Run Modèle B avec λ_e = 5 (Aabla)
│   ├── 03-modele-b-lambda-10-kaggle.ipynb # Run Modèle B avec λ_e = 10 retenu (Fatima)
│   ├── 04-inference-modele-a-resize-kaggle.ipynb # Cartes de A régénérées avec les mêmes options d'inférence que B (Fatima)
│   ├── 04-entrainement-modele-c-kaggle.ipynb # Modèle C template (Pix2Pix + soft-clDice différentiable)
│   ├── 05-unet-segmentation-directe-kaggle.ipynb # Référence de segmentation directe U-Net (Aabla)
│   └── 06-entrainement-modele-c-lambda-{0.1,1,5,10}.ipynb # Runs d'ablation du Modèle C (λ_c ∈ {0,1; 1; 5; 10})
│
├── splits/                            # Listes officielles des partitions (listes versionnées)
│   ├── train.txt                      # 987 paires d'entraînement
│   ├── val.txt                        # 109 paires de validation interne (10 % du train)
│   ├── test.txt                       # 1 098 paires de test (val officiel de Pix2Pix)
│   └── liste_30_tuiles.txt            # 30 tuiles de la validation annotées à la main (1 nom par ligne)
│
├── src/                               # Code source du projet
│   ├── data/
│   │   └── prepare_data.py            # Partitions, masques HSV, squelettes, tuiles à annoter, précision
│   ├── models/
│   │   ├── baseline_classique.py      # Méthode simple sans apprentissage (OpenCV)
│   │   └── pix2pix_edge_model.py      # Modèle B : Pix2Pix + perte de contours de Sobel (Fatima)
│
├── eval/                              # Évaluation des cartes générées (Fatima)
│   ├── metrics.py                     # Extraction HSV, métriques de pixels et de réseau, bootstrap
│   ├── evaluate.py                    # Métriques d'une méthode, image par image
│   ├── select_lambda.py               # Choix de λ_e sur la validation (A contre B)
│   ├── make_table.py                  # Tableau final, comparaisons appariées, exemples
│   ├── check_masks.py                 # Planches de contrôle visuel de l'extraction des routes
│   ├── tune_hsv.py                    # Contrôle des seuils HSV à 256×256 (validation seulement)
│   ├── test_metrics.py                # Tests sur cartes synthétiques
│   └── README.md                      # Définitions des métriques et mode d'emploi
│
├── eval_out_val/                      # Métriques de validation pour l'ablation λ_e ∈ {1, 5}
│   ├── modele_b_le1_val_par_image.csv
│   ├── modele_b_le1_val_resume.json
│   ├── modele_b_le5_val_par_image.csv
│   └── modele_b_le5_val_resume.json
│
├── generated_data/                    # Dossier des données produites (Livrable officiel)
│   ├── approche_classique/            # Sorties de la méthode sans IA (masques & squelettes)
│   │   ├── masques/                   # 1 098 masques test extraits
│   │   ├── squelettes/                # 1 098 squelettes test correspondants
│   │   └── README.md                  # Documentation et analyse critique de la baseline
│   ├── modele_a/                      # Sorties du Modèle A (Pix2Pix standard)
│   │   ├── cartes/                    # 1 098 cartes de test synthétisées (256x256)
│   │   ├── cartes_val/                # 109 cartes de validation générées
│   │   ├── calibration_gpu_modele_a.csv # Calibration GPU 256×256 vs 512×512
│   │   ├── loss_log.txt               # Journal complet de convergence de l'entraînement
│   │   └── README.md                  # Documentation et traçabilité du Modèle A
│   ├── modele_b/                      # Sorties du Modèle B (+ perte contours, λ_e = 10)
│   │   ├── cartes/                    # 1 098 cartes de test synthétisées (256x256)
│   │   ├── poid 1/                    # Cartes val & logs pour λ_e = 1
│   │   ├── poid 5/                    # Cartes val & logs pour λ_e = 5
│   │   ├── loss_log.txt               # Journal des pertes de l'entraînement
│   │   ├── parametres_modele_b.json   # Réglages et durée d'entraînement
│   │   └── README.md                  # Documentation et traçabilité du Modèle B
│   ├── u-net segmentation/            # Sorties du U-Net de segmentation directe
│   │   ├── masques_val/               # 109 masques prédits sur validation
│   │   ├── masques_test/              # 1 098 masques prédits sur test
│   │   ├── squelettes_test/           # 1 098 squelettes test extraits
│   │   ├── courbe_unet_direct.png     # Courbe d'entraînement et validation
│   │   └── parametres_unet_direct.json # Réglages, temps GPU et métriques finales
│   └── modele_c/                      # Sorties du Modèle C (+ perte continuité soft-clDice)
│       ├── poids_0.1/, poids_1.0/, poids_5.0/ # Ablation sur validation (109 cartes val + métriques)
│       └── poids_10/                  # Meilleur Modèle C (λ_c = 10) : cartes_val, cartes_test, masques & squelettes
│
└── docs/                              # Rapport scientifique (LaTeX), figures et schémas
    └── section_evaluation.tex         # Section « Protocole d'évaluation » (Fatima)
```
 
---
 
## 📊 Données & Métrologie Préalable
 
- **Jeu de données :** _Maps_ (UC Berkeley / dépôt Pix2Pix), composé de paires aériennes $\leftrightarrow$ cartes en $1200 \times 600$ (redimensionnées à $256 \times 256$).
- **Éthique des données :** Conformément aux consignes officielles du projet, le jeu de données source complet n'est pas redistribué dans ce dépôt en raison de sa licence d'origine. Les plans et masques d’annotation restent sur Drive ; les listes de noms de fichiers (`splits/`), le code et les métriques sont versionnés. Les exemples d'images intégrés aux visualisations du notebook restent soumis aux droits de partage du jeu de données.
- **Fidélité de l’extracteur HSV sur les cartes réelles (pas la qualité du GAN)** : sur 28 tuiles avec route, IoU 0,900, précision 0,980, rappel 0,912 et F1 0,931 ; sur 2 tuiles sans route, les scores valent 1,000 (deux masques vides). Les 30 masques ont été corrigés à partir de HSV, ce qui peut rendre les scores optimistes.
- **Contrôle complémentaire (10 tuiles de validation)** : tracés manuels dans Photopea à partir des plans seuls, avec assistance IA au repérage. IoU automatique 0,654 ; précision 0,929 ; rappel 0,689 ; IoU des anciens masques corrigés face aux nouveaux tracés 0,767. Échantillon ciblé, non entièrement aveugle ; routes fines et crème souvent manquées.
- **Audit des doublons** : aucune paire inter-partitions aux seuils pHash 4 et 8 ; 5 paires test/train au seuil 12 et 169 au seuil 16. Cela ne prouve pas l’indépendance géographique (GPS absent). Partitions inchangées (987/109/1098).
- **Extracteur HSV v1** : paramètres inchangés, gel enregistré le 08/12/2026. Même version pour tous les modèles ; aucun réglage sur le test. Voir `data_card.md` et `parametres_preparation.json`.
- **Notebook de préparation :** les résultats et les visualisations des cellules exécutées sont conservés conformément aux consignes pédagogiques.
- **Reproductibilité des 30 tuiles :** pour retrouver exactement les mêmes tuiles annotées, copier `splits/liste_30_tuiles.txt` dans le dossier de sortie `annotation_30/` avant de lancer `python src/data/prepare_data.py tiles ...`.
---
 
## 🛠️ Installation & Démarrage
 
### 1. Cloner le dépôt et installer les dépendances
 
```bash
git clone https://github.com/AablaEssadaq/UrbanMap-AI.git
cd UrbanMap-AI
pip install -r requirements.txt
```
 
### 2. Récupérer et placer les données (`urbanmap_data`)
 
Conformément aux règles du projet, les images sources volumineuses (241 Mo) ne sont pas hébergées directement sur GitHub.
 
Avant de lancer les scripts, vous devez placer le dossier des données à la racine du dépôt :
 
1. Téléchargez l'archive des données préparées (`urbanmap_data.zip`) depuis le [Google Drive partagé du projet](https://drive.google.com/drive/folders/1xwm-xrbdOSVLGvBjvzmN62hiyONfbvsQ?usp=sharing) _(ou reconstituez-le via le script `src/data/prepare_data.py` depuis l'archive officielle Maps Pix2Pix)_.
2. Extrayez l'archive à la racine du projet `UrbanMap-AI/` de manière à obtenir l'arborescence suivante :
   ```text
   UrbanMap-AI/
   └── urbanmap_data/
       ├── train/       # 987 paires d'entraînement
       ├── val/         # 109 paires de validation
       ├── test/        # 1 098 paires du test officiel
       └── splits/      # listes officielles (train.txt, val.txt, test.txt)
   ```
 
### 3. Exécuter la Baseline Classique (OpenCV)
 
```bash
# Sur une seule image (pour tester et visualiser) :
python src/models/baseline_classique.py --image "urbanmap_data/test/5.jpg" --save_vis "visu_5.png"
 
# Sur l'ensemble du jeu de test (génère les 1 098 masques et squelettes) :
python src/models/baseline_classique.py --input_dir "urbanmap_data/test" --output_dir "generated_data/approche_classique"
```
 
### 4. Entraîner le Modèle A (Pix2Pix standard depuis zéro)
L'entraînement sur GPU cloud (Kaggle P100 / T4) s'effectue directement via le notebook :
* `notebooks/02-entrainement-modele-a-kaggle.ipynb` : inclut la **calibration GPU (`256×256` en `5,87 h` contre `17,5–19,25 h` en `512×512`)** justifiant le choix de `256×256` (`generated_data/modele_a/calibration_gpu_modele_a.csv`), l'entraînement 200 époques (`--model pix2pix --direction AtoB --netG unet_256 --norm batch`), l'inférence sur `val` (`cartes_val/`) et `test` (`cartes/`), et l'audit HSV préliminaire.
 
### 5. Entraîner le Modèle B (Pix2Pix + perte de contours)
 
Le modèle B ajoute à la perte du générateur un terme de contours de Sobel : `L_G = L_GAN + 100·L1 + λ_e·L_edge`. Même réglages que A (200 époques, lot de 1, images 256×256, mêmes partitions) : seule la perte change.
 
* `notebooks/03-entrainement-modele-b-kaggle.ipynb` : copie `src/models/pix2pix_edge_model.py` dans le dépôt Pix2Pix, entraîne avec `--model pix2pix_edge --lambda_edge 10` et génère les cartes de validation et de test.
* Avec `--lambda_edge 0`, le modèle B est identique à A.
* Pour comparer A, B et C sur les mêmes pixels, les cartes sont générées avec `--preprocess resize --load_size 256 --crop_size 256` (image entière redimensionnée, sans recadrage aléatoire). Les cartes de A pour l'évaluation sont régénérées avec `notebooks/04-inference-modele-a-resize-kaggle.ipynb`, sans réentraîner.
 
### 6. Évaluer les modèles (dossier `eval/`)
 
```bash
pip install opencv-python scikit-image scipy pandas numpy
 
# tests du code d'évaluation (cartes synthétiques)
python eval/test_metrics.py
 
# métriques d'une méthode (cartes_test contient les fichiers *_fake_B.png et *_real_B.png)
python eval/evaluate.py --name modele_b --gt-dir <cartes_test> --pred-dir <cartes_test> \
    --pred-kind maps --pred-suffix _fake_B.png --out-dir eval_out_test
 
# tableau final avec intervalles de confiance à 95 % (bootstrap)
python eval/make_table.py --out-dir eval_out_test --methodes modele_a modele_b --reference modele_a --principale f1
# mêmes tableaux séparés selon la carte réelle : ajouter --avec-route puis --sans-route
```
 
Les définitions des métriques (F1 et IoU route, composantes du squelette, ruptures, faux raccordements, précision et rappel de connexion, fausses routes) sont dans `eval/README.md`. Le coefficient λ_e se règle uniquement sur la validation (`eval/select_lambda.py`) ; l'extracteur HSV v1 est le même pour toutes les méthodes.
 
### Résultats sur la validation (109 images) : choix de λ_e
 
| Modèle | F1 route | Différence avec A (IC 95 %) |
| :----- | :------- | :-------------------------- |
| A | 0,582 | n/a |
| B, λ_e = 1 | 0,601 | +0,019 *(IC 95 % F1 : [0,550 ; 0,650])* |
| B, λ_e = 5 | 0,592 | +0,010 *(IC 95 % F1 : [0,539 ; 0,641])* |
| **B, λ_e = 10 (retenu)** | **0,610** | **+0,028 [+0,010 ; +0,051]** |
| B, λ_e = 50 | 0,553 | −0,029 [−0,068 ; +0,011] |
| B, λ_e = 100 | 0,587 | +0,005 [−0,032 ; +0,043] |
 
Un seul entraînement par valeur de λ_e ; λ_e = 10 reste le meilleur compromis sur l'ensemble de la grille `{1, 5, 10, 50, 100}`. Les résultats sur le test sont dans le rapport (`docs/`).

### 7. Référence de segmentation directe : U-Net (`256×256`)

Conformément aux remarques d'encadrement, un modèle de segmentation supervisée directe (**photo aérienne $\rightarrow$ masque binaire**, sans discriminateur GAN) a été entraîné depuis zéro via `notebooks/05-unet-segmentation-directe-kaggle.ipynb` (U-Net 31,04 M de paramètres, perte `0,5 BCE + 0,5 Dice`, 80 époques, batch size 8, `94,48 min` sur T4) :
* **Validation (`109` images, seuil `0,5`) :** F1 global = `0,799` (AVEC routes `96` : `IoU = 0,676 | F1 = 0,792` ; SANS route `13` : `0,846`).
* **Test (`1 098` images) :** F1 global = `0,754` (AVEC routes `1 083` : `IoU = 0,627 | F1 = 0,756` ; SANS route `15` : `0,600`).
* Sorties archivées dans `generated_data/u-net segmentation/`.

### 8. Modèle C (`soft-clDice` différentiable) & Comparaison Finale des 5 Approches

Le Modèle C étend le Modèle A ($\lambda_e = 0$) avec une perte de continuité topologique différentiable (`1 - soft_clDice`) calculée sur des probabilités de route douces (sigmoïdes sur les seuils HSV v1, squelettisation morphologique en croix à 5 itérations en `float32`), sous le même protocole exact (`987/109/1 098`, 200 époques, inférence `train()`, seuils HSV v1 figés).

#### Calibration sur la validation (109 images) : choix de $\lambda_c$

| Modèle (`val`, 109 tuiles) | F1 [IC 95 %] | IoU | Ruptures / 1 000 px | Rappel conn. | Faux (px) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| A (référence) | `0,582` `[0,533 ; 0,630]` | `0,454` | `2,31` | `0,716` | `157` |
| B ($\lambda_e = 10$) | `0,610` `[0,562 ; 0,655]` | `0,481` | `2,62` | `0,747` | **`153`** |
| C ($\lambda_c = 0,1$) | `0,599` `[0,550 ; 0,646]` | `0,472` | **`1,52`** | `0,728` | `170` |
| C ($\lambda_c = 1,0$) | `0,570` `[0,520 ; 0,618]` | `0,445` | `2,18` | `0,740` | `172` |
| C ($\lambda_c = 5,0$) | `0,640` `[0,600 ; 0,682]` | `0,508` | `1,87` | `0,782` | `164` |
| **C ($\lambda_c = 10,0$, retenu)** | **`0,648`** `[0,607 ; 0,689]` | **`0,516`** | `1,82` | **`0,783`** | `159` |

#### Résultats finaux unifiés sur le jeu de test (1 098 images)

| Méthode | F1 [IC 95 %] | IoU | Ruptures / 1 000 px | Rappel conn. | Préc. conn. | Composantes | Faux (px) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Classique (OpenCV)** | `0,113` `[0,104 ; 0,122]` | `0,069` | `1,86` | `0,122` | `0,249` | `11,43` | `492` |
| **A (Pix2Pix)** | `0,635` `[0,625 ; 0,645]` | `0,484` | `2,39` | `0,785` | `0,865` | `~6,7` | `161` |
| **B ($\lambda_e=10$, Sobel)** | `0,643` `[0,633 ; 0,653]` | `0,493` | `2,32` | `0,792` | `0,868` | `~6,7` | `154` |
| **C ($\lambda_c=10$, soft-clDice)** | `0,670` `[0,660 ; 0,679]` | `0,522` | `1,87` | `0,815` | `0,880` | `5,61` | `145` |
| **U-Net direct (seg.)** | **`0,754`** `[0,744 ; 0,763]` | **`0,626`** | **`0,68`** | **`0,883`** | **`0,927`** | **`3,37`** | **`90`** |

*(Référence : `2,74` composantes connexes en moyenne par tuile. Sur `test`, le Modèle C gagne `+0,036` F1 sur A et `+0,027` sur B, tout en réduisant significativement les ruptures à `1,87`.)*

#### Robustesse multi-graines sur `test` (3 seeds : `42`, `0` et `123`)

| Modèle (`3 seeds`) | F1 ($\mu \pm \sigma$) | IoU ($\mu \pm \sigma$) | Ruptures / 1 000 px | Rappel conn. | Faux (px) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **A (Pix2Pix)** | `0,633 ± 0,002` | `0,484 ± 0,001` | `2,64 ± 0,24` | `0,781 ± 0,004` | `150 ± 10` |
| **B ($\lambda_e=10$)** | `0,643 ± 0,003` | `0,495 ± 0,003` | `2,33 ± 0,08` | `0,790 ± 0,002` | `155 ± 7` |
| **C ($\lambda_c=10$)** | **`0,667 ± 0,002`** | **`0,520 ± 0,002`** | **`1,77 ± 0,11`** | **`0,815 ± 0,005`** | **`143 ± 4`** |
| **U-Net direct** | **`0,756 ± 0,002`** | **`0,630 ± 0,003`** | **`0,66 ± 0,03`** | **`0,887 ± 0,004`** | **`95 ± 4`** |
 
---
 
## 📜 Déclarations d'Intégrité Académique
 
- **Code existant repris :** L'architecture U-Net / PatchGAN de départ provient du dépôt officiel de Jun-Yan Zhu (_pytorch-CycleGAN-and-pix2pix_, licence BSD).
- **Assistance IA :** Conformément au règlement de projet, l'assistance d'outils d'IA générative (Claude / ChatGPT / Antigravity) a été utilisée pour l'aide à la conception architecturale, la structuration du code et la relecture de la documentation. Pour les 10 tracés complémentaires, ChatGPT a aidé au repérage des routes et à la vérification visuelle ; Rihab a réalisé les tracés manuellement dans Photopea. Les essais de génération automatique de ces masques n’ont pas été retenus. Pour le modèle B et le dossier `eval/` (perte de Sobel, métriques, notebooks 03 et 04, section d'évaluation), Claude (Anthropic) a aidé à écrire et à tester le code ; Fatima El Montassir a lancé les entraînements et les évaluations et a choisi λ_e sur la validation. Toute la logique d'adaptation et d'expérimentation reste la contribution propre du groupe.
 
