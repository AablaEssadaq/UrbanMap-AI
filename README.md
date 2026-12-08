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
| **El montassir Fatima** | _Modèle B & Évaluation_    | Perte de contours Sobel $\mathcal{L}_{edge}$, métriques topologiques (IoU, F1, ruptures) |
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
│   ├── UrbanMap_P1_Preparation_Donnees.ipynb # Préparation des données, masquage HSV & métrologie (Rihab)
│   ├── 02_exploration_baseline.ipynb  # Décomposition pas à pas de la méthode classique (Aabla)
│   └── 02-entrainement-modele-a-kaggle.ipynb # Entraînement Modèle A (Pix2Pix standard) sur GPU Kaggle (Aabla)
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
│
├── generated_data/                    # Dossier des données produites (Livrable officiel)
│   ├── approche_classique/            # Sorties de la méthode sans IA (masques & squelettes)
│   │   ├── masques/                   # 1 098 masques test extraits
│   │   ├── squelettes/                # 1 098 squelettes test correspondants
│   │   └── README.md                  # Documentation et analyse critique de la baseline
│   ├── modele_a/                      # Sorties du Modèle A (Pix2Pix standard)
│   │   ├── cartes/                    # 1 098 cartes de test synthétisées (256x256)
│   │   ├── loss_log.txt               # Journal complet de convergence de l'entraînement
│   │   └── README.md                  # Documentation et traçabilité du Modèle A
│   ├── modele_b/                      # Sorties du Modèle B (+ perte contours)
│   └── modele_c/                      # Sorties du Modèle C (+ perte continuité)
│
└── docs/                              # Rapport scientifique (LaTeX), figures et schémas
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
* `notebooks/02-entrainement-modele-a-kaggle.ipynb` : Clône le code officiel de Jun-Yan Zhu, gère l'entraînement 200 époques (`--model pix2pix --direction AtoB --netG unet_256 --norm batch`), l'inférence sur les 1 098 images de test et l'archivage automatique des poids.

---

## 📜 Déclarations d'Intégrité Académique

- **Code existant repris :** L'architecture U-Net / PatchGAN de départ provient du dépôt officiel de Jun-Yan Zhu (_pytorch-CycleGAN-and-pix2pix_, licence BSD).
- **Assistance IA :** Conformément au règlement de projet, l'assistance d'outils d'IA générative (Claude / ChatGPT / Antigravity) a été utilisée pour l'aide à la conception architecturale, la structuration du code et la relecture de la documentation. Pour les 10 tracés complémentaires, ChatGPT a aidé au repérage des routes et à la vérification visuelle ; Rihab a réalisé les tracés manuellement dans Photopea. Les essais de génération automatique de ces masques n’ont pas été retenus. Toute la logique d'adaptation et d'expérimentation reste la contribution propre du groupe.
