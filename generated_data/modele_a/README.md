# Données Produites — Modèle A : Pix2Pix Standard (Référence cGAN)

> **Livrable officiel :** Dossier des données produites (Modèle A — Référence sans amélioration)  
> **Auteure :** Aabla Essadaq  
> **Date d'exécution :** 29 novembre 2026  
> **Jeu évalué :** Partition `test` officielle (1 098 photographies aériennes)  
> **Environnement de calcul :** GPU NVIDIA T4 x2 (Kaggle Cloud), 200 époques complétées  

---

## 1. Description du Modèle & Protocole d'Entraînement

Le **Modèle A** constitue la référence générative sans amélioration (*baseline deep learning*), implémentant fidèlement l'architecture conditionnelle de Phillip Isola et al. (*Image-to-Image Translation with Conditional Adversarial Networks*, CVPR 2017).

### Caractéristiques Architecturales
* **Générateur ($G$) :** Architecture **U-Net 256** (8 étages d'encodage et 8 étages de décodage avec connexions résiduelles directes *skip connections*). Total : **54,414 millions de paramètres**.
* **Discriminateur ($D$) :** **PatchGAN $70 \times 70$** (`netD: basic`, `n_layers_D: 3`, `ndf: 64`). Le discriminateur évalue la vraisemblance sur des fenêtres glissantes locales de $70 \times 70$ pixels pour forcer le rendu des textures urbaines. Total : **2,769 millions de paramètres**.
* **Initialisation des poids :** Initialisation normale gaussienne ($\mu=0, \sigma=0{,}02$). Entraîné **strictement depuis zéro** (*from scratch*, aucun poids préentraîné), conformément aux directives du projet.

### Hyperparamètres d'Entraînement
* **Données d'entraînement :** 987 paires d'entraînement (`urbanmap_data/train`), résolution $256 \times 256$.
* **Direction :** `AtoB` (Photo satellite $A \rightarrow$ Carte routière $B$).
* **Fonction d'objectif :**
  $$\mathcal{L}_{total} = \mathcal{L}_{cGAN}(G, D) + \lambda_{L1} \cdot \mathcal{L}_{1}(G) \quad \text{avec } \lambda_{L1} = 100$$
* **Optimiseur :** Adam ($\beta_1 = 0{,}5$, $\beta_2 = 0{,}999$, $\text{lr} = 0{,}0002$).
* **Régime d'époques :** **200 époques complètes** :
  * Époques 1 à 100 : taux d'apprentissage constant ($\text{lr} = 2 \times 10^{-4}$).
  * Époques 101 à 200 : décroissance linéaire (*linear decay*) de $\text{lr} = 2 \times 10^{-4}$ jusqu'à $0$.
* **Taille de lot (*batch size*) :** 1 paire (conserve les statistiques de texture locale).
* **Normalisation :** Batch Normalization (`--norm batch`).

---

## 2. Contenu du Dossier

| Élément | Description | Format & Résolution | Nombre de fichiers |
| :--- | :--- | :---: | :---: |
| `cartes/` | Cartes routières synthétisées par le Modèle A sur le jeu de test | PNG ($256 \times 256$) | 1 098 fichiers |
| `cartes_val/` | Cartes routières synthétisées par le Modèle A sur la validation | PNG ($256 \times 256$) | 109 fichiers |
| `calibration_gpu_modele_a.csv` | Mesures VRAM et temps/itération ($256^2$ vs $512^2$) sur GPU Kaggle | CSV | 1 fichier |
| `loss_log.txt` | Journal complet d'entraînement (historique numérique des pertes) | Texte brut | 1 fichier |

Chaque carte générée correspond exactement à l'identifiant de la photo aérienne correspondante du jeu de test (ex. `5_fake_B.png` correspond à `urbanmap_data/test/5.jpg`).

---

## 3. Analyse Critique des Résultats Visuels

L'inspection des prédictions sur les 1 098 images de test (notamment la tuile témoin `5.jpg`) met en lumière les forces et les faiblesses inhérentes au Pix2Pix standard :

### Points Forts & Supériorité face à la Baseline Classique
1. **Inférence de continuité sous occlusion :**  
   Contrairement à la baseline OpenCV qui coupait les routes dès qu'un arbre ou une ombre apparaissait, le générateur U-Net infère avec succès la trajectoire continue des chaussées sous la canopée végétale.
2. **Discrimination sémantique contextuelle :**  
   Le réseau distingue sans ambiguïté les toits goudronnés des routes réelles et traduit fidèlement les complexes sportifs et parcs en surfaces vertes caractéristiques.
3. **Convergence quantitative :**  
   La perte moyenne $\mathcal{L}_1$ est passée de $> 25$ en début d'apprentissage à $\approx 3{,}2$ en fin de décroissance, démontrant une fidélité géométrique élevée.

### Limites Observées (Faiblesses du Modèle A)
1. **Flou de bordure (*Edge Blurring*) :**  
   La perte $\mathcal{L}_1$ moyenne les pixels incertains. En conséquence, les bordures de trottoirs et les délimitations entre route et parc ne sont pas parfaitement franches (aspect légèrement lissé).
2. **Amincissements locaux :**  
   En l'absence de contrainte topologique explicite, certaines voies secondaires présentent des variations locales de contraste susceptibles de créer des déconnexions lors de la binarisation.

---

## 4. Rôle dans l'Étude Comparative du Projet

Le Modèle A constitue l'**étalon de référence pour la modélisation générative**. Il sert de point de pivot pour démontrer quantitativement la valeur ajoutée des deux modèles améliorés du groupe :

* **Vers le Modèle B (Fatima El montassir) :**  
  L'intégration de la perte de contours Sobel ($\mathcal{L}_{edge}$) vise spécifiquement à corriger le flou de bordure du Modèle A en forçant des gradients tranchés sur les bordures de routes.
* **Vers le Modèle C (Aya Bouchtioui) :**  
  L'introduction de la perte topologique clDice ($\mathcal{L}_{cont}$) s'attaque directement aux amincissements locaux pour verrouiller mathématiquement la connectivité du squelette routier.
