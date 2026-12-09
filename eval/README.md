# Évaluation et modèle B (Fatima El montassir)

Contenu livré :

| Fichier | Rôle |
|---|---|
| `src/models/pix2pix_edge_model.py` | modèle B : Pix2Pix + perte de contours de Sobel (`--lambda_edge`) |
| `notebooks/03-entrainement-modele-b-kaggle.ipynb` | entraînement de B sur Kaggle, avec les mêmes réglages que A |
| `eval/metrics.py` | extraction HSV (copie de celle de Rihab) et toutes les métriques, bootstrap |
| `eval/evaluate.py` | calcule les métriques d'**une** méthode, image par image |
| `eval/make_table.py` | tableau final, comparaisons appariées, exemples réussis et ratés |
| `eval/test_metrics.py` | tests sur des cartes synthétiques |

## 1. Installer le modèle B dans le dépôt Pix2Pix
Copier `src/models/pix2pix_edge_model.py` dans `models/` du dépôt cloné, puis entraîner avec
`--model pix2pix_edge --lambda_edge <valeur>` (le notebook fait tout cela).
Contrôle : avec `--lambda_edge 0`, B est identique à A.

## 2. Règle essentielle : mêmes options d'inférence pour A, B et C
Le dépôt Pix2Pix, à l'inférence, applique par défaut `resize_and_crop` : l'image est agrandie à
286×286 puis **recadrée en 256×256 à une position aléatoire**. Deux passages de `test.py` ne
montrent donc pas forcément la même zone, et A, B et C ne seraient pas comparés sur les mêmes
pixels. Le notebook de B utilise donc `--preprocess resize --load_size 256 --crop_size 256`
(image entière, redimensionnée, déterministe).

**Il faut relancer `test.py` pour A avec les mêmes options** (les poids `latest_net_G.pth` de A
suffisent, pas besoin de réentraîner) :

```bash
python test.py --dataroot urbanmap_data --name urbanmap_modele_a --model pix2pix --direction AtoB \
    --netG unet_256 --norm batch --phase test --num_test 1098 \
    --preprocess resize --load_size 256 --crop_size 256
```

Même chose pour C (Aya). Pour la méthode simple, les masques sont redimensionnés en 256×256 par
`evaluate.py`.

## 3. Évaluer une méthode

```bash
# validation (pour choisir λ_e) ; test (une seule fois, à la fin)
python eval/evaluate.py --name modele_b \
    --gt-dir  results/urbanmap_modele_b_le10/test_latest/images \
    --pred-dir results/urbanmap_modele_b_le10/test_latest/images \
    --pred-kind maps --pred-suffix _fake_B.png --out-dir eval_out

# méthode simple (masques déjà calculés)
python eval/evaluate.py --name classique \
    --gt-dir  results/urbanmap_modele_b_le10/test_latest/images \
    --pred-dir generated_data/approche_classique/masques \
    --pred-kind masks --pred-suffix .png --out-dir eval_out

python eval/make_table.py --out-dir eval_out --methodes classique modele_a modele_b modele_c \
    --reference modele_a --principale f1
# mêmes tableaux séparés selon la carte réelle (demande de l'encadrante) :
#   ajouter --avec-route (cartes réelles avec au moins une route) puis --sans-route (sans route :
#   seules les fausses routes en pixels ont un sens)
```

La vérité terrain est la carte `*_real_B.png` sauvegardée par `test.py` à côté de `*_fake_B.png`
(même découpe, donc alignée pixel à pixel). Prédiction et vérité sont passées dans **le même**
seuillage HSV que celui de Rihab.

## 4. Définitions des métriques (à recopier dans l'article)

Toutes les métriques sont calculées par image puis moyennées. Tolérance du squelette ρ = 3 px ;
les composantes de squelette de moins de 10 px sont ignorées (bruit).

* **IoU, précision, rappel, F1 route** : sur les pixels de route, mêmes conventions que
  `prepare_data.py` (deux masques vides sont d'accord).
* **Composantes connexes du squelette** : nombre de composantes 8-connexes du squelette, prédit
  et de référence. Plus il y en a par rapport à la référence, plus le réseau est fragmenté.
* **Rupture** : une route de référence (composante du squelette de référence) couverte par
  k ≥ 2 composantes distinctes du squelette prédit compte k − 1 ruptures.
  **Taux de ruptures** = ruptures pour 1000 px de squelette de référence.
* **Faux raccordement** : une route prédite qui relie k ≥ 2 routes de référence distinctes
  (des routes qui ne sont pas connectées dans la réalité) compte k − 1 faux raccordements.
* **Précision de connexion** : part du squelette prédit situé à moins de ρ px du squelette de
  référence. **Rappel de connexion** : part du squelette de référence retrouvé à moins de ρ px.
* **Longueur de fausses routes** : nombre de pixels de squelette prédit à plus de ρ px de tout
  squelette de référence (la longueur est comptée en pixels, ce qui sous-estime un peu les
  segments en diagonale).
* **IC à 95 %** : bootstrap percentile sur les images de test (10 000 tirages avec remise,
  graine 0). Les comparaisons B − A utilisent le **bootstrap apparié** (mêmes images tirées pour
  les deux méthodes) : si l'intervalle exclut 0, le gain n'est pas dû à l'échantillon.

## 4 bis. Régler les seuils HSV sur la validation (avant tout calcul final)
```bash
python eval/check_masks.py --dir <cartes_val> --n 8 --out-dir verif            # contrôle visuel
python eval/tune_hsv.py --maps-dir <originaux 1200x600 de la validation> --real-dir <cartes_val> --out hsv_256.json
python eval/check_masks.py --dir <cartes_val> --n 8 --out-dir verif2 --hsv-json hsv_256.json
```
Puis ajouter `--hsv-json hsv_256.json` à **chaque** appel de `evaluate.py` (A, B, C, méthode simple).
`tune_hsv.py` ne doit jamais être lancé sur le test.

## 5. Limites à connaître
* Les seuils HSV de Rihab ont été validés sur des plans en pleine résolution (1200×600 → plan
  600×600). Sur des cartes 256×256, et surtout générées par un GAN (couleurs un peu lavées), les
  routes fines peuvent être mal détectées. Les seuils doivent être **contrôlés sur la
  validation** (règle du sujet) avant de lancer le test : comparer le masque tiré de
  `val_real_B.png` à celui de Rihab pour les 30 tuiles annotées. Si besoin, passer d'autres
  seuils avec `--hsv-json` (clés de `metrics.HSV_PAR_DEFAUT`).
* Les définitions de rupture et de précision/rappel de connexion sont des choix de ce projet
  (le sujet donne seulement les noms des métriques).
* Le générateur du dépôt Pix2Pix utilise du dropout, actif à l'inférence si on n'ajoute pas
  `--eval` : deux passages de `test.py` donnent des cartes légèrement différentes. On garde le
  comportement par défaut pour A, B et C, comme dans le dépôt d'origine.
