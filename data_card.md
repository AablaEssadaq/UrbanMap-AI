# Fiche de données (data card) : UrbanMap Gen

Projet n°6 du module IA générative visuelle (EMSI, 5IIR, groupe IADATA G5).
Ce document décrit les données utilisées et préparées pour entraîner et évaluer un modèle Pix2Pix
qui traduit des images aériennes en cartes routières.

## 1. Résumé

| | |
|---|---|
| Nom | Maps (jeu de données du dépôt Pix2Pix), version préparée pour UrbanMap Gen |
| Tâche | Traduction d'image à image : photo aérienne (entrée) vers plan de rues (sortie) |
| Sens de traduction | `--direction AtoB` (photo à gauche, plan à droite dans chaque fichier) |
| Format | Images JPEG de 1200 × 600 pixels, deux moitiés de 600 × 600 pixels |
| Taille d'entrée du modèle | 256 × 256 pixels (redimensionnement fait par le code Pix2Pix) |
| Langue des documents | Français |

## 2. Source et licence

- **Source :** jeu de données *Maps* distribué avec le dépôt Pix2Pix
  (https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix). Les images viennent de Google Maps.
- **Licence :** à vérifier. Les images sources viennent d'un service de cartographie commercial et leur
  licence de redistribution n'est pas claire pour nous. **Nous ne publions pas les images sources dans le dépôt GitHub.**
  Le dépôt contient seulement le code, les listes de fichiers (noms des images) et les paramètres.
  Chaque personne doit télécharger le jeu de données depuis la source d'origine.
- **Fichier utilisé :** `maps.tar.gz` (243 Mo). Ce fichier portait l'extension `.gz` mais c'était en réalité une
  archive `tar` non compressée : il s'extrait avec `tar -xf` (sans l'option `z`).

## 3. Composition

Le fichier d'origine contient deux dossiers : `train` (1096 images) et `val` (1098 images).
Le `val` officiel est séparé du `train` officiel géographiquement.
Chaque image contient la photo aérienne (moitié gauche) et le plan (moitié droite).

## 4. Partitions utilisées dans le projet

| Partition | Nombre d'images | Origine |
|---|---|---|
| `train` | 987 | train officiel moins les 109 images de la validation |
| `val` (validation) | 109 | 10 % du train officiel, tirés au hasard (graine 42) |
| `test` | 1098 | `val` officiel en entier |

- Le **test** n'est jamais utilisé pour entraîner, pour régler un paramètre ni pour choisir un seuil.
- Les listes de fichiers sont sauvegardées dans `splits/train.txt`, `splits/val.txt` et `splits/test.txt`.
  Elles ne doivent plus changer.
- Les modèles A, B et C utilisent les mêmes partitions.

## 5. Préparation des données

1. **Extraction** de `maps.tar.gz`, vérification du sens (photo à gauche, plan à droite) et de l'alignement
   (superposition de paires tirées au hasard : les routes du plan coïncident avec celles de la photo).
2. **Doublons :** empreinte perceptuelle (`phash`) de la photo de chaque image, seuil de distance 4.
   Une seule paire proche a été trouvée (`180.jpg` et `433.jpg`, dans le train). Les deux plans sont différents
   (zones différentes), les deux images ont été conservées. Aucune paire proche entre deux partitions.
3. **Masques de routes** (routes en blanc, reste en noir), calculés sur le plan en espace HSV :

   | Élément | Réglage |
   |---|---|
   | Petites routes blanches | saturation ≤ 25 et valeur ≥ 250 |
   | Grandes routes orange ou jaunes | teinte 10 à 30, saturation ≥ 90, valeur ≥ 180 |
   | Fermeture (boucher les trous) | noyau 5 × 5 |
   | Ouverture (enlever les petits points) | noyau 3 × 3 |

   987 masques pour le train, 109 pour la validation, 1098 pour le test.
4. **Squelettes** de chaque masque (fonction `skeletonize` de scikit-image) : 987, 109 et 1098.

## 6. Annotation manuelle (référence humaine)

- **30 tuiles** tirées au hasard dans la validation (graine 7), jamais dans le test.
- Chaque tuile a trois fichiers de départ (`_plan.png`, `_auto.png`, `_surimpression.png`).
  Chaque annotateur corrige le masque automatique dans Photopea et enregistre `NN_xxx_manuel.png`.
- Répartition : 8, 8, 7 et 7 tuiles entre les quatre membres du groupe.
- **Règle commune.** *Est une route :* toute bande claire ou colorée dessinée comme une voie de circulation
  (rues, avenues, autoroutes orange, routes grises), y compris dans un parc si elle a la largeur d'une route.
  *N'est pas une route :* les bâtiments, les trottoirs et sentiers très fins ou en pointillé, les voies ferrées,
  les rives et les cours d'eau.

**Fiabilité de l'extraction automatique** (masques automatiques contre masques manuels, 30 tuiles) :

| | IoU | Précision | Rappel | F1 |
|---|---|---|---|---|
| Moyenne | 0,906 | 0,981 | 0,918 | 0,935 |
| Écart-type | 0,196 | 0,027 | 0,195 | 0,156 |

Les deux tuiles sans aucune route comptent pour 1,0 (deux masques vides, donc d'accord).
Le détail par tuile est dans `precision_extraction_30_tuiles.csv`.

## 7. Usages prévus et non prévus

**Prévus :**
- entraîner et comparer les modèles Pix2Pix A (référence), B (+ perte de contours) et C (+ perte de continuité) ;
- mesurer la qualité du réseau routier extrait des cartes générées (IoU, F1, ruptures, fausses routes).

**Non prévus :**
- navigation ou cartographie réelles : les cartes générées sont des images stylisées, sans garantie de fidélité ;
- toute décision où une route inventée ou manquée aurait des conséquences ;
- redistribution des images sources.

## 8. Limites et biais connus

- Les masques par seuillage HSV ne sont pas parfaits. Les **routes grisâtres ou fines** sont souvent manquées
  (elles ne sont retrouvées qu'en petits points), car leur couleur est proche de celle du fond.
  Baisser le seuil du blanc ferait entrer les bâtiments clairs dans le masque.
- Ce défaut touche les deux côtés de la comparaison : la même extraction sert à fabriquer les masques de
  référence et à extraire les routes des cartes générées.
- Certaines images n'ont aucune route (par exemple de l'eau) : leur masque est vide. Il faut en tenir compte
  dans le calcul des métriques.
- Les cartes sont des cartes stylisées, pas des annotations parfaites : le masque dépend des couleurs du fond de carte.
- L'annotation manuelle part du masque automatique (on le corrige au lieu de tout redessiner),
  ce qui peut influencer les annotateurs et rendre les scores un peu optimistes.
- Les scores varient d'un annotateur à l'autre (selon le contenu des tuiles ou la façon d'annoter).
- Les images couvrent des zones urbaines précises : le modèle peut mal généraliser à d'autres villes ou à d'autres styles de carte.
- Le choix des tuiles dépend d'un tirage au hasard fait sur l'ordre des fichiers du disque :
  pour retrouver exactement les mêmes tuiles, utiliser `liste_30_tuiles.txt`.

## 9. Reproductibilité

```bash
# 1) extraire (sans l'option z)
tar -xf maps.tar.gz

# 2) partitions, masques, squelettes et tuiles
python src/data/prepare_data.py all --maps-dir maps --work-dir travail

# 3) doublons (demande : pip install imagehash)
python src/data/prepare_data.py duplicates --data-dir travail/urbanmap_data

# 4) après annotation des 30 tuiles
python src/data/prepare_data.py precision --tiles-dir travail/annotation_30
```

Graines : 42 pour la partition train / validation, 7 pour le choix des tuiles.
Outils : Python, Pillow, NumPy, OpenCV, scikit-image, imagehash, pandas, Matplotlib (Google Colab).

## 10. Déclaration de code existant et d'outils d'IA

- Le dataset *Maps* et le dépôt Pix2Pix viennent de leurs auteurs d'origine (voir section 2).
- Un outil d'IA générative (Claude, Anthropic) a été utilisé pour expliquer les étapes, aider à écrire et à
  corriger le code de préparation (`prepare_data.py`), et rédiger ce document. Le groupe a exécuté et vérifié
  le code sur les données réelles, et a fait lui-même l'annotation manuelle des 30 tuiles.

## 11. Auteurs

Ajabboune Rihab, Essadaq Aabla, Bouchtioui Aya, El montassir Fatima (EMSI, 5IIR, groupe IADATA G5).
Partie « données et masques » : Ajabboune Rihab.
