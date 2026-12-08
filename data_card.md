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
  Pour la partie données, le dépôt contient le code, les listes de fichiers, les paramètres et les résultats chiffrés ; les plans et masques d’annotation restent sur Drive.
  Chaque personne doit télécharger le jeu de données depuis la source d'origine.
- **Fichier utilisé :** `maps.tar.gz` (243 Mo). Ce fichier portait l'extension `.gz` mais c'était en réalité une
  archive `tar` non compressée : il s'extrait avec `tar -xf` (sans l'option `z`).

## 3. Composition

Le fichier d'origine contient deux dossiers : `train` (1096 images) et `val` (1098 images).
Le `val` officiel est une partition distincte du `train` officiel. Aucune coordonnée GPS n’est fournie ; leur indépendance géographique n’a pas pu être vérifiée.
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
   (superposition de quatre paires du train : les routes du plan coïncident avec celles de la photo). Deux paires de validation supplémentaires ont été vérifiées dans la cellule 8.8 du notebook. Au total, six paires ont été contrôlées visuellement, sans décalage notable.
2. **Doublons :** empreinte perceptuelle (`phash`) de la photo de chaque image, seuil de distance 4.
   Une seule paire proche a été trouvée (`180.jpg` et `433.jpg`, dans le train). Les deux plans sont différents
   (zones différentes), les deux images ont été conservées. Aucune paire inter-partitions n’a été détectée aux seuils 4 et 8. L’audit complémentaire donne :

   | Seuil pHash | train/train | val/train | test/train | test/val |
   |---:|---:|---:|---:|---:|
   | 4 | 1 | 0 | 0 | 0 |
   | 8 | 5 | 0 | 0 | 0 |
   | 12 | 13 | 1 | 5 | 0 |
   | 16 | 95 | 17 | 169 | 16 |

   Les cinq paires test/train au seuil 12 ont été affichées pour inspection. Une distance pHash faible indique une ressemblance visuelle, pas une preuve de chevauchement géographique ; les seuils plus larges donnent davantage de candidats. Ce contrôle ne permet pas d’exclure toutes les fuites spatiales. Détail : `verification_doublons_seuils.csv`. Les partitions restent inchangées.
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

**Fidélité de l’extracteur HSV sur les cartes réelles (et non qualité du GAN).** Les 30 masques de référence ont été corrigés à partir du masque automatique ; ces scores peuvent donc être optimistes. Les résultats sont des moyennes par tuile.

| Sous-ensemble | n | IoU | Précision | Rappel | F1 |
|---|---:|---:|---:|---:|---:|
| Avec route | 28 | 0,900 | 0,980 | 0,912 | 0,931 |
| Sans route | 2 | 1,000 | 1,000 | 1,000 | 1,000 |
| Global | 30 | 0,906 | 0,981 | 0,918 | 0,935 |

Les deux tuiles sans route (15_605 et 19_716) sont comptées à 1 lorsque les deux masques sont vides. Écart-type empirique sur les 28 tuiles avec route : 0,201 (IoU), 0,028 (précision), 0,201 (rappel), 0,161 (F1). Détail : `precision_extraction_30_tuiles.csv`.

### 6.1. Contrôle complémentaire par tracé manuel sans masque HSV initial

Les 10 tuiles proviennent uniquement de la validation : les 5 plus faibles selon l’audit initial (01, 05, 28, 29, 30) et 5 autres tuiles variées (03, 09, 12, 20, 25). Rihab a redessiné les routes dans Photopea à partir des plans seuls, sur un calque noir, sans utiliser le masque HSV comme calque de départ. Les tracés couvrent la largeur visible des routes et excluent les bâtiments, voies ferrées et sentiers gris fins. Les masques ont été exportés en PNG de 600 × 600 pixels. ChatGPT a aidé à identifier les routes et à vérifier visuellement les tracés ; les essais automatiques précédents n’ont pas été retenus. Il ne s’agit donc pas d’une annotation humaine totalement aveugle ni d’un échantillon aléatoire représentatif ; les anciens scores étaient connus et les largeurs restent approximatives.

| Tuile | IoU auto | Précision auto | Rappel auto | IoU corrigé / indépendant |
|---|---:|---:|---:|---:|
| 01_1019 | 0.574 | 0.921 | 0.603 | 0.838 |
| 05_15 | 0.626 | 0.957 | 0.644 | 0.763 |
| 28_878 | 0.795 | 0.906 | 0.867 | 0.724 |
| 29_921 | 0.349 | 0.910 | 0.361 | 0.542 |
| 30_982 | 0.195 | 0.878 | 0.201 | 0.761 |
| 03_1087 | 0.800 | 0.968 | 0.822 | 0.810 |
| 09_378 | 0.831 | 0.953 | 0.867 | 0.825 |
| 12_513 | 0.810 | 0.921 | 0.871 | 0.809 |
| 20_719 | 0.750 | 0.929 | 0.796 | 0.775 |
| 25_770 | 0.814 | 0.944 | 0.855 | 0.820 |
| **Moyenne (10)** | **0,654** | **0,929** | **0,689** | **0,767** |

Sur cet échantillon ciblé, la précision moyenne de 0,929 est supérieure au rappel de 0,689 : le seuil strict tend à manquer des pixels de route. Les tuiles 29_921 (rappel 0,361) et 30_982 (0,201) illustrent particulièrement cette limite. L’IoU moyen des masques initialement corrigés est de 0,767 contre 0,654 pour l’extracteur, soit un écart de 0,113 sur les mêmes 10 tuiles. Ces résultats ne mesurent pas la qualité des cartes générées et ne démontrent pas à eux seuls un biais d’annotation. Les valeurs affichées sont arrondies à trois décimales. Le CSV original `annotation_independante_resultats.csv` exporté par Colab contient le détail numérique ; les fichiers PNG restent sur Drive.

### 6.2. Gel de l’extracteur

La version **v1** a été enregistrée le **8 décembre 2026** dans `parametres_preparation.json`, avec les seuils HSV et les noyaux inchangés. Le choix privilégie la précision et tient compte de l’audit sur les cartes générées de validation décrit dans le rapport. Tous les modèles doivent utiliser les mêmes paramètres pour la comparaison finale ; aucun réglage sur le test. Toute modification ultérieure nécessite une version distincte et la régénération des références et des métriques concernées.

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
- La même extraction est appliquée aux cartes réelles et générées, ce qui standardise le protocole mais ne supprime pas ses biais : les couleurs et les erreurs peuvent différer selon le modèle. Les masques HSV sont des pseudo-références, non une vérité terrain exhaustive.
- Certaines images n'ont aucune route (par exemple de l'eau) : leur masque est vide. Il faut en tenir compte
  dans le calcul des métriques.
- Les cartes sont des cartes stylisées, pas des annotations parfaites : le masque dépend des couleurs du fond de carte.
- Les 30 annotations initiales partent du masque automatique. Le contrôle de 10 tracés manuels réduit cette dépendance, mais n’est pas totalement aveugle, cible en partie les cas difficiles et reste sensible à la largeur du pinceau et à l’assistance IA. Aucun accord inter-annotateurs indépendant n’a été mesuré.
- Aucune géolocalisation disponible : l’indépendance géographique entre partitions n’est pas vérifiée ; la validation est issue du train officiel.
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

Pour reproduire les 30 tuiles, copier `splits/liste_30_tuiles.txt` dans le dossier de sortie avant la commande `tiles`. Pour l’audit complémentaire, suivre les cellules 8.1 à 8.7 du notebook `notebooks/UrbanMap_P1_Preparation_Donnees.ipynb`, en utilisant les annotations humaines sauvegardées sur Drive.

Graines : 42 pour la partition train / validation, 7 pour le choix des 30 tuiles ; sous-ensemble de 10 tuiles fixé explicitement (pas de nouveau tirage aléatoire).
Outils : Python, Pillow, NumPy, OpenCV, scikit-image, imagehash, pandas, Matplotlib (Google Colab).

## 10. Déclaration de code existant et d'outils d'IA

- Le dataset *Maps* et le dépôt Pix2Pix viennent de leurs auteurs d'origine (voir section 2).
- Un outil d'IA générative (Claude, Anthropic) a été utilisé pour expliquer les étapes, aider à écrire et à
  corriger le code de préparation (`prepare_data.py`), et rédiger ce document. Le groupe a exécuté et vérifié
  le code sur les données réelles, et a fait lui-même l'annotation manuelle des 30 tuiles. ChatGPT a aussi aidé à la correction de la documentation et au repérage visuel des routes lors des 10 tracés réalisés manuellement par Rihab dans Photopea. Les masques automatiques proposés lors des essais n’ont pas été utilisés dans les résultats finaux.

## 11. Auteurs

Ajabboune Rihab, Essadaq Aabla, Bouchtioui Aya, El montassir Fatima (EMSI, 5IIR, groupe IADATA G5).
Partie « données et masques » : Ajabboune Rihab.
