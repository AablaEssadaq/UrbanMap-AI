# Données Produites — Méthode Classique (Baseline sans IA)

> **Livrable officiel :** Dossier des données produites (Approche 0 / Témoin sans apprentissage)  
> **Auteure :** Aabla Essadaq  
> **Jeu évalué :** Partition `test` officielle (1 098 photographies aériennes)  

---

## 1. Description de la méthode d'extraction

Cette approche classique extrait le réseau routier **directement depuis la photographie satellite** sans aucun modèle de Deep Learning, en s'appuyant sur des règles de traitement d'images traditionnelles (OpenCV & scikit-image) :

1. **Seuillage colorimétrique de l'asphalte (HSV) :**  
   Sélection des surfaces neutres et grises via une saturation basse ($S \le 35$) et une luminosité moyenne ($50 \le V \le 160$).
2. **Nettoyage morphologique :**  
   * *Ouverture* (noyau $3 \times 3$) pour éliminer le bruit ponctuel (véhicules, petits toits, parcelles isolées).  
   * *Fermeture* (noyau $5 \times 5$) pour combler les micro-trous sur la chaussée.
3. **Filtrage géométrique d'élongation :**  
   Ajustement d'un rectangle englobant orienté (`cv2.minAreaRect`) pour chaque composante connexe. Seules les formes ayant une élongation $\ge 2.2$ (aspect de ruban routier) et une aire $\ge 100$ pixels sont conservées, éliminant les bâtiments carrés et parkings compacts.
4. **Squelettisation topologique :**  
   Extraction de l'axe médian 1-pixel avec l'algorithme `skimage.morphology.skeletonize`.

---

## 2. Contenu du dossier

| Dossier | Contenu | Format & Résolution | Nombre de fichiers |
| :--- | :--- | :---: | :---: |
| `masques/` | Masques binaires des routes détectées ($255$ = route, $0$ = fond) | PNG ($600 \times 600$) | 1 098 fichiers |
| `squelettes/` | Squelettes topologiques 1-pixel de chaque masque | PNG ($600 \times 600$) | 1 098 fichiers |

Chaque fichier porte le nom exact de l'image de test correspondante (ex. `5.png` correspond à `urbanmap_data/test/5.jpg`).

---

## 3. Analyse Critique des Résultats & Limites Observées

L'inspection visuelle des 1 098 sorties sur le jeu de test met en évidence les limites physiques et structurelles du traitement d'image sans compréhension sémantique :

* **Sensibilité extrême à la canopée arborée :**  
  Dans les zones résidentielles, la présence d'arbres le long des rues masque physiquement l'asphalte depuis la vue du dessus. Le filtre HSV voit des pixels verts et coupe la route, générant un réseau haché et un nombre très élevé de composantes connexes (faible connectivité).
* **Impact des ombres portées :**  
  Les ombres projetées par les grands immeubles font chuter la luminosité ($V < 50$), créant des discontinuités artificielles sur des voies pourtant parfaitement praticables.
* **Comportement sur les voies principales :**  
  Seules les grandes artères larges, bien éclairées et dégagées de toute végétation sont correctement extraites de façon continue.

### Intérêt pour l'étude comparative
Ce dossier constitue la **référence minimale (baseline témoin)** du projet. Il permet de quantifier précisément, dans le rapport scientifique, le gain apporté par les architectures génératives (Pix2Pix A, B et C) capables d'inférer la continuité globale du réseau routier au-delà des occlusions locales.
