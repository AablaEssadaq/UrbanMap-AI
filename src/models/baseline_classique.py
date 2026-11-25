#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
UrbanMap Gen - Méthode Classique (Baseline sans IA)
====================================================
Extraction du réseau routier directement depuis des photographies aériennes
sans réseau de neurones, par traitement d'images classique (OpenCV / scikit-image).

Étapes de la méthode :
  1. Conversion en espace HSV et seuillage de la couleur asphalte (faible saturation, luminosité moyenne).
  2. Nettoyage morphologique (ouverture pour le bruit, fermeture pour les micro-trous).
  3. Filtrage géométrique : conservation exclusive des formes allongées (ratio longueur/largeur).
  4. Calcul du squelette topologique (axe médian de la route).

Auteure : Aabla Essadaq
"""

import os
import argparse
import cv2
import numpy as np
from PIL import Image
from skimage.morphology import skeletonize
import matplotlib.pyplot as plt


def extraire_photo_aerienne(chemin_ou_array):
    """
    Extrait la moitié gauche (photo aérienne) si l'image est appariée (1200x600 ou 512x256),
    ou conserve l'image telle quelle si elle est déjà au format carré (600x600 ou 256x256).
    """
    if isinstance(chemin_ou_array, str):
        img = Image.open(chemin_ou_array).convert("RGB")
        img_np = np.array(img)
    else:
        img_np = chemin_ou_array

    h, w = img_np.shape[:2]
    # Si l'image est deux fois plus large que haute, la photo aérienne est à gauche
    if w == 2 * h:
        photo = img_np[:, :w // 2]
    else:
        photo = img_np
    return photo


def detecter_asphalte_hsv(photo_rgb, s_max=35, v_min=50, v_max=160):
    """
    Isole les pixels ayant les caractéristiques colorimétriques de l'asphalte :
      - Saturation faible (S <= s_max) : l'asphalte est gris/neutre, contrairement
        à la végétation (vert) ou aux toits en tuiles (rouge/orange).
      - Luminosité moyenne (v_min <= V <= v_max) : l'asphalte n'est ni du noir pur
        (ombres profondes) ni du blanc pur (toits métalliques clairs).
    """
    hsv = cv2.cvtColor(photo_rgb, cv2.COLOR_RGB2HSV)
    S = hsv[:, :, 1]
    V = hsv[:, :, 2]

    masque_asphalte = (S <= s_max) & (V >= v_min) & (V <= v_max)
    return masque_asphalte.astype(np.uint8) * 255


def nettoyer_morphologie(masque_binaire, taille_ouverture=3, taille_fermeture=5):
    """
    Nettoyage morphologique :
      - Ouverture (Érosion puis Dilatation) : élimine les petits bruits isolés
        (véhicules, cheminées, petites parcelles).
      - Fermeture (Dilatation puis Érosion) : comble les petites interruptions
        sur la chaussée (passages piétons, ombres fines).
    """
    noyau_ouv = cv2.getStructuringElement(cv2.MORPH_RECT, (taille_ouverture, taille_ouverture))
    noyau_ferm = cv2.getStructuringElement(cv2.MORPH_RECT, (taille_fermeture, taille_fermeture))

    masque_propre = cv2.morphologyEx(masque_binaire, cv2.MORPH_OPEN, noyau_ouv)
    masque_propre = cv2.morphologyEx(masque_propre, cv2.MORPH_CLOSE, noyau_ferm)
    return masque_propre


def filtrer_formes_allongees(masque_nettoye, surface_min=100, elongation_min=2.2):
    """
    Filtre géométrique :
    Une route est une bande étroite et allongée, contrairement aux toits de bâtiments
    ou aux parkings qui sont plutôt carrés ou compacts.
    
    Pour chaque composante connexe :
      - On vérifie que la surface est >= surface_min.
      - On ajuste un rectangle englobant orienté (cv2.minAreaRect).
      - On calcule l'élongation = max(longueur, largeur) / min(longueur, largeur).
      - On ne conserve que les composantes dont l'élongation >= elongation_min.
    """
    contours, _ = cv2.findContours(masque_nettoye, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    masque_routes = np.zeros_like(masque_nettoye)

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < surface_min:
            continue

        rect = cv2.minAreaRect(cnt)
        dim1, dim2 = rect[1]
        if min(dim1, dim2) < 1.0:
            continue

        elongation = max(dim1, dim2) / min(dim1, dim2)
        if elongation >= elongation_min:
            cv2.drawContours(masque_routes, [cnt], -1, 255, -1)

    return masque_routes


def calculer_squelette(masque_routes):
    """
    Extrait le squelette (axe médian 1-pixel de large) des routes détectées.
    Utilise la fonction skeletonize de scikit-image pour garantir la connexité.
    """
    bin_routes = masque_routes > 127
    squelette = skeletonize(bin_routes).astype(np.uint8) * 255
    return squelette


def pipeline_methode_classique(image_ou_chemin, s_max=35, v_min=50, v_max=160, surface_min=100, elongation_min=2.2):
    """
    Exécute la chaîne complète de traitement d'image sur une photo aérienne.
    Retourne un dictionnaire avec tous les masques intermédiaires et finaux.
    """
    photo = extraire_photo_aerienne(image_ou_chemin)
    asphalte_brut = detecter_asphalte_hsv(photo, s_max=s_max, v_min=v_min, v_max=v_max)
    masque_nettoye = nettoyer_morphologie(asphalte_brut)
    masque_routes = filtrer_formes_allongees(masque_nettoye, surface_min=surface_min, elongation_min=elongation_min)
    squelette = calculer_squelette(masque_routes)

    # Superposition visuelle (routes en rouge sur la photo)
    surimpression = photo.copy()
    surimpression[masque_routes > 0] = (0.4 * surimpression[masque_routes > 0] + 0.6 * np.array([255, 0, 0])).astype(np.uint8)

    return {
        "photo": photo,
        "asphalte_brut": asphalte_brut,
        "masque_nettoye": masque_nettoye,
        "masque_routes": masque_routes,
        "squelette": squelette,
        "surimpression": surimpression
    }


def visualiser_resultats(resultats, chemin_sauvegarde=None):
    """
    Génère une figure comparative montrant les étapes du traitement d'image.
    """
    _, axes = plt.subplots(1, 4, figsize=(18, 5))
    
    axes[0].imshow(resultats["photo"])
    axes[0].set_title("1. Photo Aérienne (Entrée)")
    
    axes[1].imshow(resultats["asphalte_brut"], cmap="gray")
    axes[1].set_title("2. Détection Asphalte (HSV)")
    
    axes[2].imshow(resultats["masque_routes"], cmap="gray")
    axes[2].set_title("3. Routes (Formes Allongées)")
    
    axes[3].imshow(resultats["surimpression"])
    axes[3].set_title("4. Détection superposée")
    
    for ax in axes:
        ax.axis("off")
        
    plt.tight_layout()
    if chemin_sauvegarde:
        plt.savefig(chemin_sauvegarde, dpi=150, bbox_inches="tight")
        print(f"Figure sauvegardée sous : {chemin_sauvegarde}")
    plt.show()


def traiter_dossier(dossier_source, dossier_dest):
    """
    Traite un dossier entier d'images satellites et sauvegarde les masques et squelettes.
    """
    os.makedirs(os.path.join(dossier_dest, "masques"), exist_ok=True)
    os.makedirs(os.path.join(dossier_dest, "squelettes"), exist_ok=True)

    extensions = (".jpg", ".jpeg", ".png")
    fichiers = [f for f in sorted(os.listdir(dossier_source)) if f.lower().endswith(extensions)]

    print(f"Traitement classique de {len(fichiers)} images depuis '{dossier_source}'...")
    for idx, f in enumerate(fichiers, start=1):
        chemin = os.path.join(dossier_source, f)
        res = pipeline_methode_classique(chemin)

        nom_base = os.path.splitext(f)[0]
        cv2.imwrite(os.path.join(dossier_dest, "masques", f"{nom_base}.png"), res["masque_routes"])
        cv2.imwrite(os.path.join(dossier_dest, "squelettes", f"{nom_base}.png"), res["squelette"])

        if idx % 100 == 0 or idx == len(fichiers):
            print(f"  [{idx}/{len(fichiers)}] images traitées")

    print(f"Terminé ! Résultats sauvegardés dans : {dossier_dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="UrbanMap Gen - Méthode Classique (Baseline OpenCV)")
    parser.add_argument("--image", type=str, default=None, help="Chemin vers une seule image à traiter")
    parser.add_argument("--input_dir", type=str, default=None, help="Dossier contenant les images à traiter")
    parser.add_argument("--output_dir", type=str, default="resultats_classique", help="Dossier de sortie")
    parser.add_argument("--save_vis", type=str, default=None, help="Chemin pour sauvegarder la figure de visualisation")
    args = parser.parse_args()

    if args.image:
        print(f"Traitement de l'image : {args.image}")
        res = pipeline_methode_classique(args.image)
        visualiser_resultats(res, chemin_sauvegarde=args.save_vis)
    elif args.input_dir:
        traiter_dossier(args.input_dir, args.output_dir)
    else:
        print("UrbanMap Gen - Baseline Classique")
        print("Usage:")
        print("  python baseline_classique.py --image chemin/vers/image.jpg --save_vis visu.png")
        print("  python baseline_classique.py --input_dir chemin/vers/dossier --output_dir resultats")
