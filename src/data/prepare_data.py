#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
prepare_data.py : preparation des donnees du projet UrbanMap Gen (Rihab Ajabboune).

Ce script reprend, dans l'ordre, ce qui a ete fait dans le notebook
UrbanMap_P1_Preparation_Donnees.ipynb :

    split       1. fabrique les dossiers train / val / test et sauvegarde les listes de fichiers
    duplicates  2. cherche les images presque identiques (hachage perceptuel)
    masks       3. fabrique les masques de routes (seuillage HSV sur le plan)
    skeletons   4. calcule le squelette de chaque masque
    tiles       5. prepare les 30 tuiles a annoter a la main
    precision   6. compare les masques automatiques aux masques manuels (IoU, F1)
    all         enchaine split, masks, skeletons et tiles

Le dataset utilise est "Maps" du depot Pix2Pix : chaque image fait 1200x600 pixels,
avec la PHOTO AERIENNE a gauche et le PLAN (carte) a droite.
Sens de traduction : photo -> plan (option --direction AtoB du depot Pix2Pix).

Exemples d'utilisation :
    python prepare_data.py split --maps-dir maps --out-dir urbanmap_data
    python prepare_data.py masks --data-dir urbanmap_data --out-dir urbanmap_masks
    python prepare_data.py precision --tiles-dir annotation_30
"""

import argparse
import os
import random
import shutil

import cv2
import numpy as np
from PIL import Image

# ----------------------------------------------------------------------------
# Parametres retenus (voir le rapport de la Personne 1, section 2.4)
# ----------------------------------------------------------------------------
SEED_SPLIT = 42        # graine du tirage train / validation
VAL_FRACTION = 0.10    # 10 % du train officiel devient la validation
SEED_TILES = 7         # graine du choix des tuiles a annoter
N_TILES = 30           # nombre de tuiles a annoter
DUP_THRESHOLD = 4      # distance maximale pour dire que deux images sont presque identiques

# Seuils HSV (OpenCV : H entre 0 et 179, S et V entre 0 et 255)
S_MAX_BLANC, V_MIN_BLANC = 25, 250                          # petites routes blanches
H_MIN, H_MAX, S_MIN_COUL, V_MIN_COUL = 10, 30, 90, 180      # routes orange ou jaunes
KERNEL_FERMETURE = (5, 5)                                   # boucher les petits trous
KERNEL_OUVERTURE = (3, 3)                                   # enlever les petits points


# ----------------------------------------------------------------------------
# Fonctions de base
# ----------------------------------------------------------------------------
def lister_images(dossier):
    """Liste triee des fichiers .jpg d'un dossier."""
    return sorted(f for f in os.listdir(dossier) if f.lower().endswith(".jpg"))


def moitie_photo(img):
    """Moitie gauche d'une image 1200x600 : la photo aerienne (entree du modele)."""
    w, h = img.size
    return img.crop((0, 0, w // 2, h))


def moitie_plan(img):
    """Moitie droite d'une image 1200x600 : le plan (sortie du modele)."""
    w, h = img.size
    return img.crop((w // 2, 0, w, h))


def lire_plan(chemin):
    """Lit une image et renvoie son plan (moitie droite) sous forme de tableau RGB."""
    img = Image.open(chemin).convert("RGB")
    return np.array(moitie_plan(img))


def masque_routes(plan, s_max=S_MAX_BLANC, v_min=V_MIN_BLANC, ferme=True):
    """
    Masque de routes d'un plan RGB : routes en blanc (255), reste en noir (0).

    1) on passe en HSV ;
    2) petites routes = pixels presque blancs (saturation faible, valeur haute) ;
    3) grandes routes = pixels orange ou jaunes (teinte entre H_MIN et H_MAX) ;
    4) fermeture pour boucher les trous (compression JPEG), puis ouverture
       pour enlever les petits points isoles.
    """
    hsv = cv2.cvtColor(plan, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    blanc = (s <= s_max) & (v >= v_min)
    couleur = (h >= H_MIN) & (h <= H_MAX) & (s >= S_MIN_COUL) & (v >= V_MIN_COUL)
    m = (blanc | couleur).astype(np.uint8) * 255
    if ferme:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones(KERNEL_FERMETURE, np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones(KERNEL_OUVERTURE, np.uint8))
    return m


# ----------------------------------------------------------------------------
# 1. Partitions train / val / test
# ----------------------------------------------------------------------------
def cmd_split(args):
    """
    Le val officiel devient le test (il est separe geographiquement du train).
    La validation est prise dans le train officiel (10 %, graine fixee).
    """
    src_train = os.path.join(args.maps_dir, "train")
    src_val = os.path.join(args.maps_dir, "val")

    test_files = lister_images(src_val)
    train_officiel = lister_images(src_train)

    random.seed(args.seed)
    random.shuffle(train_officiel)
    n_val = int(args.val_fraction * len(train_officiel))
    val_files = sorted(train_officiel[:n_val])
    train_files = sorted(train_officiel[n_val:])

    plan = [("train", src_train, train_files),
            ("val", src_train, val_files),
            ("test", src_val, test_files)]
    for nom, source, fichiers in plan:
        os.makedirs(os.path.join(args.out_dir, nom), exist_ok=True)
        for f in fichiers:
            shutil.copy(os.path.join(source, f), os.path.join(args.out_dir, nom, f))

    # listes de fichiers : elles ne doivent plus changer apres cette etape
    os.makedirs(os.path.join(args.out_dir, "splits"), exist_ok=True)
    for nom, _, fichiers in plan:
        with open(os.path.join(args.out_dir, "splits", f"{nom}.txt"), "w") as fh:
            fh.write("\n".join(fichiers))
    print(f"train : {len(train_files)} | val : {len(val_files)} | test : {len(test_files)}")


# ----------------------------------------------------------------------------
# 2. Doublons (hachage perceptuel de la photo)
# ----------------------------------------------------------------------------
def cmd_duplicates(args):
    """
    Calcule une empreinte (phash) de la photo de chaque image et affiche les paires
    dont la distance est <= seuil. Les paires entre deux partitions sont les plus
    importantes : elles risquent de fausser le test.
    """
    try:
        import imagehash
    except ImportError:
        raise SystemExit("Il faut installer imagehash :  pip install imagehash")

    items, hashes = [], []
    for part in ["train", "val", "test"]:
        dossier = os.path.join(args.data_dir, part)
        for f in lister_images(dossier):
            photo = moitie_photo(Image.open(os.path.join(dossier, f)))
            hashes.append(imagehash.phash(photo).hash.flatten())
            items.append((part, f))

    H = np.array(hashes, dtype=np.float32)
    # distance de Hamming entre toutes les paires d'empreintes
    D = H.sum(1)[:, None] + H.sum(1)[None, :] - 2 * (H @ H.T)
    np.fill_diagonal(D, 99)
    paires = np.argwhere(np.triu(D <= args.threshold))

    croisees = [(i, j) for i, j in paires if items[i][0] != items[j][0]]
    print("Paires presque identiques :", len(paires))
    print("Dont entre deux partitions differentes :", len(croisees))
    for i, j in paires[:20]:
        print(items[i], items[j], "distance =", int(D[i, j]))


# ----------------------------------------------------------------------------
# 3. Masques de routes
# ----------------------------------------------------------------------------
def cmd_masks(args):
    """Un masque PNG (routes en blanc) par image, pour train / val / test."""
    for part in ["train", "val", "test"]:
        sortie = os.path.join(args.out_dir, part)
        os.makedirs(sortie, exist_ok=True)
        for f in lister_images(os.path.join(args.data_dir, part)):
            plan = lire_plan(os.path.join(args.data_dir, part, f))
            cv2.imwrite(os.path.join(sortie, f.replace(".jpg", ".png")), masque_routes(plan))
        print(part, ":", len(os.listdir(sortie)), "masques")


# ----------------------------------------------------------------------------
# 4. Squelettes
# ----------------------------------------------------------------------------
def cmd_skeletons(args):
    """Squelette (ligne fine au centre des routes) de chaque masque."""
    from skimage.morphology import skeletonize
    for part in ["train", "val", "test"]:
        sortie = os.path.join(args.out_dir, part)
        os.makedirs(sortie, exist_ok=True)
        for f in sorted(os.listdir(os.path.join(args.masks_dir, part))):
            m = cv2.imread(os.path.join(args.masks_dir, part, f), 0) > 127
            cv2.imwrite(os.path.join(sortie, f), (skeletonize(m) * 255).astype(np.uint8))
        print(part, ":", len(os.listdir(sortie)), "squelettes")


# ----------------------------------------------------------------------------
# 5. Tuiles a annoter a la main
# ----------------------------------------------------------------------------
def nom_tuile(k, fichier):
    """Exemple : k=1, fichier='1019.jpg'  ->  '01_1019'."""
    return f"{k:02d}_{fichier.replace('.jpg', '')}"


def cmd_tiles(args):
    """
    Prepare, pour N tuiles de la VALIDATION (jamais du test) :
      NN_xxx_plan.png           le plan
      NN_xxx_auto.png           le masque automatique
      NN_xxx_surimpression.png  le plan avec les routes detectees en rouge
    Chaque annotateur corrige NN_xxx_auto.png et l'enregistre sous NN_xxx_manuel.png.

    Pour retrouver EXACTEMENT les memes tuiles, on relit la liste sauvegardee
    (liste_30_tuiles.txt) si elle existe : le tirage au hasard dependait de l'ordre
    des fichiers du disque, qui peut changer d'une machine a l'autre.
    """
    os.makedirs(args.out_dir, exist_ok=True)
    liste = os.path.join(args.out_dir, "liste_30_tuiles.txt")
    if os.path.exists(liste):
        tuiles = open(liste).read().split("\n")
    else:
        random.seed(args.seed)
        pool = lister_images(os.path.join(args.data_dir, "val"))
        tuiles = sorted(random.sample(pool, min(args.n, len(pool))))   # min : au cas ou la validation est petite
        with open(liste, "w") as fh:
            fh.write("\n".join(tuiles))

    for k, f in enumerate(tuiles, start=1):
        plan = lire_plan(os.path.join(args.data_dir, "val", f))
        m = masque_routes(plan)
        sur = plan.copy()
        sur[m > 0] = (0.5 * sur[m > 0] + 0.5 * np.array([255, 0, 0])).astype(np.uint8)
        nom = nom_tuile(k, f)
        Image.fromarray(plan).save(os.path.join(args.out_dir, f"{nom}_plan.png"))
        Image.fromarray(m).save(os.path.join(args.out_dir, f"{nom}_auto.png"))
        Image.fromarray(sur).save(os.path.join(args.out_dir, f"{nom}_surimpression.png"))
    print(len(tuiles), "tuiles pretes dans", args.out_dir)


# ----------------------------------------------------------------------------
# 6. Precision de l'extraction (masques automatiques contre masques manuels)
# ----------------------------------------------------------------------------
def metriques(auto, man):
    """IoU, precision, rappel et F1 entre deux masques booleens."""
    inter, union = (auto & man).sum(), (auto | man).sum()
    iou = inter / union if union > 0 else 1.0            # deux masques vides : d'accord
    prec = inter / auto.sum() if auto.sum() > 0 else 1.0
    rap = inter / man.sum() if man.sum() > 0 else 1.0
    f1 = 2 * prec * rap / (prec + rap) if (prec + rap) > 0 else 0.0
    return iou, prec, rap, f1


def cmd_precision(args):
    import pandas as pd
    tuiles = open(os.path.join(args.tiles_dir, "liste_30_tuiles.txt")).read().split("\n")
    lignes, manquants = [], []
    for k, f in enumerate(tuiles, start=1):
        nom = nom_tuile(k, f)
        chemin_man = os.path.join(args.tiles_dir, f"{nom}_manuel.png")
        if not os.path.exists(chemin_man):
            manquants.append(nom)
            continue
        auto = np.array(Image.open(os.path.join(args.tiles_dir, f"{nom}_auto.png")).convert("L")) > 127
        man = np.array(Image.open(chemin_man).convert("L")) > 127
        iou, prec, rap, f1 = metriques(auto, man)
        lignes.append((nom, iou, prec, rap, f1, int(man.sum() == 0)))

    if manquants:
        print("Masques manuels manquants :", manquants)
    df = pd.DataFrame(lignes, columns=["tuile", "IoU", "precision", "rappel", "F1", "sans_route"])
    print(df.round(3).to_string(index=False))
    cols = ["IoU", "precision", "rappel", "F1"]
    print("\nMOYENNE sur", len(df), "tuiles\n", df[cols].mean().round(3).to_string())
    print("\nECART-TYPE\n", df[cols].std().round(3).to_string())
    df.to_csv(args.csv, index=False)
    print("\nResultats enregistres dans", args.csv)


# ----------------------------------------------------------------------------
# Programme principal
# ----------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="commande", required=True)

    a = sub.add_parser("split", help="faire train / val / test")
    a.add_argument("--maps-dir", required=True, help="dossier maps/ extrait (avec train/ et val/)")
    a.add_argument("--out-dir", required=True, help="dossier de sortie (urbanmap_data)")
    a.add_argument("--seed", type=int, default=SEED_SPLIT)
    a.add_argument("--val-fraction", type=float, default=VAL_FRACTION)
    a.set_defaults(f=cmd_split)

    a = sub.add_parser("duplicates", help="chercher les doublons")
    a.add_argument("--data-dir", required=True)
    a.add_argument("--threshold", type=int, default=DUP_THRESHOLD)
    a.set_defaults(f=cmd_duplicates)

    a = sub.add_parser("masks", help="fabriquer les masques de routes")
    a.add_argument("--data-dir", required=True)
    a.add_argument("--out-dir", required=True)
    a.set_defaults(f=cmd_masks)

    a = sub.add_parser("skeletons", help="calculer les squelettes")
    a.add_argument("--masks-dir", required=True)
    a.add_argument("--out-dir", required=True)
    a.set_defaults(f=cmd_skeletons)

    a = sub.add_parser("tiles", help="preparer les tuiles a annoter")
    a.add_argument("--data-dir", required=True)
    a.add_argument("--out-dir", required=True)
    a.add_argument("--n", type=int, default=N_TILES)
    a.add_argument("--seed", type=int, default=SEED_TILES)
    a.set_defaults(f=cmd_tiles)

    a = sub.add_parser("precision", help="IoU / F1 entre masques automatiques et manuels")
    a.add_argument("--tiles-dir", required=True)
    a.add_argument("--csv", default="precision_extraction_30_tuiles.csv")
    a.set_defaults(f=cmd_precision)

    a = sub.add_parser("all", help="split + masks + skeletons + tiles")
    a.add_argument("--maps-dir", required=True)
    a.add_argument("--work-dir", required=True, help="dossier ou tout sera range")
    a.set_defaults(f=cmd_all)

    args = p.parse_args()
    args.f(args)


def cmd_all(args):
    """Enchaine les etapes 1, 3, 4 et 5. Les doublons (etape 2) et la precision (etape 6)
    se lancent a part : les doublons demandent imagehash, la precision attend les masques manuels."""
    data = os.path.join(args.work_dir, "urbanmap_data")
    masks = os.path.join(args.work_dir, "urbanmap_masks")
    skels = os.path.join(args.work_dir, "urbanmap_skeletons")
    tiles = os.path.join(args.work_dir, "annotation_30")
    cmd_split(argparse.Namespace(maps_dir=args.maps_dir, out_dir=data, seed=SEED_SPLIT, val_fraction=VAL_FRACTION))
    cmd_masks(argparse.Namespace(data_dir=data, out_dir=masks))
    cmd_skeletons(argparse.Namespace(masks_dir=masks, out_dir=skels))
    cmd_tiles(argparse.Namespace(data_dir=data, out_dir=tiles, n=N_TILES, seed=SEED_TILES))


if __name__ == "__main__":
    main()
