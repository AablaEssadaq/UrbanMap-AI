#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tune_hsv.py : regle les seuils HSV pour des cartes 256x256, sur la VALIDATION.

Probleme : les seuils de Rihab ont ete valides sur les plans en pleine resolution (600x600).
Une fois la carte reduite a 256x256, les routes fines sont plus pales et plus minces :
elles passent sous le seuil de luminosite et l'ouverture 3x3 les efface.

Principe : la REFERENCE est le masque de Rihab (seuils d'origine, plan en pleine resolution,
valide sur les 30 tuiles annotees), reduit a 256x256. On cherche les seuils qui, appliques a
la carte reelle 256x256 (*_real_B.png), retrouvent le mieux cette reference. Les memes seuils
sont ensuite utilises pour TOUTES les methodes (A, B, C, methode simple).

Il ne faut jamais l'utiliser sur le test. On compare avec une tolerance de 1 pixel
(la reduction deplace un peu les bords).

Exemple
    python eval/tune_hsv.py --maps-dir urbanmap_data/val --real-dir kaggle_b/.../cartes_val \
        --out hsv_256.json
puis, pour chaque methode :   python eval/evaluate.py ... --hsv-json hsv_256.json
"""

import argparse
import itertools
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics import HSV_PAR_DEFAUT, masque_routes  # noqa: E402

GRILLE = dict(
    s_max_blanc=[25, 35, 45, 60],
    v_min_blanc=[225, 232, 238, 244, 250],
    kernel_ouverture=[1, 3],       # 1 = pas d'ouverture (3x3 efface les routes de 1 a 2 pixels)
    kernel_fermeture=[3, 5],
)
SEUIL_REDUCTION = 0.35             # part de route dans un pixel reduit pour le compter comme route


def reference_reduite(chemin_jpg, taille):
    """Masque de Rihab (seuils d'origine) sur le plan pleine resolution, reduit a taille x taille."""
    img = cv2.cvtColor(cv2.imread(chemin_jpg), cv2.COLOR_BGR2RGB)
    plan = img[:, img.shape[1] // 2:]                      # moitie droite = le plan
    m = masque_routes(plan, HSV_PAR_DEFAUT).astype(np.uint8) * 255
    m = cv2.resize(m, (taille, taille), interpolation=cv2.INTER_AREA)
    return m > 255 * SEUIL_REDUCTION


def compter(cand, ref, ref_d, cand_d):
    """Comptes pour une precision / un rappel avec tolerance de 1 pixel."""
    return (np.logical_and(cand, ref_d).sum(), cand.sum(),
            np.logical_and(ref, cand_d).sum(), ref.sum())


def score(images, params):
    tp_p = n_p = tp_r = n_r = 0
    for rgb, ref, ref_d in images:
        cand = masque_routes(rgb, params)
        cand_d = cv2.dilate(cand.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        a, b, c, d = compter(cand, ref, ref_d, cand_d)
        tp_p += a; n_p += b; tp_r += c; n_r += d
    prec = tp_p / n_p if n_p else 0.0
    rap = tp_r / n_r if n_r else 0.0
    f1 = 2 * prec * rap / (prec + rap) if prec + rap else 0.0
    return f1, prec, rap


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--maps-dir", required=True,
                   help="images ORIGINALES 1200x600 de la VALIDATION (xxx.jpg)")
    p.add_argument("--real-dir", required=True, help="cartes_val avec *_real_B.png")
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--out", default="hsv_256.json")
    a = p.parse_args()

    ids = sorted(f[:-len("_real_B.png")] for f in os.listdir(a.real_dir) if f.endswith("_real_B.png"))
    images, absents = [], []
    for i in ids:
        jpg = os.path.join(a.maps_dir, i + ".jpg")
        if not os.path.exists(jpg):
            absents.append(i)
            continue
        rgb = cv2.cvtColor(cv2.imread(os.path.join(a.real_dir, i + "_real_B.png")), cv2.COLOR_BGR2RGB)
        ref = reference_reduite(jpg, a.size)
        ref_d = cv2.dilate(ref.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        images.append((rgb, ref, ref_d))
    if absents:
        print(f"ATTENTION : {len(absents)} images sans original dans {a.maps_dir} (ex. {absents[:3]})")
    if not images:
        raise SystemExit("Aucune image : verifier --maps-dir (fichiers xxx.jpg 1200x600)")
    print(len(images), "images de validation utilisees")

    f0 = score(images, HSV_PAR_DEFAUT)
    print(f"Seuils de Rihab tels quels sur 256x256 : F1 = {f0[0]:.3f} "
          f"(precision {f0[1]:.3f}, rappel {f0[2]:.3f})")

    resultats = []
    cles = list(GRILLE)
    for valeurs in itertools.product(*[GRILLE[c] for c in cles]):
        params = {**HSV_PAR_DEFAUT, **dict(zip(cles, valeurs))}
        resultats.append((score(images, params), params))
    resultats.sort(key=lambda r: -r[0][0])

    print("\nMeilleures combinaisons :")
    for (f1, pr, rp), par in resultats[:6]:
        print(f"  F1 {f1:.3f} (P {pr:.3f}, R {rp:.3f})  "
              + ", ".join(f"{c}={par[c]}" for c in cles))
    (f1, pr, rp), meilleur = resultats[0]
    json.dump({c: meilleur[c] for c in cles}, open(a.out, "w"), indent=2)
    print(f"\nEcrit dans {a.out} : F1 {f0[0]:.3f} -> {f1:.3f}")
    print("A utiliser avec  --hsv-json " + a.out + "  pour TOUTES les methodes.")
    print("Regarde ensuite les planches : python eval/check_masks.py ... (avec les nouveaux seuils)")


if __name__ == "__main__":
    main()
