#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
evaluate.py : calcule les metriques de routes pour UNE methode (A, B, C ou methode simple).

Principe : pour chaque image, on compare le masque de routes de la prediction au masque
de routes de la carte reelle. La carte reelle utilisee est celle que test.py sauvegarde
a cote de la prediction ({id}_real_B.png) : elle est recadree exactement comme la
prediction, donc les deux sont alignees pixel a pixel.

Exemples
    # modeles A, B, C : cartes generees par test.py
    python evaluate.py --name modele_b \
        --gt-dir results/urbanmap_modele_b/test_latest/images \
        --pred-dir results/urbanmap_modele_b/test_latest/images \
        --pred-kind maps --pred-suffix _fake_B.png --out-dir eval_out

    # methode simple : masques deja calcules (png blanc = route)
    python evaluate.py --name classique \
        --gt-dir results/urbanmap_modele_a/test_latest/images \
        --pred-dir generated_data/approche_classique/masques \
        --pred-kind masks --pred-suffix .png --out-dir eval_out

Sorties (dans --out-dir) : <name>_par_image.csv et <name>_resume.json
"""

import argparse
import json
import os
import sys

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics import HSV_PAR_DEFAUT, masque_routes, toutes_metriques  # noqa: E402


def lire_rgb(chemin, taille):
    img = cv2.imread(chemin, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(chemin)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if img.shape[0] != taille or img.shape[1] != taille:
        img = cv2.resize(img, (taille, taille), interpolation=cv2.INTER_AREA)
    return img


def lire_masque(chemin, taille, seuil=127):
    m = cv2.imread(chemin, cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(chemin)
    if m.shape[0] != taille or m.shape[1] != taille:
        m = cv2.resize(m, (taille, taille), interpolation=cv2.INTER_AREA)
    return m > seuil


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True, help="nom de la methode (modele_a, modele_b...)")
    p.add_argument("--gt-dir", required=True, help="dossier des cartes reelles")
    p.add_argument("--gt-suffix", default="_real_B.png")
    p.add_argument("--pred-dir", required=True)
    p.add_argument("--pred-kind", choices=["maps", "masks"], default="maps",
                   help="maps = cartes RGB (seuillage HSV applique) ; masks = masques deja faits")
    p.add_argument("--pred-suffix", default="_fake_B.png")
    p.add_argument("--ids-file", default=None,
                   help="liste de noms (ex. splits/test.txt) pour restreindre l'evaluation")
    p.add_argument("--size", type=int, default=256, help="taille de comparaison (256)")
    p.add_argument("--rho", type=float, default=3.0, help="tolerance du squelette, en pixels")
    p.add_argument("--min-component", type=int, default=10,
                   help="longueur minimale (pixels) d'une composante de squelette")
    p.add_argument("--hsv-json", default=None,
                   help="json qui remplace des seuils HSV (cles de metrics.HSV_PAR_DEFAUT)")
    p.add_argument("--out-dir", default="eval_out")
    args = p.parse_args()

    hsv = dict(HSV_PAR_DEFAUT)
    if args.hsv_json:
        hsv.update(json.load(open(args.hsv_json)))

    ids = sorted(f[:-len(args.gt_suffix)] for f in os.listdir(args.gt_dir)
                 if f.endswith(args.gt_suffix))
    if args.ids_file:
        voulus = {x.strip().rsplit(".", 1)[0] for x in open(args.ids_file) if x.strip()}
        ids = [i for i in ids if i in voulus]
        absents = voulus - set(ids)
        if absents:
            print(f"ATTENTION : {len(absents)} images de {args.ids_file} sans carte reelle")
    if not ids:
        raise SystemExit("Aucune image trouvee : verifier --gt-dir et --gt-suffix")

    lignes, manquantes = [], []
    for k, i in enumerate(ids, 1):
        chemin_pred = os.path.join(args.pred_dir, i + args.pred_suffix)
        if not os.path.exists(chemin_pred):
            manquantes.append(i)
            continue
        ref = masque_routes(lire_rgb(os.path.join(args.gt_dir, i + args.gt_suffix), args.size), hsv)
        if args.pred_kind == "maps":
            pred = masque_routes(lire_rgb(chemin_pred, args.size), hsv)
        else:
            pred = lire_masque(chemin_pred, args.size)
        m = toutes_metriques(pred, ref, rho=args.rho, min_component=args.min_component)
        m["image"] = i
        lignes.append(m)
        if k % 200 == 0:
            print(f"  {k}/{len(ids)}")

    if manquantes:
        print(f"ATTENTION : {len(manquantes)} predictions manquantes (ex. {manquantes[:3]})")
    df = pd.DataFrame(lignes)
    cols = ["image"] + [c for c in df.columns if c != "image"]
    df = df[cols]
    os.makedirs(args.out_dir, exist_ok=True)
    df.to_csv(os.path.join(args.out_dir, f"{args.name}_par_image.csv"), index=False)

    resume = dict(methode=args.name, n_images=len(df), n_manquantes=len(manquantes),
                  taille=args.size, rho=args.rho, min_component=args.min_component,
                  hsv=hsv, moyennes={c: float(df[c].mean()) for c in cols[1:]})
    json.dump(resume, open(os.path.join(args.out_dir, f"{args.name}_resume.json"), "w"),
              indent=2, ensure_ascii=False)
    print(f"\n{args.name} : {len(df)} images")
    print(df[cols[1:]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
