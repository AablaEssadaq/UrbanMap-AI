#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
check_masks.py : controle VISUEL des seuils HSV sur les cartes 256x256.

Pour quelques images, sauvegarde une planche de 4 panneaux :
   carte reelle | routes detectees sur la carte reelle | carte generee | routes detectees sur la carte generee

Les routes detectees sont dessinees en rouge par-dessus la carte. Si, sur la carte REELLE,
des routes visibles ne sont pas en rouge (ou si du fond est en rouge), les seuils HSV de
Rihab ne conviennent pas a la resolution 256x256 et il faut les regler sur la validation.

Exemple
    python eval/check_masks.py --dir kaggle_b\\...\\cartes_val --n 8 --out-dir eval_out_val\\verif
"""

import argparse
import json
import os
import random
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics import HSV_PAR_DEFAUT, masque_routes  # noqa: E402


def superposer(rgb, masque):
    out = rgb.copy()
    out[masque] = (0.4 * out[masque] + 0.6 * np.array([255, 0, 0])).astype(np.uint8)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", required=True, help="dossier avec *_real_B.png et *_fake_B.png")
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", default="verif_masques")
    p.add_argument("--hsv-json", default=None, help="seuils HSV (sortie de tune_hsv.py)")
    a = p.parse_args()

    hsv = dict(HSV_PAR_DEFAUT)
    if a.hsv_json:
        hsv.update(json.load(open(a.hsv_json)))

    ids = sorted(f[:-len("_real_B.png")] for f in os.listdir(a.dir) if f.endswith("_real_B.png"))
    if not ids:
        raise SystemExit("Aucun fichier *_real_B.png dans " + a.dir)
    random.seed(a.seed)
    choix = sorted(random.sample(ids, min(a.n, len(ids))))
    os.makedirs(a.out_dir, exist_ok=True)

    for i in choix:
        reel = cv2.cvtColor(cv2.imread(os.path.join(a.dir, i + "_real_B.png")), cv2.COLOR_BGR2RGB)
        gen = cv2.cvtColor(cv2.imread(os.path.join(a.dir, i + "_fake_B.png")), cv2.COLOR_BGR2RGB)
        m_reel, m_gen = masque_routes(reel, hsv), masque_routes(gen, hsv)
        planche = np.concatenate([reel, superposer(reel, m_reel), gen, superposer(gen, m_gen)], axis=1)
        planche = cv2.copyMakeBorder(planche, 24, 0, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        for k, t in enumerate(["carte reelle", "routes (reelle)", "carte generee", "routes (generee)"]):
            cv2.putText(planche, t, (k * reel.shape[1] + 6, 17), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.imwrite(os.path.join(a.out_dir, f"verif_{i}.png"), cv2.cvtColor(planche, cv2.COLOR_RGB2BGR))
    print(len(choix), "planches ecrites dans", a.out_dir)


if __name__ == "__main__":
    main()
