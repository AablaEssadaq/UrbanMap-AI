#!/usr/bin/env python3
"""
Tests de metrics.py sur des cartes synthetiques (aucune donnee reelle necessaire).
Lancer :  python eval/test_metrics.py
Si le fichier prepare_data.py de Rihab est trouve (--prepare-data), on verifie aussi que
masque_routes donne exactement le meme resultat que le sien.
"""

import argparse
import importlib.util
import os
import subprocess
import sys
import tempfile

import cv2
import numpy as np
import pandas as pd

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ICI)
from metrics import (bootstrap_difference, bootstrap_moyenne, masque_routes,  # noqa: E402
                     toutes_metriques)

BEIGE, ORANGE, BLANC = (242, 239, 230), (255, 170, 60), (255, 255, 255)


def carte(lignes, taille=256):
    """Plan RGB synthetique : fond beige, routes orange (grandes) et blanches (petites)."""
    img = np.full((taille, taille, 3), BEIGE, np.uint8)
    for (x1, y1, x2, y2, couleur, ep) in lignes:
        cv2.line(img, (x1, y1), (x2, y2), couleur, ep)
    return img


RESEAU = [(10, 60, 245, 60, ORANGE, 5), (10, 190, 245, 190, ORANGE, 5),
          (128, 5, 128, 250, BLANC, 3)]


def test_identique():
    m = masque_routes(carte(RESEAU))
    r = toutes_metriques(m, m)
    assert r["f1"] == 1.0 and r["iou"] == 1.0, r
    assert r["ruptures"] == 0 and r["fausses_routes_px"] == 0, r
    assert r["prec_connexion"] == 1.0 and r["rappel_connexion"] == 1.0, r
    assert r["cc_pred"] == r["cc_ref"] == 1, r        # le reseau forme un seul bloc connexe
    print("OK identique :", {k: round(v, 3) for k, v in r.items() if k in
                              ("f1", "cc_pred", "ruptures", "fausses_routes_px")})


def test_rupture():
    ref = masque_routes(carte(RESEAU))
    # on casse la route verticale en deux endroits et la route du haut en un endroit
    pred_img = carte(RESEAU)
    for (x, y) in [(128, 110), (128, 150), (60, 60)]:
        cv2.circle(pred_img, (x, y), 9, BEIGE, -1)
    pred = masque_routes(pred_img)
    r = toutes_metriques(pred, ref)
    assert r["ruptures"] >= 2, r
    assert r["cc_pred"] > r["cc_ref"], r
    assert r["fausses_routes_px"] == 0, r              # on n'a rien invente
    assert r["rappel_connexion"] < 1.0 and r["prec_connexion"] > 0.97, r
    print("OK ruptures :", {k: round(v, 3) for k, v in r.items() if k in
                             ("f1", "cc_pred", "cc_ref", "ruptures", "taux_ruptures")})


def test_fausse_route():
    ref = masque_routes(carte(RESEAU))
    pred = masque_routes(carte(RESEAU + [(20, 120, 230, 120, ORANGE, 5)]))   # route inventee
    r = toutes_metriques(pred, ref)
    assert r["fausses_routes_px"] > 150, r             # ~210 px de squelette faux
    assert r["prec_connexion"] < 0.9 and r["rappel_connexion"] > 0.97, r
    assert r["precision"] < 1.0 and r["rappel"] > 0.99, r
    print("OK fausse route :", {k: round(v, 3) for k, v in r.items() if k in
                                 ("precision", "rappel", "fausses_routes_px")})


def test_faux_raccordement():
    deux = [(10, 60, 245, 60, ORANGE, 5), (10, 190, 245, 190, ORANGE, 5)]      # 2 routes separees
    ref = masque_routes(carte(deux))
    pred = masque_routes(carte(deux + [(128, 60, 128, 190, ORANGE, 5)]))         # un pont invente
    r = toutes_metriques(pred, ref)
    assert r["cc_ref"] == 2 and r["cc_pred"] == 1, r
    assert r["faux_raccordements"] == 1, r
    assert toutes_metriques(ref, ref)["faux_raccordements"] == 0
    print("OK faux raccordement :", r["faux_raccordements"], "(pont invente entre 2 routes)")


def test_decalage_tolere():
    ref = masque_routes(carte(RESEAU))
    decale = [(x1, y1 + 2, x2, y2 + 2, c, e) for (x1, y1, x2, y2, c, e) in RESEAU]
    r = toutes_metriques(masque_routes(carte(decale)), ref, rho=3)
    assert r["prec_connexion"] > 0.97 and r["rappel_connexion"] > 0.97, r
    assert r["f1"] < 0.95, r        # le pixel exact, lui, est sensible au decalage
    print("OK decalage de 2 px tolere par le squelette (rho=3) :",
          round(r["prec_connexion"], 3), "mais F1 pixel =", round(r["f1"], 3))


def test_vides():
    vide = np.zeros((256, 256), bool)
    ref = masque_routes(carte(RESEAU))
    r = toutes_metriques(vide, ref)
    assert r["f1"] == 0.0 and r["rappel"] == 0.0 and r["rappel_connexion"] == 0.0, r
    r2 = toutes_metriques(vide, vide)
    assert r2["f1"] == 1.0, r2
    r3 = toutes_metriques(ref, vide)
    assert r3["fausses_routes_px"] > 0 and r3["prec_connexion"] == 0.0, r3
    print("OK cas vides")


def test_bootstrap():
    rng = np.random.default_rng(1)
    a = rng.normal(0.60, 0.1, 500)
    b = a + rng.normal(0.03, 0.05, 500)               # B un peu meilleur sur les memes images
    moy, lo, hi = bootstrap_moyenne(a, 2000, 0)
    assert lo < a.mean() < hi and hi - lo < 0.03
    d, lo, hi, p = bootstrap_difference(a, b, 2000, 0)
    assert lo > 0 and p < 0.01, (d, lo, hi, p)
    d0, lo0, hi0, _ = bootstrap_difference(a, a + rng.normal(0, 0.05, 500), 2000, 0)
    assert lo0 < 0 < hi0, (d0, lo0, hi0)              # pas de gain : l'IC contient 0
    print(f"OK bootstrap : IC moyenne [{lo:.3f}...], gain B-A = {d:.3f} [{lo:.3f} ; {hi:.3f}]")


def test_equivalence_rihab(chemin):
    spec = importlib.util.spec_from_file_location("prepare_data", chemin)
    pd_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pd_mod)
    rng = np.random.default_rng(0)
    for _ in range(5):
        img = carte(RESEAU)
        bruit = rng.integers(-12, 12, img.shape)
        img = np.clip(img.astype(int) + bruit, 0, 255).astype(np.uint8)
        a = pd_mod.masque_routes(img) > 0
        b = masque_routes(img)
        assert (a == b).all()
    print("OK masque_routes identique a celui de prepare_data.py (5 images bruitees)")


def test_bout_en_bout():
    """evaluate.py puis make_table.py sur de fausses sorties de test.py."""
    with tempfile.TemporaryDirectory() as tmp:
        rng = np.random.default_rng(3)
        res = {m: os.path.join(tmp, m) for m in ["modele_a", "modele_b"]}
        for d in res.values():
            os.makedirs(d)
        n = 12
        for i in range(n):
            ligs = [(10, int(rng.integers(30, 220)), 245, int(rng.integers(30, 220)), ORANGE, 5),
                    (int(rng.integers(30, 220)), 5, int(rng.integers(30, 220)), 250, BLANC, 3)]
            vrai = carte(ligs)
            for m, d in res.items():
                img = vrai.copy()
                # A casse 2 routes ; B n'en casse qu'une (B meilleur par construction)
                for k in range(2 if m == "modele_a" else 1):
                    cv2.circle(img, (int(rng.integers(40, 200)), int(rng.integers(40, 200))), 12, BEIGE, -1)
                cv2.imwrite(os.path.join(d, f"{i}_real_B.png"), cv2.cvtColor(vrai, cv2.COLOR_RGB2BGR))
                cv2.imwrite(os.path.join(d, f"{i}_fake_B.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        out = os.path.join(tmp, "out")
        for m, d in res.items():
            subprocess.run([sys.executable, os.path.join(ICI, "evaluate.py"), "--name", m,
                            "--gt-dir", d, "--pred-dir", d, "--out-dir", out],
                           check=True, capture_output=True)
        subprocess.run([sys.executable, os.path.join(ICI, "make_table.py"), "--out-dir", out,
                        "--methodes", "modele_a", "modele_b", "--n-boot", "500", "--n-exemples", "3"],
                       check=True, capture_output=True)
        for f in ["modele_a_par_image.csv", "tableau_resultats.md", "comparaisons_appariees.csv",
                  "exemples.csv"]:
            assert os.path.exists(os.path.join(out, f)), f
        cmp_df = pd.read_csv(os.path.join(out, "comparaisons_appariees.csv"))
        assert cmp_df.loc[0, "difference"] >= 0, cmp_df
        print("OK bout en bout (evaluate.py + make_table.py), gain F1 B-A =",
              cmp_df.loc[0, "difference"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare-data", default=None, help="chemin de prepare_data.py de Rihab")
    a = ap.parse_args()
    test_identique()
    test_rupture()
    test_fausse_route()
    test_faux_raccordement()
    test_decalage_tolere()
    test_vides()
    test_bootstrap()
    if a.prepare_data:
        test_equivalence_rihab(a.prepare_data)
    test_bout_en_bout()
    print("\nTous les tests passent.")
