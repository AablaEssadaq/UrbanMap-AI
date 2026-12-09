#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
select_lambda.py : choisit lambda_e en comparant plusieurs modeles B sur la VALIDATION.

Pour chaque modele B candidat (un par valeur de lambda_e) et pour le modele A de reference,
lance evaluate.py sur les cartes de VALIDATION, puis ecrit un tableau :
  moyenne [IC 95 %] de la metrique principale, difference B - A (bootstrap apparie),
  et quelques metriques de reseau. La valeur retenue est celle qui a la meilleure moyenne
  de la metrique principale.

Securite : refuse de tourner si un chemin ressemble a des cartes de TEST (lambda_e ne se regle
jamais sur le test).

Exemple
    python eval/select_lambda.py --ref modele_a=kaggle_a\\cartes_val ^
        --candidats le10=kaggle_b10\\cartes_val le50=kaggle_b50\\cartes_val le100=kaggle_b100\\cartes_val ^
        --out-dir eval_out_val
"""

import argparse
import os
import subprocess
import sys

import numpy as np
import pandas as pd

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ICI)
from metrics import bootstrap_difference, bootstrap_moyenne  # noqa: E402


def separer(paire):
    if "=" not in paire:
        raise SystemExit(f"Format attendu nom=dossier, recu : {paire}")
    nom, dossier = paire.split("=", 1)
    return nom, dossier


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ref", required=True, help="nom=dossier des cartes de VALIDATION du modele A")
    p.add_argument("--candidats", nargs="+", required=True,
                   help="nom=dossier des cartes de VALIDATION de chaque B (ex. le10=...)")
    p.add_argument("--out-dir", default="eval_out_val")
    p.add_argument("--principale", default="f1")
    p.add_argument("--hsv-json", default=None)
    p.add_argument("--n-boot", type=int, default=10000)
    p.add_argument("--avec-route", action="store_true",
                   help="ignorer les images dont la carte reelle n'a aucune route detectee")
    a = p.parse_args()

    methodes = [separer(a.ref)] + [separer(c) for c in a.candidats]
    for nom, dossier in methodes:
        bas = dossier.lower().replace("\\", "/")
        if "cartes_test" in bas or "/test_latest" in bas or bas.endswith("/test"):
            raise SystemExit(f"STOP : {dossier} ressemble au TEST. lambda_e se regle sur la validation.")
        if not os.path.isdir(dossier):
            raise SystemExit(f"Dossier introuvable : {dossier}")

    os.makedirs(a.out_dir, exist_ok=True)
    for nom, dossier in methodes:
        cmd = [sys.executable, os.path.join(ICI, "evaluate.py"), "--name", nom + "_val",
               "--gt-dir", dossier, "--pred-dir", dossier, "--pred-kind", "maps",
               "--pred-suffix", "_fake_B.png", "--out-dir", a.out_dir]
        if a.hsv_json:
            cmd += ["--hsv-json", a.hsv_json]
        print("-> evaluation de", nom)
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)

    dfs = {nom: pd.read_csv(os.path.join(a.out_dir, nom + "_val_par_image.csv")).set_index("image")
           for nom, _ in methodes}
    communes = sorted(set.intersection(*[set(d.index) for d in dfs.values()]))
    if a.avec_route:
        communes = [i for i in communes if all(d.loc[i, "cc_ref"] > 0 for d in dfs.values())]
    dfs = {n: d.loc[communes] for n, d in dfs.items()}
    print(f"{len(communes)} images de validation communes")

    nom_ref = methodes[0][0]
    lignes = []
    for nom, d in dfs.items():
        m, lo, hi = bootstrap_moyenne(d[a.principale].values, a.n_boot, 0)
        ligne = {"modele": nom, a.principale: round(m, 4), "ic95_bas": round(lo, 4),
                 "ic95_haut": round(hi, 4)}
        if nom != nom_ref:
            diff, dlo, dhi, _ = bootstrap_difference(dfs[nom_ref][a.principale].values,
                                                     d[a.principale].values, a.n_boot, 0)
            ligne.update({"diff_vs_A": round(diff, 4), "diff_ic95_bas": round(dlo, 4),
                          "diff_ic95_haut": round(dhi, 4)})
        for c in ["iou", "taux_ruptures", "prec_connexion", "rappel_connexion", "fausses_routes_px"]:
            ligne[c] = round(float(np.nanmean(d[c].values)), 4)
        lignes.append(ligne)
    tab = pd.DataFrame(lignes)
    suf = "_avec_route" if a.avec_route else ""
    tab.to_csv(os.path.join(a.out_dir, f"choix_lambda{suf}.csv"), index=False)
    print("\n" + tab.to_string(index=False))

    cand = tab[tab["modele"] != nom_ref].sort_values(a.principale, ascending=False)
    meilleur = cand.iloc[0]
    print(f"\nMeilleure valeur sur la validation ({a.principale}) : {meilleur['modele']}")
    autres = cand.iloc[1:]
    for _, r in autres.iterrows():
        d, lo, hi, _ = bootstrap_difference(dfs[r["modele"]][a.principale].values,
                                            dfs[meilleur["modele"]][a.principale].values, a.n_boot, 0)
        verdict = (f"{r['modele']} est nettement moins bon" if lo > 0
                   else f"pas de difference nette avec {r['modele']}")
        print(f"  ecart {meilleur['modele']} - {r['modele']} : {d:+.4f} [{lo:+.4f} ; {hi:+.4f}] -> {verdict}")
    print("Ecrit :", os.path.join(a.out_dir, f"choix_lambda{suf}.csv"))
    print("A ecrire dans l'article : lambda_e retenu sur la validation ; le test n'a pas ete utilise.")


if __name__ == "__main__":
    main()
