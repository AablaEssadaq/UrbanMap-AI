#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_table.py : tableau final de comparaison A, B, C et methode simple.

Lit les fichiers <name>_par_image.csv produits par evaluate.py et ecrit :
  tableau_resultats.csv / .md   moyenne [IC 95 % bootstrap] de chaque metrique
  comparaisons_appariees.csv    difference de la metrique principale entre methodes
                                (bootstrap apparie sur les memes images)
  exemples.csv                  images ou B gagne le plus / perd le plus par rapport a A

Exemple
    python make_table.py --out-dir eval_out --methodes classique modele_a modele_b modele_c \
        --reference modele_a --principale f1
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics import bootstrap_difference, bootstrap_moyenne  # noqa: E402

# (colonne, libelle, plus grand = mieux ?)
METRIQUES = [
    ("f1", "F1 route", True),
    ("iou", "IoU route", True),
    ("precision", "Precision route", True),
    ("rappel", "Rappel route", True),
    ("cc_pred", "Composantes (predites)", None),
    ("taux_ruptures", "Ruptures / 1000 px", False),
    ("faux_raccordements", "Faux raccordements", False),
    ("prec_connexion", "Precision de connexion", True),
    ("rappel_connexion", "Rappel de connexion", True),
    ("fausses_routes_px", "Fausses routes (px)", False),
]


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", default="eval_out")
    p.add_argument("--methodes", nargs="+", required=True, help="noms, dans l'ordre du tableau")
    p.add_argument("--reference", default="modele_a", help="methode de reference des comparaisons")
    p.add_argument("--principale", default="f1", help="metrique principale du bootstrap")
    p.add_argument("--n-boot", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-exemples", type=int, default=8)
    p.add_argument("--sans-route", action="store_true",
                   help="ne garde que les images dont la carte reelle n'a AUCUNE route detectee : "
                        "seules les fausses routes (px) ont alors un sens (suffixe _sans_route)")
    p.add_argument("--avec-route", action="store_true",
                   help="ne garde que les images dont la carte reelle contient au moins une route "
                        "detectee (cc_ref > 0) ; les fichiers de sortie recoivent le suffixe _avec_route")
    args = p.parse_args()

    dfs = {}
    for m in args.methodes:
        chemin = os.path.join(args.out_dir, f"{m}_par_image.csv")
        if not os.path.exists(chemin):
            print(f"ATTENTION : {chemin} introuvable, methode ignoree")
            continue
        dfs[m] = pd.read_csv(chemin).set_index("image")
    if not dfs:
        raise SystemExit("Aucun fichier <methode>_par_image.csv trouve")

    # on compare toutes les methodes sur les images communes
    communes = sorted(set.intersection(*[set(d.index) for d in dfs.values()]))
    print(f"{len(communes)} images communes a toutes les methodes")
    dfs = {m: d.loc[communes] for m, d in dfs.items()}
    suf = ""
    if args.avec_route:
        ref_df = next(iter(dfs.values()))
        garde = [i for i in communes if all(d.loc[i, "cc_ref"] > 0 for d in dfs.values())]
        print(f"--avec-route : {len(garde)} images gardees, {len(communes) - len(garde)} sans route de reference retirees")
        communes = garde
        dfs = {m: d.loc[communes] for m, d in dfs.items()}
        suf = "_avec_route"
    if args.sans_route:
        garde = [i for i in communes if all(d.loc[i, "cc_ref"] == 0 for d in dfs.values())]
        print(f"--sans-route : {len(garde)} images gardees (carte reelle sans route detectee)")
        communes = garde
        dfs = {m: d.loc[communes] for m, d in dfs.items()}
        suf = "_sans_route"

    # --- tableau : moyenne [IC 95 %] ---
    lignes = []
    for m, d in dfs.items():
        ligne = {"methode": m}
        for col, lib, _ in METRIQUES:
            moy, lo, hi = bootstrap_moyenne(d[col].values, args.n_boot, args.seed)
            ligne[lib] = f"{moy:.3f} [{lo:.3f} ; {hi:.3f}]"
        lignes.append(ligne)
    tab = pd.DataFrame(lignes)
    tab.to_csv(os.path.join(args.out_dir, f"tableau_resultats{suf}.csv"), index=False)
    with open(os.path.join(args.out_dir, f"tableau_resultats{suf}.md"), "w") as fh:
        cols = list(tab.columns)
        fh.write("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n")
        for _, r in tab.iterrows():
            fh.write("| " + " | ".join(str(r[c]) for c in cols) + " |\n")
        fh.write(f"\nN = {len(communes)} images de test. Moyenne par image et intervalle "
                 f"de confiance a 95 % (bootstrap, {args.n_boot} tirages).\n")
    print(tab.to_string(index=False))

    # --- comparaisons appariees sur la metrique principale ---
    if args.reference in dfs:
        res = []
        for m, d in dfs.items():
            if m == args.reference:
                continue
            diff, lo, hi, p_le0 = bootstrap_difference(
                dfs[args.reference][args.principale].values, d[args.principale].values,
                args.n_boot, args.seed)
            res.append(dict(methode=m, reference=args.reference, metrique=args.principale,
                            difference=round(diff, 4), ic95_bas=round(lo, 4),
                            ic95_haut=round(hi, 4), part_tirages_sans_gain=round(p_le0, 4),
                            significatif=bool(lo > 0 or hi < 0)))
        cmp_df = pd.DataFrame(res)
        cmp_df.to_csv(os.path.join(args.out_dir, f"comparaisons_appariees{suf}.csv"), index=False)
        print("\nDifferences par rapport a", args.reference, "(", args.principale, ")")
        print(cmp_df.to_string(index=False))

    # --- exemples reussis et rates : B contre la reference ---
    cible = "modele_b"
    if cible in dfs and args.reference in dfs and cible != args.reference:
        gain = (dfs[cible][args.principale] - dfs[args.reference][args.principale]).sort_values()
        ex = pd.concat([
            pd.DataFrame({"image": gain.index[-args.n_exemples:][::-1],
                          "type": "B bien meilleur que " + args.reference,
                          "gain": gain.values[-args.n_exemples:][::-1]}),
            pd.DataFrame({"image": gain.index[:args.n_exemples],
                          "type": "B pire que " + args.reference,
                          "gain": gain.values[:args.n_exemples]}),
            pd.DataFrame({"image": dfs[cible][args.principale].sort_values().index[:args.n_exemples],
                          "type": "B tres faible en absolu",
                          "gain": dfs[cible][args.principale].sort_values().values[:args.n_exemples]}),
        ])
        ex.to_csv(os.path.join(args.out_dir, f"exemples{suf}.csv"), index=False)
        print("\nExemples enregistres dans exemples.csv")


if __name__ == "__main__":
    main()
