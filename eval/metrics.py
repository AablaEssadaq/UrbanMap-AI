"""
metrics.py : metriques d'evaluation du projet UrbanMap Gen (Fatima El montassir).

Pour chaque image de test on compare le masque de routes de la carte GENEREE (ou
produit par la methode simple) au masque de routes de la carte REELLE.

Les deux masques sont extraits avec le MEME seuillage HSV (celui de Rihab, repris a
l'identique de prepare_data.py), puis on mesure :

  Niveau pixel
    iou, precision, rappel, f1        sur les pixels de route

  Niveau squelette (reseau routier), tolerance de rho pixels
    cc_pred, cc_ref                   nombre de composantes connexes du squelette
    ruptures                          nombre de ruptures (voir ci-dessous)
    taux_ruptures                     ruptures pour 1000 px de squelette de reference
    prec_connexion, rappel_connexion  part du squelette predit proche du squelette de
                                      reference, et inversement
    fausses_routes_px                 longueur (en pixels) du squelette predit qui est a plus
                                      de rho pixels de tout squelette de reference
    faux_raccordements                une route predite qui relie k >= 2 routes de reference
                                      distinctes compte k - 1 faux raccordements

Definition d'une rupture : une route de reference (composante connexe du squelette de
reference) est "coupee" quand elle est couverte par k >= 2 composantes distinctes du
squelette predit (a rho pixels pres). Elle compte alors k - 1 ruptures.

Les definitions du sujet ne sont pas detaillees : celles-ci sont documentees ici et
doivent etre ecrites telles quelles dans l'article.
"""

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

# ----------------------------------------------------------------------------
# Extraction des routes : copie fidele de prepare_data.py (Rihab Ajabboune)
# ----------------------------------------------------------------------------
HSV_PAR_DEFAUT = dict(
    s_max_blanc=25, v_min_blanc=250,
    h_min=10, h_max=30, s_min_coul=90, v_min_coul=180,
    kernel_fermeture=5, kernel_ouverture=3,
)


def masque_routes(plan_rgb, p=None):
    """Masque booleen des routes d'un plan RGB (tableau uint8 H x W x 3)."""
    p = {**HSV_PAR_DEFAUT, **(p or {})}
    hsv = cv2.cvtColor(plan_rgb, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    blanc = (s <= p["s_max_blanc"]) & (v >= p["v_min_blanc"])
    couleur = ((h >= p["h_min"]) & (h <= p["h_max"])
               & (s >= p["s_min_coul"]) & (v >= p["v_min_coul"]))
    m = (blanc | couleur).astype(np.uint8) * 255
    kf, ko = p["kernel_fermeture"], p["kernel_ouverture"]
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((kf, kf), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((ko, ko), np.uint8))
    return m > 0


# ----------------------------------------------------------------------------
# Metriques pixel
# ----------------------------------------------------------------------------
def metriques_pixel(pred, ref):
    """IoU, precision, rappel, F1. Memes conventions que prepare_data.metriques :
    deux masques vides sont d'accord (IoU = 1)."""
    inter = np.logical_and(pred, ref).sum()
    union = np.logical_or(pred, ref).sum()
    iou = inter / union if union > 0 else 1.0
    prec = inter / pred.sum() if pred.sum() > 0 else 1.0
    rap = inter / ref.sum() if ref.sum() > 0 else 1.0
    f1 = 2 * prec * rap / (prec + rap) if (prec + rap) > 0 else 0.0
    return dict(iou=float(iou), precision=float(prec), rappel=float(rap), f1=float(f1))


# ----------------------------------------------------------------------------
# Metriques squelette
# ----------------------------------------------------------------------------
_VOISINAGE_8 = np.ones((3, 3), dtype=int)


def _composantes(sk, min_component):
    """Image d'etiquettes des composantes (8-connexes) de longueur >= min_component.
    Les petits fragments sont supprimes (etiquette 0) : ils viennent surtout du bruit."""
    lab, n = ndi.label(sk, structure=_VOISINAGE_8)
    if n == 0:
        return lab, 0
    tailles = ndi.sum(sk, lab, index=np.arange(1, n + 1))
    garde = np.zeros(n + 1, dtype=bool)
    garde[1:] = tailles >= min_component
    lab = np.where(garde[lab], lab, 0)
    return lab, int(garde.sum())


def metriques_squelette(pred, ref, rho=3, min_component=10):
    """Metriques de reseau routier a partir de deux masques booleens (meme taille)."""
    sk_p = skeletonize(pred)
    sk_r = skeletonize(ref)
    lab_p, _ = _composantes(sk_p, min_component)
    lab_r, _ = _composantes(sk_r, min_component)
    # on ne garde dans le squelette que les composantes assez longues, des deux cotes
    sk_p, sk_r = lab_p > 0, lab_r > 0
    ids_p = np.unique(lab_p[sk_p])
    ids_r = np.unique(lab_r[sk_r])
    cc_p, cc_r = len(ids_p), len(ids_r)
    len_p, len_r = int(sk_p.sum()), int(sk_r.sum())

    if len_r == 0 and len_p == 0:
        return dict(cc_pred=0, cc_ref=0, ruptures=0, taux_ruptures=np.nan, faux_raccordements=0,
                    prec_connexion=1.0, rappel_connexion=1.0, fausses_routes_px=0)
    if len_r == 0:   # rien a retrouver : tout ce qui est predit est faux
        return dict(cc_pred=cc_p, cc_ref=0, ruptures=0, taux_ruptures=np.nan, faux_raccordements=0,
                    prec_connexion=0.0, rappel_connexion=1.0, fausses_routes_px=len_p)
    if len_p == 0:   # rien de predit
        return dict(cc_pred=0, cc_ref=cc_r, ruptures=0, taux_ruptures=0.0, faux_raccordements=0,
                    prec_connexion=1.0, rappel_connexion=0.0, fausses_routes_px=0)

    # distance de chaque pixel au squelette de reference (et au squelette predit)
    d_r, idx_r = ndi.distance_transform_edt(~sk_r, return_indices=True)
    d_p = ndi.distance_transform_edt(~sk_p)

    proche_p = d_r[sk_p] <= rho              # pixels predits proches d'une vraie route
    proche_r = d_p[sk_r] <= rho              # pixels de reference retrouves
    prec_c = float(proche_p.mean())
    rap_c = float(proche_r.mean())
    fausses = int((~proche_p).sum())

    # ruptures : pour chaque route de reference, combien de composantes predites la couvrent
    ys, xs = np.nonzero(sk_p)
    ok = d_r[ys, xs] <= rho
    ys, xs = ys[ok], xs[ok]
    comp_ref = lab_r[idx_r[0][ys, xs], idx_r[1][ys, xs]]   # route de reference la plus proche
    comp_pred = lab_p[ys, xs]
    paires = set(zip(comp_ref.tolist(), comp_pred.tolist()))
    couverture = {}
    for r, q in paires:
        couverture.setdefault(r, set()).add(q)
    ruptures = int(sum(max(0, len(s) - 1) for s in couverture.values()))
    taux = ruptures / (len_r / 1000.0)

    # faux raccordements : une route predite qui relie k >= 2 routes de reference distinctes
    # (fusion de routes qui ne sont pas connectees dans la realite) compte k - 1 raccordements
    liens = {}
    for r, q in paires:
        liens.setdefault(q, set()).add(r)
    faux_racc = int(sum(max(0, len(v) - 1) for v in liens.values()))

    return dict(cc_pred=cc_p, cc_ref=cc_r, ruptures=ruptures, taux_ruptures=float(taux),
                faux_raccordements=faux_racc,
                prec_connexion=prec_c, rappel_connexion=rap_c, fausses_routes_px=fausses)


def toutes_metriques(pred, ref, rho=3, min_component=10):
    """Toutes les metriques d'une image : pixel + squelette."""
    pred, ref = pred.astype(bool), ref.astype(bool)
    out = metriques_pixel(pred, ref)
    out.update(metriques_squelette(pred, ref, rho=rho, min_component=min_component))
    return out


# ----------------------------------------------------------------------------
# Bootstrap (intervalle de confiance a 95 %)
# ----------------------------------------------------------------------------
def bootstrap_moyenne(valeurs, n_boot=10000, seed=0, niveau=0.95):
    """Moyenne et intervalle de confiance percentile, en retirant les images au hasard
    AVEC remise. Les NaN (metrique non definie pour une image) sont ignores."""
    v = np.asarray(valeurs, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    moy = v[idx].mean(axis=1)
    a = (1 - niveau) / 2
    return float(v.mean()), float(np.quantile(moy, a)), float(np.quantile(moy, 1 - a))


def bootstrap_difference(a, b, n_boot=10000, seed=0, niveau=0.95):
    """Difference moyenne b - a sur les MEMES images (bootstrap apparie).
    Renvoie (difference, borne basse, borne haute, part des tirages ou b <= a).
    Si l'intervalle exclut 0, la difference n'est pas due au hasard de l'echantillon test."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    d = (b - a)[ok]
    if len(d) == 0:
        return np.nan, np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    moy = d[idx].mean(axis=1)
    al = (1 - niveau) / 2
    return (float(d.mean()), float(np.quantile(moy, al)), float(np.quantile(moy, 1 - al)),
            float((moy <= 0).mean()))
