"""Boîtes tracées par les bénévoles d'Open Food Facts, retrouvées par corrélation (appariement de gabarit).

Sur Open Food Facts, un bénévole choisit la photo « nutrition » d'un produit et peut la RECADRER sur le tableau.
La base donne la taille de la photo brute et celle de la sélection, mais pas la position du recadrage.
On la retrouve :

1. on télécharge la photo brute (seau public S3) et la sélection en 400 px (serveur d'images statique) ;
2. on cherche la sélection dans la photo brute par corrélation croisée normalisée (cv2.matchTemplate,
   TM_CCOEFF_NORMED), dans les 4 rotations de 90° (beaucoup de tableaux sont photographiés de côté) ;
3. la position du maximum donne la boîte. On la garde si le score dépasse SEUIL (0,85 par défaut). Un recadrage
   tourné d'un angle quelconque, retouché ou mal retrouvé donne un score bas : il est écarté.

La taille de la sélection est connue (base), donc on ne cherche qu'une échelle : rapide (moins d'une seconde
de calcul par photo) et sans fausse correspondance à une autre échelle.

La corrélation croisée normalisée est vue en cours (filtrage, mise en correspondance de gabarits).
"""
import json
import time
import urllib.request

import cv2
import numpy as np

from donnees import S3, UA, chemin_produit
from outils import reduire

STATIQUE = "https://images.openfoodfacts.org/images/products"
SEUIL = 0.85
COTE_RECHERCHE = 1000     # la recherche se fait sur la photo brute réduite à 1 000 px
COTE_SAUVEGARDE = 1600    # photo gardée sur disque (l'OCR de l'évaluation profite des pixels en plus)


def est_recadree(selection, aire_max=0.8):
    """Une sélection couvrant moins de 80 % de l'aire de la photo brute a été recadrée par un bénévole."""
    if not selection:
        return False
    s = json.loads(selection) if isinstance(selection, str) else selection
    return s["w"] * s["h"] < aire_max * s["brute_w"] * s["brute_h"]


def _lire(url, couleur=True, essais=3):
    for essai in range(essais):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return cv2.imdecode(np.frombuffer(r.read(), np.uint8), cv2.IMREAD_COLOR if couleur else cv2.IMREAD_GRAYSCALE)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(2 * (essai + 1))
        except Exception:
            time.sleep(2 * (essai + 1))
    return None


def localiser(brute_gris, gabarit_gris, taille_selection):
    """Cherche le gabarit (sélection) dans la photo brute. taille_selection : (w, h) en pixels de la photo brute.

    Retourne (score, boîte x0 y0 x1 y1 en pixels de brute_gris, rotation en quarts de tour).
    """
    f = COTE_RECHERCHE / max(brute_gris.shape)
    petite = cv2.resize(brute_gris, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else brute_gris
    f = min(f, 1.0)
    meilleur = (-1.0, None, 0)
    for rot in range(4):
        w, h = taille_selection if rot % 2 == 0 else taille_selection[::-1]
        tw, th = round(w * f), round(h * f)
        if tw < 16 or th < 16 or tw > petite.shape[1] or th > petite.shape[0]:
            continue
        g = cv2.resize(np.ascontiguousarray(np.rot90(gabarit_gris, rot)), (tw, th), interpolation=cv2.INTER_LINEAR)
        carte = cv2.matchTemplate(petite, g, cv2.TM_CCOEFF_NORMED)
        _, score, _, (x, y) = cv2.minMaxLoc(carte)
        if score > meilleur[0]:
            meilleur = (float(score), np.array([x, y, x + tw, y + th]) / f, rot)
    return meilleur


def traiter(code, selection, dossier_images, dossier_labels):
    """Un produit : télécharge, localise, écrit la photo (1 600 px) et son étiquette YOLO si le score suffit.

    Retourne un dict (toujours, pour garder la trace des échecs) : nom, produit, chemin, etiquette, score, rot.
    """
    s = json.loads(selection) if isinstance(selection, str) else selection
    nom = f"recadre_{code}_{s['imgid']}"
    dest, etiquette = dossier_images / f"{nom}.jpg", dossier_labels / f"{nom}.txt"
    ligne = {"nom": nom, "produit": str(code), "chemin": str(dest), "etiquette": str(etiquette), "score": np.nan, "rot": -1}
    chemin = chemin_produit(code)
    brute = _lire(f"{S3}/{chemin}/{s['imgid']}.jpg")
    gabarit = _lire(f"{STATIQUE}/{chemin}/{s['cle']}.{s['rev']}.400.jpg", couleur=False)
    if brute is None or gabarit is None:
        ligne["erreur"] = "introuvable"
        return ligne
    # la taille de la sélection est donnée en pixels de la photo brute d'origine
    echelle = brute.shape[1] / s["brute_w"] if s["brute_w"] else 1.0
    score, boite, rot = localiser(cv2.cvtColor(brute, cv2.COLOR_BGR2GRAY), gabarit, (s["w"] * echelle, s["h"] * echelle))
    ligne.update(score=score, rot=rot)
    if boite is None or score < SEUIL:
        ligne["erreur"] = "score_bas"
        return ligne
    petite = reduire(brute, COTE_SAUVEGARDE)
    k = petite.shape[1] / brute.shape[1]
    x0, y0, x1, y1 = np.clip(boite * k, 0, [petite.shape[1], petite.shape[0]] * 2)
    h, w = petite.shape[:2]
    temp = dest.with_name(dest.stem + ".part.jpg")
    cv2.imwrite(str(temp), petite, [cv2.IMWRITE_JPEG_QUALITY, 92])
    temp.replace(dest)
    etiquette.write_text(f"0 {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}\n")
    ligne["erreur"] = ""
    return ligne
