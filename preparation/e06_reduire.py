"""Étape 06. Réduire les photos à 1 024 px, avec et sans filtre anti-repliement.

YOLO travaille à 1 024 px ; les photos font jusqu'à 6 000 px. Garder un pixel sur f sans filtre viole le critère
de Nyquist : les hautes fréquences du texte se replient en motifs parasites. Un filtre gaussien σ = f/k précède
donc le sous-échantillonnage.

Jeux écrits :
* jeu/brut : TOUTES les photos (même rejetées), réduites SANS filtre. Données de E1 (entraînement et validation).
* cache/propre_k2, propre_k3, propre_k4 : photos gardées, filtre σ = f/2, f/3, f/4. L'étape 07 en choisit un.

Figure repliement_spectral.png : le même tableau réduit sans filtre et avec les trois filtres.
Reprise : les images déjà écrites sont sautées (jeux.ecrire_jeu).
"""
from pathlib import Path
import cv2
import pandas as pd

from tables import lire_hf
from etat import journal
from jeux import compter_images, ecrire_jeu, planche
from outils import lire_boites, reduire

NOM = Path(__file__).stem[1:]   # "e05_qualite.py" -> "05_qualite"
GPU = False
PHASE = "serveur"   # local : ordinateur (téléchargements, pas d'entraînement) ; serveur : GPU de l'école


def executer(cfg, e):
    hf = lire_hf(cfg)
    gardees = hf[hf.rejet == ""]

    # figure : la plus grande photo, où le repliement se voit le mieux
    ligne = gardees.sort_values("taille").iloc[-1]
    img = cv2.imread(ligne.chemin)
    f = max(img.shape[:2]) / cfg.TAILLE
    x0, y0, x1, y1 = (lire_boites(ligne.etiquette, img)[0] / f).astype(int)
    vues = [reduire(img, cfg.TAILLE, filtre=False)] + [reduire(img, cfg.TAILLE, k) for k in cfg.DIVISEURS]
    planche([v[max(y0, 0):y1, max(x0, 0):x1] for v in vues],
            ["sans filtre (repliement)"] + [f"σ = f/{k}" for k in cfg.DIVISEURS],
            cfg.RAPPORT / "repliement_spectral.png", colonnes=4, taille=4)

    journal("jeu brut (E1) : toutes les photos d'entraînement et de validation, sans filtre")
    ecrire_jeu(hf[hf.split != "test"], cfg.JEU / "brut", cfg.TAILLE, filtre=False, processus=cfg.OUVRIERS)
    for k in cfg.DIVISEURS:
        journal(f"jeu propre σ = f/{k}")
        ecrire_jeu(gardees, cfg.CACHE / f"propre_k{k}", cfg.TAILLE, diviseur=k, processus=cfg.OUVRIERS)

    e.bilan["brut"] = {s: compter_images(cfg.JEU / "brut", s) for s in ("train", "val")}
    e.bilan["propre"] = {s: compter_images(cfg.CACHE / f"propre_k{cfg.DIVISEURS[0]}", s) for s in ("train", "val", "test")}
    journal(f"images : {e.bilan}")
