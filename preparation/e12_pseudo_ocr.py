"""Étape 12 (GPU conseillé). Pseudo-étiquettes sur les photos canadiennes, vérifiées par l'OCR.

Le professeur propose une boîte (confiance >= 0,5). EasyOCR lit l'intérieur de la boîte, dans ses 4
orientations. La boîte est gardée si l'OCR y trouve au moins MOTS_MIN mots du vocabulaire nutritionnel
(calories, lipides, sodium, glucides, protéines, nutrition...), dont 2 propres aux tableaux (une liste
d'ingrédients contient « sucre », « sel », « sodium », mais rarement « calories » ou « lipides »).
Avec plusieurs boîtes, chacune doit passer.

C'est l'étape la plus longue (environ 1 à 2 s par photo sur GPU). Reprise : csv partiel complété après chaque
lot de 16 photos ; au relancement, les photos déjà lues sont sautées.

Contrôle humain : 48 photos acceptées, dessinées avec leur boîte dans rapport_preparation/audit_pseudo/.
Regardez-les et comptez les boîtes fausses : c'est la précision des pseudo-étiquettes, à citer au rapport.
Sortie : tables/pseudo_ocr.csv (boites, mots, accepte), rapport_preparation/pseudo_ocr.png.
"""
from pathlib import Path
import json
import shutil

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

from etat import ecrire_csv, journal
from outils import dessiner
from pseudo import planche_pseudo, pseudo_ocr

NOM = Path(__file__).stem[1:]   # "e05_qualite.py" -> "05_qualite"
GPU = True
PHASE = "serveur"   # local : ordinateur (téléchargements, pas d'entraînement) ; serveur : GPU de l'école


def executer(cfg, e):
    off = pd.read_csv(cfg.TABLES / "off_canada.csv", dtype={"nom": str, "produit": str})
    prof = YOLO(cfg.RUNS / "professeur" / "weights" / "best.pt")
    res = pseudo_ocr(prof, off, cfg.TAILLE, cfg.CACHE / "pseudo_ocr_partiel.csv", gpu=cfg.GPU, conf=cfg.CONF_OCR,
                     mots_min=cfg.MOTS_MIN, journal=journal)
    ecrire_csv(cfg.TABLES / "pseudo_ocr.csv", res)
    planche_pseudo(res, cfg.RAPPORT / "pseudo_ocr.png")

    audit = cfg.RAPPORT / "audit_pseudo"
    shutil.rmtree(audit, ignore_errors=True)
    audit.mkdir()
    acc = res[res.accepte]
    for r in acc.sample(min(48, len(acc)), random_state=cfg.GRAINE).itertuples():
        img = cv2.imread(r.chemin)
        cv2.imwrite(str(audit / f"{r.nom}.jpg"), dessiner(img, np.array(json.loads(r.boites)).reshape(-1, 4), (0, 200, 0), 6))

    journal(f"Open Food Facts Canada : {res.accepte.sum()} acceptées sur {len(res)} ({res.accepte.mean():.0%})")
    e.bilan.update(acceptees=int(res.accepte.sum()), lues=len(res))
