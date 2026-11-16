"""Pseudo-étiquettes vérifiées : plus de photos d'entraînement sans annoter à la main.

Un « professeur » (YOLO entraîné sur les photos annotées par des humains) propose une boîte. On ne garde la
boîte que si une vérification INDÉPENDANTE du professeur la confirme :

* photos de nutrient-detection-layout : un humain a encadré chaque valeur nutritive. La boîte doit contenir
  le centre de TOUTES ces valeurs (donnees.verifier_boites) ;
* photos Open Food Facts sans annotation : EasyOCR doit lire au moins MOTS_MIN mots nutritionnels DANS la boîte,
  dont 2 propres aux tableaux (calories, lipides, glucides...) : une liste d'ingrédients ne passe pas.

Reprise : les résultats sont ajoutés à un csv partiel après chaque lot. Au relancement, les photos déjà
traitées sont sautées. Une coupure fait perdre au plus un lot.
"""
import json
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from donnees import verifier_boites
from jeux import planche
from outils import dessiner


def _deja_traitees(partiel):
    if not Path(partiel).exists():
        return pd.DataFrame(), set()
    fait = pd.read_csv(partiel, dtype={"nom": str, "produit": str})
    return fait, set(fait.chemin)


def _ajouter(partiel, lignes):
    """Ajoute des lignes au csv partiel, puis force l'écriture sur disque."""
    df = pd.DataFrame(lignes)
    nouveau = not Path(partiel).exists()
    with open(partiel, "a", encoding="utf-8") as f:
        df.to_csv(f, header=nouveau, index=False)
        f.flush()
        os.fsync(f.fileno())


def pseudo_valeurs(modele, df, imgsz, partiel, conf=0.25, lot=16, journal=print):
    """df : nom, produit, chemin, valeurs (json, fractions x0 y0 x1 y1). Ajoute boites (json, pixels) et accepte."""
    fait, vus = _deja_traitees(partiel)
    reste = df[~df.chemin.isin(vus)]
    journal(f"pseudo valeurs : {len(vus)} déjà traitées, {len(reste)} à faire")
    for i in range(0, len(reste), lot):
        part = reste.iloc[i:i + lot]
        lignes = []
        for r, res in zip(part.itertuples(), modele.predict(list(part.chemin), imgsz=imgsz, conf=conf, verbose=False)):
            h, w = res.orig_shape
            b = res.boxes.xyxy.cpu().numpy()
            lignes.append({"nom": r.nom, "produit": r.produit, "chemin": r.chemin,
                           "boites": json.dumps(b.round(1).tolist()),
                           "accepte": verifier_boites(b, json.loads(r.valeurs), w, h)})
        _ajouter(partiel, lignes)
        if (i // lot) % 20 == 0:
            journal(f"  {len(vus) + i + len(part)}/{len(df)}")
    return pd.read_csv(partiel, dtype={"nom": str, "produit": str})


def pseudo_ocr(modele, df, imgsz, partiel, gpu=True, conf=0.5, mots_min=3, lot=16, journal=print):
    """df : nom, produit, chemin. Ajoute boites (json), mots (score OCR le plus faible des boîtes), accepte."""
    from pipeline import est_un_tableau

    fait, vus = _deja_traitees(partiel)
    reste = df[~df.chemin.isin(vus)]
    journal(f"pseudo OCR : {len(vus)} déjà traitées, {len(reste)} à faire")
    acceptees = int(fait.accepte.astype(str).eq("True").sum()) if len(fait) else 0
    for i in range(0, len(reste), lot):
        part = reste.iloc[i:i + lot]
        lignes = []
        for r, res in zip(part.itertuples(), modele.predict(list(part.chemin), imgsz=imgsz, conf=conf, verbose=False)):
            b = res.boxes.xyxy.cpu().numpy()
            verifs = [est_un_tableau(res.orig_img, boite, gpu, mots_min) for boite in b]
            ok = len(b) > 0 and all(v[0] for v in verifs)     # chaque boîte doit être un vrai tableau
            acceptees += ok
            lignes.append({"nom": r.nom, "produit": r.produit, "chemin": r.chemin,
                           "boites": json.dumps(b.round(1).tolist()),
                           "mots": min((v[1] for v in verifs), default=0),
                           "forts": min((v[2] for v in verifs), default=0), "accepte": bool(ok)})
        _ajouter(partiel, lignes)
        if (i // lot) % 10 == 0:
            journal(f"  {len(vus) + i + len(part)}/{len(df)} photos, {acceptees} acceptées")
    return pd.read_csv(partiel, dtype={"nom": str, "produit": str})


def planche_pseudo(df, chemin, n=12, graine=0):
    """Exemples acceptés (vert) et rejetés (rouge), pour vérifier à l'œil."""
    images, titres = [], []
    for statut, couleur in ((True, (0, 200, 0)), (False, (0, 0, 255))):
        part = df[df.accepte == statut]
        for r in part.sample(min(n // 2, len(part)), random_state=graine).itertuples():
            img = cv2.imread(r.chemin)
            if img is None:
                continue
            images.append(dessiner(img, np.array(json.loads(r.boites)).reshape(-1, 4), couleur,
                                   max(3, img.shape[1] // 250)))
            titres.append(("acceptée" if statut else "rejetée") + f" : {r.nom}")
    planche(images, titres, chemin, colonnes=6, taille=3)
