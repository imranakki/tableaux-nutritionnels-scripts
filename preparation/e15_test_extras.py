"""Étape 15. Ce qu'il faut pour évaluer la LECTURE du tableau sur le Jupyter de l'école, sans la base de 8 Go.

* jeu/originaux_test : photos du test à pleine résolution. YOLO trouve le tableau sur la photo réduite, mais
  l'OCR lit mieux sur l'original (texte plus fin que 1 024 px ne permet).
* jeu/nutriments_test.json : valeurs nutritives déclarées sur Open Food Facts pour chaque produit du test.
  Vérité terrain du taux d'erreur par caractère (objectif S+4 du rapport préliminaire).
* jeu/meta : tables et figures de la préparation, pour le rapport final.
"""
from pathlib import Path
import json
import shutil

import pandas as pd

from etat import ecrire_json, journal
from tables import lire_hf

NOM = Path(__file__).stem[1:]   # "e05_qualite.py" -> "05_qualite"
GPU = False
PHASE = "local"   # local : ordinateur (téléchargements, pas d'entraînement) ; serveur : GPU de l'école


def executer(cfg, e):
    hf = lire_hf(cfg)
    test = hf[hf.split == "test"]
    dest = cfg.JEU / "originaux_test"
    dest.mkdir(parents=True, exist_ok=True)
    for r in test.itertuples():
        cible = dest / f"{r.nom}.jpg"
        if not cible.exists():
            shutil.copy(r.chemin, cible)

    base = pd.read_parquet(cfg.TELECHARGEMENTS / ("off_rapide" if cfg.MODE_RAPIDE else "off") / "base_off_nutrition_v3.parquet",
                           columns=["code", "nutriments"])
    base["cle"] = base.code.astype(str).str.lstrip("0")
    cles = set(test.cle)
    nut = {r.cle: json.loads(r.nutriments) for r in base[base.cle.isin(cles)].itertuples()}
    ecrire_json(cfg.JEU / "nutriments_test.json", nut)

    meta = cfg.JEU / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    shutil.copytree(cfg.TABLES, meta / "tables", dirs_exist_ok=True)
    shutil.copytree(cfg.RAPPORT, meta / "rapport_preparation", dirs_exist_ok=True)
    journal(f"{len(test)} originaux du test, valeurs déclarées pour {len(nut)} produits sur {len(cles)}")
    e.bilan.update(originaux=len(test), produits_avec_valeurs=len(nut), produits_test=len(cles))
