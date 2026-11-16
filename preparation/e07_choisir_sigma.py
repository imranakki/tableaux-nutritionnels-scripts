"""Étape 07 (GPU). Choisir le filtre σ = f/k sur la VALIDATION.

Au rapport préliminaire, E2 (σ = f/2) résistait moins au bruit que E1. Hypothèse : filtre trop fort. On entraîne
un modèle court (EPOQUES_SIGMA époques) par valeur de k, puis on mesure le mAP@0,5:0,95 sur la validation propre
et sur la validation bruitée (σ du bruit = 30). On garde le k qui maximise la moyenne des deux.
Le test n'est jamais regardé ici.

Le jeu propre retenu devient jeu/propre (renommage, aucune copie). Les deux autres restent dans cache/.
Reprise : chaque entraînement reprend de son last.pt (entrainement.entrainer) ; un entraînement fini est rechargé.
Sortie : rapport_preparation/choix_sigma.csv, tables/sigma.json (k retenu).
"""
from pathlib import Path
import shutil

import pandas as pd

from entrainement import ecrire_yaml, entrainer, map_ultralytics
from etat import ecrire_csv, ecrire_json, journal
from jeux import ecrire_robustesse
from poids import poids_coco

NOM = Path(__file__).stem[1:]   # "e05_qualite.py" -> "05_qualite"
GPU = True
PHASE = "serveur"   # local : ordinateur (téléchargements, pas d'entraînement) ; serveur : GPU de l'école


def executer(cfg, e):
    modele = poids_coco(cfg, cfg.MODELE_PREP)
    lignes = []
    for k in cfg.DIVISEURS:
        d = cfg.CACHE / f"propre_k{k}"
        if not d.exists():          # reprise après le renommage en jeu/propre
            d = cfg.JEU / "propre"
        y = ecrire_yaml(cfg.CACHE / f"sigma_k{k}.yaml", d / "images/train", d / "images/val", d / "images/val")
        m = entrainer(f"sigma_k{k}", y, cfg.RUNS, modele, **cfg.reglages_yolo(cfg.EPOQUES_SIGMA))
        bruite = ecrire_robustesse(d, cfg.CACHE / f"val_bruit_k{k}", {"bruit": [30]}, cfg.OUVRIERS, split="val")[("bruit", 30)]
        yb = ecrire_yaml(cfg.CACHE / f"sigma_k{k}_bruit.yaml", bruite / "images/val", bruite / "images/val", bruite / "images/val")
        propre = map_ultralytics(m, y, cfg.TAILLE, cfg.RUNS, "val")
        bruit = map_ultralytics(m, yb, cfg.TAILLE, cfg.RUNS, "val")
        lignes.append({"k": k, **{f"{n}_propre": v for n, v in propre.items()},
                       **{f"{n}_bruit30": v for n, v in bruit.items()}})
        journal(f"σ = f/{k} : {lignes[-1]}")
    sigma = pd.DataFrame(lignes)
    sigma["moyenne"] = sigma[["mAP50_95_propre", "mAP50_95_bruit30"]].mean(axis=1)
    K = int(sigma.loc[sigma.moyenne.idxmax(), "k"])
    ecrire_csv(cfg.RAPPORT / "choix_sigma.csv", sigma)
    journal(f"σ retenu : f/{K}\n" + sigma.round(3).to_string(index=False))

    # le jeu retenu devient jeu/propre
    source, cible = cfg.CACHE / f"propre_k{K}", cfg.JEU / "propre"
    if source.exists() and not cible.exists():
        shutil.move(str(source), str(cible))
    ecrire_json(cfg.TABLES / "sigma.json", {"K": K})
    e.bilan.update(K=K, tableau=sigma.round(4).to_dict(orient="records"))
