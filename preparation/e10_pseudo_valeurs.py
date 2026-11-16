"""Étape 10 (GPU). Pseudo-étiquettes sur nutrient-detection-layout, vérifiées par les valeurs humaines.

Sur ces photos, un humain a encadré chaque valeur nutritive (« 365 kcal », « 3,6 g »...), mais pas le tableau.
Le professeur propose la boîte du tableau. On la garde si elle contient le centre de TOUTES les valeurs
encadrées (marge de 2 % de l'image). Une seule valeur dehors : boîte refusée.

Les produits de validation et de test sont retirés avant tout : aucune photo d'un produit testé n'entre à
l'entraînement, même sous un autre angle.

Reprise : csv partiel, complété après chaque lot (src/pseudo.py).
Sortie : tables/pseudo_valeurs.csv (boites, accepte), rapport_preparation/pseudo_valeurs.png.
"""
from pathlib import Path
import pandas as pd
from ultralytics import YOLO

from etat import ecrire_csv, journal, lire_json
from pseudo import planche_pseudo, pseudo_valeurs

NOM = Path(__file__).stem[1:]   # "e05_qualite.py" -> "05_qualite"
GPU = True
PHASE = "serveur"   # local : ordinateur (téléchargements, pas d'entraînement) ; serveur : GPU de l'école


def executer(cfg, e):
    sep = lire_json(cfg.TABLES / "separation.json")
    exclus = {str(p).lstrip("0") for p in sep["val"] + sep["test"]}
    valeurs = pd.read_csv(cfg.TABLES / "valeurs.csv", dtype={"nom": str, "produit": str})
    avant = len(valeurs)
    valeurs = valeurs[~valeurs.produit.fillna("").str.lstrip("0").isin(exclus)]
    retirees = avant - len(valeurs)
    if cfg.MODE_RAPIDE:
        valeurs = valeurs.sample(min(60, len(valeurs)), random_state=cfg.GRAINE)
    journal(f"{retirees} photos de produits de validation ou de test retirées ; {len(valeurs)} à vérifier")

    prof = YOLO(cfg.RUNS / "professeur" / "weights" / "best.pt")
    res = pseudo_valeurs(prof, valeurs, cfg.TAILLE, cfg.CACHE / "pseudo_valeurs_partiel.csv", cfg.CONF_VALEURS,
                         journal=journal)
    ecrire_csv(cfg.TABLES / "pseudo_valeurs.csv", res)
    planche_pseudo(res, cfg.RAPPORT / "pseudo_valeurs.png")
    journal(f"nutrient-detection-layout : {res.accepte.sum()} acceptées sur {len(res)} ({res.accepte.mean():.0%})")
    e.bilan.update(acceptees=int(res.accepte.sum()), verifiees=len(res), retirees_val_test=retirees)
