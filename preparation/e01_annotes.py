"""Étape 01. Télécharger les deux jeux annotés par des humains (Hugging Face).

1. openfoodfacts/nutrition-table-detection : 1 206 photos de 1 118 produits, la boîte du tableau tracée à la
   main. Avec les recadrages de l'étape 03, source de la validation et du test.
2. openfoodfacts/nutrient-detection-layout : 3 083 photos où un humain a encadré chaque VALEUR nutritive, sans
   boîte du tableau entier. Elles servent à l'étape 10 pour vérifier les boîtes proposées par le professeur.

Reprise : snapshot_download reprend les fichiers parquet interrompus ; un index csv marque chaque jeu fini.
Sortie : tables/annotees.csv (nom, produit, chemin, etiquette) et tables/valeurs.csv (nom, produit, chemin, valeurs).
"""
from pathlib import Path
import pandas as pd

from donnees import telecharger_hf, telecharger_valeurs
from etat import ecrire_csv, journal

NOM = Path(__file__).stem[1:]   # "e05_qualite.py" -> "05_qualite"
GPU = False
PHASE = "local"   # local : ordinateur (téléchargements, pas d'entraînement) ; serveur : GPU de l'école


def executer(cfg, e):
    hf = telecharger_hf(cfg.TELECHARGEMENTS / "hf")
    if cfg.MODE_RAPIDE:   # mode rapide : un échantillon de produits, toutes leurs photos
        garde = pd.Series(sorted(hf.produit.unique())).sample(cfg.PRODUITS_RAPIDE, random_state=cfg.GRAINE)
        hf = hf[hf.produit.isin(garde)].reset_index(drop=True)
    hf["cle"] = hf.produit.astype(str).str.lstrip("0")   # code-barres sans zéros de tête, pour les jointures
    hf["source"] = "hf"                                   # l'étape 03 ajoute les recadrages des bénévoles
    ecrire_csv(cfg.TABLES / "annotees.csv", hf)
    journal(f"jeu annoté : {len(hf)} photos de {hf.produit.nunique()} produits")

    # Aucune exclusion ici : les produits de validation et de test seront retirés à l'étape 10,
    # une fois la séparation faite (étape 05).
    valeurs = telecharger_valeurs(cfg.TELECHARGEMENTS / "valeurs")
    ecrire_csv(cfg.TABLES / "valeurs.csv", valeurs)
    journal(f"nutrient-detection-layout : {len(valeurs)} photos avec valeurs encadrées")
    e.bilan.update(photos_annotees=len(hf), produits=int(hf.produit.nunique()), photos_valeurs=len(valeurs))
