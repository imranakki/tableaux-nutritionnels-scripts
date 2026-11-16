"""Étape 11. Télécharger N_CANADA photos « nutrition » de produits vendus au Canada.

Source : le seau public AWS Open Data « openfoodfacts-images » (aucune API, aucune limite de débit). Pour chaque
produit canadien, on prend la première photo choisie par les bénévoles comme photo « nutrition ».

Exclus : tous les produits annotés (Hugging Face et recadrages, dont la validation et le test) et ceux de
nutrient-detection-layout. N_CANADA = 0 : tous les produits canadiens restants.
Chaque photo est réduite à 1 280 px dès la réception, avec le filtre gaussien anti-repliement : environ
250 Ko par photo au lieu de 2,5 Mo.

Reprise : une photo déjà sur le disque n'est pas retéléchargée ; l'écriture est atomique (fichier .part
renommé), donc une photo coupée en plein téléchargement est refaite. La liste des produits tirés est écrite
avant le premier téléchargement : après une coupure, on reprend exactement la même liste.
Sortie : tables/off_canada.csv (nom, produit, chemin).
"""
from pathlib import Path
import pandas as pd

from donnees import telecharger_s3
from etat import ecrire_csv, journal

NOM = Path(__file__).stem[1:]   # "e05_qualite.py" -> "05_qualite"
GPU = False
PHASE = "local"   # local : ordinateur (téléchargements, pas d'entraînement) ; serveur : GPU de l'école


def executer(cfg, e):
    fichier_tirage = cfg.TABLES / "off_canada_tirage.csv"
    if fichier_tirage.exists():
        candidats = pd.read_csv(fichier_tirage, dtype=str)
    else:
        canada = pd.read_csv(cfg.TABLES / "canada.csv", dtype=str)
        hf = pd.read_csv(cfg.TABLES / "annotees.csv", dtype={"cle": str})
        valeurs = pd.read_csv(cfg.TABLES / "valeurs.csv", dtype={"produit": str})
        deja = set(hf.cle) | set(valeurs.produit.fillna("").str.lstrip("0"))
        candidats = canada[~canada.cle.isin(deja)].sample(frac=1, random_state=cfg.GRAINE)
        if cfg.N_CANADA:
            candidats = candidats.head(cfg.N_CANADA)
        ecrire_csv(fichier_tirage, candidats)
    taches = [(r.code, r.imgids.split(";")[0]) for r in candidats.itertuples()]
    journal(f"{len(taches)} photos canadiennes à télécharger (celles déjà présentes sont sautées)")
    off = telecharger_s3(cfg.TRAVAIL / "off_canada", taches)
    ecrire_csv(cfg.TABLES / "off_canada.csv", off)
    journal(f"{len(off)} photos canadiennes sur le disque ({len(taches) - len(off)} introuvables)")
    e.bilan.update(demandees=len(taches), obtenues=len(off))
