"""Étape 02. Lire la base Open Food Facts : quels produits sont vendus au Canada, quelles photos « nutrition ».

openfoodfacts/product-database (food.parquet, environ 8 Go, 4,9 millions de produits). On la lit colonne par
colonne et on garde un extrait : code-barres, vendu au Canada ou non, identifiants des photos nutrition,
valeurs nutritives déclarées (vérité terrain pour l'OCR). Les 8 Go sont supprimés après l'extraction.

Aucune requête à l'API Open Food Facts : pas de limite de débit à contourner, pas de serveur surchargé.
Reprise : hf_hub_download reprend un téléchargement interrompu ; l'extrait (parquet) marque la fin.
Mode rapide : lecture à distance de 6 groupes de lignes seulement, sans télécharger les 8 Go.
Sortie : tables/canada.csv (produits vendus au Canada : code, photos nutrition, sélection), extrait dans telechargements/off.
"""
from pathlib import Path
import pandas as pd

from donnees import lire_base_off
from etat import ecrire_csv, journal

NOM = Path(__file__).stem[1:]   # "e05_qualite.py" -> "05_qualite"
GPU = False
PHASE = "local"   # local : ordinateur (téléchargements, pas d'entraînement) ; serveur : GPU de l'école


def executer(cfg, e):
    base = lire_base_off(cfg.TELECHARGEMENTS / ("off_rapide" if cfg.MODE_RAPIDE else "off"),
                         max_groupes=6 if cfg.MODE_RAPIDE else None)
    base["cle"] = base.code.astype(str).str.lstrip("0")
    canada = base[base.canada]
    ecrire_csv(cfg.TABLES / "canada.csv", canada[["cle", "code", "imgids", "selection"]])
    hf = pd.read_csv(cfg.TABLES / "annotees.csv", dtype=str)
    n_can = hf[hf.cle.isin(set(canada.cle))].produit.nunique()
    journal(f"base : {len(base):,} produits avec photo nutrition, dont {len(canada):,} vendus au Canada")
    journal(f"jeu annoté : {n_can} produits canadiens sur {hf.produit.nunique()}")
    e.bilan.update(produits_base=len(base), produits_canada=len(canada), produits_annotes_canadiens=int(n_can))
