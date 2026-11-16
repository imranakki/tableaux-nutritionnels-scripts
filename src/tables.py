"""Lecture des tables partagées entre les étapes (types corrects, cases vides gérées)."""
import pandas as pd


def lire_hf(cfg):
    """tables/annotees.csv : une ligne par photo annotée (chemin, étiquette, mesures, rejet, split)."""
    hf = pd.read_csv(cfg.TABLES / "annotees.csv", dtype={"nom": str, "produit": str, "cle": str})
    if "rejet" in hf:
        hf["rejet"] = hf.rejet.fillna("")          # case vide = photo gardée
    if "canada" in hf:
        hf["canada"] = hf.canada.astype(str) == "True"
    return hf
