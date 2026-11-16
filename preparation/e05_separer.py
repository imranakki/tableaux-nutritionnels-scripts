"""Étape 05. Séparer entraînement, validation et test PAR PRODUIT, à part égale de produits canadiens.

Deux photos du même produit se ressemblent beaucoup. Si l'une était à l'entraînement et l'autre au test, le
score de test serait gonflé. Toutes les photos d'un produit restent donc dans le même ensemble.

Tirage stratifié : on sépare À PART les produits canadiens et les autres, 70 % / 15 % / 15 % dans chaque groupe.
Les trois ensembles ont donc la même part de produits canadiens, et le test en compte des centaines grâce aux
recadrages de l'étape 03 (au dernier essai : 18 photos canadiennes, intervalle de confiance du F1 de 0,80 à 1,00,
trop large pour départager des modèles). Le score sur la partie canadienne du test est donné à part.

Sortie : colonne split dans tables/annotees.csv, tables/separation.json (produits de validation et de test).
"""
from pathlib import Path

import numpy as np
import pandas as pd

from etat import ecrire_csv, ecrire_json, journal
from tables import lire_hf

NOM = Path(__file__).stem[1:]
GPU = False
PHASE = "local"   # local : ordinateur (téléchargements, pas d'entraînement) ; serveur : GPU de l'école
PARTS = (0.70, 0.15, 0.15)


def executer(cfg, e):
    hf = lire_hf(cfg)
    rng = np.random.default_rng(cfg.GRAINE)
    canadien = hf.groupby("produit").canada.any()
    test_p, val_p = set(), set()
    for groupe in (True, False):
        produits = np.array(sorted(canadien.index[canadien == groupe]))
        rng.shuffle(produits)
        n_test, n_val = round(PARTS[2] * len(produits)), round(PARTS[1] * len(produits))
        test_p |= set(produits[:n_test])
        val_p |= set(produits[n_test:n_test + n_val])
    hf["split"] = np.where(hf.produit.isin(test_p), "test", np.where(hf.produit.isin(val_p), "val", "train"))
    ecrire_csv(cfg.TABLES / "annotees.csv", hf)
    ecrire_json(cfg.TABLES / "separation.json", {"test": sorted(test_p), "val": sorted(val_p)})

    tableau = pd.crosstab([hf.split, hf.canada.map({True: "Canada", False: "autres"})],
                          hf.rejet.map(lambda r: "gardée" if r == "" else "rejetée"), margins=True)
    ecrire_csv(cfg.RAPPORT / "separation.csv", tableau.reset_index())
    n_can_test = int(canadien[list(test_p)].sum())
    journal(f"test : {len(test_p)} produits dont {n_can_test} canadiens | validation : {len(val_p)} produits\n"
            + tableau.to_string())
    e.bilan.update(produits_test=len(test_p), produits_test_canadiens=n_can_test, produits_val=len(val_p),
                   photos={s: int((hf.split == s).sum()) for s in ("train", "val", "test")},
                   photos_canadiennes={s: int(((hf.split == s) & hf.canada).sum()) for s in ("train", "val", "test")})
