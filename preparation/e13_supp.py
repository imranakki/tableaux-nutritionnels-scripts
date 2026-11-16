"""Étape 13. Écrire le jeu supplémentaire de E4 : photos à pseudo-étiquettes vérifiées, et leurs copies.

Les photos acceptées aux étapes 10 et 12 sont réduites avec le filtre σ = f/K retenu à l'étape 07, comme le jeu
propre, puis reçoivent NB_COPIES_SUPP copies modifiées (1 par défaut : ces photos réelles sont déjà
variées, et le jeu reste téléchargeable) (graine différente de celle de E3).
Ces photos vont à l'ENTRAÎNEMENT seulement. La validation et le test restent 100 % annotés par des humains.

Toutes les photos acceptées sont écrites. Si E4 est trop long sur le Jupyter de l'école, le script
d'entraînement pourra n'en prendre qu'une partie.
Reprise : images et copies déjà écrites sautées.
Sortie : jeu/supp, jeu/supp_copies.
"""
from pathlib import Path
import pandas as pd

from etat import journal, lire_json
from jeux import compter_images, ecrire_copies, ecrire_jeu

NOM = Path(__file__).stem[1:]   # "e05_qualite.py" -> "05_qualite"
GPU = False
PHASE = "serveur"   # local : ordinateur (téléchargements, pas d'entraînement) ; serveur : GPU de l'école


def executer(cfg, e):
    K = lire_json(cfg.TABLES / "sigma.json")["K"]
    parts = []
    for f in ("pseudo_valeurs.csv", "pseudo_ocr.csv"):
        d = pd.read_csv(cfg.TABLES / f, dtype={"nom": str, "produit": str})
        parts.append(d[d.accepte.astype(str) == "True"][["nom", "produit", "chemin", "boites"]].assign(source=f[:-4]))
    supp = pd.concat(parts).drop_duplicates("nom").assign(split="train", etiquette="")
    journal(f"jeu supplémentaire : {len(supp)} photos vérifiées ({supp.source.value_counts().to_dict()}), σ = f/{K}")
    ecrire_jeu(supp, cfg.JEU / "supp", cfg.TAILLE, diviseur=K, processus=cfg.OUVRIERS)
    ecrire_copies(cfg.JEU / "supp", cfg.JEU / "supp_copies", cfg.NB_COPIES_SUPP, processus=cfg.OUVRIERS, graine=cfg.GRAINE + 1)
    e.bilan.update(photos=compter_images(cfg.JEU / "supp", "train"), copies=compter_images(cfg.JEU / "supp_copies", "train"),
                   sources=supp.source.value_counts().to_dict())
