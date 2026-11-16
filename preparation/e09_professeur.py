"""Étape 09 (GPU). Entraîner le « professeur » qui propose des boîtes sur les photos sans annotation.

Données : jeu/propre + jeu/copies (comme E3), annotées par des humains. Entraînement équitable : à chaque époque,
une seule version (originale ou copie) de chaque photo (entrainement.UneVersionParGroupe).

Le professeur ne sert QU'À proposer des boîtes. Une boîte n'entre dans le jeu que si une vérification
indépendante la confirme (étapes 10 et 12). Ses erreurs sont donc filtrées, pas recopiées.
Le test n'est jamais utilisé ici.

Reprise : l'entraînement repart de last.pt à l'époque où il s'était arrêté.
Sortie : runs/professeur/weights/best.pt, copié dans jeu/meta/professeur.pt.
"""
from pathlib import Path
import shutil

from entrainement import ecrire_yaml, entrainer, map_ultralytics
from etat import journal
from poids import poids_coco

NOM = Path(__file__).stem[1:]   # "e05_qualite.py" -> "05_qualite"
GPU = True
PHASE = "serveur"   # local : ordinateur (téléchargements, pas d'entraînement) ; serveur : GPU de l'école


def chemin_professeur(cfg):
    return cfg.RUNS / "professeur" / "weights" / "best.pt"


def executer(cfg, e):
    p, c = cfg.JEU / "propre", cfg.JEU / "copies"
    y = ecrire_yaml(cfg.CACHE / "professeur.yaml", [p / "images/train", c / "images/train"], p / "images/val", p / "images/val")
    modele = entrainer("professeur", y, cfg.RUNS, poids_coco(cfg, cfg.MODELE_PREP), **cfg.reglages_yolo(cfg.EPOQUES_PROF))
    score = map_ultralytics(modele, y, cfg.TAILLE, cfg.RUNS, "val")
    journal(f"professeur, validation : {score}")
    (cfg.JEU / "meta").mkdir(parents=True, exist_ok=True)
    shutil.copy(chemin_professeur(cfg), cfg.JEU / "meta" / "professeur.pt")
    e.bilan.update(validation=score, epoques=cfg.EPOQUES_PROF, modele=cfg.MODELE_PREP)
