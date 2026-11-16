"""Réglages communs à tous les scripts.

Chaque réglage se change par une variable d'environnement, sans toucher au code. Exemple :

    export TRAVAIL=/media/imranakki/Seagate/tableaux_donnees
    export N_CANADA=8000
    python preparer.py

Ce fichier règle aussi les dossiers de cache (Hugging Face, Ultralytics, EasyOCR) pour que rien de gros
n'atterrisse dans /home. Il doit donc être importé AVANT ultralytics, easyocr et huggingface_hub.
"""
import os
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent          # dossier du code
sys.path.insert(0, str(RACINE / "src"))


def _env(nom, defaut, type_=str):
    v = os.environ.get(nom)
    return type_(v) if v not in (None, "") else defaut


# ---------------------------------------------------------------- mode rapide
# MODE_RAPIDE=1 : petit échantillon, 1 époque, yolov8n. Vérifie toute la chaîne en 20 à 40 minutes.
# Il écrit dans un autre dossier pour ne jamais mélanger un essai et le vrai jeu.
MODE_RAPIDE = _env("MODE_RAPIDE", "0") == "1"

# ---------------------------------------------------------------- dossiers
TRAVAIL = Path(_env("TRAVAIL", str(RACINE / ("donnees_rapide" if MODE_RAPIDE else "donnees")))).resolve()
# Les téléchargements bruts (jeux Hugging Face, extrait de la base OFF) peuvent être partagés entre le mode
# rapide et le vrai jeu : on ne télécharge alors qu'une fois.
TELECHARGEMENTS = Path(_env("TELECHARGEMENTS", str(TRAVAIL / "telechargements"))).resolve()
CACHE = TRAVAIL / "cache"          # jeux intermédiaires (σ = f/2, f/3, f/4, validation bruitée...)
JEU = TRAVAIL / "jeu"              # jeux YOLO finaux, ceux qu'on envoie au Jupyter de l'école
TABLES = TRAVAIL / "tables"        # index des images, séparation, pseudo-étiquettes (csv, json)
RAPPORT = TRAVAIL / "rapport_preparation"   # figures et tableaux pour le rapport final
RUNS = TRAVAIL / "runs"            # entraînements courts de la préparation (choix de σ, modèle professeur)
ETAT = TRAVAIL / "etat"            # un fichier par étape terminée : c'est ce qui permet la reprise
SORTIE = TRAVAIL / "sortie"        # résultats de l'entraînement : figures, tableaux, poids (sortie.zip)

for d in (TRAVAIL, TELECHARGEMENTS, CACHE, JEU, TABLES, RAPPORT, RUNS, ETAT, SORTIE):
    d.mkdir(parents=True, exist_ok=True)

# Caches des bibliothèques : sur le grand disque, pas dans /home
os.environ.setdefault("HF_HOME", str(TELECHARGEMENTS / "hf_cache"))
os.environ.setdefault("YOLO_CONFIG_DIR", str(TRAVAIL / "yolo_config"))
os.environ.setdefault("MODELES_OCR", str(TELECHARGEMENTS / "easyocr"))
os.environ.setdefault("MPLBACKEND", "Agg")          # figures écrites sur disque, aucune fenêtre
for _v in ("HF_HOME", "YOLO_CONFIG_DIR", "MODELES_OCR"):
    Path(os.environ[_v]).mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- matériel
def _memoire_gpu():
    try:
        import torch
        return torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0.0
    except Exception:
        return 0.0


MEMOIRE_GPU = _memoire_gpu()
GPU = MEMOIRE_GPU > 0
OUVRIERS = _env("OUVRIERS", min(8, os.cpu_count() or 2), int)

# ---------------------------------------------------------------- données
GRAINE = _env("GRAINE", 0, int)
TAILLE = _env("TAILLE", 640 if MODE_RAPIDE else 1024, int)   # à 640 px, les lignes du tableau deviennent trop fines
NB_COPIES = _env("NB_COPIES", 3, int)                         # copies modifiées par image d'entraînement
# Supervisé : recadrages des bénévoles (boîtes humaines), étape 03. 0 = tous (991 produits canadiens candidats, environ 80 % gardés).
RECADRES_MAX = _env("RECADRES_MAX", 30 if MODE_RAPIDE else 0, int)
# Semi-supervisé : photos canadiennes NON recadrées, boîte du professeur vérifiée par OCR, étapes 11 et 12.
# 0 = toutes (environ 80 000 : 25 à 45 h d'OCR sur le portable). 20 000 : environ 6 à 10 h.
N_CANADA = _env("N_CANADA", 40 if MODE_RAPIDE else 20000, int)
NB_COPIES_SUPP = _env("NB_COPIES_SUPP", 1, int)                # copies par photo vérifiée (déjà très variées)
PRODUITS_RAPIDE = 150                                          # mode rapide : produits gardés du jeu annoté

# Règles de nettoyage (justifiées dans EXPLICATIONS.md, étape 03)
TAILLE_MIN = 640           # plus grand côté de la photo, en pixels
LARGEUR_MIN_NETTETE = 200  # sous cette largeur de tableau, on ne juge pas la netteté
SEUIL_NETTETE = 15         # variance du laplacien sur le tableau remis à 512 px de large
SEUIL_SOMBRE = 50          # luminosité moyenne du tableau (0 à 255)
BITS_DOUBLON = 5           # empreintes dHash de 64 bits : moins de 5 bits différents = même photo

# Choix du filtre anti-repliement σ = f/k, essayé sur la validation
DIVISEURS = (2, 3, 4)

# ---------------------------------------------------------------- entraînements courts de la préparation
MODELE_PREP = _env("MODELE_PREP", "yolov8n.pt" if MODE_RAPIDE else "yolov8s.pt")
# Taille de lot à 1 024 px. Repères mesurés : yolov8m, lot 16 = 8,1 Go ; yolov8s, lot 8 = environ 5 Go.
# GPU de 10 Go (MIG) : il annonce un peu moins de 10 Go, d'où le seuil à 9.
LOT = _env("LOT", 4 if MODE_RAPIDE else (16 if MEMOIRE_GPU >= 30 else 8 if MEMOIRE_GPU >= 9 else 4), int)
EPOQUES_SIGMA = _env("EPOQUES_SIGMA", 1 if MODE_RAPIDE else 20, int)
EPOQUES_PROF = _env("EPOQUES_PROF", 1 if MODE_RAPIDE else 40, int)

# Pseudo-étiquettes
CONF_VALEURS = 0.25        # seuil du professeur sur les photos aux valeurs annotées (la vérification est stricte)
CONF_OCR = 0.5             # seuil du professeur sur les photos sans annotation
MOTS_MIN = 3               # mots nutritionnels que l'OCR doit lire DANS la boîte

# ---------------------------------------------------------------- entraînement final (entrainer.py, serveur)
MODELE = _env("MODELE", "yolov8n.pt" if MODE_RAPIDE else "yolov8m.pt")
# yolov8m à 1 024 px : lot 8 sur un GPU de 10 Go (environ 4,5 Go utilisés, marge pour les pics de mémoire)
LOT_FINAL = _env("LOT_FINAL", 4 if MODE_RAPIDE else (16 if MEMOIRE_GPU >= 20 else 8 if MEMOIRE_GPU >= 9 else 4), int)
EPOQUES = _env("EPOQUES", 2 if MODE_RAPIDE else 100, int)
ABLATIONS = _env("ABLATIONS", "1") == "1"       # 0 : sauter les 5 ablations (environ 40 % du temps de calcul)


def reglages_finaux(epoques=None):
    """Réglages IDENTIQUES pour E1, E2, E3, E4 et les ablations (commentaire du professeur)."""
    e = epoques or EPOQUES
    return dict(epochs=e, imgsz=TAILLE, batch=LOT_FINAL, seed=GRAINE, workers=OUVRIERS, patience=e,
                close_mosaic=max(1, e // 10), cache=False)


# ---------------------------------------------------------------- publication
DEPOT_HF = _env("DEPOT_HF", "")   # ex. : votre-nom/tableaux-nutritionnels-sources


def reglages_yolo(epoques):
    """Réglages identiques pour tous les entraînements de la préparation."""
    return dict(epochs=epoques, imgsz=TAILLE, batch=LOT, seed=GRAINE, workers=OUVRIERS, patience=epoques,
                close_mosaic=max(1, epoques // 10), cache=False)


def resume():
    return (f"TRAVAIL={TRAVAIL} | mode rapide={'oui' if MODE_RAPIDE else 'non'} | "
            f"GPU={'%.0f Go' % MEMOIRE_GPU if GPU else 'aucun'} | {TAILLE} px | lot {LOT} | "
            f"N_CANADA={N_CANADA} | modèle de préparation {MODELE_PREP}")
