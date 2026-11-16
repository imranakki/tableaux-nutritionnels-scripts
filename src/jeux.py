"""Écriture des jeux YOLO, des copies modifiées et des tests dégradés, en parallèle et avec reprise.

Format YOLO : `racine/images/<split>/<nom>.jpg` et `racine/labels/<split>/<nom>.txt`, une ligne par boîte :
`0 cx cy w h` en fractions de l'image. Une seule classe : 0 = tableau nutritionnel.

Reprise : l'étiquette (.txt) est écrite APRÈS l'image. Une étiquette présente prouve donc que l'image est finie.
Au relancement, chaque fonction saute les exemples dont l'étiquette existe déjà.
"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from outils import MODIFICATIONS, degrader, ecrire_exemple, lire_boites, lire_exemple, modifier, reduire


def deja_fait(racine, split, nom):
    return (Path(racine) / "labels" / split / f"{nom}.txt").exists()


def compter_images(racine, split):
    d = Path(racine) / "images" / split
    return len(list(d.glob("*.jpg"))) if d.exists() else 0


# ---------------------------------------------------------------- mesures de qualité en parallèle
def _mesurer_un(args):
    from donnees import mesurer
    chemin, etiquette = args
    img = cv2.imread(chemin)
    return mesurer(chemin, lire_boites(etiquette, img))


def mesurer_tout(df, processus=8):
    """Mesures de qualité de chaque image (voir donnees.mesurer). Retourne (DataFrame des mesures, empreintes)."""
    with ProcessPoolExecutor(processus) as ex:
        res = list(ex.map(_mesurer_un, zip(df.chemin, df.etiquette), chunksize=8))
    return pd.DataFrame([r[0] for r in res], index=df.index), np.array([r[1] for r in res])


# ---------------------------------------------------------------- jeux YOLO
def _ecrire_un(args):
    chemin, etiquette, boites_json, dossier, split, nom, taille, diviseur, filtre = args
    if deja_fait(dossier, split, nom):
        return nom
    img = cv2.imread(chemin)
    if img is None:
        return None
    boites = lire_boites(etiquette, img) if etiquette else np.array(json.loads(boites_json)).reshape(-1, 4)
    petite = reduire(img, taille, diviseur, filtre)
    ecrire_exemple(Path(dossier), split, nom, petite, boites * petite.shape[1] / img.shape[1])
    return nom


def ecrire_jeu(lignes, dossier, taille, diviseur=2.0, filtre=True, processus=8):
    """lignes : DataFrame avec chemin, split, nom et soit etiquette (fichier YOLO), soit boites (json, pixels).

    Réduit chaque photo à `taille` px (filtre gaussien σ = f/diviseur avant sous-échantillonnage, sauf si
    filtre=False) et l'écrit au format YOLO. Retourne le nombre d'exemples écrits.
    """
    taches = [(r.chemin, getattr(r, "etiquette", "") or "", getattr(r, "boites", "") or "[]", str(dossier),
               r.split, r.nom, taille, diviseur, filtre) for r in lignes.itertuples()]
    with ProcessPoolExecutor(processus) as ex:
        faits = [n for n in ex.map(_ecrire_un, taches, chunksize=16) if n]
    return len(faits)


# ---------------------------------------------------------------- copies modifiées (modèles du cours)
def _copier_un(args):
    racine, sortie, nom, nb, actives, graine = args
    if all(deja_fait(sortie, "train", f"{nom}_copie{c}") for c in range(nb)):
        return
    rng = np.random.default_rng(graine)     # graine propre à l'image : même résultat après une reprise
    img, boites = lire_exemple(Path(racine), "train", nom)
    for c in range(nb):
        copie, b, _ = modifier(img, boites, rng, actives)
        ecrire_exemple(Path(sortie), "train", f"{nom}_copie{c}", copie, b)


def ecrire_copies(racine, sortie, nb=3, actives=MODIFICATIONS, processus=8, graine=0):
    """nb copies modifiées par image d'entraînement de `racine`, nommées `<nom>_copie<c>`.

    Ce nom permet à l'entraînement équitable de regrouper l'originale et ses copies (entrainement.cle_groupe).
    """
    noms = sorted(p.stem for p in (Path(racine) / "images" / "train").glob("*.jpg"))
    taches = [(str(racine), str(sortie), n, nb, tuple(actives), graine * 100003 + i) for i, n in enumerate(noms)]
    with ProcessPoolExecutor(processus) as ex:
        list(ex.map(_copier_un, taches, chunksize=8))
    return len(noms) * nb


# ---------------------------------------------------------------- tests dégradés à niveau fixe
def _degrader_un(args):
    racine, sortie, nom, type_, niveau, graine, split = args
    if deja_fait(sortie, split, nom):
        return
    img, boites = lire_exemple(Path(racine), split, nom)
    nouvelle, nb = degrader(img, boites, type_, niveau, np.random.default_rng(graine))
    ecrire_exemple(Path(sortie), split, nom, nouvelle, nb)


def ecrire_robustesse(racine, sortie, niveaux, processus=8, split="test"):
    """Une copie du jeu `split` par (type, niveau), dans `sortie/<type>_<niveau>`. Graines fixes : les modèles
    comparés voient exactement les mêmes images dégradées. Retourne {(type, niveau): dossier}."""
    noms = sorted(p.stem for p in (Path(racine) / "images" / split).glob("*.jpg"))
    dossiers = {}
    with ProcessPoolExecutor(processus) as ex:
        for type_, liste in niveaux.items():
            for niveau in liste:
                d = Path(sortie) / f"{type_}_{niveau}"
                dossiers[(type_, niveau)] = d
                taches = [(str(racine), str(d), n, type_, niveau, i, split) for i, n in enumerate(noms)]
                list(ex.map(_degrader_un, taches, chunksize=8))
    return dossiers


# ---------------------------------------------------------------- figures
def planche(images, titres, chemin, colonnes=4, taille=4):
    """Grille d'images enregistrée dans `chemin` (aucune fenêtre ne s'ouvre)."""
    if not len(images):
        return
    lignes = (len(images) + colonnes - 1) // colonnes
    fig, axes = plt.subplots(lignes, colonnes, figsize=(taille * colonnes, taille * 1.25 * lignes), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, img, titre in zip(axes.flat, images, titres):
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(titre, fontsize=9)
    plt.tight_layout()
    fig.savefig(chemin, dpi=110)
    plt.close(fig)
