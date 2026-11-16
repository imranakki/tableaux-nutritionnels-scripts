"""Étape 03. Boîtes HUMAINES de produits canadiens : les recadrages des bénévoles Open Food Facts.

Le jeu annoté de Hugging Face ne compte qu'une quarantaine de produits canadiens. Or, environ 1,2 % des
84 700 produits canadiens d'Open Food Facts (991) ont une photo nutrition recadrée par un bénévole :
environ 790 boîtes humaines après vérification. On retrouve chaque recadrage dans la photo brute par corrélation
croisée normalisée (src/recadrages.py) et on ne garde que les correspondances de score >= 0,85.
Le bénévole recadre parfois autre chose (liste d'ingrédients, logo) : EasyOCR doit lire dans la boîte au moins
3 mots nutritionnels, dont 2 propres aux tableaux (calories, lipides, glucides, cholestérol, nutrition...).

Ces photos rejoignent le jeu annoté (tables/annotees.csv, source = « recadre ») : elles passent le même contrôle
qualité, la même séparation par produit, et vont à l'entraînement, à la validation ET au test. Le test compte
ainsi des centaines de produits canadiens au lieu d'une vingtaine.

Apprentissage supervisé : ces boîtes humaines. Semi-supervisé : les photos NON recadrées (étapes 11 et 12),
où le professeur propose une boîte vérifiée par OCR.

Serveurs : photo brute sur le seau public S3 ; sélection en 400 px (petite) sur le serveur d'images statique
d'Open Food Facts, avec 6 connexions à la fois au plus, pour ne pas le surcharger.
Reprise : csv partiel complété au fil de l'eau ; les produits déjà traités sont sautés.
Sorties : tables/recadrages.csv (score de chaque produit), rapport_preparation/recadrages*.png.
"""
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from etat import ecrire_csv, journal
from jeux import planche
from outils import dessiner, lire_boites
from pipeline import est_un_tableau
from recadrages import SEUIL, est_recadree, traiter

NOM = Path(__file__).stem[1:]
GPU = True
PHASE = "local"   # local : ordinateur (téléchargements, pas d'entraînement) ; serveur : GPU de l'école    # pour l'OCR de vérification ; marche aussi sur CPU, plus lentement
CONNEXIONS = 6


def executer(cfg, e):
    annotees = pd.read_csv(cfg.TABLES / "annotees.csv", dtype={"nom": str, "produit": str, "cle": str})
    annotees = annotees[annotees.source == "hf"]          # idempotent : on repart du jeu Hugging Face seul
    canada = pd.read_csv(cfg.TABLES / "canada.csv", dtype=str, keep_default_na=False)
    candidats = canada[canada.selection.map(est_recadree) & ~canada.cle.isin(set(annotees.cle))]
    candidats = candidats.sample(frac=1, random_state=cfg.GRAINE)
    if cfg.RECADRES_MAX:
        candidats = candidats.head(cfg.RECADRES_MAX)
    journal(f"{len(candidats)} produits canadiens avec un recadrage de bénévole (sur {len(canada):,})")

    dossier = cfg.TRAVAIL / "recadrages"
    images, labels = dossier / "images", dossier / "labels"
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    partiel = cfg.CACHE / "recadrages_partiel.csv"
    faits = set(pd.read_csv(partiel, dtype=str).produit) if partiel.exists() else set()
    reste = [(r.code, r.selection) for r in candidats.itertuples() if str(r.code) not in faits]
    journal(f"{len(faits)} déjà traités, {len(reste)} à faire")

    with ThreadPoolExecutor(CONNEXIONS) as ex, open(partiel, "a", encoding="utf-8") as f:
        entete = not faits
        for i, ligne in enumerate(ex.map(lambda t: traiter(t[0], t[1], images, labels), reste), 1):
            # Le bénévole a parfois recadré autre chose (liste d'ingrédients) : l'OCR vérifie que la boîte
            # contient bien un tableau. Fait ici, dans le fil principal (EasyOCR n'aime pas les fils multiples).
            ligne["mots"] = ligne["forts"] = 0
            if ligne["erreur"] == "":
                img = cv2.imread(ligne["chemin"])
                ok, ligne["mots"], ligne["forts"] = est_un_tableau(img, lire_boites(ligne["etiquette"], img)[0], cfg.GPU)
                if not ok:
                    ligne["erreur"] = "pas_un_tableau"
                    Path(ligne["etiquette"]).unlink(missing_ok=True)
            pd.DataFrame([ligne]).to_csv(f, header=entete, index=False)
            entete = False
            if i % 50 == 0:
                f.flush()
                os.fsync(f.fileno())
                journal(f"  {i}/{len(reste)}")

    res = pd.read_csv(partiel, dtype={"nom": str, "produit": str}, keep_default_na=False)
    res["score"] = pd.to_numeric(res.score, errors="coerce")
    ecrire_csv(cfg.TABLES / "recadrages.csv", res)
    gardes = res[res.erreur == ""].copy()
    gardes["cle"] = gardes.produit.str.lstrip("0")
    gardes["source"] = "recadre"
    tout = pd.concat([annotees, gardes[["nom", "produit", "chemin", "etiquette", "cle", "source"]]], ignore_index=True)
    ecrire_csv(cfg.TABLES / "annotees.csv", tout)

    # figures : distribution des scores, exemples gardés (vert) et le plus faible des gardés
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.hist(res.score.dropna(), bins=40, color="#4a7")
    ax.axvline(SEUIL, color="#c33")
    ax.set_xlabel("score de corrélation (TM_CCOEFF_NORMED)")
    ax.set_ylabel("produits")
    ax.set_title(f"Recadrages retrouvés : seuil {SEUIL}")
    plt.tight_layout()
    fig.savefig(cfg.RAPPORT / "recadrages_scores.png", dpi=150)
    plt.close(fig)
    exemples = (gardes.sort_values("score").head(6).to_dict("records")
                + gardes.sample(min(6, len(gardes)), random_state=cfg.GRAINE).to_dict("records"))
    imgs = []
    for r in exemples:
        img = cv2.imread(r["chemin"])
        imgs.append(dessiner(img, lire_boites(r["etiquette"], img), (0, 200, 0), max(3, img.shape[1] // 200)))
    planche(imgs, [f"score {r['score']:.2f}" for r in exemples], cfg.RAPPORT / "recadrages_exemples.png", colonnes=6, taille=3)

    comptes = res.erreur.replace("", "gardé").value_counts().to_dict()
    journal(f"recadrages : {comptes} ; {len(tout)} photos annotées au total ({len(gardes)} recadrages canadiens)")
    e.bilan.update(candidats=len(candidats), resultats=comptes, gardes=len(gardes),
                   score_median=float(gardes.score.median()) if len(gardes) else None)
