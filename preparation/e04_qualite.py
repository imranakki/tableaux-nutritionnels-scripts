"""Étape 04. Mesurer la qualité de chaque photo annotée, puis décider qui garder.

Mesures (donnees.mesurer), prises SUR LE TABLEAU remis à 512 px de large :
* netteté : variance du laplacien. Le laplacien répond aux contours ; une photo floue a peu de contours.
  À largeur fixe, le texte a toujours à peu près la même taille, donc un gros plan n'est plus pénalisé ;
* luminosité moyenne du tableau ;
* reflets : part du tableau couverte par une tache saturée PLEINE (pixels >= 250, puis ouverture morphologique).

Règles : photo trop petite, tableau flou, tableau sombre, doublon (empreinte dHash). La règle des reflets du
rapport préliminaire est retirée : elle rejetait les étiquettes à fond blanc (voir figure ancien_reflets.png).

Commentaire du professeur « expliquer le seuil de 250 » : figure seuil_250.png. L'histogramme des niveaux
230 à 255 descend jusqu'à un creux vers 249, puis remonte au pic de 254-255 : le plafond du capteur 8 bits,
étalé par la compression JPEG. 250 sépare les pixels mesurés des pixels saturés.

Objectif du rapport préliminaire « faux rejets mesurés sur 100 images » : 50 rejets de l'ancienne règle et 50 de
la nouvelle sont lus par EasyOCR ; un tableau lisible (>= 3 mots nutritionnels) rejeté est un faux rejet.

Sortie : tables/annotees.csv enrichi (mesures, rejet), rapport_preparation/{seuil_250.png, faux_rejets.csv, ...}.
"""
from pathlib import Path
import json

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from donnees import histogramme_haut
from etat import ecrire_csv, ecrire_json, journal
from jeux import mesurer_tout, planche
from outils import lire_boites

NOM = Path(__file__).stem[1:]   # "e05_qualite.py" -> "05_qualite"
GPU = False
PHASE = "local"   # local : ordinateur (téléchargements, pas d'entraînement) ; serveur : GPU de l'école   # l'OCR des faux rejets tourne aussi sur CPU (plus lentement)


def figure_seuil_250(hf, cfg):
    h = histogramme_haut(list(hf.chemin.sample(min(200, len(hf)), random_state=cfg.GRAINE)))
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.bar(range(230, 256), h[230:256], color=["#888"] * 20 + ["#c33"] * 6)
    ax.set_yscale("log")
    ax.set_xlabel("niveau de gris")
    ax.set_ylabel("nombre de pixels (log)")
    ax.set_title("Pixels clairs sur 200 photos : creux vers 250, pic du plafond à 255")
    plt.tight_layout()
    fig.savefig(cfg.RAPPORT / "seuil_250.png", dpi=150)
    plt.close(fig)
    creux = 240 + int(np.argmin(h[240:256]))
    rapport = float(h[255] / max(h[240:250].mean(), 1))
    ecrire_json(cfg.RAPPORT / "seuil_250.json", {"creux": creux, "rapport_255_sur_240_249": rapport,
                                                 "pixels_par_niveau_230_255": h[230:256].astype(int).tolist()})
    journal(f"seuil 250 : creux au niveau {creux}, le niveau 255 compte {rapport:.1f} fois la moyenne de 240 à 249")


def appliquer_regles(hf, empreintes, cfg):
    hf["rejet"] = ""
    hf.loc[hf.taille < cfg.TAILLE_MIN, "rejet"] = "trop_petite"
    floue = (hf.rejet == "") & (hf.largeur_tableau >= cfg.LARGEUR_MIN_NETTETE) & (hf.nettete_tableau < cfg.SEUIL_NETTETE)
    hf.loc[floue, "rejet"] = "floue"
    hf.loc[(hf.rejet == "") & (hf.luminosite_tableau < cfg.SEUIL_SOMBRE), "rejet"] = "sombre"
    # doublon : moins de BITS_DOUBLON bits différents avec une image déjà gardée
    rejet = hf.rejet.to_numpy(dtype=object)
    for i in range(len(hf)):
        if rejet[i] == "":
            diff = (empreintes[:i] != empreintes[i]).sum(axis=1)
            if np.any((diff < cfg.BITS_DOUBLON) & (rejet[:i] == "")):
                rejet[i] = "doublon"
    hf["rejet"] = rejet
    return hf


def faux_rejets(hf, cfg):
    """Lit par OCR 50 photos rejetées par l'ancienne règle et 50 par la nouvelle."""
    from pipeline import lire_redresse

    def lisible(r):
        img = cv2.imread(r.chemin)
        x0, y0, x1, y1 = lire_boites(r.etiquette, img)[0].astype(int)
        crop = img[max(y0, 0):y1, max(x0, 0):x1]
        if crop.size == 0:
            return False
        if crop.shape[1] > 1200:
            crop = cv2.resize(crop, (1200, int(crop.shape[0] * 1200 / crop.shape[1])), interpolation=cv2.INTER_AREA)
        return lire_redresse(crop, cfg.GPU, assez=3)[1] >= 3

    ancienne_floue = hf.nettete_image < hf.nettete_image.quantile(0.05)
    regles = {"ancienne": hf[(hf.reflets_image > 0.15) | ancienne_floue],
              "nouvelle": hf[hf.rejet.isin(["floue", "sombre"])]}
    lignes = []
    for regle, d in regles.items():
        for r in d.sample(min(50, len(d)), random_state=cfg.GRAINE).itertuples():
            lignes.append({"règle": regle, "nom": r.nom, "lisible": lisible(r)})
    audit = pd.DataFrame(lignes, columns=["règle", "nom", "lisible"])
    ecrire_csv(cfg.RAPPORT / "faux_rejets.csv", audit)
    resume = audit.groupby("règle").agg(images=("nom", "count"), faux_rejets=("lisible", "sum"), taux=("lisible", "mean"))
    ecrire_csv(cfg.RAPPORT / "faux_rejets_resume.csv", resume.reset_index())
    journal("faux rejets :\n" + resume.round(2).to_string())
    return resume, int(ancienne_floue.sum())


def executer(cfg, e):
    hf = pd.read_csv(cfg.TABLES / "annotees.csv", dtype={"nom": str, "produit": str, "cle": str})
    canada = set(pd.read_csv(cfg.TABLES / "canada.csv", dtype=str).cle)
    hf["canada"] = hf.cle.isin(canada)

    journal(f"mesures de qualité sur {len(hf)} photos")
    mesures, empreintes = mesurer_tout(hf, cfg.OUVRIERS)
    hf = pd.concat([hf.drop(columns=[c for c in mesures.columns if c in hf.columns]), mesures], axis=1)
    ecrire_csv(cfg.RAPPORT / "mesures_resume.csv",
               hf[["taille", "largeur_tableau", "nettete_image", "nettete_tableau", "reflets_image",
                   "reflets_tableau", "luminosite_tableau"]].describe(percentiles=[.01, .05, .5, .95]).reset_index())

    figure_seuil_250(hf, cfg)

    ancien_reflet = hf[hf.reflets_image > 0.15]
    planche([cv2.imread(c) for c in ancien_reflet.chemin.head(12)],
            [f"{p:.0%} saturés" for p in ancien_reflet.reflets_image.head(12)],
            cfg.RAPPORT / "ancien_reflets.png", colonnes=6, taille=3)

    hf = appliquer_regles(hf, empreintes, cfg)
    comptes = hf.rejet[hf.rejet != ""].value_counts().to_dict()
    journal(f"rejets : {comptes} | gardées : {(hf.rejet == '').sum()}")

    rej = hf[hf.rejet != ""].sort_values("rejet")
    imgs, titres = [], []
    for r in rej.head(18).itertuples():
        img = cv2.imread(r.chemin)
        x0, y0, x1, y1 = lire_boites(r.etiquette, img)[0].astype(int)
        imgs.append(img[max(y0, 0):y1, max(x0, 0):x1] if r.rejet in ("floue", "sombre") else img)
        titres.append(f"{r.rejet} ({r.nettete_tableau:.0f})" if r.rejet == "floue" else r.rejet)
    planche(imgs, titres, cfg.RAPPORT / "exemples_rejets.png", colonnes=6, taille=3)

    resume, n_ancienne_floue = faux_rejets(hf, cfg)
    ecrire_csv(cfg.TABLES / "annotees.csv", hf)
    e.bilan.update(rejets=comptes, gardees=int((hf.rejet == "").sum()), ancienne_regle_floue=n_ancienne_floue,
                   faux_rejets=json.loads(resume.to_json(orient="index")))
