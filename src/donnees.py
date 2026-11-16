"""Données : jeu Hugging Face annoté, photos Open Food Facts supplémentaires, mesures de qualité."""
import csv
import io
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

UA = {"User-Agent": "GIF7001-Equipe11/1.0 (projet universitaire, Universite Laval)"}
HF_DEPOT = "openfoodfacts/nutrition-table-detection"
HF_VALEURS = "openfoodfacts/nutrient-detection-layout"


# ---------------------------------------------------------------- Hugging Face (annotations humaines)
def telecharger_hf(dossier):
    """Télécharge le jeu annoté (parquet) et l'écrit en images + boîtes. Une seule classe : tableau.

    Retourne un DataFrame : nom, produit, chemin, etiquette.
    Les 4 classes d'origine (nutrition-table, -small, -small-energy, -text) sont toutes des tableaux.
    """
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download

    dossier = Path(dossier)
    index = dossier / "index_hf.csv"
    if index.exists():
        return pd.read_csv(index, dtype=str)
    local = snapshot_download(HF_DEPOT, repo_type="dataset", allow_patterns=["data/*.parquet"],
                              local_dir=dossier / "parquet")
    (dossier / "images").mkdir(parents=True, exist_ok=True)
    (dossier / "labels").mkdir(parents=True, exist_ok=True)
    lignes = []
    for f in sorted(Path(local, "data").glob("*.parquet")):
        for lot in pq.ParquetFile(f).iter_batches(batch_size=32):
            for r in lot.to_pylist():
                nom = r["image_id"]
                chemin = dossier / "images" / f"{nom}.jpg"
                chemin.write_bytes(r["image"]["bytes"])
                # bbox HF : (y_min, x_min, y_max, x_max) normalisés -> YOLO : (cx, cy, w, h)
                boites = [f"0 {(x0 + x1) / 2:.6f} {(y0 + y1) / 2:.6f} {x1 - x0:.6f} {y1 - y0:.6f}"
                          for (y0, x0, y1, x1) in r["objects"]["bbox"]]
                etiquette = dossier / "labels" / f"{nom}.txt"
                etiquette.write_text("\n".join(boites) + "\n")
                produit = (r.get("meta") or {}).get("barcode") or nom.split("_")[0]
                lignes.append({"nom": nom, "produit": str(produit), "chemin": str(chemin), "etiquette": str(etiquette)})
    df = pd.DataFrame(lignes).drop_duplicates("nom").reset_index(drop=True)
    df.to_csv(index, index=False)
    return df


# ---------------------------------------------------------------- nutrient-detection-layout (valeurs annotées)
def telecharger_valeurs(dossier, exclus=()):
    """Photos Open Food Facts où un humain a encadré chaque valeur nutritive (« 365 kcal », « 3,6 g »...).

    Pas de boîte du tableau entier : seulement les valeurs. On garde, pour chaque photo, les boîtes des valeurs
    (fractions de l'image, x0 y0 x1 y1). Elles servent plus tard à VÉRIFIER la boîte proposée par notre modèle.
    Les produits de validation et de test (exclus) sont écartés.
    """
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download

    dossier = Path(dossier)
    index = dossier / "index_valeurs.csv"
    if index.exists():
        return pd.read_csv(index, dtype={"nom": str, "produit": str})
    local = snapshot_download(HF_VALEURS, repo_type="dataset", allow_patterns=["data/*.parquet"],
                              local_dir=dossier / "parquet")
    (dossier / "images").mkdir(parents=True, exist_ok=True)
    exclus = {str(e).lstrip("0") for e in exclus}
    lignes, ecartees = [], {"sans_tableau": 0, "sans_valeur": 0, "produit_val_test": 0}
    for f in sorted(Path(local, "data").glob("*.parquet")):
        for lot in pq.ParquetFile(f).iter_batches(batch_size=32):
            for r in lot.to_pylist():
                meta = r["meta"] or {}
                code = str(meta.get("barcode") or "")
                if meta.get("no_nutrition_table"):
                    ecartees["sans_tableau"] += 1
                    continue
                if code.lstrip("0") in exclus:
                    ecartees["produit_val_test"] += 1
                    continue
                valeurs = [[v / 1000 for v in b] for b, t in zip(r["bboxes"], r["ner_tags"]) if t != 0]
                if not valeurs:
                    ecartees["sans_valeur"] += 1
                    continue
                nom = f"val_{code}_{meta.get('image_id', len(lignes))}"
                chemin = dossier / "images" / f"{nom}.jpg"
                chemin.write_bytes(r["image"]["bytes"])
                lignes.append({"nom": nom, "produit": code, "chemin": str(chemin), "valeurs": json.dumps(valeurs)})
    df = pd.DataFrame(lignes).drop_duplicates("nom").reset_index(drop=True)
    df.to_csv(index, index=False)
    print("écartées :", ecartees)
    return df


def verifier_boites(boites, valeurs, w, h, marge=0.02):
    """Accepte les boîtes du modèle si le centre de CHAQUE valeur annotée tombe dans une des boîtes.

    boites : pixels x0 y0 x1 y1. valeurs : fractions x0 y0 x1 y1. Une valeur hors de toute boîte = boîte fausse.
    """
    if len(boites) == 0:
        return False
    b = np.asarray(boites, dtype=float).copy()
    b[:, [0, 2]] += np.array([-1, 1]) * marge * w
    b[:, [1, 3]] += np.array([-1, 1]) * marge * h
    v = np.asarray(valeurs, dtype=float)
    cx, cy = (v[:, 0] + v[:, 2]) / 2 * w, (v[:, 1] + v[:, 3]) / 2 * h
    dedans = (cx[:, None] >= b[:, 0]) & (cx[:, None] <= b[:, 2]) & (cy[:, None] >= b[:, 1]) & (cy[:, None] <= b[:, 3])
    return bool(dedans.any(axis=1).all())


# ---------------------------------------------------------------- Open Food Facts en bloc (aucune API, aucune limite)
# Base complète : openfoodfacts/product-database (food.parquet, 8 Go, 4,9 M produits) sur Hugging Face.
# Photos : seau public AWS Open Data « openfoodfacts-images ». Aucun proxy ni contournement de limite.
S3 = "https://openfoodfacts-images.s3.eu-west-3.amazonaws.com/data"
NUTRIMENTS = ["energy-kcal", "energy-kj", "fat", "saturated-fat", "carbohydrates", "sugars", "fiber",
              "proteins", "salt", "sodium"]


def chemin_produit(code):
    code = str(code)
    if len(code) <= 13:
        code = code.zfill(13)
        return f"{code[0:3]}/{code[3:6]}/{code[6:9]}/{code[9:]}"
    return code


def lire_base_off(dossier, max_groupes=None):
    """Lit food.parquet colonne par colonne et garde les produits qui ont une photo « nutrition ».

    Retourne un DataFrame : code, canada (bool), imgids (photos nutrition, séparées par « ; »),
    nutriments (json : valeurs pour 100 g et par portion, vérité terrain pour l'OCR),
    selection (json : clé, révision et taille de la photo nutrition choisie, taille de la photo brute).
    Une sélection plus petite que la photo brute = un bénévole a recadré le tableau (voir recadrages.py).
    """
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    dossier = Path(dossier)
    dossier.mkdir(parents=True, exist_ok=True)
    sortie = dossier / "base_off_nutrition_v3.parquet"   # v3 : + sélection recadrée
    if sortie.exists():
        return pd.read_parquet(sortie)
    if max_groupes:  # mode rapide : lecture à distance de quelques groupes, sans télécharger les 8 Go
        import fsspec
        chemin = None
        pf = pq.ParquetFile(fsspec.open("https://huggingface.co/datasets/openfoodfacts/product-database/resolve/main/"
                                        "food.parquet", block_size=2 ** 24).open())
        groupes = np.linspace(0, pf.num_row_groups - 1, max_groupes).astype(int)
    else:
        chemin = hf_hub_download("openfoodfacts/product-database", "food.parquet", repo_type="dataset",
                                 local_dir=dossier)
        pf = pq.ParquetFile(chemin)
        groupes = range(pf.num_row_groups)
    lignes = []
    for g in groupes:
        t = pf.read_row_group(g, columns=["code", "countries_tags", "images", "nutriments", "serving_quantity"]).to_pylist()
        for r in t:
            ids = sorted({str(im["imgid"]) for im in (r["images"] or [])
                          if im.get("key", "").startswith("nutrition") and im.get("imgid") is not None})
            if not ids or not r["code"]:
                continue
            portion_g = r.get("serving_quantity")
            try:
                portion_g = float(portion_g) if portion_g else None
            except (TypeError, ValueError):
                portion_g = None
            nut = {n["name"]: {"100g": n.get("100g"), "portion": n.get("serving"), "valeur": n.get("value"),
                               "portion_g": portion_g, "unite": n.get("unit")}
                   for n in (r["nutriments"] or []) if n.get("name") in NUTRIMENTS}
            selection = None
            brutes = {im["key"]: (im.get("sizes") or {}).get("full") for im in r["images"] if im.get("key", "").isdigit()}
            for im in r["images"]:
                taille = (im.get("sizes") or {}).get("full")
                brute = brutes.get(str(im.get("imgid")))
                if im.get("key", "").startswith("nutrition") and taille and brute and im.get("rev") is not None:
                    selection = {"cle": im["key"], "rev": im["rev"], "imgid": im["imgid"], "w": taille["w"],
                                 "h": taille["h"], "brute_w": brute["w"], "brute_h": brute["h"]}
                    break
            lignes.append({"code": r["code"], "canada": "en:canada" in (r["countries_tags"] or []),
                           "imgids": ";".join(ids), "nutriments": json.dumps(nut),
                           "selection": json.dumps(selection) if selection else ""})
        if g % 500 == 0:
            print(f"groupe {g}/{pf.num_row_groups} : {len(lignes)} produits avec photo nutrition", flush=True)
    df = pd.DataFrame(lignes).drop_duplicates("code")
    df.to_parquet(sortie)
    if chemin:
        Path(chemin).unlink()  # 8 Go libérés : on ne garde que l'extrait
    return df


def telecharger_s3(dossier, taches, fils=32, cote_max=1280):
    """taches : liste de (code, imgid). Photos du seau public, réduites à cote_max px dès la réception.

    Réduction avec filtre gaussien sigma = f/2 avant sous-échantillonnage (Nyquist) : 10 000 photos tiennent
    dans environ 3 Go au lieu de 25 Go. Retourne un DataFrame nom, produit, chemin.
    """
    from outils import reduire
    dossier = Path(dossier)
    (dossier / "images").mkdir(parents=True, exist_ok=True)

    def une(t):
        code, imgid = t
        dest = dossier / "images" / f"off_{code}_{imgid}.jpg"
        if not dest.exists():
            for essai in range(3):
                try:
                    with urllib.request.urlopen(urllib.request.Request(
                            f"{S3}/{chemin_produit(code)}/{imgid}.jpg", headers=UA), timeout=60) as r:
                        img = cv2.imdecode(np.frombuffer(r.read(), np.uint8), cv2.IMREAD_COLOR)
                    if img is None:
                        return None
                    # écriture atomique : un fichier à moitié écrit (coupure) ne passe jamais pour une photo finie
                    temp = dest.with_name(dest.stem + ".part.jpg")
                    cv2.imwrite(str(temp), reduire(img, cote_max), [cv2.IMWRITE_JPEG_QUALITY, 92])
                    temp.replace(dest)
                    break
                except Exception:
                    time.sleep(2 * (essai + 1))
            else:
                return None
        return {"nom": dest.stem, "produit": str(code), "chemin": str(dest)}

    lignes = []
    with ThreadPoolExecutor(fils) as ex:
        for i, r in enumerate(ex.map(une, taches), 1):
            if r:
                lignes.append(r)
            if i % 1000 == 0:
                print(f"{i}/{len(taches)} photos", flush=True)
    return pd.DataFrame(lignes)


# ---------------------------------------------------------------- mesures de qualité
LARGEUR_TABLEAU = 512   # le tableau est remis à cette largeur avant les mesures
SEUIL_SATURE = 250      # un capteur 8 bits plafonne à 255 ; la compression JPEG étale ce plafond sur 250-255


def decouper_tableau(gris, boite):
    x0, y0, x1, y1 = [int(round(v)) for v in boite]
    h, w = gris.shape
    crop = gris[max(y0, 0):min(y1, h), max(x0, 0):min(x1, w)]
    if crop.size == 0 or crop.shape[1] < 8 or crop.shape[0] < 8:
        return None
    f = LARGEUR_TABLEAU / crop.shape[1]
    inter = cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC
    return cv2.resize(crop, (LARGEUR_TABLEAU, max(8, round(crop.shape[0] * f))), interpolation=inter)


def nettete_tableau(tab):
    """Variance du laplacien, mesurée sur le tableau remis à 512 px de large.

    Un tableau compte toujours une vingtaine de lignes. À largeur fixe, le texte a donc à peu près la même taille
    partout : un gros plan n'est plus pénalisé (défaut du rapport préliminaire).
    """
    return cv2.Laplacian(tab, cv2.CV_64F).var()


def reflet_tableau(tab, rayon=15):
    """Part du tableau couverte par une tache saturée pleine.

    Pixels >= 250 puis ouverture morphologique par un disque de 31 px (6 % de la largeur).
    Le fond blanc entre les lignes de texte forme des bandes minces : l'ouverture les efface.
    Un reflet spéculaire forme une tache pleine : elle survit. Les étiquettes à fond blanc ne sont plus rejetées.
    """
    sature = (tab >= SEUIL_SATURE).astype(np.uint8)
    disque = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rayon + 1, 2 * rayon + 1))
    return cv2.morphologyEx(sature, cv2.MORPH_OPEN, disque).mean()


def empreinte(gris):
    """dHash 64 bits : image 9x8, chaque pixel plus clair que son voisin de droite ?"""
    petit = cv2.resize(gris, (9, 8), interpolation=cv2.INTER_AREA)
    return (petit[:, 1:] > petit[:, :-1]).flatten()


def mesurer(chemin, boites):
    """Mesures sur l'image entière (ancienne règle) et sur le tableau (nouvelle règle)."""
    gris = cv2.imread(str(chemin), cv2.IMREAD_GRAYSCALE)
    f = max(gris.shape) / 1024
    petit = cv2.resize(gris, (round(gris.shape[1] / f), round(gris.shape[0] / f)), interpolation=cv2.INTER_AREA) if f > 1 else gris
    m = {"taille": max(gris.shape),
         "nettete_image": cv2.Laplacian(petit, cv2.CV_64F).var(),
         "reflets_image": (petit >= SEUIL_SATURE).mean(),
         "luminosite_image": petit.mean()}
    m["largeur_tableau"] = float((boites[:, 2] - boites[:, 0]).min()) if len(boites) else 0.0
    tabs = [t for t in (decouper_tableau(gris, b) for b in boites) if t is not None]
    if tabs:
        m["nettete_tableau"] = min(nettete_tableau(t) for t in tabs)
        m["reflets_tableau"] = max(reflet_tableau(t) for t in tabs)
        m["luminosite_tableau"] = min(t.mean() for t in tabs)
    else:
        m["nettete_tableau"] = m["reflets_tableau"] = m["luminosite_tableau"] = np.nan
    return m, empreinte(petit)


def histogramme_haut(chemins, n=200):
    """Nombre de pixels par niveau 230-255 sur n images : montre le plafond du capteur étalé par le JPEG."""
    total = np.zeros(256)
    for c in chemins[:n]:
        gris = cv2.imread(str(c), cv2.IMREAD_GRAYSCALE)
        total += np.bincount(gris.ravel(), minlength=256)
    return total


def separer_par_produit(produits, rng, parts=(0.70, 0.15, 0.15)):
    """Toutes les photos d'un produit restent dans le même ensemble."""
    produits = np.array(sorted(set(produits)))
    rng.shuffle(produits)
    n = len(produits)
    return {p: ("train" if i < parts[0] * n else "val" if i < (parts[0] + parts[1]) * n else "test")
            for i, p in enumerate(produits)}
