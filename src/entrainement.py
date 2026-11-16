"""Entraînement équitable, évaluation (mAP, F1, matrice de confusion), courbes d'apprentissage."""
import re
from pathlib import Path

import numpy as np
import torch
import pandas as pd
import yaml
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer


# ---------------------------------------------------------------- même nombre d'images par époque
def cle_groupe(chemin):
    """« 123_1_copie2.jpg » et « 123_1.jpg » appartiennent au même groupe « 123_1 »."""
    return re.sub(r"_copie\d+$", "", Path(chemin).stem)


class UneVersionParGroupe:
    """Même nombre d'images par époque pour tous les modèles (commentaire du professeur sur E3).

    Groupe = une photo d'origine et ses copies (« 123_1.jpg », « 123_1_copie0.jpg »...). À chaque tirage, on prend
    UNE version au hasard du groupe : les copies changent d'une époque à l'autre.

    n_par_epoque : nombre d'images par époque, le même pour E1, E2, E3, E4 et les ablations (taille de
    l'entraînement de E2). Si le jeu compte plus de groupes (E4, avec ses milliers de photos vérifiées), chaque
    tirage prend un groupe au hasard parmi TOUS : chaque époque voit un nouvel échantillon de la réserve.
    Si le jeu en compte autant ou moins, chaque groupe passe une fois par époque.
    """

    def __init__(self, ds, n_par_epoque=None):
        self.ds = ds
        groupes = {}
        for i, f in enumerate(ds.im_files):
            groupes.setdefault(cle_groupe(f), []).append(i)
        self.groupes = list(groupes.values())
        self.n = min(n_par_epoque, len(self.groupes)) if n_par_epoque else len(self.groupes)
        self.reserve = len(self.groupes) > self.n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        membres = self.groupes[np.random.randint(len(self.groupes)) if self.reserve else i]
        return self.ds[membres[np.random.randint(len(membres))]]

    def __getattr__(self, nom):
        if nom in ("ds", "groupes", "n", "reserve") or nom.startswith("__"):
            raise AttributeError(nom)
        return getattr(self.ds, nom)


class EntraineurEquitable(DetectionTrainer):
    n_par_epoque = None      # fixé par entrainer() : le même pour tous les modèles

    def build_dataset(self, img_path, mode="train", batch=None):
        ds = super().build_dataset(img_path, mode, batch)
        return UneVersionParGroupe(ds, self.n_par_epoque) if mode == "train" else ds


def ecrire_yaml(chemin, train, val, test):
    contenu = {"train": [str(t) for t in train] if isinstance(train, (list, tuple)) else str(train),
               "val": str(val), "test": str(test), "names": {0: "tableau_nutritionnel"}}
    Path(chemin).write_text(yaml.safe_dump(contenu, allow_unicode=True))
    return Path(chemin)


def entrainer(nom, fichier_yaml, projet, modele="yolov8m.pt", n_par_epoque=None, **reglages):
    """Entraîne, reprend ou recharge un modèle. Tous les modèles partagent les mêmes réglages.
    best.pt existe dès la première époque : seul le fichier « fini » marque un entraînement complet.
    Après une coupure, l'entraînement repart de last.pt à l'époque où il s'était arrêté."""
    dossier = Path(projet) / nom
    poids, dernier, fini = dossier / "weights" / "best.pt", dossier / "weights" / "last.pt", dossier / "fini"
    if fini.exists() and poids.exists():
        print(f"{nom} : déjà entraîné, on recharge {poids}")
        return YOLO(poids)
    args = dict(model=modele, data=str(fichier_yaml), project=str(projet), name=nom, exist_ok=True,
                verbose=False, plots=True, **reglages)
    if dernier.exists():
        epoque = torch.load(dernier, map_location="cpu", weights_only=False).get("epoch", -1)
        if epoque >= 0:
            print(f"{nom} : reprise après l'époque {epoque + 1}", flush=True)
            args = dict(model=str(dernier), resume=str(dernier))
        elif poids.exists():  # last.pt d'un entraînement terminé (époque -1) : rien à refaire
            fini.write_text("ok")
            return YOLO(poids)
    EntraineurEquitable.n_par_epoque = n_par_epoque
    entraineur = EntraineurEquitable(overrides=args)
    entraineur.train()
    fini.write_text("ok")
    return YOLO(entraineur.best)


# ---------------------------------------------------------------- évaluation
def iou(a, b):
    """IoU entre chaque boîte de a (n,4) et de b (m,4) en x0 y0 x1 y1."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    x0 = np.maximum(a[:, None, 0], b[None, :, 0])
    y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2])
    y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    aire = lambda c: (c[:, 2] - c[:, 0]) * (c[:, 3] - c[:, 1])
    return inter / (aire(a)[:, None] + aire(b)[None, :] - inter + 1e-9)


def predire_dossier(modele, dossier_images, imgsz, lot=16):
    """Prédictions (conf >= 0,001) sur toutes les images : {nom: (boites, confiances)}."""
    sortie = {}
    fichiers = sorted(Path(dossier_images).glob("*.jpg"))
    for i in range(0, len(fichiers), lot):
        for f, r in zip(fichiers[i:i + lot], modele.predict([str(f) for f in fichiers[i:i + lot]], imgsz=imgsz,
                                                            conf=0.001, verbose=False)):
            sortie[f.stem] = (r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy())
    return sortie


def compter(predictions, verites, seuil_conf, seuil_iou=0.5):
    """Vrais positifs, faux positifs, faux négatifs par image, appariement glouton par confiance."""
    lignes = []
    for nom, vraies in verites.items():
        boites, conf = predictions.get(nom, (np.zeros((0, 4)), np.zeros(0)))
        garde = conf >= seuil_conf
        boites, conf = boites[garde][np.argsort(-conf[garde])], conf[garde]
        prises = np.zeros(len(vraies), bool)
        vp = 0
        if len(vraies) and len(boites):
            m = iou(boites, vraies)
            for i in range(len(boites)):
                j = np.argmax(np.where(prises, -1, m[i]))
                if not prises[j] and m[i, j] >= seuil_iou:
                    prises[j] = True
                    vp += 1
        lignes.append({"nom": nom, "vp": vp, "fp": len(boites) - vp, "fn": len(vraies) - vp})
    return pd.DataFrame(lignes)


def f1(c):
    vp, fp, fn = c.vp.sum(), c.fp.sum(), c.fn.sum()
    p = vp / max(vp + fp, 1)
    r = vp / max(vp + fn, 1)
    return {"precision": p, "rappel": r, "F1": 2 * p * r / max(p + r, 1e-9), "VP": int(vp), "FP": int(fp), "FN": int(fn)}


def meilleur_seuil(predictions, verites):
    """Seuil de confiance qui maximise le F1. On le choisit sur la VALIDATION, puis on le fixe pour le test."""
    seuils = np.round(np.arange(0.05, 0.96, 0.05), 2)
    scores = [f1(compter(predictions, verites, s))["F1"] for s in seuils]
    return float(seuils[int(np.argmax(scores))])


def intervalle_f1(c, n=2000, graine=0):
    """Intervalle de confiance à 95 % du F1 par rééchantillonnage des images (bootstrap)."""
    rng = np.random.default_rng(graine)
    tirages = [f1(c.iloc[rng.integers(0, len(c), len(c))])["F1"] for _ in range(n)]
    return np.percentile(tirages, [2.5, 97.5])


def map_ultralytics(modele, fichier_yaml, imgsz, projet, split="test", lot=16):
    m = modele.val(data=str(fichier_yaml), split=split, imgsz=imgsz, batch=lot, plots=False, verbose=False,
                   project=str(projet), name="eval", exist_ok=True)
    return {"mAP50": float(m.box.map50), "mAP50_95": float(m.box.map)}


def courbes(dossier_runs, noms):
    """Lit results.csv de chaque entraînement pour tracer les courbes d'apprentissage."""
    sortie = {}
    for nom in noms:
        f = Path(dossier_runs) / nom / "results.csv"
        if f.exists():
            d = pd.read_csv(f)
            d.columns = [c.strip() for c in d.columns]
            sortie[nom] = d
    return sortie
