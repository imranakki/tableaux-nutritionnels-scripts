"""Entraînements et évaluation, sur le serveur de l'école (GPU de 10 Go). Après `preparer.py --phase serveur`.

    python entrainer.py                    # tout, en sautant ce qui est déjà fini
    python entrainer.py --liste            # état de chaque partie
    EPOQUES=60 ABLATIONS=0 python entrainer.py   # plus court

Parties (chacune reprend après une coupure ; un entraînement coupé repart de son last.pt) :
 1. E1 brut, E2 propre, E3 copies, E4 plus : mêmes réglages, même nombre d'époques ET même nombre d'images par
    époque (taille de l'entraînement de E2). Correction demandée par le professeur au rapport préliminaire.
 2. Résultats sur le test : mAP, précision, rappel, F1 (seuil choisi sur la validation), intervalle de confiance
    du F1 (bootstrap), F1 sur la partie canadienne, matrices de confusion, courbes d'apprentissage.
 3. Robustesse : mAP@0,5 sur le test dégradé à niveaux fixes.
 4. Ablations : E3 sans une modification à la fois (ABLATIONS=1).
 5. Coins (Canny, Harris) et redressement par notre DLT, sur le test incliné par une homographie connue.
 6. Lecture OCR du tableau redressé : valeurs justes et taux d'erreur par caractère.
 7. Nos propres photos (si mes_photos/ existe), puis export : <TRAVAIL>/sortie.zip.

Réglages (variables d'environnement) : MODELE (yolov8m.pt), EPOQUES (100), LOT_FINAL (8 sur 10 Go), TAILLE
(1 024), ABLATIONS (1). Durée indicative sur 10 Go : environ 2 à 3 h par modèle de 100 époques.
"""
import argparse
import json
import shutil
import sys
import traceback
from pathlib import Path

import config as cfg     # en premier : règle les caches avant ultralytics

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from entrainement import (compter, courbes, entrainer, f1, intervalle_f1, iou, map_ultralytics, meilleur_seuil,
                          predire_dossier)
from etat import Etape, ecrire_csv, ecrire_json, ecrire_texte, journal, lire_json
from jeu_final import MODIFICATIONS, ecrire_yamls
from jeux import compter_images, planche
from outils import NIVEAUX, appliquer_H, coins_de, incliner, lire_boites, lire_exemple
from poids import poids_coco
from tables import lire_hf

FIG, RES = cfg.SORTIE / "figures", cfg.SORTIE / "resultats"
EXPERIENCES = ["E1_brut", "E2_propre", "E3_copies", "E4_plus"]
PROPRE = cfg.JEU / "propre"
LIEN_ABLATION = {"inclinaison": ("inclinaison", 0.4), "eclairage": ("eclairage", 0.3), "reflet": ("reflet", 1.0),
                 "flou": ("flou", 3), "bruit": ("bruit", 30)}

LEGENDE = """Colonnes du tableau de résultats (test commun, jamais vu à l'entraînement ni pour les choix)
modèle         : E1 brut (toutes les photos, sans filtre), E2 propre (photos gardées, filtre anti-repliement),
                 E3 copies (E2 + copies modifiées par les modèles du cours), E4 plus (E3 + photos à
                 pseudo-étiquettes vérifiées)
mAP50          : précision moyenne, une boîte est juste si IoU >= 0,5 avec la vraie boîte
mAP50_95       : moyenne des mAP pour IoU de 0,50 à 0,95 (exige des boîtes précises)
precision      : part des boîtes prédites qui sont justes (IoU >= 0,5), au seuil de confiance « seuil »
rappel         : part des vrais tableaux trouvés
F1             : 2 x précision x rappel / (précision + rappel)
F1 IC95 bas/haut : intervalle de confiance à 95 % du F1, 2 000 tirages des images du test (bootstrap)
VP, FP, FN     : tableaux trouvés, fausses détections, tableaux manqués
seuil          : seuil de confiance qui maximise le F1 sur la VALIDATION, puis fixé pour le test
F1 Canada      : F1 sur les seules photos de produits canadiens du test ; photos Canada : leur nombre
"""


def yamls():
    return ecrire_yamls(cfg.JEU)


def n_par_epoque():
    """Images par époque pour TOUS les modèles : taille de l'entraînement de E2."""
    return compter_images(PROPRE, "train")


def modele(nom, y):
    return entrainer(nom, y, cfg.RUNS, poids_coco(cfg, cfg.MODELE), n_par_epoque=n_par_epoque(),
                     **cfg.reglages_finaux())


def modeles_disponibles():
    from ultralytics import YOLO
    return {n: YOLO(cfg.RUNS / n / "weights" / "best.pt") for n in EXPERIENCES if (cfg.RUNS / n / "fini").exists()}


# ----------------------------------------------------------------------------------------------- 1
def p1_entrainements(e):
    y = yamls()
    n = n_par_epoque()
    journal(f"{cfg.MODELE}, {cfg.TAILLE} px, lot {cfg.LOT_FINAL}, {cfg.EPOQUES} époques, {n} images par époque "
            f"pour chaque modèle")
    for nom in EXPERIENCES:
        if nom not in y:
            journal(f"{nom} : jeu absent, sauté")
            continue
        journal(f"----- {nom} -----")
        modele(nom, y[nom])
    e.bilan.update(epoques=cfg.EPOQUES, images_par_epoque=n, modele=cfg.MODELE, lot=cfg.LOT_FINAL)


# ----------------------------------------------------------------------------------------------- 2
def verites(split):
    d = PROPRE / "images" / split
    return {p.stem: lire_boites(PROPRE / "labels" / split / f"{p.stem}.txt", cv2.imread(str(p))) for p in d.glob("*.jpg")}


def p2_resultats(e):
    y = yamls()
    hf = lire_hf(cfg)
    noms_canada = set(hf.nom[hf.canada & (hf.split == "test")])
    vraies_val, vraies_test = verites("val"), verites("test")
    lignes, comptes = [], {}
    for nom, m in modeles_disponibles().items():
        seuil = meilleur_seuil(predire_dossier(m, PROPRE / "images/val", cfg.TAILLE), vraies_val)
        c = compter(predire_dossier(m, PROPRE / "images/test", cfg.TAILLE), vraies_test, seuil)
        comptes[nom] = c
        bas, haut = intervalle_f1(c)
        can = c[c.nom.isin(noms_canada)]
        lignes.append({"modèle": nom, **map_ultralytics(m, y["test"], cfg.TAILLE, cfg.RUNS), **f1(c),
                       "F1 IC95 bas": bas, "F1 IC95 haut": haut, "seuil": seuil,
                       "F1 Canada": f1(can)["F1"] if len(can) else np.nan, "photos Canada": len(can)})
        journal(f"{nom} : {lignes[-1]}")
    res = pd.DataFrame(lignes)
    ecrire_csv(RES / "resultats_test.csv", res)
    ecrire_texte(RES / "resultats_test_legende.txt", LEGENDE)
    journal("\n" + res.round(3).to_string(index=False))

    fig, axes = plt.subplots(1, len(comptes), figsize=(3.4 * len(comptes), 3.2), squeeze=False)
    for ax, (nom, c) in zip(axes[0], comptes.items()):
        mat = np.array([[c.vp.sum(), c.fn.sum()], [c.fp.sum(), 0]])
        ax.imshow(mat, cmap="Blues")
        for (i, j), v in np.ndenumerate(mat):
            ax.text(j, i, "-" if (i, j) == (1, 1) else int(v), ha="center", va="center", fontsize=13)
        ax.set_xticks([0, 1], ["prédit : tableau", "prédit : rien"])
        ax.set_yticks([0, 1], ["vrai : tableau", "vrai : fond"])
        ax.set_title(nom)
    plt.suptitle("Matrices de confusion sur le test (IoU >= 0,5). La case « fond / rien » n'a pas de sens en détection.", fontsize=10)
    plt.tight_layout()
    fig.savefig(FIG / "matrices_confusion.png", dpi=150)
    plt.close(fig)

    c = courbes(cfg.RUNS, EXPERIENCES)
    fig, axes = plt.subplots(1, 3, figsize=(16, 3.8))
    for nom, d in c.items():
        axes[0].plot(d.epoch, d["train/box_loss"], label=nom)
        axes[1].plot(d.epoch, d["val/box_loss"], label=nom)
        axes[2].plot(d.epoch, d["metrics/mAP50-95(B)"], label=nom)
    for ax, t in zip(axes, ["perte des boîtes, entraînement", "perte des boîtes, validation", "mAP@0,5:0,95, validation"]):
        ax.set_title(t)
        ax.set_xlabel("époque")
        ax.grid(alpha=0.3)
    axes[0].legend()
    plt.tight_layout()
    fig.savefig(FIG / "courbes_apprentissage.png", dpi=150)
    plt.close(fig)
    # diagnostic sous- / sur-apprentissage, à citer au rapport
    diag = []
    for nom, d in c.items():
        v = d["val/box_loss"]
        diag.append({"modèle": nom, "mAP50_95 val max": d["metrics/mAP50-95(B)"].max(),
                     "époque du max": int(d.epoch[d["metrics/mAP50-95(B)"].idxmax()]),
                     "perte val min": v.min(), "perte val finale": v.iloc[-1],
                     "perte train, baisse sur les 10 dernières époques": d["train/box_loss"].iloc[-10] - d["train/box_loss"].iloc[-1]
                     if len(d) >= 10 else np.nan})
    diag = pd.DataFrame(diag)
    ecrire_csv(RES / "diagnostic_apprentissage.csv", diag)
    journal("diagnostic (perte val finale >> min : sur-apprentissage ; perte train encore en forte baisse : "
            "sous-apprentissage, ajouter des époques)\n" + diag.round(4).to_string(index=False))
    e.bilan["resultats"] = res.round(4).to_dict(orient="records")


# ----------------------------------------------------------------------------------------------- 3
def p3_robustesse(e):
    y = yamls()
    res = pd.read_csv(RES / "resultats_test.csv").set_index("modèle")
    lignes = []
    for nom, m in modeles_disponibles().items():
        for type_, niveaux in NIVEAUX.items():
            for niveau in niveaux:
                cle = f"rob_{type_}_{niveau}"
                if cle in y:
                    lignes.append({"type": type_, "niveau": niveau, "modèle": nom,
                                   **map_ultralytics(m, y[cle], cfg.TAILLE, cfg.RUNS)})
            lignes.append({"type": type_, "niveau": 1.0 if type_ == "eclairage" else 0.0, "modèle": nom,
                           "mAP50": res.loc[nom, "mAP50"], "mAP50_95": res.loc[nom, "mAP50_95"]})
    rob = pd.DataFrame(lignes).sort_values(["type", "modèle", "niveau"])
    ecrire_csv(RES / "robustesse.csv", rob)
    fig, axes = plt.subplots(1, len(NIVEAUX), figsize=(20, 3.8), sharey=True)
    for ax, type_ in zip(axes, NIVEAUX):
        for nom in rob["modèle"].unique():
            d = rob[(rob.type == type_) & (rob["modèle"] == nom)]
            ax.plot(d.niveau, d.mAP50, "o-", label=nom)
        ax.set_title(type_)
        ax.set_xlabel("niveau")
        ax.grid(alpha=0.3)
    axes[list(NIVEAUX).index("eclairage")].invert_xaxis()
    axes[0].set_ylabel("mAP@0,5")
    axes[0].legend()
    plt.tight_layout()
    fig.savefig(FIG / "robustesse.png", dpi=150)
    plt.close(fig)
    journal("\n" + rob.pivot_table(index=["type", "niveau"], columns="modèle", values="mAP50").round(3).to_string())


# ----------------------------------------------------------------------------------------------- 4
def p4_ablations(e):
    if not cfg.ABLATIONS:
        journal("ABLATIONS=0 : sautées")
        return
    y = yamls()
    rob = pd.read_csv(RES / "robustesse.csv")
    lignes = []
    for retiree in MODIFICATIONS:
        nom = f"E3_sans_{retiree}"
        if nom not in y:
            continue
        journal(f"----- {nom} -----")
        m = modele(nom, y[nom])
        t, n = LIEN_ABLATION[retiree]
        complet = rob[(rob.type == t) & (rob.niveau == n) & (rob["modèle"] == "E3_copies")].mAP50
        lignes.append({"modification retirée": retiree,
                       "test mAP50": map_ultralytics(m, y["test"], cfg.TAILLE, cfg.RUNS)["mAP50"],
                       "dégradation": f"{t} {n}",
                       "mAP50 dégradé": map_ultralytics(m, y[f"rob_{t}_{n}"], cfg.TAILLE, cfg.RUNS)["mAP50"],
                       "E3 complet, dégradé": complet.iat[0] if len(complet) else np.nan})
    ab = pd.DataFrame(lignes)
    if len(ab):
        ab["perte"] = ab["E3 complet, dégradé"] - ab["mAP50 dégradé"]
        ecrire_csv(RES / "ablations.csv", ab)
        journal("\n" + ab.round(3).to_string(index=False))


# ----------------------------------------------------------------------------------------------- 5
def meilleur_modele():
    """Choisi sur la VALIDATION (mAP@0,5:0,95), jamais sur le test."""
    y = yamls()
    choix = {n: map_ultralytics(m, y[n], cfg.TAILLE, cfg.RUNS, "val")["mAP50_95"] for n, m in modeles_disponibles().items()}
    nom = max(choix, key=choix.get)
    journal(f"mAP50-95 en validation : { {k: round(v, 3) for k, v in choix.items()} } -> meilleur : {nom}")
    ecrire_json(RES / "meilleur.json", {"meilleur": nom, "validation": choix})
    return nom


def p5_coins(e):
    from pipeline import erreur_coins, redresser, trouver_coins
    nom = meilleur_modele()
    m = modeles_disponibles()[nom]
    lignes, exemples = [], []
    for i, nom_img in enumerate(sorted(verites("test"))):
        img, b = lire_exemple(PROPRE, "test", nom_img)
        for force in (0.2, 0.4):
            inc, _, H = incliner(img, b[:1], force, "droite" if i % 2 else "gauche")
            vrais = appliquer_H(H, coins_de(*b[0]))
            p = m.predict(inc, imgsz=cfg.TAILLE, conf=0.25, verbose=False)[0].boxes.xyxy.cpu().numpy()
            if not len(p):
                lignes.append({"force": force, "methode": "non détecté", "erreur": np.nan})
                continue
            q, methode = trouver_coins(inc, p[np.argmax(iou(p, b[:1]).ravel())])
            lignes.append({"force": force, "methode": methode, "erreur": erreur_coins(q, vrais)})
            if force == 0.4 and len(exemples) < 8:
                red, _ = redresser(inc, q)
                vue = inc.copy()
                cv2.polylines(vue, [vrais.astype(np.int32)], True, (0, 255, 0), 4)
                cv2.polylines(vue, [q.astype(np.int32)], True, (0, 0, 255), 3)
                exemples += [vue, red]
    co = pd.DataFrame(lignes)
    co["< 5 %"], co["< 10 %"] = co.erreur < 0.05, co.erreur < 0.10
    ecrire_csv(RES / "coins.csv", co)
    reussite = float(co["< 10 %"].mean())
    journal(co.groupby("force")[["erreur", "< 5 %", "< 10 %"]].mean().round(3).to_string())
    journal(f"coins à moins de 10 % de la diagonale : {reussite:.0%} du test incliné (objectif : 80 %, "
            f"{'atteint' if reussite >= 0.8 else 'non atteint'})")
    planche(exemples, ["vrais coins (vert), trouvés (rouge)", "redressé par notre DLT"] * 4, FIG / "rectification.png")
    e.bilan.update(meilleur=nom, coins_moins_10pc=reussite)


# ----------------------------------------------------------------------------------------------- 6
def p6_ocr(e):
    from pipeline import (CHAMPS, cibles_off, comparer, distance_edition, extraire_valeurs, lire_redresse,
                          redresser, trouver_coins)
    nom = lire_json(RES / "meilleur.json")["meilleur"]
    m = modeles_disponibles()[nom]
    hf = lire_hf(cfg).set_index("nom")
    nut = lire_json(cfg.JEU / "nutriments_test.json", {})
    lignes, exemples = [], []
    for nom_img in sorted(verites("test")):
        orig = cv2.imread(str(cfg.JEU / "originaux_test" / f"{nom_img}.jpg"))
        img = cv2.imread(str(PROPRE / "images/test" / f"{nom_img}.jpg"))
        vrai = nut.get(str(hf.cle.get(nom_img, "")), {})
        par_portion = any(v.get("portion") is not None or v.get("valeur") is not None or v.get("portion_g")
                          for v in vrai.values()) if vrai else False
        if orig is None or not par_portion:
            continue
        r = m.predict(img, imgsz=cfg.TAILLE, conf=0.25, verbose=False)[0].boxes.xyxy.cpu().numpy()
        if not len(r):
            continue
        f = orig.shape[1] / img.shape[1]
        q, _ = trouver_coins(orig, r[0] * f)
        red, _ = redresser(orig, q, largeur_min=900)
        res, _ = lire_redresse(red, cfg.GPU)
        lues = extraire_valeurs(res)
        ok = comparer(lues, vrai)
        for champ in [c for c in CHAMPS if cibles_off(vrai.get(c))]:
            cibles = cibles_off(vrai.get(champ))
            lu = lues.get(champ)
            cer = min(distance_edition(f"{lu:g}", f"{c:g}") / len(f"{c:g}") for c in cibles) if lu is not None else 1.0
            lignes.append({"image": nom_img, "canada": bool(hf.canada.get(nom_img, False)), "champ": champ,
                           "lu": lu is not None, "juste": ok.get(champ, False), "cer": min(cer, 1.0)})
        if len(exemples) < 3:
            exemples.append((red, f"{nom_img} : " + ", ".join(f"{k}={v:g}" for k, v in list(lues.items())[:4])))
    ocr = pd.DataFrame(lignes, columns=["image", "canada", "champ", "lu", "juste", "cer"])
    ecrire_csv(RES / "ocr.csv", ocr)
    if len(ocr):
        par_champ = ocr.groupby("champ").agg(images=("image", "nunique"), lu=("lu", "mean"), juste=("juste", "mean"), cer=("cer", "mean"))
        ecrire_csv(RES / "ocr_par_champ.csv", par_champ.reset_index())
        journal(f"valeurs justes : {ocr.juste.mean():.0%} de {len(ocr)} valeurs ({ocr.image.nunique()} tableaux) ; "
                f"taux d'erreur par caractère : {ocr.cer.mean():.1%} (valeur manquante = 100 %), "
                f"{ocr[ocr.lu].cer.mean():.1%} sur les valeurs lues")
        e.bilan.update(valeurs=len(ocr), justes=float(ocr.juste.mean()), cer=float(ocr.cer.mean()))
    planche([x[0] for x in exemples], [x[1] for x in exemples], FIG / "ocr_exemples.png", colonnes=3, taille=5)


# ----------------------------------------------------------------------------------------------- 7
def p7_export(e):
    mes = cfg.RACINE / "mes_photos"
    if (mes / "labels/test").exists() and any((mes / "labels/test").glob("*.txt")):
        from jeu_final import _yaml
        t = mes.resolve() / "images/test"
        y = _yaml(cfg.CACHE / "mes_photos.yaml", t, t, t)
        res = pd.read_csv(RES / "resultats_test.csv").set_index("modèle")
        vraies = {p.stem: lire_boites(mes / "labels/test" / f"{p.stem}.txt", cv2.imread(str(p)))
                  for p in t.glob("*.jpg") if (mes / "labels/test" / f"{p.stem}.txt").exists()}
        lignes = [{"modèle": n, **map_ultralytics(m, y, cfg.TAILLE, cfg.RUNS),
                   **f1(compter(predire_dossier(m, t, cfg.TAILLE), vraies, res.loc[n, "seuil"]))}
                  for n, m in modeles_disponibles().items()]
        ecrire_csv(RES / "mes_photos.csv", pd.DataFrame(lignes))
    poids = cfg.SORTIE / "poids"
    poids.mkdir(exist_ok=True)
    for d in cfg.RUNS.iterdir():
        if (d / "fini").exists() and (d / "weights/best.pt").exists() and not d.name.startswith(("sigma", "chrono")):
            shutil.copy(d / "weights/best.pt", poids / f"{d.name}.pt")
            if (d / "results.csv").exists():
                shutil.copy(d / "results.csv", RES / f"courbe_{d.name}.csv")
    meilleur = lire_json(RES / "meilleur.json", {}).get("meilleur")
    if meilleur:
        shutil.copy(poids / f"{meilleur}.pt", poids / "meilleur.pt")
    shutil.copytree(cfg.RAPPORT, cfg.SORTIE / "rapport_preparation", dirs_exist_ok=True)
    resume = {p.stem: lire_json(p) for p in sorted(cfg.ETAT.glob("*.json"))}
    ecrire_json(RES / "resume.json", resume)
    archive = shutil.make_archive(str(cfg.TRAVAIL / "sortie"), "zip", cfg.SORTIE)
    journal(f"À télécharger : {archive} (figures, tableaux, poids ; meilleur.pt sert à la démo en temps réel)")


PARTIES = [("entr_1_entrainements", p1_entrainements), ("entr_2_resultats", p2_resultats),
           ("entr_3_robustesse", p3_robustesse), ("entr_4_ablations", p4_ablations), ("entr_5_coins", p5_coins),
           ("entr_6_ocr", p6_ocr), ("entr_7_export", p7_export)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--liste", action="store_true")
    p.add_argument("--refaire", type=int, help="refaire la partie N et les suivantes (les modèles finis restent)")
    a = p.parse_args()
    if a.liste:
        for i, (nom, _) in enumerate(PARTIES, 1):
            print(f"{i}  {'fini    ' if (cfg.ETAT / f'{nom}.json').exists() else 'à faire '} {nom}")
        return
    if not (cfg.JEU / "propre/images/train").exists():
        raise SystemExit("Pas de jeu propre : lancez d'abord `python preparer.py --phase serveur`.")
    if a.refaire:
        for nom, _ in PARTIES[a.refaire - 1:]:
            (cfg.ETAT / f"{nom}.json").unlink(missing_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    journal("=" * 20, cfg.resume(), f"| modèle final {cfg.MODELE}, lot {cfg.LOT_FINAL}, {cfg.EPOQUES} époques")
    for nom, f in PARTIES:
        if (cfg.ETAT / f"{nom}.json").exists():
            journal(f"{nom} : déjà fini, sauté")
            continue
        journal(f"===== {nom} =====")
        with Etape(cfg, nom) as e:
            try:
                f(e)
            except Exception:
                journal(f"ÉCHEC de {nom}. Corrigez puis relancez : le travail fait est gardé.")
                traceback.print_exc()
                sys.exit(1)
    journal("Entraînement et évaluation terminés.")


if __name__ == "__main__":
    main()
