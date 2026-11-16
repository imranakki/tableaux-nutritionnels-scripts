"""Chaîne complète après YOLO : coins du tableau, redressement par DLT, lecture OCR, extraction des valeurs."""
import re
import unicodedata

import cv2
import numpy as np

from outils import appliquer_H, coins_de, dlt


# ---------------------------------------------------------------- coins du tableau dans la boîte de YOLO
def ordonner(p):
    """Haut-gauche, haut-droite, bas-droite, bas-gauche."""
    p = np.asarray(p, float).reshape(4, 2)
    s, d = p.sum(1), p[:, 0] - p[:, 1]
    return np.array([p[np.argmin(s)], p[np.argmax(d)], p[np.argmax(s)], p[np.argmin(d)]])


def _canny_auto(gris):
    """Seuils de Canny tirés de la médiane des niveaux de gris (0,66 et 1,33 fois la médiane)."""
    m = np.median(gris)
    return cv2.Canny(gris, int(max(0, 0.66 * m)), int(min(255, 1.33 * m)))


def coins_canny(crop):
    """Plus grand contour à 4 côtés, trouvé sur les contours de Canny. None si aucun quadrilatère crédible."""
    gris = cv2.GaussianBlur(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    bords = cv2.dilate(_canny_auto(gris), np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(bords, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    aire_crop = crop.shape[0] * crop.shape[1]
    for c in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        if cv2.contourArea(c) < 0.35 * aire_crop:
            break
        perimetre = cv2.arcLength(c, True)
        for eps in (0.02, 0.03, 0.05):
            approx = cv2.approxPolyDP(c, eps * perimetre, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                return ordonner(approx.reshape(4, 2))
    return None


def coins_harris(crop):
    """Réponse de Harris : dans chaque quart du recadrage, le coin le plus fort proche du coin de la boîte."""
    gris = np.float32(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY))
    R = cv2.cornerHarris(gris, blockSize=5, ksize=3, k=0.04)
    h, w = R.shape
    if R.max() <= 0:
        return None
    coins = []
    for (cx, cy) in [(0, 0), (w, 0), (w, h), (0, h)]:
        x0, x1 = (0, w // 3) if cx == 0 else (2 * w // 3, w)
        y0, y1 = (0, h // 3) if cy == 0 else (2 * h // 3, h)
        zone = R[y0:y1, x0:x1]
        ys, xs = np.nonzero(zone > 0.05 * R.max())
        if len(xs) == 0:
            return None
        xs, ys = xs + x0, ys + y0
        i = np.argmin((xs - cx) ** 2 + (ys - cy) ** 2)  # le plus proche du coin de la boîte
        coins.append([xs[i], ys[i]])
    q = ordonner(coins)
    return q if cv2.contourArea(q.astype(np.float32)) > 0.35 * h * w else None


def trouver_coins(img, boite, marge=0.08):
    """Coins du tableau en pixels de l'image. Canny d'abord, Harris ensuite, sinon les coins de la boîte."""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = boite
    mx, my = marge * (x1 - x0), marge * (y1 - y0)
    X0, Y0 = int(max(0, x0 - mx)), int(max(0, y0 - my))
    X1, Y1 = int(min(w, x1 + mx)), int(min(h, y1 + my))
    crop = img[Y0:Y1, X0:X1]
    if crop.shape[0] < 16 or crop.shape[1] < 16:
        return coins_de(*boite), "boite"
    for methode, f in (("canny", coins_canny), ("harris", coins_harris)):
        q = f(crop)
        if q is not None:
            return q + [X0, Y0], methode
    return coins_de(*boite), "boite"


def redresser(img, coins, largeur_min=600):
    """Notre DLT : les 4 coins vont aux 4 coins d'un rectangle de mêmes proportions, puis warpPerspective."""
    c = ordonner(coins)
    largeur = max(np.linalg.norm(c[1] - c[0]), np.linalg.norm(c[2] - c[3]))
    hauteur = max(np.linalg.norm(c[3] - c[0]), np.linalg.norm(c[2] - c[1]))
    f = max(1.0, largeur_min / max(largeur, 1))
    W, H = int(largeur * f), int(hauteur * f)
    Hm = dlt(c, coins_de(0, 0, W, H))
    return cv2.warpPerspective(img, Hm, (W, H), flags=cv2.INTER_CUBIC), Hm


def erreur_coins(trouves, vrais):
    """Erreur moyenne des coins, en fraction de la diagonale du vrai tableau."""
    t, v = ordonner(trouves), ordonner(vrais)
    diag = np.linalg.norm(v[2] - v[0])
    return float(np.linalg.norm(t - v, axis=1).mean() / diag)


# ---------------------------------------------------------------- lecture OCR
_LECTEUR = None


def lecteur(gpu=True):
    global _LECTEUR
    if _LECTEUR is None:
        import bidi
        if not hasattr(bidi, "get_display"):   # python-bidi 0.4 (grappes Alliance) : la fonction est dans bidi.algorithm
            from bidi.algorithm import get_display
            bidi.get_display = get_display
        import easyocr
        import os
        dossier = os.environ.get("MODELES_OCR")   # où ranger les modèles EasyOCR (défaut : ~/.EasyOCR)
        _LECTEUR = easyocr.Reader(["fr", "en"], gpu=gpu, verbose=False,
                                  **({"model_storage_directory": dossier} if dossier else {}))
    return _LECTEUR


def lire(img, gpu=True):
    """Liste de (boîte, texte, confiance) triée de haut en bas."""
    res = lecteur(gpu).readtext(img, paragraph=False)
    return sorted(res, key=lambda r: (np.mean([p[1] for p in r[0]]), np.mean([p[0] for p in r[0]])))


def lire_redresse(img, gpu=True, assez=4):
    """Lit le tableau dans ses 4 orientations (0, 90, 180, 270 degrés) et garde celle qui donne le plus de mots
    nutritionnels. Beaucoup de tableaux sont imprimés de côté sur l'emballage."""
    meilleur, score_max = [], -1
    for k in range(4):
        res = lire(np.ascontiguousarray(np.rot90(img, k)), gpu)
        score = mots_nutrition([t for _, t, _ in res])
        if score > score_max:
            meilleur, score_max = res, score
        if score >= assez:
            break
    return meilleur, score_max


def sans_accent(t):
    return "".join(c for c in unicodedata.normalize("NFD", t.lower()) if unicodedata.category(c) != "Mn")


MOTS_NUTRITION = ["nutrition", "nutritive", "nutritionnelle", "calorie", "energie", "energy", "kcal", "kj",
                  "lipide", "fat", "gras", "glucide", "carbohydrate", "sucre", "sugar", "proteine", "protein",
                  "sodium", "sel", "salt", "fibre", "fiber", "cholesterol", "portion", "serving", "valeur"]


# Mots qu'on trouve dans un tableau nutritionnel mais presque jamais dans une liste d'ingrédients
# (une liste d'ingrédients contient souvent « sucre », « sel », « sodium », « protéine »).
MOTS_FORTS = ["nutrition", "nutritive", "calorie", "kcal", "lipide", "glucide", "carbohydrate", "cholesterol"]


def mots_forts(textes):
    tout = " ".join(sans_accent(t) for t in textes)
    return sum(1 for m in MOTS_FORTS if re.search(rf"\b{m}", tout))


def est_un_tableau(img, boite, gpu=True, mots_min=3, forts_min=2):
    """Vérification par OCR : la boîte contient-elle un tableau nutritionnel ?

    Au moins mots_min mots du vocabulaire nutritionnel, dont forts_min mots propres aux tableaux.
    Retourne (accepte, mots, forts).
    """
    x0, y0, x1, y1 = [int(round(v)) for v in boite]
    crop = img[max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0)]
    if crop.size == 0 or min(crop.shape[:2]) < 16:
        return False, 0, 0
    if crop.shape[1] > 1200:     # l'OCR n'a pas besoin de plus : on gagne du temps
        crop = cv2.resize(crop, (1200, int(crop.shape[0] * 1200 / crop.shape[1])), interpolation=cv2.INTER_AREA)
    elif crop.shape[1] < 800:    # petit tableau : agrandi, sinon l'OCR rate les lettres de quelques pixels
        crop = cv2.resize(crop, (800, int(crop.shape[0] * 800 / crop.shape[1])), interpolation=cv2.INTER_CUBIC)
    res, mots = lire_redresse(crop, gpu, assez=mots_min + 2)
    forts = mots_forts([t for _, t, _ in res])
    return mots >= mots_min and forts >= forts_min, mots, forts


def mots_nutrition(textes):
    """Nombre de mots du vocabulaire nutritionnel distincts trouvés : sert à vérifier une pseudo-boîte."""
    tout = " ".join(sans_accent(t) for t in textes)
    return sum(1 for m in MOTS_NUTRITION if re.search(rf"\b{m}", tout))


# ---------------------------------------------------------------- extraction des valeurs
CHAMPS = {
    "energy-kcal": ["calories", "calorie", "energie", "energy", "kcal"],
    "fat": ["lipides", "matieres grasses", "total fat", "fat", "graisses"],
    "saturated-fat": ["satures", "saturated", "acides gras satures"],
    "carbohydrates": ["glucides", "carbohydrate", "carbs"],
    "sugars": ["sucres", "sugars"],
    "fiber": ["fibres", "fibre", "fiber"],
    "proteins": ["proteines", "protein"],
    "sodium": ["sodium"],
    "salt": ["sel", "salt"],
}
_NOMBRE = re.compile(r"(\d+(?:[.,]\d+)?)\s*(kcal|cal|kj|mg|g)?", re.I)


def extraire_valeurs(resultats):
    """Pour chaque nutriment : premier nombre sur la même ligne, à droite du libellé.

    La ligne d'un mot = les mots dont le centre vertical est à moins d'une demi-hauteur de texte.
    Les valeurs sont rendues en g (mg divisé par 1 000) et en kcal.
    """
    mots = []
    for boite, texte, conf in resultats:
        b = np.array(boite, float)
        mots.append({"t": sans_accent(texte), "x": b[:, 0].min(), "x1": b[:, 0].max(),
                     "y": b[:, 1].mean(), "h": b[:, 1].max() - b[:, 1].min()})
    valeurs = {}
    for champ, libelles in CHAMPS.items():
        for m in mots:
            if champ in valeurs or not any(l in m["t"] for l in libelles):
                continue
            if champ == "fat" and ("satur" in m["t"] or "from fat" in m["t"] or "lipides" not in m["t"]
                                   and "calories" in m["t"]):
                continue
            candidats = [m] + sorted([o for o in mots if o is not m and abs(o["y"] - m["y"]) < 0.6 * max(m["h"], 1)
                                      and o["x"] >= m["x"]], key=lambda o: o["x"])
            for o in candidats:
                texte = o["t"].split(next((l for l in libelles if l in o["t"]), ""), 1)[-1] if o is m else o["t"]
                for nombre, unite in _NOMBRE.findall(texte):
                    unite = unite.lower()
                    # EasyOCR lit souvent le « g » collé au nombre comme un 9 : « 33g » devient « 339 ».
                    if not unite and champ not in ("energy-kcal",) and len(nombre) >= 2 and nombre.endswith("9") \
                            and o["t"].strip().endswith(nombre):
                        nombre = nombre[:-1].rstrip(".,")
                        unite = "g"
                    if not nombre:
                        continue
                    v = float(nombre.replace(",", "."))
                    if champ == "energy-kcal" and unite == "kj":
                        continue
                    if unite == "mg":
                        v /= 1000
                    valeurs[champ] = v
                    break
                if champ in valeurs:
                    break
    return valeurs


def distance_edition(a, b):
    """Distance de Levenshtein : nombre minimal d'insertions, suppressions et substitutions de caractères."""
    precedente = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        courante = [i]
        for j, cb in enumerate(b, 1):
            courante.append(min(precedente[j] + 1, courante[j - 1] + 1, precedente[j - 1] + (ca != cb)))
        precedente = courante
    return precedente[-1]


def cibles_off(ref):
    """Valeurs déclarées sur Open Food Facts pour un nutriment : pour 100 g, par portion (déclarée, ou calculée
    avec la taille de la portion) et telle que saisie par le bénévole (souvent la valeur imprimée)."""
    ref = ref or {}
    valeur = ref.get("valeur")
    unite = (ref.get("unite") or "").lower()
    if valeur is not None and unite in ("mg", "µg"):   # 100g et portion sont en g ; la valeur saisie garde son unité
        valeur = valeur / (1000 if unite == "mg" else 1e6)
    cibles = [ref.get("100g"), ref.get("portion"), valeur]
    if ref.get("100g") is not None and ref.get("portion_g"):
        cibles.append(ref["100g"] * ref["portion_g"] / 100)
    return [x for x in cibles if x is not None]


def comparer(lues, vraies, tolerance=0.05):
    """Une valeur lue est juste si elle égale une valeur déclarée (cibles_off), à 5 % ou 0,1 près."""
    sortie = {}
    for champ, v in lues.items():
        cibles = cibles_off(vraies.get(champ))
        if cibles:
            sortie[champ] = any(abs(v - c) <= max(tolerance * abs(c), 0.1) for c in cibles)
    return sortie


def analyser(img, modele, imgsz=1024, conf=0.25, ocr=True, gpu=True):
    """Image -> boîtes YOLO -> coins -> tableau redressé -> texte -> valeurs. Utilisé par la démo en temps réel."""
    r = modele.predict(img, imgsz=imgsz, conf=conf, verbose=False)[0]
    sortie = []
    for boite, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
        coins, methode = trouver_coins(img, boite)
        redresse, _ = redresser(img, coins)
        item = {"boite": boite, "conf": float(c), "coins": coins, "methode": methode, "redresse": redresse}
        if ocr:
            res, item["mots"] = lire_redresse(redresse, gpu)
            item["texte"] = [t for _, t, _ in res]
            item["valeurs"] = extraire_valeurs(res)
        sortie.append(item)
    return sortie


__all__ = ["cibles_off", "trouver_coins", "redresser", "erreur_coins", "lire", "lire_redresse", "mots_nutrition", "extraire_valeurs",
           "comparer", "analyser", "ordonner", "appliquer_H", "CHAMPS", "distance_edition"]
