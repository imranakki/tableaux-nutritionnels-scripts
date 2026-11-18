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


# Lignes d'un tableau canadien, dans l'ordre réglementaire : (clé, nom affiché, sous-ligne, libellés sans accent)
LIGNES = [
    ("portion", "Portion", False, [r"portion", r"serving", r"pour \d"]),
    ("calories", "Calories", False, [r"calories?", r"energie", r"energy"]),
    ("lipides", "Lipides", False, [r"lipides?", r"fat", r"matieres grasses"]),
    ("satures", "saturés", True, [r"satur\w*", r"sabrat\w*"]),
    ("trans", "trans", True, [r"trans", r"tans"]),
    ("glucides", "Glucides", False, [r"glucides?", r"carbohydrates?"]),
    ("fibres", "Fibres", True, [r"fibres?", r"fiber"]),
    ("sucres", "Sucres", True, [r"sucres?", r"sugars?"]),
    ("proteines", "Protéines", False, [r"proteines?", r"proteins?"]),
    ("cholesterol", "Cholestérol", False, [r"cholesterol"]),
    ("sodium", "Sodium", False, [r"sodium"]),
    ("potassium", "Potassium", False, [r"potassium"]),
    ("calcium", "Calcium", False, [r"calcium"]),
    ("fer", "Fer", False, [r"fer", r"iron"]),
]
EXTRAS = [("vitamine a", "Vitamine A", r"vitamin[e]? a"), ("vitamine c", "Vitamine C", r"vitamin[e]? c"),
          ("vitamine d", "Vitamine D", r"vitamin[e]? d"), ("magnesium", "Magnésium", r"magnesium"),
          ("phosphore", "Phosphore", r"phosphor\w*"), ("zinc", "Zinc", r"zinc")]
# Valeurs quotidiennes canadiennes (Règlement sur les aliments et drogues, 2016) et maximum plausible par portion,
# dans l'unité imprimée : servent à remettre la virgule que l'OCR perd (« 2.25 mg » lu « 225 mg »).
VQ = {"lipides": (75, "g"), "fibres": (28, "g"), "sucres": (100, "g"), "sodium": (2300, "mg"),
      "potassium": (3400, "mg"), "calcium": (1300, "mg"), "fer": (18, "mg")}
MAXIMUM = {"lipides": 100, "satures": 50, "trans": 10, "glucides": 150, "fibres": 50, "sucres": 150,
           "proteines": 100, "cholesterol": 500, "sodium": 5000, "potassium": 5000, "calcium": 2000, "fer": 40}
# ordre de recherche : les sous-lignes d'abord (« saturés » contient souvent « lipides » sur la même ligne)
_ORDRE = sorted(range(len(LIGNES)), key=lambda i: not LIGNES[i][2])
_QUANTITE = re.compile(r"(\d+(?:[.,]\d+)?)\s*(kcal|cal|kj|mg|mcg|µg|ug|g|ml)?(?![\d%])", re.I)
_POURCENT = re.compile(r"(\d+(?:[.,]\d+)?)\s*%")


def _cle_ligne(texte):
    t = sans_accent(texte)
    for i in _ORDRE:
        cle, nom, sous, motifs = LIGNES[i]
        if any(re.search(rf"\b{m}\b", t) for m in motifs):
            return cle, nom, sous
    for cle, nom, motif in EXTRAS:
        if re.search(rf"\b{motif}\b", t):
            return cle, nom, False
    return None


def _quantite(reste, cle):
    reste = _POURCENT.sub(" ", reste)
    if cle not in ("calories", "portion"):
        reste = re.sub(r"(\d)\s+9\b", r"\1 g", reste)          # « 33 9 » : le « g » lu comme un 9
    for nombre, unite in _QUANTITE.findall(reste):
        unite = unite.lower()
        if not unite and cle not in ("calories", "portion") and len(nombre) >= 2 and nombre.endswith("9"):
            nombre, unite = nombre[:-1].rstrip(".,"), "g"            # « 59 » : 5 g
        if nombre:
            return f"{nombre.replace(',', '.')} {unite}".strip()
    return ""


def _motifs(cle):
    return next((m for c, _, _, m in LIGNES if c == cle), None) or [m for c, _, m in EXTRAS if c == cle]


def _apres_libelle(texte, cle):
    """Le texte après le DERNIER libellé de la ligne : « Carbohydrate / Glucides 33 g », où l'OCR lit souvent
    la barre « / » comme un 1, donne « 33 g » et non « 1 »."""
    t = sans_accent(texte)
    fins = [m.end() for motif in _motifs(cle) for m in re.finditer(rf"\b{motif}\b", t)]
    return t[max(fins):] if fins else t


def _remettre_virgule(cle, quantite, vq):
    """« 225 mg » avec 13 % de VQ pour le fer : 2.25 mg. Garde la lecture si elle est cohérente."""
    m = re.fullmatch(r"(\d+)\s*(mg|g)?", quantite or "")
    if not m or len(m.group(1)) < 2 or cle not in MAXIMUM:
        return quantite
    chiffres, unite = m.group(1), m.group(2) or ""
    candidats = [chiffres] + [f"{chiffres[:i]}.{chiffres[i:]}" for i in range(len(chiffres) - 1, 0, -1)]
    pc = float(vq.split()[0]) if vq else None
    if pc and cle in VQ and unite == VQ[cle][1]:
        attendu = pc * VQ[cle][0] / 100                  # quantité que le % annonce
        ecart = lambda c: abs(float(c) - attendu) / max(attendu, 1e-6)
        meilleur = min(candidats, key=ecart)
        if ecart(chiffres) > 0.5 and ecart(meilleur) <= 0.5:
            return f"{meilleur} {unite}".strip()
        return quantite
    if float(chiffres) > MAXIMUM[cle]:
        plausibles = [c for c in candidats if float(c) <= MAXIMUM[cle]]
        if plausibles:
            return f"{plausibles[0]} {unite}".strip()
    return quantite


def lignes_tableau(resultats):
    """Toutes les lignes d'un tableau canadien (portion, calories, 12 nutriments, vitamines lues) avec quantité
    et % de la valeur quotidienne. Une ligne non lue garde des champs vides.

    Les mots dont le centre vertical est à moins d'une demi-hauteur de texte forment une ligne. Une ligne de
    nombres seuls complète la ligne d'au-dessus. Sert à l'affichage : l'évaluation de l'OCR garde extraire_valeurs.
    """
    mots = []
    for boite, texte, conf in resultats:
        b = np.array(boite, float)
        mots.append({"t": texte.strip(), "x": b[:, 0].min(), "y": b[:, 1].mean(), "h": b[:, 1].max() - b[:, 1].min()})
    trouvees = {}
    if mots:
        hauteur = float(np.median([m["h"] for m in mots])) or 1.0
        groupes = []
        for m in sorted(mots, key=lambda m: m["y"]):
            if groupes and abs(m["y"] - groupes[-1]["y"]) < 0.5 * hauteur:
                groupes[-1]["mots"].append(m)
                groupes[-1]["y"] = np.mean([o["y"] for o in groupes[-1]["mots"]])
            else:
                groupes.append({"y": m["y"], "mots": [m]})
        derniere = None
        for g in groupes:
            texte = " ".join(o["t"] for o in sorted(g["mots"], key=lambda o: o["x"]) if o["t"])
            debut = re.search(r"\d", texte)
            libelle, reste = (texte[:debut.start()], texte[debut.start():]) if debut else (texte, "")
            ligne = _cle_ligne(libelle) if libelle.strip(" :.-/|_") else None
            if ligne is None and debut:              # « 1 Glucides 33 g » : un chiffre parasite avant le libellé
                ligne = _cle_ligne(texte)
            if ligne is None:
                if derniere and not libelle.strip(" :.-/|_") and reste:      # nombres seuls : ligne d'au-dessus
                    d = trouvees[derniere]
                    d["quantite"] = d["quantite"] or _quantite(reste, derniere)
                    pc = _POURCENT.findall(reste)
                    d["vq"] = d["vq"] or (f"{pc[-1]} %" if pc else "")
                continue
            cle, nom, sous = ligne
            derniere = cle
            if cle in trouvees and trouvees[cle]["quantite"]:
                continue
            if cle == "portion":     # « Serving Size 1 bun (63 g) » : du libellé jusqu'à la parenthèse fermante
                m = re.search(r"(?i)(?:serving size|serving|portion|pour)\s*(.*?\))", texte)
                quantite = re.sub(r"(\d)\s*9\)", r"\1 g)", m.group(1) if m else reste).strip(" :")
            else:
                reste = _apres_libelle(texte, cle)
                quantite = _quantite(reste, cle)
            pc = _POURCENT.findall(reste)
            trouvees[cle] = {"cle": cle, "nom": nom, "sous": sous, "quantite": quantite,
                             "vq": f"{pc[-1]} %" if pc else ""}
    for d in trouvees.values():
        d["quantite"] = _remettre_virgule(d["cle"], d["quantite"], d["vq"])
    lignes = [trouvees.get(cle, {"cle": cle, "nom": nom, "sous": sous, "quantite": "", "vq": ""})
              for cle, nom, sous, _ in LIGNES]
    return lignes + [trouvees[cle] for cle, _, _ in EXTRAS if cle in trouvees]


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
