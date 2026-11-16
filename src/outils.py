"""Outils communs : chemins, lecture/écriture YOLO, modèles du cours (DLT, Lambert, Blinn-Phong, flou, bruit)."""
from pathlib import Path

import cv2
import numpy as np

TAILLE = 1024
GRAINE = 0


# ---------------------------------------------------------------- format YOLO
def lire_boites(chemin_txt, img):
    """Boîtes YOLO (cx cy w h en fractions) converties en pixels x0 y0 x1 y1."""
    h, w = img.shape[:2]
    boites = []
    for ligne in Path(chemin_txt).read_text().splitlines():
        if ligne.strip():
            _, cx, cy, bw, bh = map(float, ligne.split()[:5])
            boites.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
    return np.array(boites).reshape(-1, 4)


def ecrire_exemple(racine, split, nom, img, boites):
    h, w = img.shape[:2]
    (racine / "images" / split).mkdir(parents=True, exist_ok=True)
    (racine / "labels" / split).mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(racine / "images" / split / f"{nom}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    lignes = []
    for x0, y0, x1, y1 in boites:
        x0, x1 = max(x0, 0), min(x1, w)
        y0, y1 = max(y0, 0), min(y1, h)
        if x1 - x0 > 4 and y1 - y0 > 4:
            lignes.append(f"0 {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}")
    (racine / "labels" / split / f"{nom}.txt").write_text("\n".join(lignes) + "\n")


def lire_exemple(racine, split, nom):
    img = cv2.imread(str(racine / "images" / split / f"{nom}.jpg"))
    return img, lire_boites(racine / "labels" / split / f"{nom}.txt", img)


def dessiner(img, boites, couleur=(0, 255, 0), epaisseur=5):
    img = img.copy()
    for x0, y0, x1, y1 in boites:
        cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), couleur, epaisseur)
    return img


# ---------------------------------------------------------------- réduction
def reduire(img, taille, diviseur=2.0, filtre=True):
    """Filtre gaussien sigma = f / diviseur, puis un pixel sur f (critère de Nyquist)."""
    f = max(img.shape[:2]) / taille
    if f <= 1:
        return img
    if filtre:
        img = cv2.GaussianBlur(img, (0, 0), f / diviseur)
    return cv2.resize(img, (round(img.shape[1] / f), round(img.shape[0] / f)), interpolation=cv2.INTER_NEAREST)


# ---------------------------------------------------------------- homographie
def dlt(points, points_vises):
    """DLT : 2 lignes de A par paire, h = vecteur singulier de la plus petite valeur singulière."""
    A = []
    for (x, y), (xp, yp) in zip(points, points_vises):
        A.append([-x, -y, -1, 0, 0, 0, xp * x, xp * y, xp])
        A.append([0, 0, 0, -x, -y, -1, yp * x, yp * y, yp])
    _, _, Vt = np.linalg.svd(np.array(A, dtype=float))
    H = Vt[-1].reshape(3, 3)
    return H / H[2, 2]


def appliquer_H(H, points):
    p = np.c_[points, np.ones(len(points))] @ H.T
    return p[:, :2] / p[:, 2:]


def coins_de(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)


def incliner(img, boites, force, cote="droite"):
    h, w = img.shape[:2]
    depart = coins_de(0, 0, w, h)
    arrivee = depart.copy()
    if cote == "droite":
        arrivee[1, 1] += force * h / 2
        arrivee[2, 1] -= force * h / 2
    else:
        arrivee[0, 1] += force * h / 2
        arrivee[3, 1] -= force * h / 2
    H = dlt(depart, arrivee)
    nouvelle = cv2.warpPerspective(img, H, (w, h), borderValue=(114, 114, 114))
    nouvelles = []
    for boite in boites:
        p = appliquer_H(H, coins_de(*boite))
        nouvelles.append([p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()])
    return nouvelle, np.array(nouvelles).reshape(-1, 4), H


# ---------------------------------------------------------------- photométrie
def eclairer(img, gain, lampe_x, lampe_y, hauteur):
    """Lambert et inverse du carré : E proportionnel à cos(theta) / r^2."""
    h, w = img.shape[:2]
    y, x = np.mgrid[0:h, 0:w]
    r = np.sqrt((x - lampe_x) ** 2 + (y - lampe_y) ** 2 + hauteur ** 2)
    E = (hauteur / r) / r ** 2
    E = E / E.mean() * gain
    return np.clip(img * E[:, :, None], 0, 255).astype(np.uint8)


def reflet(img, k, u, centre_x, centre_y, hauteur):
    """Blinn-Phong : rho_s = k (n.h)^u, n = (0,0,1), caméra au loin v = (0,0,1)."""
    h, w = img.shape[:2]
    y, x = np.mgrid[0:h, 0:w]
    s = np.stack([centre_x - x, centre_y - y, np.full((h, w), float(hauteur))], axis=-1)
    s /= np.linalg.norm(s, axis=-1, keepdims=True)
    b = s + np.array([0, 0, 1.0])
    b /= np.linalg.norm(b, axis=-1, keepdims=True)
    rho = k * b[:, :, 2] ** u
    return np.clip(img + 255 * rho[:, :, None], 0, 255).astype(np.uint8)


def flouter(img, sigma):
    return cv2.GaussianBlur(img, (0, 0), sigma)


def bruiter(img, sigma, rng):
    return np.clip(img + rng.normal(0, sigma, img.shape), 0, 255).astype(np.uint8)


MODIFICATIONS = ("inclinaison", "eclairage", "reflet", "flou", "bruit")


def modifier(img, boites, rng, actives=MODIFICATIONS, p=0.5):
    """Copie modifiée. Ordre de formation de l'image : géométrie, lumière, optique, capteur.

    Le reflet tombe n'importe où dans l'image (correction du raccourci appris par E3 au rapport préliminaire).
    """
    h, w = img.shape[:2]
    noms = []
    if "inclinaison" in actives and rng.random() < p:
        force = rng.uniform(0.1, 0.5)
        img, boites, _ = incliner(img, boites, force, rng.choice(["droite", "gauche"]))
        noms.append(f"inclinaison {force:.1f}")
    if "eclairage" in actives and rng.random() < p:
        gain = rng.uniform(0.35, 1.2)
        img = eclairer(img, gain, rng.uniform(0, w), rng.uniform(0, h), rng.uniform(0.4, 1.5) * w)
        noms.append(f"éclairage {gain:.1f}")
    if "reflet" in actives and rng.random() < p:
        img = reflet(img, rng.uniform(0.3, 1.0), rng.uniform(30, 300), rng.uniform(0, w), rng.uniform(0, h), w / 2)
        noms.append("reflet")
    if "flou" in actives and rng.random() < p:
        sigma = rng.uniform(0.5, 2.5)
        img = flouter(img, sigma)
        noms.append(f"flou {sigma:.1f}")
    if "bruit" in actives and rng.random() < p:
        sigma = rng.uniform(3, 20)
        img = bruiter(img, sigma, rng)
        noms.append(f"bruit {sigma:.0f}")
    return img, boites, ", ".join(noms) or "aucune"


def degrader(img, boites, type_, niveau, rng):
    """Dégradation à niveau fixe pour le test de robustesse."""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = boites[0]
    if type_ == "bruit":
        return bruiter(img, niveau, rng), boites
    if type_ == "flou":
        return flouter(img, niveau), boites
    if type_ == "reflet":
        return reflet(img, niveau, 60, (x0 + x1) / 2, (y0 + y1) / 2, w / 2), boites
    if type_ == "eclairage":
        return eclairer(img, niveau, 0, 0, w / 2), boites
    if type_ == "inclinaison":
        nouvelle, nb, _ = incliner(img, boites, niveau, "droite")
        return nouvelle, nb
    raise ValueError(type_)


NIVEAUX = {
    "bruit": [10, 20, 30, 45],
    "flou": [1.5, 3, 4.5, 6],
    "reflet": [0.5, 1.0, 1.5],
    "eclairage": [0.5, 0.3, 0.15],
    "inclinaison": [0.2, 0.4, 0.6],
}
