"""Étape 08. Copies modifiées : des photos difficiles réalistes, faites avec les modèles du cours.

| Ce qui arrive en vrai              | Modèle du cours (src/outils.py)                 |
|------------------------------------|-------------------------------------------------|
| Photo prise de côté                | Homographie estimée par notre DLT (SVD de Ah=0) |
| Lampe proche, éclairage inégal     | Lambert et inverse du carré : E ∝ cos θ / r²    |
| Reflet sur le plastique            | Blinn-Phong : ρ = k (nᵀh)ᵘ                      |
| Mise au point ratée                | Flou gaussien                                   |
| Capteur en faible lumière          | Bruit additif gaussien                          |

Chaque modification s'applique avec une probabilité de 0,5, dans l'ordre de formation de l'image : géométrie,
lumière, optique, capteur. Correction du rapport préliminaire : le reflet tombe n'importe où dans l'image, et
plus toujours sur le tableau (E3 avait appris à encadrer la tache blanche).

Jeux écrits :
* jeu/copies : NB_COPIES copies de chaque photo d'entraînement de jeu/propre (E3) ;
* jeu/copies_sans_<m> : mêmes copies sans la modification m (ablations, objectif S+2 du rapport préliminaire).

Vérification de notre DLT : on retrouve une homographie connue à partir de 4 paires de points.
Reprise : les copies déjà écrites sont sautées. Graine propre à chaque image : résultat identique après reprise.
"""
from pathlib import Path
import numpy as np

from etat import journal
from jeux import compter_images, ecrire_copies, planche
from outils import MODIFICATIONS, appliquer_H, dessiner, dlt, lire_exemple, modifier

NOM = Path(__file__).stem[1:]   # "e05_qualite.py" -> "05_qualite"
GPU = False
PHASE = "serveur"   # local : ordinateur (téléchargements, pas d'entraînement) ; serveur : GPU de l'école


def executer(cfg, e):
    propre = cfg.JEU / "propre"
    H_vraie = np.array([[1.1, 0.2, 30], [-0.1, 0.9, 50], [0.0004, 0.0002, 1]])
    pts = np.array([[0, 0], [500, 0], [500, 400], [0, 400]], float)
    ecart = float(np.abs(H_vraie - dlt(pts, appliquer_H(H_vraie, pts))).max())
    journal(f"DLT : écart maximal entre H vraie et H trouvée = {ecart:.1e}")

    nom_ex = sorted(p.stem for p in (propre / "images/train").glob("*.jpg"))[0]
    img, b = lire_exemple(propre, "train", nom_ex)
    rng = np.random.default_rng(cfg.GRAINE)
    copies = [modifier(img, b, rng) for _ in range(8)]
    planche([dessiner(c, bb) for c, bb, _ in copies], [n for _, _, n in copies], cfg.RAPPORT / "copies_modifiees.png")

    journal(f"copies E3 : {compter_images(propre, 'train')} photos x {cfg.NB_COPIES}")
    ecrire_copies(propre, cfg.JEU / "copies", cfg.NB_COPIES, processus=cfg.OUVRIERS, graine=cfg.GRAINE)
    for retiree in MODIFICATIONS:
        actives = tuple(m for m in MODIFICATIONS if m != retiree)
        journal(f"copies sans {retiree} (ablation)")
        ecrire_copies(propre, cfg.JEU / f"copies_sans_{retiree}", cfg.NB_COPIES, actives, cfg.OUVRIERS, cfg.GRAINE)

    e.bilan.update(ecart_dlt=ecart, copies=compter_images(cfg.JEU / "copies", "train"),
                   ablations={m: compter_images(cfg.JEU / f"copies_sans_{m}", "train") for m in MODIFICATIONS})
