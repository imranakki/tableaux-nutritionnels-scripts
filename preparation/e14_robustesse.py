"""Étape 14. Test dégradé à niveaux fixes (robustesse).

Chaque photo du test reçoit une dégradation à niveau FIXE, avec une graine fixe : tous les modèles comparés
voient exactement les mêmes images. Les niveaux les plus forts dépassent ceux des copies d'entraînement : on
mesure aussi des cas jamais vus.

| Dégradation  | Niveaux                       |
|--------------|-------------------------------|
| bruit (σ)    | 10, 20, 30, 45                |
| flou (σ)     | 1,5 ; 3 ; 4,5 ; 6             |
| reflet (k)   | 0,5 ; 1,0 ; 1,5               |
| éclairage    | gain 0,5 ; 0,3 ; 0,15         |
| inclinaison  | 0,2 ; 0,4 ; 0,6               |

Reprise : images déjà écrites sautées. Sortie : jeu/robustesse/<type>_<niveau>/.
"""
from pathlib import Path
from etat import journal
from jeux import ecrire_robustesse
from outils import NIVEAUX

NOM = Path(__file__).stem[1:]   # "e05_qualite.py" -> "05_qualite"
GPU = False
PHASE = "serveur"   # local : ordinateur (téléchargements, pas d'entraînement) ; serveur : GPU de l'école


def executer(cfg, e):
    dossiers = ecrire_robustesse(cfg.JEU / "propre", cfg.JEU / "robustesse", NIVEAUX, cfg.OUVRIERS)
    journal(f"{len(dossiers)} jeux dégradés écrits")
    e.bilan.update(jeux=sorted(d.name for d in dossiers.values()))
