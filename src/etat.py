"""Reprise après une coupure : marqueurs d'étape, écritures atomiques, journal.

Principe. Une étape écrit ses résultats, PUIS un marqueur `etat/<étape>.json`. Au lancement suivant, une étape
dont le marqueur existe est sautée. Si la coupure tombe au milieu d'une étape, le marqueur n'existe pas : l'étape
recommence, mais chaque étape longue saute aussi le travail déjà fait à l'intérieur (images déjà écrites, photos
déjà téléchargées, photos déjà lues par l'OCR, époques déjà faites).

Écriture atomique. On écrit dans un fichier temporaire, puis on le renomme. Un renommage est instantané : après
une coupure, le fichier est soit l'ancien, soit le nouveau, jamais à moitié écrit.
"""
import json
import time
from datetime import datetime
from pathlib import Path


def ecrire_texte(chemin, texte):
    chemin = Path(chemin)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    temp = chemin.with_name(chemin.name + ".part")
    temp.write_text(texte, encoding="utf-8")
    temp.replace(chemin)


def ecrire_json(chemin, objet):
    ecrire_texte(chemin, json.dumps(objet, indent=2, ensure_ascii=False, default=_convertir))


def lire_json(chemin, defaut=None):
    chemin = Path(chemin)
    return json.loads(chemin.read_text(encoding="utf-8")) if chemin.exists() else defaut


def ecrire_csv(chemin, df):
    chemin = Path(chemin)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    temp = chemin.with_name(chemin.name + ".part")
    df.to_csv(temp, index=False)
    temp.replace(chemin)


def _convertir(v):
    """numpy et pandas -> types JSON."""
    if hasattr(v, "item"):
        return v.item()
    if hasattr(v, "tolist"):
        return v.tolist()
    return str(v)


class Etape:
    """Contexte d'une étape : `with Etape(cfg, "03_qualite") as e: ...; e.bilan["x"] = 1`.

    Le marqueur n'est écrit que si le bloc se termine sans erreur.
    """

    def __init__(self, cfg, nom):
        self.cfg, self.nom = cfg, nom
        self.marqueur = Path(cfg.ETAT) / f"{nom}.json"
        self.bilan = {}

    def finie(self):
        return self.marqueur.exists()

    def __enter__(self):
        self.debut = time.time()
        return self

    def __exit__(self, type_, valeur, trace):
        if type_ is None:
            self.bilan["duree_min"] = round((time.time() - self.debut) / 60, 1)
            self.bilan["fini_le"] = datetime.now().isoformat(timespec="seconds")
            ecrire_json(self.marqueur, self.bilan)
        return False


def etape_finie(cfg, nom):
    return (Path(cfg.ETAT) / f"{nom}.json").exists()


def bilan(cfg, nom):
    return lire_json(Path(cfg.ETAT) / f"{nom}.json", {})


def journal(*morceaux):
    """print horodaté, vidé tout de suite (lisible avec `tail -f journal.log`)."""
    print(datetime.now().strftime("[%H:%M:%S]"), *morceaux, flush=True)
