"""Prépare tout le jeu de données, étape par étape, avec reprise après une coupure.

Deux phases :
* local   : sur votre ordinateur. Téléchargements, recadrages, qualité, séparation, photos canadiennes.
            AUCUN entraînement. Ensuite : python empaqueter_sources.py puis python publier.py.
* serveur : sur le GPU de l'école, après python telecharger_sources.py. Réduction, choix de σ, copies,
            professeur, pseudo-étiquettes, robustesse. Ensuite : python entrainer.py.

    python preparer.py --phase local              # lance les étapes locales pas encore finies
    python preparer.py --phase serveur
    python preparer.py --liste                    # état de chaque étape
    python preparer.py --phase serveur --jusqua 9 # s'arrête après l'étape 09
    python preparer.py --seulement 4              # une seule étape, quelle que soit sa phase
    python preparer.py --phase serveur --refaire 7  # efface les marqueurs des étapes 07 et suivantes, puis relance

Une étape finie écrit etat/<étape>.json et n'est plus relancée. Une étape coupée au milieu recommence, mais
saute le travail déjà fait à l'intérieur (voir src/etat.py). Relancer la même commande suffit donc toujours.

Journal : tout ce qui s'affiche est aussi écrit dans <TRAVAIL>/journal.log.
"""
import argparse
import importlib
import sys
import traceback
from pathlib import Path

import config as cfg     # en premier : règle les caches avant ultralytics / easyocr / huggingface_hub
from etat import Etape, journal

sys.path.insert(0, str(cfg.RACINE / "preparation"))
ETAPES = sorted(p.stem for p in (cfg.RACINE / "preparation").glob("e[0-9][0-9]_*.py"))


class Double:
    """Écrit à la fois dans le terminal et dans journal.log."""

    def __init__(self, flux, fichier):
        self.flux, self.fichier = flux, fichier

    def write(self, t):
        self.flux.write(t)
        self.fichier.write(t)
        self.fichier.flush()

    def flush(self):
        self.flux.flush()

    def __getattr__(self, nom):
        return getattr(self.flux, nom)


def numero(nom_module):
    return int(nom_module[1:3])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--liste", action="store_true")
    p.add_argument("--phase", choices=["local", "serveur"])
    p.add_argument("--depuis", type=int, default=1)
    p.add_argument("--jusqua", type=int, default=99)
    p.add_argument("--seulement", type=int)
    p.add_argument("--refaire", type=int)
    a = p.parse_args()

    modules = {numero(n): importlib.import_module(n) for n in ETAPES}
    if a.liste:
        for i, m in modules.items():
            marqueur = cfg.ETAT / f"{m.NOM}.json"
            print(f"{i:02d}  {'fini    ' if marqueur.exists() else 'à faire '} {m.PHASE:8s} {'GPU ' if m.GPU else '    '} {m.NOM}")
        return
    if not a.phase and not a.seulement:
        p.error("précisez --phase local (votre ordinateur) ou --phase serveur (GPU de l'école)")

    sys.stdout = Double(sys.stdout, open(cfg.TRAVAIL / "journal.log", "a", encoding="utf-8"))
    sys.stderr = Double(sys.stderr, sys.stdout.fichier)
    if a.refaire:
        for i, m in modules.items():     # l'étape demandée et toutes les suivantes, qui dépendent d'elle
            if i >= a.refaire and (m.PHASE == a.phase or not a.phase):
                (cfg.ETAT / f"{m.NOM}.json").unlink(missing_ok=True)
        a.depuis = a.refaire
    choisies = [a.seulement] if a.seulement else [i for i, m in modules.items()
                                                  if a.depuis <= i <= a.jusqua and m.PHASE == a.phase]

    journal("=" * 20, cfg.resume())
    for i in choisies:
        m = modules[i]
        if (cfg.ETAT / f"{m.NOM}.json").exists() and not a.seulement:
            journal(f"{m.NOM} : déjà fini, sauté")
            continue
        with Etape(cfg, m.NOM) as e:
            if m.GPU and not cfg.GPU:
                journal(f"ATTENTION {m.NOM} demande un GPU ; sur CPU, ce sera très lent")
            journal(f"----- {m.NOM} -----")
            try:
                m.executer(cfg, e)
            except Exception:
                journal(f"ÉCHEC de {m.NOM}. Corrigez puis relancez la même commande : le travail fait est gardé.")
                traceback.print_exc()
                sys.exit(1)
            journal(f"{m.NOM} : fini")
    journal(f"Étapes demandées terminées (phase {a.phase or 'unique'}).")


if __name__ == "__main__":
    main()
