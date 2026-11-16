"""Poids COCO de départ (Ultralytics), téléchargés une fois dans telechargements/poids, avec 10 essais
(GitHub répond parfois 504)."""
import time
import urllib.request
from pathlib import Path


def poids_coco(cfg, nom):
    dossier = Path(cfg.TELECHARGEMENTS) / "poids"
    dossier.mkdir(parents=True, exist_ok=True)
    chemin = dossier / nom
    for essai in range(10):
        if chemin.exists() and chemin.stat().st_size > 1e6:
            return str(chemin)
        try:
            temp = chemin.with_name(nom + ".part")
            urllib.request.urlretrieve(f"https://github.com/ultralytics/assets/releases/download/v8.4.0/{nom}", temp)
            temp.replace(chemin)
        except Exception as e:
            print(f"téléchargement de {nom} : {e}, nouvel essai dans 30 s", flush=True)
            time.sleep(30)
    raise RuntimeError(f"impossible de télécharger {nom}")
