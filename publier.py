"""Envoie le paquet de sources (archives .tar.xz + manifeste + fiche) dans un dépôt de données Hugging Face.
À lancer UNE fois, après `python empaqueter_sources.py`, sur l'ordinateur qui a préparé les données.

    export HF_TOKEN=...            # jeton avec droit d'écriture (ou : hf auth login)
    python publier.py --depot VOTRE_NOM/tableaux-nutritionnels-sources
    python publier.py --depot VOTRE_NOM/tableaux-nutritionnels-sources --public

Le dépôt est PRIVÉ par défaut : le serveur aura alors besoin d'un jeton (lecture suffit). Public, aucun jeton
n'est nécessaire ; la licence des photos Open Food Facts (CC BY-SA) le permet, avec citation (déjà dans README.md).

Reprise : upload_large_folder est fait pour les gros envois. Relancé après une coupure, il n'envoie que ce qui
manque.
"""
import argparse

import config as cfg
from huggingface_hub import HfApi


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--depot", default=cfg.DEPOT_HF, required=not cfg.DEPOT_HF)
    p.add_argument("--public", action="store_true")
    a = p.parse_args()
    dossier = cfg.TRAVAIL / "paquet_sources"
    if not (dossier / "manifeste_sources.json").exists():
        raise SystemExit("Pas de manifeste : lancez d'abord `python empaqueter_sources.py`.")
    api = HfApi()
    api.create_repo(a.depot, repo_type="dataset", private=not a.public, exist_ok=True)
    api.upload_large_folder(repo_id=a.depot, repo_type="dataset", folder_path=str(dossier),
                            allow_patterns=["*.tar.xz", "manifeste_sources.json", "README.md"])
    print(f"Publié : https://huggingface.co/datasets/{a.depot}")


if __name__ == "__main__":
    main()
