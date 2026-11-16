"""Envoie le paquet de sources (archives .tar.xz + manifeste + fiche) dans un dépôt de données Hugging Face.
À lancer UNE fois, après `python empaqueter_sources.py`, sur l'ordinateur qui a préparé les données.

    export HF_TOKEN=...            # jeton avec droit d'écriture (ou : hf auth login)
    python publier.py --depot VOTRE_NOM/tableaux-nutritionnels-sources
    python publier.py --depot VOTRE_NOM/tableaux-nutritionnels-sources --public

Le dépôt est PRIVÉ par défaut : le serveur aura alors besoin d'un jeton (lecture suffit). Public, aucun jeton
n'est nécessaire ; la licence des photos Open Food Facts (CC BY-SA) le permet, avec citation (déjà dans README.md).

Reprise : une archive par envoi. Relancé après une coupure, le script saute les archives déjà présentes dans le
dépôt avec la bonne taille (upload_large_folder n'existe plus dans huggingface_hub 2.x).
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
    deja = {f.path: f.size for f in api.list_repo_tree(a.depot, repo_type="dataset") if hasattr(f, "size")}
    fichiers = sorted(dossier.glob("*.tar.xz")) + [dossier / "README.md", dossier / "manifeste_sources.json"]
    for f in fichiers:                                     # manifeste en dernier : le dépôt est complet quand il arrive
        if f.suffix == ".xz" and deja.get(f.name) == f.stat().st_size:
            print(f"{f.name} : déjà envoyé", flush=True)
            continue
        print(f"{f.name} : envoi ({f.stat().st_size / 1e6:.0f} Mo)", flush=True)
        api.upload_file(path_or_fileobj=str(f), path_in_repo=f.name, repo_id=a.depot, repo_type="dataset",
                        commit_message=f"ajout {f.name}")
    print(f"Publié : https://huggingface.co/datasets/{a.depot}")


if __name__ == "__main__":
    main()
