"""Assemble le dossier de l'application hébergée, puis (option --publier) l'envoie sur Hugging Face Spaces.

    python deploiement/construire_space.py                                  # écrit deploiement/space/
    docker build -t tableaux deploiement/space && docker run -p 7860:7860 tableaux   # essai local
    HF_TOKEN=... python deploiement/construire_space.py --publier --depot VOTRE_NOM/tableaux-nutritionnels

Contenu : l'application web, les deux fichiers de src/ qu'elle utilise, les poids de modeles/ (E1 et E3).
"""
import argparse
import shutil
from pathlib import Path

ICI = Path(__file__).resolve().parent
RACINE = ICI.parent
FICHIERS = {"demo/web/app.py": "demo/web/app.py", "demo/web/static/index.html": "demo/web/static/index.html",
            "src/pipeline.py": "src/pipeline.py", "src/outils.py": "src/outils.py",
            "deploiement/Dockerfile": "Dockerfile", "deploiement/requirements.txt": "requirements.txt",
            "deploiement/README_SPACE.md": "README.md"}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--publier", action="store_true")
    p.add_argument("--depot", default="imranakki/tableaux-nutritionnels")
    p.add_argument("--prive", action="store_true", help="Space privé : seuls vous (connecté) y avez accès")
    p.add_argument("--materiel", default="t4-small", help="matériel du Space (cpu-basic, t4-small, l4x1...)")
    p.add_argument("--veille", type=int, default=900, help="secondes sans visiteur avant la mise en veille")
    a = p.parse_args()

    sortie = ICI / "space"
    shutil.rmtree(sortie, ignore_errors=True)
    for src, dst in FICHIERS.items():
        (sortie / dst).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(RACINE / src, sortie / dst)
    poids = {"meilleur.pt": "meilleur.pt", "E3_copies.pt": "E3_copies.pt"}
    (sortie / "modeles").mkdir()
    for nom in poids:
        if not (RACINE / "modeles" / nom).exists():
            raise SystemExit(f"modeles/{nom} manque : copiez-le depuis sortie.zip (poids/)")
        shutil.copy2(RACINE / "modeles" / nom, sortie / "modeles" / nom)
    print("Dossier prêt :", sortie)

    if a.publier:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(a.depot, repo_type="space", space_sdk="docker", private=a.prive, exist_ok=True)
        api.upload_folder(repo_id=a.depot, repo_type="space", folder_path=str(sortie),
                          commit_message="Application web : détection et lecture des tableaux nutritionnels")
        api.request_space_hardware(a.depot, a.materiel, sleep_time=a.veille)
        print(f"Matériel : {a.materiel}, veille après {a.veille} s sans visiteur")
        print(f"Publié : https://huggingface.co/spaces/{a.depot}")
        print(f"Adresse directe : https://{a.depot.replace('/', '-').replace('_', '-').lower()}.hf.space")


if __name__ == "__main__":
    main()
