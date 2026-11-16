"""Sur le serveur de l'école : télécharge les données sources, vérifie, décompresse, adapte les chemins.

    export TRAVAIL=~/tableaux_donnees          # disque PERMANENT du serveur (pas /tmp ni /var/tmp)
    export HF_TOKEN=...                        # seulement si le dépôt est privé (jeton en lecture)
    python telecharger_sources.py --depot VOTRE_NOM/tableaux-nutritionnels-sources
    python preparer.py --phase serveur         # suite : réduction, σ, copies, professeur, pseudo-étiquettes
    python entrainer.py                        # puis les entraînements et l'évaluation

Reprise, archive par archive :
1. les archives arrivent en parallèle (--fils, 8 par défaut ; hf_xet découpe en plus chaque fichier) ;
2. l'empreinte SHA-256 est comparée au manifeste (archive abîmée = retéléchargée) ;
3. une archive décompressée laisse un marqueur `.sources/<archive>.fini` ;
4. l'archive est supprimée après la décompression (--garder pour la conserver).

Chemins : les tables (csv) contiennent les chemins de l'ordinateur qui a préparé les données. On les remplace
par ceux de ce serveur.
"""
import argparse
import hashlib
import json
import tarfile
from pathlib import Path

import config as cfg


def sha256(chemin, bloc=2 ** 22):
    h = hashlib.sha256()
    with open(chemin, "rb") as f:
        while morceau := f.read(bloc):
            h.update(morceau)
    return h.hexdigest()


def adapter_chemins(manifeste):
    """Remplace les chemins d'origine par ceux de ce serveur dans toutes les tables csv."""
    remplacements = [(manifeste["telechargements_origine"], str(cfg.TELECHARGEMENTS)),
                     (manifeste["travail_origine"], str(cfg.TRAVAIL))]
    fichiers = [f for d in (cfg.TABLES, cfg.JEU / "meta" / "tables") if d.exists() for f in d.glob("*.csv")]
    fichiers += list(cfg.TELECHARGEMENTS.glob("*/index_*.csv"))
    for f in fichiers:
        texte = f.read_text(encoding="utf-8")
        nouveau = texte
        for ancien, neuf in remplacements:
            nouveau = nouveau.replace(ancien, neuf)
        if nouveau != texte:
            f.write_text(nouveau, encoding="utf-8")
    print(f"chemins adaptés dans {len(fichiers)} tables : {remplacements[1][0]} -> {remplacements[1][1]}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--depot", default=cfg.DEPOT_HF, required=not cfg.DEPOT_HF)
    p.add_argument("--fils", type=int, default=8, help="téléchargements en parallèle")
    p.add_argument("--garder", action="store_true", help="garder les archives après décompression")
    a = p.parse_args()
    from huggingface_hub import hf_hub_download, snapshot_download

    zips = cfg.TRAVAIL / ".sources"
    zips.mkdir(exist_ok=True)
    manifeste = json.loads(Path(hf_hub_download(a.depot, "manifeste_sources.json", repo_type="dataset",
                                                local_dir=zips, force_download=True)).read_text())
    if manifeste["telechargements_relatif"] != cfg.TELECHARGEMENTS.relative_to(cfg.TRAVAIL).as_posix():
        raise SystemExit("Laissez TELECHARGEMENTS à sa valeur par défaut (<TRAVAIL>/telechargements) sur le serveur.")

    a_faire = {n: i for n, i in manifeste["archives"].items() if not (zips / f"{n}.fini").exists()}
    if a_faire:
        total = sum(i["octets"] for i in a_faire.values()) / 1e9
        print(f"téléchargement de {len(a_faire)} archives ({total:.1f} Go), {a.fils} à la fois", flush=True)
        snapshot_download(a.depot, repo_type="dataset", local_dir=zips, allow_patterns=list(a_faire), max_workers=a.fils)
    for nom, info in a_faire.items():
        chemin = zips / nom
        for essai in range(3):
            if chemin.exists() and sha256(chemin) == info["sha256"]:
                break
            print(f"{nom} : empreinte fausse ou fichier absent, nouveau téléchargement", flush=True)
            chemin = Path(hf_hub_download(a.depot, nom, repo_type="dataset", local_dir=zips, force_download=True))
        else:
            raise SystemExit(f"{nom} : trois téléchargements abîmés, abandon")
        print(f"{nom} : décompression", flush=True)
        with tarfile.open(chemin, "r:xz") as t:
            try:
                t.extractall(cfg.TRAVAIL, filter="data")    # Python >= 3.12 : refuse les chemins hors de TRAVAIL
            except TypeError:
                t.extractall(cfg.TRAVAIL)
        (zips / f"{nom}.fini").write_text("ok")
        if not a.garder:
            chemin.unlink()

    adapter_chemins(manifeste)
    print("Sources en place dans", cfg.TRAVAIL, "\nSuite : python preparer.py --phase serveur")


if __name__ == "__main__":
    main()
