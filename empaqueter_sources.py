"""Après `python preparer.py --phase local` : compresse les données sources pour le serveur de l'école.

    python empaqueter_sources.py            # écrit <TRAVAIL>/paquet_sources/*.tar.xz + manifeste_sources.json

Compression maximale : xz -9e (LZMA2, niveau 9 « extrême »), sur plusieurs cœurs (-T). À savoir : les photos
sont déjà compressées en JPEG ; xz n'y gagne que quelques pour cent. Les tables (csv, json) se compressent bien.

Contenu (chemins relatifs à TRAVAIL, rien de ce que le serveur sait refaire) :
* annotes.tar.xz   : photos Hugging Face (images + étiquettes) et recadrages des bénévoles canadiens ;
* valeurs.tar.xz   : photos de nutrient-detection-layout ;
* canada_N.tar.xz  : photos canadiennes non recadrées, en morceaux de 5 000 (téléchargement en parallèle,
                     une coupure ne fait perdre qu'un morceau) ;
* meta.tar.xz      : tables, figures, marqueurs des étapes locales, originaux du test et valeurs déclarées.
Exclus : fichiers parquet (déjà convertis en images), extrait de la base (8 Go lus, résultat dans tables/),
caches, poids, modèles OCR (le serveur les télécharge).

Le manifeste donne, pour chaque archive, taille et SHA-256 (vérifiés au téléchargement), et le chemin de
TRAVAIL sur cet ordinateur : le serveur le remplace par le sien dans les tables.
Reprise : une archive finie (renommée depuis .part) n'est pas refaite.
"""
import argparse
import hashlib
import os
import subprocess
from pathlib import Path

import config as cfg
from etat import ecrire_json, ecrire_texte, etape_finie

TAILLE_MORCEAU = 5000


def sha256(chemin, bloc=2 ** 22):
    h = hashlib.sha256()
    with open(chemin, "rb") as f:
        while morceau := f.read(bloc):
            h.update(morceau)
    return h.hexdigest()


def archiver(racine, elements, archive, fils):
    """tar | xz -9e -T<fils>. `elements` : chemins relatifs à racine (dossiers ou fichiers), ou une liste de
    fichiers écrite dans un fichier (pour les morceaux)."""
    temp = archive.with_name(archive.name + ".part")
    liste = archive.with_name(archive.name + ".liste")
    liste.write_text("\n".join(elements) + "\n")
    with open(temp, "wb") as sortie:
        tar = subprocess.Popen(["tar", "-C", str(racine), "-cf", "-", "--exclude=*.cache", "--exclude=*.part",
                                "--exclude=*.part.jpg", "-T", str(liste)], stdout=subprocess.PIPE)
        xz = subprocess.run(["xz", "-9e", f"-T{fils}", "-c"], stdin=tar.stdout, stdout=sortie)
        tar.stdout.close()
        if tar.wait() != 0 or xz.returncode != 0:
            raise RuntimeError(f"échec de la compression de {archive.name}")
    liste.unlink()
    temp.replace(archive)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fils", type=int, default=min(6, os.cpu_count() or 2), help="cœurs pour xz (≈ 700 Mo de mémoire chacun)")
    a = p.parse_args()
    for etape in ("01_annotes", "02_base_off", "03_recadrages", "04_qualite", "05_separer", "11_photos_canada", "15_test_extras"):
        if not etape_finie(cfg, etape):
            raise SystemExit(f"Étape {etape} pas finie : lancez d'abord `python preparer.py --phase local`.")

    T = cfg.TRAVAIL
    dl = cfg.TELECHARGEMENTS.relative_to(T).as_posix()       # « telechargements »
    sortie = T / "paquet_sources"
    sortie.mkdir(exist_ok=True)
    groupes = {
        "annotes.tar.xz": [f"{dl}/hf/images", f"{dl}/hf/labels", f"{dl}/hf/index_hf.csv", "recadrages"],
        "valeurs.tar.xz": [f"{dl}/valeurs/images", f"{dl}/valeurs/index_valeurs.csv"],
        "meta.tar.xz": ["tables", "rapport_preparation", "etat", "jeu"],
    }
    photos = sorted(p.relative_to(T).as_posix() for p in (T / "off_canada" / "images").glob("*.jpg"))
    for i in range(0, len(photos), TAILLE_MORCEAU):
        groupes[f"canada_{i // TAILLE_MORCEAU + 1}.tar.xz"] = photos[i:i + TAILLE_MORCEAU]

    archives = {}
    for nom, elements in groupes.items():
        archive = sortie / nom
        if nom == "meta.tar.xz" or not archive.exists():      # meta est petite : toujours refaite
            print(f"{nom} : compression ({len(elements)} éléments)", flush=True)
            archiver(T, elements, archive, a.fils)
        archives[nom] = {"octets": archive.stat().st_size, "sha256": sha256(archive)}
        print(f"  {nom} : {archive.stat().st_size / 1e6:.0f} Mo", flush=True)

    ecrire_json(sortie / "manifeste_sources.json", {
        "archives": archives, "travail_origine": str(T), "telechargements_origine": str(cfg.TELECHARGEMENTS),
        "telechargements_relatif": dl})
    ecrire_texte(sortie / "README.md", FICHE)
    total = sum(x["octets"] for x in archives.values())
    print(f"Paquet prêt : {sortie} ({total / 1e9:.2f} Go, {len(archives)} archives). "
          f"Suite : python publier.py --depot VOTRE_NOM/tableaux-nutritionnels-sources")


FICHE = """---
license: cc-by-sa-4.0
task_categories: [object-detection]
pretty_name: Tableaux nutritionnels canadiens, sources (GIF-7001, équipe 11)
---

# Tableaux nutritionnels canadiens : données sources

Projet de session GIF-7001 Vision numérique (Université Laval, équipe 11). Photos d'emballages et boîtes du
tableau nutritionnel, prêtes pour la phase serveur du projet (`telecharger_sources.py`).

Sources : [Open Food Facts](https://world.openfoodfacts.org) (photos CC BY-SA, base ODbL), via
`openfoodfacts/nutrition-table-detection`, `openfoodfacts/nutrient-detection-layout` et le seau public
`openfoodfacts-images`. Les boîtes « recadrages » viennent des recadrages faits par les bénévoles d'Open Food
Facts, retrouvés par corrélation croisée normalisée et vérifiés par OCR.
"""


if __name__ == "__main__":
    main()
