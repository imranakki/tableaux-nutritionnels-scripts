"""Description du jeu final : quels dossiers et quels fichiers YAML pour quelle expérience.

Utilisé par entrainer.py sur le serveur : écrit les YAML d'Ultralytics avec les chemins de la machine.
"""
from pathlib import Path

import yaml

MODIFICATIONS = ("inclinaison", "eclairage", "reflet", "flou", "bruit")
CLASSES = {0: "tableau_nutritionnel"}

def _yaml(chemin, train, val, test):
    contenu = {"train": [str(t) for t in train] if isinstance(train, (list, tuple)) else str(train),
               "val": str(val), "test": str(test), "names": CLASSES}
    Path(chemin).parent.mkdir(parents=True, exist_ok=True)
    Path(chemin).write_text(yaml.safe_dump(contenu, allow_unicode=True))
    return Path(chemin)


def ecrire_yamls(racine):
    """Écrit racine/yaml/*.yaml avec des chemins absolus. Retourne {nom: chemin}.

    E1 brut      : toutes les photos, sans filtre
    E2 propre    : photos gardées, filtre σ retenu
    E3 copies    : E2 + copies modifiées (l'entraînement équitable tire une version par photo à chaque époque)
    E4 plus      : E3 + photos à pseudo-étiquettes vérifiées et leurs copies
    E3_sans_<m>  : ablation, copies faites sans la modification m
    Tous partagent la même validation et le même test (jeu propre).
    """
    r = Path(racine).resolve()
    tr = lambda d: r / d / "images" / "train"
    val, test = r / "propre/images/val", r / "propre/images/test"
    y = r / "yaml"
    sortie = {
        "E1_brut": _yaml(y / "E1_brut.yaml", tr("brut"), r / "brut/images/val", test),
        "E2_propre": _yaml(y / "E2_propre.yaml", tr("propre"), val, test),
        "E3_copies": _yaml(y / "E3_copies.yaml", [tr("propre"), tr("copies")], val, test),
        "test": _yaml(y / "test.yaml", test, test, test),
    }
    if tr("supp").exists():
        sources = [tr("propre"), tr("copies"), tr("supp")] + ([tr("supp_copies")] if tr("supp_copies").exists() else [])
        sortie["E4_plus"] = _yaml(y / "E4_plus.yaml", sources, val, test)
    for m in MODIFICATIONS:
        if tr(f"copies_sans_{m}").exists():
            sortie[f"E3_sans_{m}"] = _yaml(y / f"E3_sans_{m}.yaml", [tr("propre"), tr(f"copies_sans_{m}")], val, test)
    rob = r / "robustesse"
    if rob.exists():
        for d in sorted(p for p in rob.iterdir() if p.is_dir()):
            t = d / "images/test"
            sortie[f"rob_{d.name}"] = _yaml(y / f"rob_{d.name}.yaml", t, t, t)
    return sortie
