"""Mesurer le modèle sur NOS photos d'emballages (prises à la webcam avec la touche « s » de temps_reel.py,
puis annotées avec annoter.py). Donne le mAP50, le F1 et la vitesse de la chaîne détection + coins.

    python demo/evaluer_photos.py                       # mes_photos/ et modeles/meilleur.pt
    python demo/evaluer_photos.py --conf 0.6            # seuil de confiance choisi sur la validation (E1 : 0,6)
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE / "src"))
from pipeline import redresser, trouver_coins  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--poids", default=str(RACINE / "modeles/meilleur.pt"))
    ap.add_argument("--dossier", default=str(RACINE / "mes_photos"))
    ap.add_argument("--conf", type=float, default=0.6)
    ap.add_argument("--imgsz", type=int, default=1024)
    a = ap.parse_args()
    from ultralytics import YOLO

    dossier = Path(a.dossier).resolve()
    images = sorted((dossier / "images/test").glob("*.jpg"))
    annotees = [p for p in images if (dossier / "labels/test" / f"{p.stem}.txt").exists()]
    if not annotees:
        raise SystemExit("Aucune photo annotée : prenez des photos (touche s de temps_reel.py), puis lancez annoter.py.")
    print(f"{len(annotees)} photos annotées sur {len(images)}")

    yaml = dossier / "mes_photos.yaml"
    yaml.write_text(f"path: {dossier}\ntrain: images/test\nval: images/test\nnames:\n  0: tableau\n")
    modele = YOLO(a.poids)
    m = modele.val(data=str(yaml), split="val", imgsz=a.imgsz, conf=0.001, verbose=False, plots=False)
    p, r = float(m.box.mp), float(m.box.mr)
    print(f"mAP50 {m.box.map50:.3f}   mAP50-95 {m.box.map:.3f}   P {p:.3f}   R {r:.3f}   F1 {2 * p * r / max(p + r, 1e-9):.3f}")

    # vitesse de la chaîne temps réel (détection + coins + redressement), sans l'OCR qui tourne à côté
    img = cv2.imread(str(annotees[0]))
    for _ in range(3):
        modele.predict(img, imgsz=a.imgsz, verbose=False)
    t, n = time.time(), 30
    for _ in range(n):
        res = modele.predict(img, imgsz=a.imgsz, conf=a.conf, verbose=False)[0]
        if len(res.boxes):
            coins, _ = trouver_coins(img, res.boxes.xyxy[0].cpu().numpy())
            redresser(img, coins)
    print(f"vitesse : {n / (time.time() - t):.1f} images par seconde (détection + coins + redressement)")


if __name__ == "__main__":
    main()
