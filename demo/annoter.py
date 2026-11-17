"""Annoter nos propres photos (mes_photos/images/test) au format YOLO.

    python demo/annoter.py --poids modeles/meilleur.pt

Le modèle propose une boîte (en bleu). Touches :
    entrée  la boîte proposée est juste          d  dessiner la boîte à la souris (puis entrée)
    n       aucun tableau sur la photo            espace  passer sans rien écrire
    q       quitter (le travail fait est gardé)
Seules les photos sans fichier d'étiquette sont montrées : on peut s'arrêter et reprendre.
"""
import argparse
import sys
from pathlib import Path

import cv2

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE / "src"))


def ecrire(chemin, boites, w, h):
    lignes = [f"0 {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}"
              for x0, y0, x1, y1 in boites]
    chemin.parent.mkdir(parents=True, exist_ok=True)
    chemin.write_text("\n".join(lignes) + ("\n" if lignes else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--poids", default=str(RACINE / "modeles/meilleur.pt"))
    ap.add_argument("--dossier", default=str(RACINE / "mes_photos"))
    args = ap.parse_args()
    images = Path(args.dossier) / "images/test"
    labels = Path(args.dossier) / "labels/test"
    modele = None
    if Path(args.poids).exists():
        from ultralytics import YOLO
        modele = YOLO(args.poids)
    a_faire = [p for p in sorted(images.glob("*.jpg")) if not (labels / f"{p.stem}.txt").exists()]
    print(f"{len(a_faire)} photos à annoter")
    for i, p in enumerate(a_faire, 1):
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        f = min(1.0, 900 / h)
        petite = cv2.resize(img, (int(w * f), int(h * f)))
        proposees = []
        if modele is not None:
            proposees = modele.predict(img, imgsz=1024, conf=0.25, verbose=False)[0].boxes.xyxy.cpu().numpy().tolist()
        vue = petite.copy()
        for x0, y0, x1, y1 in proposees:
            cv2.rectangle(vue, (int(x0 * f), int(y0 * f)), (int(x1 * f), int(y1 * f)), (255, 120, 0), 2)
        cv2.putText(vue, f"{i}/{len(a_faire)}  entree: ok  d: dessiner  n: aucun  espace: passer  q: quitter",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
        cv2.imshow("annoter", vue)
        touche = cv2.waitKey(0) & 0xFF
        if touche == ord("q"):
            break
        if touche in (13, 10) and proposees:
            ecrire(labels / f"{p.stem}.txt", proposees, w, h)
        elif touche == ord("n"):
            ecrire(labels / f"{p.stem}.txt", [], w, h)
        elif touche == ord("d"):
            x, y, bw, bh = cv2.selectROI("annoter", petite, showCrosshair=True)
            if bw > 5 and bh > 5:
                ecrire(labels / f"{p.stem}.txt", [[x / f, y / f, (x + bw) / f, (y + bh) / f]], w, h)
    cv2.destroyAllWindows()
    print("fini :", len(list(labels.glob("*.txt"))), "photos annotées")


if __name__ == "__main__":
    main()
