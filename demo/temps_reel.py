"""Démonstration en temps réel : webcam -> YOLO -> coins -> redressement par DLT -> lecture OCR.

    python demo/temps_reel.py --poids modeles/meilleur.pt               # webcam 0
    python demo/temps_reel.py --poids meilleur.pt --source video.mp4         # une vidéo
    python demo/temps_reel.py --poids meilleur.pt --source dossier_photos/   # des photos, une par touche

Si calibration.npz existe (demo/calibrer.py), la distorsion de la webcam est corrigée avant la détection.

Touches :
    o  lire le tableau maintenant (OCR)          a  lecture automatique toutes les 2 s (oui / non)
    s  enregistrer l'image dans mes_photos/      r  enregistrer l'écran en vidéo (oui / non)
    espace  photo suivante (mode dossier)        q  quitter
"""
import argparse
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE / "src"))
from pipeline import extraire_valeurs, lire_redresse, redresser, trouver_coins  # noqa: E402

NOMS = {"energy-kcal": "Calories", "fat": "Lipides", "saturated-fat": "  dont satures", "carbohydrates": "Glucides",
        "sugars": "  dont sucres", "fiber": "Fibres", "proteins": "Proteines", "sodium": "Sodium", "salt": "Sel"}
UNITES = {"energy-kcal": "kcal", "sodium": "mg", "salt": "g"}
PANNEAU = 440


class Lecteur(threading.Thread):
    """L'OCR prend environ une seconde : il tourne à côté pour garder l'image fluide."""

    def __init__(self, gpu):
        super().__init__(daemon=True)
        self.gpu, self.entree, self.valeurs, self.mots, self.occupe = gpu, None, {}, 0, False
        self.evenement = threading.Event()

    def demander(self, img):
        if not self.occupe:
            self.entree = img.copy()
            self.evenement.set()

    def run(self):
        while True:
            self.evenement.wait()
            self.evenement.clear()
            self.occupe = True
            try:
                res, self.mots = lire_redresse(self.entree, self.gpu)
                self.valeurs = extraire_valeurs(res)
            finally:
                self.occupe = False


def sources(arg):
    """Webcam (nombre), vidéo, ou dossier de photos."""
    p = Path(arg)
    if p.is_dir():
        for f in sorted(list(p.glob("*.jpg")) + list(p.glob("*.png")) + list(p.glob("*.jpeg"))):
            yield cv2.imread(str(f)), True
        return
    cap = cv2.VideoCapture(int(arg) if arg.isdigit() else arg)
    if arg.isdigit():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)
    while True:
        ok, img = cap.read()
        if not ok:
            return
        yield img, False


def texte(img, t, xy, taille=0.6, couleur=(255, 255, 255), epaisseur=1):
    cv2.putText(img, t, xy, cv2.FONT_HERSHEY_SIMPLEX, taille, (0, 0, 0), epaisseur + 3, cv2.LINE_AA)
    cv2.putText(img, t, xy, cv2.FONT_HERSHEY_SIMPLEX, taille, couleur, epaisseur, cv2.LINE_AA)


def composer(img, detection, redresse, lecteur, fps, auto, enregistre):
    """Image annotée à gauche, panneau à droite : tableau redressé puis valeurs lues."""
    h = max(img.shape[0], 720)
    f = h / img.shape[0]
    vue = cv2.resize(img, (int(img.shape[1] * f), h))
    if detection is not None:
        boite, conf, coins, methode = detection
        x0, y0, x1, y1 = (boite * f).astype(int)
        cv2.rectangle(vue, (x0, y0), (x1, y1), (255, 160, 0), 2)
        cv2.polylines(vue, [(coins * f).astype(np.int32)], True, (0, 230, 0), 3)
        texte(vue, f"tableau {conf:.2f}  coins : {methode}", (x0, max(25, y0 - 10)), 0.7, (0, 230, 0), 2)
    texte(vue, f"{fps:.0f} img/s", (15, 35), 0.8)
    if enregistre:
        cv2.circle(vue, (vue.shape[1] - 30, 30), 12, (0, 0, 255), -1)

    panneau = np.full((h, PANNEAU, 3), 245, np.uint8)
    y = 15
    if redresse is not None:
        r = redresse
        fr = min((PANNEAU - 20) / r.shape[1], (h * 0.55) / r.shape[0])
        r = cv2.resize(r, (int(r.shape[1] * fr), int(r.shape[0] * fr)))
        panneau[y:y + r.shape[0], 10:10 + r.shape[1]] = r
        y += r.shape[0] + 10
    cv2.putText(panneau, "Valeurs lues" + ("  (lecture...)" if lecteur.occupe else ""), (10, y + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 40, 40), 2, cv2.LINE_AA)
    y += 35
    for champ, nom in NOMS.items():
        if champ in lecteur.valeurs:
            v = lecteur.valeurs[champ]
            unite = UNITES.get(champ, "g")
            if champ == "sodium":
                v *= 1000
            cv2.putText(panneau, f"{nom:16s} {v:g} {unite}", (10, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (20, 20, 20), 1, cv2.LINE_AA)
            y += 26
    pied = "o : lire   a : auto " + ("oui" if auto else "non") + "   s : photo   r : video   q : quitter"
    cv2.putText(panneau, pied, (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (90, 90, 90), 1, cv2.LINE_AA)
    return np.hstack([vue, panneau])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--poids", default=str(RACINE / "modeles/meilleur.pt"))
    ap.add_argument("--source", default="0")
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--conf", type=float, default=0.6, help="seuil choisi sur la validation pour E1")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--calibration", default=str(RACINE / "calibration.npz"),
                    help="fichier de demo/calibrer.py : la distorsion de l'objectif est corrigée sur chaque image")
    args = ap.parse_args()

    from ultralytics import YOLO
    modele = YOLO(args.poids)
    gpu = not args.cpu
    lecteur = Lecteur(gpu)
    lecteur.start()
    dossier_photos = RACINE / "mes_photos/images/test"
    auto, video, dernier_auto = False, None, 0.0
    t_prec, fps = time.time(), 0.0
    cartes = None
    if Path(args.calibration).exists() and not Path(args.source).is_dir():
        cal = np.load(args.calibration)
        print(f"Calibration chargée (erreur de reprojection {float(cal['erreur']):.2f} px) : distorsion corrigée")

    for img, image_fixe in sources(args.source):
        if img is None:
            continue
        if Path(args.calibration).exists() and not image_fixe:
            if cartes is None or cartes[0].shape[:2] != img.shape[:2]:
                h, w = img.shape[:2]
                K_nouv, _ = cv2.getOptimalNewCameraMatrix(cal["K"], cal["distorsion"], (w, h), 0)
                cartes = cv2.initUndistortRectifyMap(cal["K"], cal["distorsion"], None, K_nouv, (w, h), cv2.CV_16SC2)
            img = cv2.remap(img, cartes[0], cartes[1], cv2.INTER_LINEAR)  # correction de la distorsion
        r = modele.predict(img, imgsz=args.imgsz, conf=args.conf, verbose=False, device="cpu" if args.cpu else None)[0]
        detection, redresse = None, None
        if len(r.boxes):
            i = int(r.boxes.conf.argmax())
            boite = r.boxes.xyxy[i].cpu().numpy()
            coins, methode = trouver_coins(img, boite)
            redresse, _ = redresser(img, coins)
            detection = (boite, float(r.boxes.conf[i]), coins, methode)
            if auto and time.time() - dernier_auto > 2:
                lecteur.demander(redresse)
                dernier_auto = time.time()
        maintenant = time.time()
        fps = 0.9 * fps + 0.1 / max(maintenant - t_prec, 1e-3)
        t_prec = maintenant

        while True:
            ecran = composer(img, detection, redresse, lecteur, fps, auto, video is not None)
            if video is not None:
                video.write(ecran)
            cv2.imshow("Tableaux nutritionnels - equipe 11", ecran)
            touche = cv2.waitKey(30 if image_fixe else 1) & 0xFF
            if touche == ord("q"):
                return
            if touche == ord("o") and redresse is not None:
                lecteur.demander(redresse)
            if touche == ord("a"):
                auto = not auto
            if touche == ord("s"):
                dossier_photos.mkdir(parents=True, exist_ok=True)
                nom = dossier_photos / f"photo_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
                cv2.imwrite(str(nom), img)
                print("enregistrée :", nom)
            if touche == ord("r"):
                if video is None:
                    nom = RACINE / f"demo_{time.strftime('%Y%m%d_%H%M%S')}.mp4"
                    video = cv2.VideoWriter(str(nom), cv2.VideoWriter_fourcc(*"mp4v"), 20, (ecran.shape[1], ecran.shape[0]))
                    print("enregistrement vidéo :", nom)
                else:
                    video.release()
                    video = None
            # mode dossier : on reste sur la photo jusqu'à « espace » (la lecture OCR peut finir)
            if not image_fixe or touche == ord(" "):
                break
    if video is not None:
        video.release()


if __name__ == "__main__":
    main()
