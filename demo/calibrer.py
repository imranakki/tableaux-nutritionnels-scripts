"""Calibrer la webcam avec un damier (modèle sténopé + distorsion radiale et tangentielle).

    python demo/calibrer.py                    # damier de 9 x 6 coins intérieurs, cases de 25 mm
    python demo/calibrer.py --coins 7x5 --case 30

Imprimer un damier (par exemple https://github.com/opencv/opencv/blob/4.x/doc/pattern.png, 9 x 6 coins intérieurs),
le coller sur un carton plat, puis le montrer à la caméra sous 15 à 20 angles et distances différents.

Touches : espace  garder la vue (quand le damier est trouvé, il apparaît en couleur)
          c       calculer la calibration (au moins 10 vues)       q  quitter

Résultat : calibration.npz (matrice K, coefficients de distorsion, erreur de reprojection) et une image
avant / après la correction de la distorsion. demo/temps_reel.py lit ce fichier et corrige chaque image.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

RACINE = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--coins", default="9x6", help="coins intérieurs du damier, colonnes x lignes")
    ap.add_argument("--case", type=float, default=25.0, help="côté d'une case en mm")
    ap.add_argument("--sortie", default=str(RACINE / "calibration.npz"))
    args = ap.parse_args()
    nx, ny = map(int, args.coins.lower().split("x"))

    # points 3D du damier dans son propre repère (plan Z = 0), en mm
    objet = np.zeros((nx * ny, 3), np.float32)
    objet[:, :2] = np.mgrid[0:nx, 0:ny].T.reshape(-1, 2) * args.case
    points_3d, points_2d = [], []
    critere = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    taille = None
    while True:
        ok, img = cap.read()
        if not ok:
            break
        gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        taille = gris.shape[::-1]
        trouve, coins = cv2.findChessboardCorners(gris, (nx, ny), cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE)
        vue = img.copy()
        if trouve:
            coins = cv2.cornerSubPix(gris, coins, (11, 11), (-1, -1), critere)  # précision sous-pixel
            cv2.drawChessboardCorners(vue, (nx, ny), coins, trouve)
        cv2.putText(vue, f"vues gardees : {len(points_2d)}   espace : garder   c : calculer   q : quitter",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        cv2.imshow("calibration", cv2.resize(vue, None, fx=0.6, fy=0.6))
        touche = cv2.waitKey(1) & 0xFF
        if touche == ord(" ") and trouve:
            points_3d.append(objet)
            points_2d.append(coins)
        if touche == ord("q"):
            break
        if touche == ord("c") and len(points_2d) >= 10:
            break
    cap.release()
    cv2.destroyAllWindows()
    if len(points_2d) < 10:
        print(f"{len(points_2d)} vues seulement : il en faut au moins 10.")
        return

    erreur, K, distorsion, rvecs, tvecs = cv2.calibrateCamera(points_3d, points_2d, taille, None, None)
    # erreur de reprojection par vue : distance moyenne entre coins détectés et coins reprojetés
    par_vue = [cv2.norm(points_2d[i], cv2.projectPoints(points_3d[i], rvecs[i], tvecs[i], K, distorsion)[0],
                        cv2.NORM_L2) / np.sqrt(len(objet)) for i in range(len(points_2d))]
    np.savez(args.sortie, K=K, distorsion=distorsion, erreur=erreur, taille=np.array(taille), vues=len(points_2d))
    print(f"{len(points_2d)} vues, erreur de reprojection RMS : {erreur:.3f} px "
          f"(par vue : min {min(par_vue):.3f}, max {max(par_vue):.3f})")
    print("Matrice intrinsèque K :\n", np.round(K, 1))
    print(f"Focale : fx = {K[0, 0]:.0f} px, fy = {K[1, 1]:.0f} px ; centre : ({K[0, 2]:.0f}, {K[1, 2]:.0f})")
    print("Distorsion (k1, k2, p1, p2, k3) :", np.round(distorsion.ravel(), 4))

    # image avant / après correction, pour le rapport
    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, taille[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, taille[1])
    ok, img = cap.read()
    cap.release()
    if ok:
        corrigee = cv2.undistort(img, K, distorsion)
        cv2.imwrite(str(Path(args.sortie).with_name("calibration_avant_apres.jpg")), np.hstack([img, corrigee]))
    print("Enregistré :", args.sortie)


if __name__ == "__main__":
    main()
