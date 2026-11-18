"""Application web : la page ouvre la webcam dans le navigateur, le serveur fait tourner la chaîne sur le GPU.

    python demo/web/app.py                         # puis ouvrir http://localhost:8000
    python demo/web/app.py --poids modeles/E3_copies.pt --port 8000
    python demo/web/app.py --cpu                   # sans GPU (plus lent)

Chaîne par image : correction de la distorsion (si calibration.npz existe, voir demo/calibrer.py), YOLO,
coins (Canny puis Harris), redressement par notre DLT, pour chaque tableau de l'image. La lecture EasyOCR (environ 1,5 s) passe par une
route à part : la détection continue pendant la lecture.

Le navigateur n'ouvre la webcam que sur http://localhost ou en https : ouvrez la page sur l'ordinateur qui
fait tourner le serveur.

Hébergement (Docker, Hugging Face Spaces) : `gunicorn "app:creer_app()"`, réglé par variables d'environnement
(POIDS, CONF, IMGSZ, CPU=1, PHOTOS=0). Voir deploiement/.
"""
import argparse
import base64
import os
import re
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, Response, jsonify, request, send_from_directory

RACINE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RACINE / "src"))
from pipeline import extraire_valeurs, lignes_tableau, lire_redresse, redresser, trouver_coins  # noqa: E402

ICI = Path(__file__).resolve().parent
app = Flask(__name__, static_folder=str(ICI / "static"), static_url_path="/static")
ETAT = {"modele": None, "nom": None, "conf": 0.6, "imgsz": 1024, "gpu": True, "cartes": None, "cal": None,
        "photos": True, "dossier_modeles": RACINE / "modeles"}
VERROU_YOLO = threading.Lock()     # Ultralytics n'est pas sûr entre fils : une prédiction à la fois
VERROU_OCR = threading.Lock()
# Téléphone relié : le téléphone envoie ses images avec ?session=CODE, le PC lit la dernière image et les
# résultats par /api/session/CODE. En mémoire : un seul processus gunicorn (-w 1).
SESSIONS = {}
VERROU_SESSIONS = threading.Lock()
CODE_SESSION = re.compile(r"^[A-Za-z0-9]{6,16}$")
MAX_TABLEAUX = 6                   # au-delà, la lecture devient trop longue (environ 1 s par tableau sur GPU)


def charger(poids):
    from ultralytics import YOLO
    with VERROU_YOLO:
        ETAT["modele"], ETAT["nom"] = YOLO(str(poids)), Path(poids).name
        ETAT["modele"].predict(np.zeros((640, 640, 3), np.uint8), imgsz=ETAT["imgsz"], verbose=False)  # préchauffe


def decoder(octets):
    img = cv2.imdecode(np.frombuffer(octets, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("image illisible")
    cal = ETAT["cal"]
    if cal is not None and request.args.get("camera") == "1":       # la distorsion vient de la webcam calibrée
        h, w = img.shape[:2]
        if ETAT["cartes"] is None or ETAT["cartes"][0].shape[:2] != (h, w):
            K, _ = cv2.getOptimalNewCameraMatrix(cal["K"], cal["distorsion"], (w, h), 0)
            ETAT["cartes"] = cv2.initUndistortRectifyMap(cal["K"], cal["distorsion"], None, K, (w, h), cv2.CV_16SC2)
        img = cv2.remap(img, ETAT["cartes"][0], ETAT["cartes"][1], cv2.INTER_LINEAR)
    return img


def en_jpeg(img, largeur_max=700):
    if img.shape[1] > largeur_max:
        f = largeur_max / img.shape[1]
        img = cv2.resize(img, (largeur_max, int(img.shape[0] * f)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


def detecter(img):
    """YOLO, puis coins et redressement de chaque tableau (du plus sûr au moins sûr, MAX_TABLEAUX au plus).
    Rend la liste des détections et la liste des images redressées (vides si aucun tableau)."""
    with VERROU_YOLO:
        r = ETAT["modele"].predict(img, imgsz=ETAT["imgsz"], conf=ETAT["conf"], verbose=False,
                                   max_det=MAX_TABLEAUX, half=ETAT["gpu"],      # demi-précision : plus rapide sur GPU
                                   device=None if ETAT["gpu"] else "cpu")[0]
    dets, redresses = [], []
    for i in r.boxes.conf.argsort(descending=True).tolist():
        boite = r.boxes.xyxy[i].cpu().numpy()
        coins, methode = trouver_coins(img, boite)
        redresse, _ = redresser(img, coins)
        dets.append({"boite": [round(float(v), 1) for v in boite], "conf": round(float(r.boxes.conf[i]), 3),
                     "coins": np.asarray(coins, float).round(1).tolist(), "methode": methode})
        redresses.append(redresse)
    return dets, redresses


def session(creer=True):
    """La session du téléphone nommée dans ?session=, ou None. Oublie les sessions de plus de 15 min."""
    code = request.args.get("session", "")
    if not CODE_SESSION.match(code):
        return None
    with VERROU_SESSIONS:
        maintenant = time.time()
        for c in [c for c, v in SESSIONS.items() if maintenant - v["t"] > 900]:
            del SESSIONS[c]
        if code not in SESSIONS:
            if not creer or len(SESSIONS) >= 100:
                return None
            SESSIONS[code] = {"t": maintenant, "vu": 0.0, "n": 0, "nl": 0, "image": None, "resultat": None,
                              "lecture": None, "demande": False}
        return SESSIONS[code]


@app.get("/")
def accueil():
    return send_from_directory(ICI / "static", "index.html")


@app.get("/api/etat")
def etat():
    modeles = sorted(p.name for p in ETAT["dossier_modeles"].glob("*.pt"))
    return jsonify(modele=ETAT["nom"], modeles=modeles, conf=ETAT["conf"], gpu=ETAT["gpu"],
                   calibration=ETAT["cal"] is not None, photos=ETAT["photos"])


@app.post("/api/modele")
def changer_modele():
    nom = Path((request.get_json(silent=True) or {}).get("nom", "")).name
    poids = ETAT["dossier_modeles"] / nom
    if not poids.is_file():
        return jsonify(erreur=f"modèle inconnu : {nom}"), 404
    charger(poids)
    return jsonify(modele=ETAT["nom"])


@app.post("/api/detecter")
def route_detecter():
    t = time.perf_counter()
    try:
        img = decoder(request.get_data())
    except ValueError as e:
        return jsonify(erreur=str(e)), 400
    dets, redresses = detecter(img)
    s = session()
    if request.args.get("redresse") == "1" or s is not None:
        for d, red in zip(dets, redresses):
            d["redresse"] = en_jpeg(red, 500)
    reponse = dict(largeur=img.shape[1], hauteur=img.shape[0], detections=dets,
                   ms=round((time.perf_counter() - t) * 1000))
    if s is not None:                    # image et résultats pour l'écran du PC, demande de lecture pour le téléphone
        with VERROU_SESSIONS:
            s.update(t=time.time(), vu=time.time(), image=en_jpeg(img, 960), resultat=reponse, n=s["n"] + 1)
            reponse = dict(reponse, lire=s["demande"])
            s["demande"] = False
    return jsonify(reponse)


@app.post("/api/lire")
def route_lire():
    """Lit chaque tableau détecté : valeurs et nombre de mots par tableau."""
    t = time.perf_counter()
    try:
        img = decoder(request.get_data())
    except ValueError as e:
        return jsonify(erreur=str(e)), 400
    dets, redresses = detecter(img)
    for d, red in zip(dets, redresses):
        with VERROU_OCR:
            res, mots = lire_redresse(red, ETAT["gpu"])
        d.update(redresse=en_jpeg(red), valeurs=extraire_valeurs(res), lignes=lignes_tableau(res), mots=int(mots))
    reponse = dict(largeur=img.shape[1], hauteur=img.shape[0], detections=dets,
                   ms=round((time.perf_counter() - t) * 1000))
    s = session()
    if s is not None:
        with VERROU_SESSIONS:            # l'image lue part aussi vers le PC (photo figée)
            s.update(t=time.time(), lecture=dict(reponse, image=en_jpeg(img, 1280)), nl=s["nl"] + 1)
    return jsonify(reponse)


@app.get("/api/session")
def route_session():
    """Pour le PC : état du téléphone, dernière image et résultats s'ils sont plus récents que n et nl."""
    s = session(creer=True)
    if s is None:
        return jsonify(erreur="code de session invalide"), 400
    n, nl = request.args.get("n", type=int, default=-1), request.args.get("nl", type=int, default=-1)
    with VERROU_SESSIONS:
        s["t"] = time.time()
        reponse = {"connecte": time.time() - s["vu"] < 5, "n": s["n"], "nl": s["nl"]}
        if s["n"] != n and s["image"]:
            reponse.update(image=s["image"], resultat=s["resultat"])
        if s["nl"] != nl and s["lecture"]:
            reponse["lecture"] = s["lecture"]
    return jsonify(reponse)


@app.post("/api/session/lire")
def route_session_lire():
    """Le PC demande une lecture : le téléphone la lance à sa prochaine image."""
    s = session(creer=False)
    if s is None:
        return jsonify(erreur="téléphone non relié"), 404
    with VERROU_SESSIONS:
        s["demande"] = True
    return jsonify(ok=True)


@app.get("/api/qr")
def route_qr():
    """Code QR (SVG) de l'adresse que le téléphone doit ouvrir."""
    import io
    import segno
    texte = request.args.get("texte", "")[:300]
    if not texte.startswith(("http://", "https://")):
        return jsonify(erreur="adresse attendue"), 400
    tampon = io.BytesIO()
    segno.make(texte, error="m").save(tampon, kind="svg", scale=6, border=2, dark="#111", light="#fff")
    return Response(tampon.getvalue(), mimetype="image/svg+xml")


@app.post("/api/photo")
def route_photo():
    """Garde l'image dans mes_photos/images/test (pour annoter.py et evaluer_photos.py). Coupé en ligne."""
    if not ETAT["photos"]:
        return jsonify(erreur="photos désactivées sur ce serveur"), 403
    try:
        img = decoder(request.get_data())
    except ValueError as e:
        return jsonify(erreur=str(e)), 400
    dossier = RACINE / "mes_photos/images/test"
    dossier.mkdir(parents=True, exist_ok=True)
    nom = dossier / f"photo_{time.strftime('%Y%m%d_%H%M%S')}_{int(time.time() * 1000) % 1000:03d}.jpg"
    cv2.imwrite(str(nom), img)
    return jsonify(fichier=str(nom.relative_to(RACINE)), total=len(list(dossier.glob("*.jpg"))))


def initialiser(poids, conf=0.6, imgsz=1024, cpu=False, calibration=None, photos=True):
    ETAT.update(conf=conf, imgsz=imgsz, gpu=not cpu, photos=photos, dossier_modeles=Path(poids).resolve().parent)
    if calibration and Path(calibration).exists():
        ETAT["cal"] = dict(np.load(calibration))
        print("Calibration chargée : la distorsion de la webcam sera corrigée", flush=True)
    print("Chargement du modèle", poids, flush=True)
    charger(poids)

    def prechauffer_ocr():           # charge EasyOCR en fond : la première lecture ne paie pas le chargement
        with VERROU_OCR:
            lire_redresse(np.full((64, 64, 3), 255, np.uint8), ETAT["gpu"])
    threading.Thread(target=prechauffer_ocr, daemon=True).start()


def creer_app():
    """Point d'entrée de gunicorn : réglages par variables d'environnement."""
    e = os.environ.get
    initialiser(e("POIDS", str(RACINE / "modeles/meilleur.pt")), float(e("CONF", "0.6")), int(e("IMGSZ", "1024")),
                e("CPU", "0") == "1", e("CALIBRATION"), e("PHOTOS", "1") == "1")
    return app


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--poids", default=str(RACINE / "modeles/meilleur.pt"))
    ap.add_argument("--conf", type=float, default=0.6, help="seuil choisi sur la validation pour E1")
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--calibration", default=str(RACINE / "calibration.npz"))
    ap.add_argument("--hote", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    initialiser(a.poids, a.conf, a.imgsz, a.cpu, a.calibration)
    print(f"Ouvrez http://localhost:{a.port}")
    app.run(host=a.hote, port=a.port, threaded=True)


if __name__ == "__main__":
    main()
