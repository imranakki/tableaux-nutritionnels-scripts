# Tableaux nutritionnels canadiens : version scripts Python

GIF-7001 Vision numérique, Université Laval, équipe 11 (Aicha Laribia, Imran Akki).

Même projet que le carnet `projet_final.ipynb`, découpé en scripts Python qui **reprennent là où ils
s'étaient arrêtés** après une coupure. Deux machines :

| Où | Quoi | Commande |
|---|---|---|
| Votre ordinateur | téléchargements, boîtes humaines canadiennes, qualité, séparation. **Aucun entraînement.** | `bash lancer_local.sh` |
| Votre ordinateur | compression maximale (xz -9e) et envoi sur Hugging Face | (fait par `lancer_local.sh`) |
| Serveur de l'école (GPU 10 Go) | téléchargement des sources, choix de σ, copies, professeur, pseudo-étiquettes | `telecharger_sources.py`, `preparer.py --phase serveur` |
| Serveur de l'école | entraînements E1 à E4, ablations, évaluation, figures du rapport | `entrainer.py` |

## Contenu

| Fichier | Rôle |
|---|---|
| `config.py` | Tous les réglages, modifiables par variables d'environnement |
| `preparer.py` | Les 15 étapes de préparation, phase `local` ou `serveur`, saute celles déjà finies |
| `preparation/eNN_*.py` | Une étape par fichier. L'en-tête de chaque fichier explique quoi et pourquoi |
| `lancer_local.sh` | Phase locale complète sans surveillance : préparation, compression, envoi |
| `empaqueter_sources.py` | Compresse les sources en archives .tar.xz (xz -9e), avec manifeste SHA-256 |
| `publier.py` | Envoie les archives dans un dépôt de données Hugging Face |
| `telecharger_sources.py` | Serveur : télécharge en parallèle, vérifie, décompresse, adapte les chemins |
| `entrainer.py` | Serveur : entraînements équitables, résultats, robustesse, ablations, coins, OCR, export |
| `src/outils.py` | Modèles du cours : DLT, homographie, Lambert, Blinn-Phong, flou, bruit, réduction anti-repliement |
| `src/recadrages.py` | Boîtes humaines retrouvées à partir des recadrages des bénévoles (corrélation) |
| `src/donnees.py` | Téléchargements et mesures de qualité |
| `src/jeux.py` | Écriture des jeux YOLO, copies, tests dégradés (parallèle, avec reprise) |
| `src/pseudo.py` | Pseudo-étiquettes vérifiées (avec reprise) |
| `src/entrainement.py` | Entraînement équitable (même nombre d'images par époque), F1, matrice de confusion |
| `src/pipeline.py` | Coins (Canny, Harris), redressement par DLT, lecture EasyOCR, vérification « est un tableau » |
| `src/etat.py` | Mécanique de reprise : marqueurs d'étape, écritures atomiques, journal |
| `EXPLICATIONS.md` | Le pourquoi de chaque étape, et la réponse à chaque commentaire du professeur |

## 1. Sur votre ordinateur

/home est presque plein : tout va sur le disque Seagate.

```bash
cd ~/Desktop/tableaux-nutritionnels-scripts
export TRAVAIL=/media/imranakki/Seagate/tableaux_donnees
export HF_TOKEN=...                                   # jeton avec droit d'ÉCRITURE (voir plus bas)
export DEPOT_HF=imranakki/tableaux-nutritionnels-sources
setsid nohup bash lancer_local.sh > $TRAVAIL/lancer_local.log 2>&1 &
tail -f $TRAVAIL/journal.log                          # suivre (Ctrl+C quitte l'affichage, pas le calcul)
python preparer.py --liste                            # état des étapes
```

| Étape locale | Quoi | Durée |
|---|---|---|
| 01 | jeux annotés Hugging Face | 10 min |
| 02 | base Open Food Facts (8 Go, supprimée après) | 10 à 60 min |
| 03 | boîtes humaines canadiennes : recadrages des bénévoles (environ 790 produits) | 20 min |
| 04, 05 | qualité (et faux rejets lus par OCR), séparation | 15 min |
| 11 | 20 000 photos canadiennes non recadrées (environ 5 Go) | 30 à 60 min |
| 15 | originaux du test, valeurs déclarées | 1 min |
| compression | xz -9e sur 6 cœurs | 1 à 2 h |

L'OCR des étapes 03 et 04 utilise le GPU pour LIRE du texte. Rien n'est entraîné sur votre ordinateur.

**Coupure ?** Relancez `lancer_local.sh` : chaque partie reprend où elle s'était arrêtée.

**Jeton Hugging Face.** huggingface.co > Settings > Access Tokens > Create new token :
* ordinateur : type **Write** (ou fine-grained avec « Write access to contents/settings of all repos ») ;
* serveur : type **Read**, seulement si le dépôt est privé.

Sans jeton d'écriture, `lancer_local.sh` s'arrête après la compression. Envoyez ensuite avec :
`HF_TOKEN=... python publier.py --depot imranakki/tableaux-nutritionnels-sources`

**Compression.** xz -9e est le niveau le plus fort de LZMA2. Les photos sont déjà en JPEG : on n'y gagne
qu'environ 2 %. Les tables (csv) se réduisent bien plus.

## 2. Sur le serveur de l'école (GPU 10 Go)

Une seule fois :

```bash
git clone <ce dépôt> && cd tableaux-nutritionnels-scripts
module load gcc opencv                # Alliance / Calcul Canada : à refaire à chaque session
pip install -r requirements-serveur.txt hf_xet
export TRAVAIL=~/tableaux_donnees      # disque PERMANENT (pas /tmp ni /var/tmp : vidés au redémarrage)
export HF_TOKEN=...                    # jeton Read, seulement si le dépôt est privé
python telecharger_sources.py --depot imranakki/tableaux-nutritionnels-sources
```

Puis, en tâche de fond (et à relancer tel quel après une coupure) :

```bash
nohup sh -c "python preparer.py --phase serveur && python entrainer.py" > $TRAVAIL/serveur.log 2>&1 &
tail -f $TRAVAIL/serveur.log
```

| Partie serveur | Durée indicative (10 Go) |
|---|---|
| 06 réduction, 08 copies, 13 jeu E4, 14 robustesse | 1 h |
| 07 choix de σ (3 x 20 époques, yolov8s) | 1 à 2 h |
| 09 professeur (40 époques, yolov8s) | 1 h |
| 10 et 12 pseudo-étiquettes (OCR de 20 000 photos) | 4 à 8 h |
| E1 à E4 (yolov8m, 100 époques, lot 8) | 2 à 3 h chacun |
| 5 ablations | 2 à 3 h chacune |
| évaluation, coins, OCR, export | 1 h |

Total : environ 30 à 40 h, donc plusieurs sessions : chaque relance reprend où la précédente s'est arrêtée.
Plus court : `EPOQUES=60` et/ou `ABLATIONS=0`. Mémoire : yolov8m à 1 024 px en lot 8 tient dans 10 Go ;
en cas de manque de mémoire, `LOT_FINAL=4`.

À la fin : `$TRAVAIL/sortie.zip` (figures, tableaux avec légende, poids `meilleur.pt` pour la démo).

## Essai rapide

`MODE_RAPIDE=1` : petit échantillon, 1 à 2 époques, autre dossier. Vérifie toute la chaîne en 20 à 40 min.

## 3. Démonstration en temps réel (webcam, votre ordinateur)

Poids : `modeles/meilleur.pt` (E1, choisi sur la validation), tiré de `sortie.zip` (`poids/meilleur.pt`).
Le fichier fait 52 Mo et n'est pas dans git : copiez-le dans `modeles/`.

```bash
pip install ultralytics==8.4.177 easyocr opencv-python
python demo/calibrer.py                 # une fois : damier 9 x 6, 15 à 20 vues, écrit calibration.npz
python demo/temps_reel.py               # webcam 0 ; --source video.mp4 ou --source dossier/ ; --cpu sans GPU
python demo/annoter.py                  # annoter les photos prises avec la touche s
python demo/evaluer_photos.py           # mAP50, F1 et images par seconde sur vos photos
```

Application web (même chaîne, dans le navigateur) :

```bash
pip install flask
python demo/web/app.py                  # puis ouvrir http://localhost:8000
```

La page ouvre la webcam, dessine la boîte YOLO (orange) et les coins (vert) en direct, montre le tableau redressé
par notre DLT et les valeurs lues par EasyOCR. Boutons : lire (O), lecture auto (A), garder la photo pour
l'évaluation (S, dans mes_photos/), prendre une photo (P : fige la caméra et lit l'image en pleine résolution), importer une photo, choix du modèle (E1 ou E3). Jusqu'à 6 tableaux par image : chacun
est numéroté, redressé et lu. La lecture montre toutes les lignes d'un tableau canadien (portion, calories,
12 nutriments, vitamines lues) avec quantité et % de la valeur quotidienne.

Téléphone comme caméra : sur le PC, « Utiliser mon téléphone » affiche un code QR. Le téléphone l'ouvre, filme,
et le PC montre ses images, les boîtes et les lectures en direct (« Lire » sur le PC lance la lecture sur le
téléphone). Le téléphone n'ouvre sa caméra qu'en https : utilisez le site hébergé. Le navigateur n'ouvre la
webcam que sur localhost ou en https : ouvrez la page sur l'ordinateur qui fait tourner le serveur.

Chaîne : correction de la distorsion (calibration), YOLO, coins (Canny puis Harris), redressement par notre DLT,
lecture EasyOCR dans un fil séparé. Touches : o lire, a lecture auto toutes les 2 s, s photo, r vidéo, q quitter.
Mesuré sur un portable RTX 3060 (6 Go) : 23 images par seconde pour détection + coins + redressement, 1,5 s par lecture OCR.

En ligne (Hugging Face Space, GPU T4, veille après 15 min sans visiteur) :
https://imranakki-tableaux-nutritionnels.hf.space . Mesuré : détection + coins 0,16 s sur le serveur
(0,35 s aller-retour), lecture OCR 1 s. Republier : `python deploiement/construire_space.py --publier`.
Version CPU sur Google Cloud Run : `bash deploiement/deployer_cloud_run.sh`.

Collecte d'images : quand une caméra tourne (webcam ou téléphone), la page envoie 2 images par seconde en pleine
résolution. Le serveur les garde avec les boîtes YOLO (images/test, labels/test, metadonnees.jsonl), au plus
5 000 par jour. En local : dans mes_photos/. En ligne : dépôt de données privé imranakki/tableaux-nutritionnels-photos,
envoi toutes les 2 min (variable DEPOT_PHOTOS et secret HF_TOKEN du Space). Corriger les boîtes : annoter.py.
