# Explications : le pourquoi de chaque étape

Ce document se lit avec le code ouvert à côté. Chaque fichier `preparation/eNN_*.py` commence par un en-tête
qui dit ce qu'il fait ; ici on explique les choix et le lien avec le rapport.

## Pourquoi deux machines ?

Au dernier essai, le carnet tournait 22 h d'affilée sur la grappe. Un redémarrage du nœud a vidé `/var/tmp`
et il a fallu tout retélécharger. Maintenant :
* **votre ordinateur** fait ce qui demande internet et peu de calcul : téléchargements depuis Open Food Facts
  et Hugging Face, recadrages des bénévoles, contrôle qualité, séparation. Aucun entraînement ;
* il compresse le résultat (xz -9e) et l'envoie sur Hugging Face, une fois ;
* **le serveur de l'école** télécharge ces archives en quelques minutes, puis fait tout ce qui entraîne un
  modèle : choix de σ, professeur, pseudo-étiquettes (qui ont besoin du professeur), E1 à E4, ablations.

`preparer.py --phase local` ne lance que les étapes locales : impossible de lancer un entraînement par erreur.

## Entraînement équitable sur le serveur

Commentaire du professeur : E3 avait 20 époques contre 80 pour E1 et E2. Maintenant, tous les modèles ont le
même nombre d'époques ET le même nombre d'images par époque : la taille de l'entraînement de E2.
* E3 : à chaque époque, une seule version (originale ou copie) de chaque photo.
* E4 : sa réserve compte des milliers de photos vérifiées ; chaque époque en tire un nouvel échantillon de la
  même taille. E4 profite de la variété sans avoir plus d'images par époque.
Les courbes d'apprentissage et `diagnostic_apprentissage.csv` montrent si chaque modèle a convergé.

## Comment marche la reprise

Trois mécanismes, du plus gros au plus fin (`src/etat.py`) :

1. **Marqueur d'étape.** Une étape finie écrit `etat/<étape>.json` (avec son bilan). Une étape avec marqueur
   est sautée.
2. **Travail déjà fait à l'intérieur d'une étape.**
   * Images : l'étiquette `.txt` est écrite après l'image. Étiquette présente = image finie = sautée.
   * Photos téléchargées : écrites sous `.part.jpg`, puis renommées. Photo présente = photo complète.
   * OCR : un csv partiel est complété après chaque lot de 16 photos. Au relancement, les photos lues sont
     sautées.
   * Entraînements : Ultralytics écrit `last.pt` à chaque époque ; `entrainer()` repart de là.
3. **Écriture atomique.** Les tables sont écrites dans un fichier temporaire puis renommées : jamais de
   fichier à moitié écrit.

## Supervisé et semi-supervisé

Le jeu de Hugging Face ne compte qu'une quarantaine de produits canadiens. Deux sources en ajoutent :

| Source | Type | Boîte | Combien | Va dans |
|---|---|---|---|---|
| Hugging Face | supervisé | tracée par un humain | 1 206 photos (40 produits canadiens) | train, val, test |
| Recadrages des bénévoles (03) | supervisé | recadrage humain, retrouvé par corrélation, vérifié par OCR | environ 790 produits canadiens | train, val, test |
| nutrient-detection-layout (10) | semi-supervisé | professeur, vérifiée par les valeurs encadrées par un humain | environ 1 000 photos | train |
| Photos canadiennes non recadrées (12) | semi-supervisé | professeur, vérifiée par OCR | environ 15 000 photos sur 20 000 | train |

Validation et test : uniquement des boîtes humaines.

**Sous-apprentissage et sur-apprentissage.** Plus de données combat surtout le **sur**-apprentissage (le
modèle apprend par cœur les 850 photos d'entraînement). Le **sous**-apprentissage vient d'un modèle trop petit
ou de trop peu d'époques. Les courbes d'apprentissage du script d'entraînement trancheront : perte de
validation qui remonte = sur-apprentissage ; pertes d'entraînement et de validation encore en baisse à la
dernière époque = sous-apprentissage (ajouter des époques).

## Les étapes

### 01. Jeux annotés
`nutrition-table-detection` : 1 206 photos, boîte du tableau tracée à la main. Les 4 classes d'origine
(tableau, petit tableau, petit tableau d'énergie, tableau en texte) deviennent une seule classe.

### 02. Base Open Food Facts
On lit la base complète en bloc (fichier parquet) au lieu d'interroger l'API : pas de limite de débit,
pas de serveur surchargé. Elle donne les produits vendus au Canada, la taille des photos (brute et
sélectionnée, pour l'étape 03) et les valeurs nutritives déclarées (vérité terrain pour l'OCR).

### 03. Boîtes humaines canadiennes : les recadrages des bénévoles
Sur Open Food Facts, un bénévole peut recadrer la photo nutrition sur le tableau. La base donne la taille du
recadrage, pas sa position. On la retrouve par **corrélation croisée normalisée** (`cv2.matchTemplate`), dans
les 4 rotations de 90°, à l'échelle connue. Score >= 0,85 exigé (figure `recadrages_scores.png`).
Le bénévole recadre parfois autre chose : sur les 100 premiers produits, 19 recadrages ne montraient pas de tableau (liste d'ingrédients, logo). L'OCR
vérifie donc la boîte : au moins 3 mots nutritionnels, dont 2 propres aux tableaux (calories, lipides,
glucides, cholestérol, nutrition). Une liste d'ingrédients contient « sucre », « sel », « sodium », mais
rarement « calories » ou « lipides ». Les petits tableaux sont agrandis à 800 px avant l'OCR.

### 04. Qualité
Mesures prises **sur le tableau**, remis à 512 px de large (au rapport préliminaire : sur l'image entière).
* La règle des reflets rejetait les étiquettes à fond blanc : on la retire (figure `ancien_reflets.png`).
* La règle de netteté rejetait les gros plans : à largeur fixe, le texte a la même taille partout.
* **Seuil de 250** (commentaire du professeur) : figure `seuil_250.png`, chiffres dans `seuil_250.json`.
  Un capteur 8 bits plafonne à 255. La compression JPEG étale ce plafond sur 250 à 255. L'histogramme
  descend jusqu'à un creux vers 249 puis remonte au pic de 255. 250 sépare les pixels mesurés des pixels
  saturés.
* **Faux rejets sur 100 images** (objectif S+1) : `faux_rejets_resume.csv`. 50 rejets par règle, lus par
  EasyOCR ; tableau lisible rejeté = faux rejet.

### 05. Séparation par produit
Toutes les photos d'un produit dans le même ensemble, sinon le test est gonflé. Tirage 70/15/15 fait à part
pour les produits canadiens et les autres : chaque ensemble a la même part de produits canadiens. Avec les
recadrages, le test compte environ 120 produits canadiens (contre 18 photos au dernier essai). Au dernier essai, le test canadien faisait
18 photos : intervalle de confiance du F1 de 0,80 à 1,00, trop large pour départager les modèles.

### 06. Réduction anti-repliement
Sans filtre, garder un pixel sur f viole Nyquist. On écrit le jeu brut (E1, sans filtre) et trois jeux propres
(σ = f/2, f/3, f/4).

### 07. Choix de σ (GPU)
Au rapport préliminaire, E2 (σ = f/2) résistait moins au bruit que E1. On choisit k sur la **validation**
(propre et bruitée). Le test n'est jamais regardé avant les résultats finaux.

### 08. Copies modifiées
Cinq modèles du cours, chacun avec une probabilité de 0,5 : homographie (notre DLT), Lambert et inverse du
carré, Blinn-Phong, flou, bruit. Le reflet tombe **n'importe où** (au rapport préliminaire, il tombait toujours
sur le tableau et E3 avait appris à encadrer la tache blanche). On écrit aussi les copies des 5 ablations
(objectif S+2).

### 09. Professeur (GPU)
YOLO entraîné sur les photos humaines (+ copies). Il propose des boîtes sur des photos sans annotation.

### 10 et 12. Pseudo-étiquettes vérifiées
Une boîte du professeur n'est gardée que si une vérification **indépendante** la confirme :
* 10 : la boîte contient toutes les valeurs nutritives encadrées par un humain ;
* 12 : même vérification OCR que l'étape 03 (3 mots, dont 2 propres aux tableaux).
Les produits de validation et de test sont exclus. **À faire par l'équipe** : regarder les 48 images de
`rapport_preparation/audit_pseudo/` et compter les boîtes fausses (précision des pseudo-étiquettes, au rapport).

### 11. Photos canadiennes
Seau public AWS d'Open Food Facts. Le tirage des produits est écrit avant le premier téléchargement : après
une coupure, on reprend la même liste.

### 13. Jeu supplémentaire (E4)
Photos acceptées, même filtre que le jeu propre, plus une copie modifiée chacune. Entraînement seulement.

### 14. Robustesse
Test dégradé à niveaux fixes et graines fixes : tous les modèles voient les mêmes images.

### 15. Extras du test
Originaux du test (l'OCR lit mieux à pleine résolution) et valeurs déclarées des produits du test : le serveur
n'a pas besoin de la base de 8 Go. Ensuite, `empaqueter_sources.py` fait les archives (empreinte SHA-256 dans
`manifeste_sources.json`).

## Commentaires du professeur et où ils sont traités

| Commentaire | Réponse | Où |
|---|---|---|
| YOLO n'est pas vu en cours | YOLO est un détecteur externe. Le cours sert à préparer (qualité, Nyquist), créer des photos difficiles (DLT, Lambert, Blinn-Phong, flou, bruit) et redresser (Canny, Harris, DLT) | rapport, section 1 |
| Expliquer le seuil de 250 | Histogramme 230 à 255 : creux vers 249, pic du plafond à 255 | étape 04, `seuil_250.png` |
| E3 : 20 époques contre 80 | Même nombre d'époques ET même nombre d'images par époque : à chaque époque, une seule version (originale ou copie) de chaque photo (`UneVersionParGroupe`) | `src/entrainement.py`, entraînement |
| Légende du tableau de résultats | Chaque colonne définie dans la légende | rapport, section 3 |
| F1, matrice de confusion, courbes | F1 avec intervalle de confiance (bootstrap), matrices, courbes d'apprentissage | script d'entraînement |
| Vidéo : présenter le projet | Script de vidéo à part | vidéo |

## Ce que contient le jeu final

| Dossier | Expérience | Contenu |
|---|---|---|
| `propre/` | E2, et validation et test pour tous | photos gardées, σ retenu |
| `brut/` | E1 | toutes les photos, sans filtre |
| `copies/` | E3 | 3 copies par photo d'entraînement |
| `copies_sans_<m>/` | ablations | copies sans la modification m |
| `supp/`, `supp_copies/` | E4 | photos à pseudo-étiquettes vérifiées |
| `robustesse/` | robustesse | test dégradé |
| `originaux_test/`, `nutriments_test.json` | lecture OCR | pleine résolution, vérité terrain |
| `meta/` | rapport | tables, figures, poids du professeur |
