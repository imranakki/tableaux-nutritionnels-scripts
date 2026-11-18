---
title: Tableaux nutritionnels
emoji: 🥫
colorFrom: green
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
license: agpl-3.0
short_description: Détection et lecture des tableaux nutritionnels canadiens
---

# Tableaux nutritionnels canadiens

Projet GIF-7001 Vision numérique (Université Laval, équipe 11). Montrez le tableau de valeur nutritive d'un
emballage à la webcam, ou importez une photo : YOLOv8m trouve le tableau, Canny et Harris trouvent ses coins,
notre DLT le redresse, EasyOCR lit les valeurs.

Quand la caméra tourne, 2 images par seconde sont enregistrées avec les boîtes détectées, pour constituer le
jeu de données du projet (imranakki/tableaux-nutritionnels-photos). Les photos importées ne sont pas enregistrées.
Code : https://github.com/imranakki/tableaux-nutritionnels-scripts
