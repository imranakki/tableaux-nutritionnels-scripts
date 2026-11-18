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

Les images passent par le serveur le temps de l'analyse. Rien n'est enregistré.
Code : https://github.com/imranakki/tableaux-nutritionnels-scripts
