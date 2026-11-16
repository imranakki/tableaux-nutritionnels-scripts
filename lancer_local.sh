#!/usr/bin/env bash
# Phase locale complète, sans surveillance : préparation, compression, puis envoi si un jeton d'écriture est là.
#   export TRAVAIL=/media/imranakki/Seagate/tableaux_donnees
#   export HF_TOKEN=...            # jeton avec droit d'écriture (facultatif : sans lui, on s'arrête après la compression)
#   export DEPOT_HF=imranakki/tableaux-nutritionnels-sources
#   setsid nohup bash lancer_local.sh > "$TRAVAIL/lancer_local.log" 2>&1 &
# Relancer le même script après une coupure : chaque partie reprend où elle s'était arrêtée.
set -e
cd "$(dirname "$0")"
PY=${PY:-/opt/anaconda3/envs/torch/bin/python}
# attendre une préparation déjà en cours (lancée à la main)
while pgrep -f "preparer.py --phase local" > /dev/null; do sleep 60; done
"$PY" preparer.py --phase local
"$PY" empaqueter_sources.py
if [ -n "$HF_TOKEN" ] && [ -n "$DEPOT_HF" ]; then
    "$PY" publier.py --depot "$DEPOT_HF"
else
    echo "Pas de HF_TOKEN ou de DEPOT_HF : paquet prêt dans $TRAVAIL/paquet_sources, envoi à faire avec publier.py"
fi
