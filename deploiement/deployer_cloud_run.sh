#!/bin/bash
# Met en ligne l'application web sur Google Cloud Run (CPU, s'éteint sans visiteur, une instance au plus).
#   bash deploiement/deployer_cloud_run.sh            # après une modification : reconstruit, pousse, déploie
set -e
P=${PROJET:-tableaux-nutritionnels-gif7001}
REGION=northamerica-northeast1
IMAGE=$REGION-docker.pkg.dev/$P/web/tableaux:$(date +%Y%m%d-%H%M)
cd "$(dirname "$0")/.."
python deploiement/construire_space.py
docker build --build-arg TORCH=cpu --build-arg CPU=1 --build-arg IMGSZ=640 -t "$IMAGE" deploiement/space
docker push "$IMAGE"
gcloud run deploy tableaux-nutritionnels --image "$IMAGE" --project "$P" --region $REGION --port 7860 \
  --cpu 2 --memory 4Gi --cpu-boost --min-instances 0 --max-instances 1 --concurrency 8 --timeout 300 \
  --allow-unauthenticated --quiet
