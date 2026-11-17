# Image de l'application web pour Hugging Face Spaces (ou tout hébergeur Docker). CPU seulement.
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH PYTHONUNBUFFERED=1 \
    YOLO_CONFIG_DIR=/tmp/Ultralytics MODELES_OCR=/home/user/easyocr \
    CPU=1 IMGSZ=640 PHOTOS=0 POIDS=/home/user/app/modeles/meilleur.pt
WORKDIR /home/user/app

# torch en version CPU : image deux fois plus petite que la version CUDA
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir --user -r requirements.txt
# modèles EasyOCR téléchargés à la construction : pas d'attente au premier visiteur
RUN python -c "import easyocr; easyocr.Reader(['fr', 'en'], gpu=False, verbose=False, model_storage_directory='/home/user/easyocr')"

COPY --chown=user . .
EXPOSE 7860
# un seul processus (le modèle est chargé une fois), plusieurs fils (la détection continue pendant l'OCR)
CMD ["gunicorn", "-w", "1", "--threads", "4", "-t", "180", "-b", "0.0.0.0:7860", "--chdir", "demo/web", "app:creer_app()"]
