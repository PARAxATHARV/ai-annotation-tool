FROM python:3.12-slim

# OpenCV (used by ultralytics) needs libgl1/libglib2.0-0; git installs the CLIP text package
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
# CPU-only PyTorch keeps the image small; Docker on a Mac can't use the Apple GPU anyway
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY tests ./tests

# Download the pretrained models (YOLOE-seg, its MobileCLIP text encoder, MobileSAM)
# at build time so the app works offline afterwards
ENV WEIGHTS_DIR=/weights DATA_DIR=/data DEVICE=cpu
RUN python -c "from app.ai import assistant; assistant._set_labels(['object']); assistant.sam; print('models ready')"

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
