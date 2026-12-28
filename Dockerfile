# Deployment (mis. Railway/Render): PyTorch versi CPU + aplikasi FastAPI.
# Model diunduh dari GitHub Release saat start (variabel MODEL_URL).
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends curl libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /srv
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY app/requirements.txt app/requirements.txt
RUN pip install --no-cache-dir -r app/requirements.txt
COPY app ./app
ENV MODEL_PATH=/srv/outputs/models/UNet_ResNet34_best.pth
CMD sh -c 'mkdir -p outputs/models && \
  [ -f "$MODEL_PATH" ] || curl -L -o "$MODEL_PATH" "$MODEL_URL"; \
  uvicorn app.app:app --host 0.0.0.0 --port ${PORT:-8000}'
