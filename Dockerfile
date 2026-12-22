FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends curl libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /srv
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir segmentation-models-pytorch opencv-python pillow numpy \
    fastapi uvicorn python-multipart trimesh shapely mapbox-earcut
COPY app ./app
CMD sh -c 'mkdir -p floorplan_v2_training && \
  [ -f floorplan_v2_training/UNet_ResNet34_best.pth ] || \
  curl -L -o floorplan_v2_training/UNet_ResNet34_best.pth "$MODEL_URL"; \
  uvicorn app.app:app --host 0.0.0.0 --port ${PORT:-8000}'
