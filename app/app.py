"""
Floorplan to Room — aplikasi FastAPI.

Upload denah 2D (PNG/JPG/JPEG) -> segmentasi (U-Net ResNet34) -> mask dibersihkan ->
model 3D (.glb / .obj) yang bisa diputar di browser.

Jalankan dari root repository:
    uvicorn app.app:app --port 8000      ->  http://localhost:8000
"""
import sys
import time
import uuid
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR))

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

import model_loader as ml
from model_loader import DEVICE, RESOLUTIONS, clean_mask, count_parts, get_model, load_floorplan, predict
from reconstruct import build_3d, png_b64

RESULTS_DIR = APP_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# Warna mask 2D di UI
MASK_COLORS = np.array([
    [239, 232, 220],   # background
    [230, 217, 195],   # floor
    [58, 50, 42],      # wall
    [180, 119, 79],    # door
    [143, 163, 166],   # window
], dtype=np.uint8)

app = FastAPI(title="Floorplan to Room")


@app.get("/api/status")
def status():
    try:
        get_model()
        return {"ready": True, "device": DEVICE.type, **ml._model_info}
    except Exception as e:
        return {"ready": False, "device": DEVICE.type, "error": str(e)}


@app.post("/api/reconstruct")
async def reconstruct(
    file: UploadFile = File(...),
    resolution: str = Form("standard"),
    clean: bool = Form(True),
    wall_height: float = Form(2.8),
    plan_width: float = Form(12.0),
):
    t0 = time.time()
    data = await file.read()
    if len(data) > 25 * 1024 * 1024:
        raise HTTPException(413, "File is larger than 25 MB.")
    try:
        image = load_floorplan(data)
    except Exception:
        raise HTTPException(400, "Could not read the image. Use PNG, JPG or JPEG.")
    if not (1.5 <= wall_height <= 6) or not (2 <= plan_width <= 200):
        raise HTTPException(400, "Wall height must be 1.5–6 m and plan width 2–200 m.")

    try:
        model = get_model()
    except FileNotFoundError as e:
        raise HTTPException(503, str(e))

    timings = {}
    t = time.time()
    raw = predict(model, image, RESOLUTIONS.get(resolution, 640))
    timings["segment_ms"] = round((time.time() - t) * 1000)
    t = time.time()
    mask = clean_mask(raw) if clean else raw
    timings["clean_ms"] = round((time.time() - t) * 1000)
    t = time.time()
    try:
        scene, size = build_3d(mask, wall_height, plan_width)
    except ValueError as e:
        raise HTTPException(422, str(e))
    timings["mesh_ms"] = round((time.time() - t) * 1000)

    job = uuid.uuid4().hex[:12]
    out = RESULTS_DIR / job
    out.mkdir()
    scene.export(out / "model.glb")
    scene.export(out / "model.obj")
    Image.fromarray(MASK_COLORS[mask]).save(out / "mask.png")

    return JSONResponse({
        "id": job,
        "filename": file.filename,
        "image_size": list(image.size),
        "mask": png_b64(MASK_COLORS[mask]),
        "glb_url": f"/api/results/{job}/model.glb",
        "obj_url": f"/api/results/{job}/model.obj",
        "mask_url": f"/api/results/{job}/mask.png",
        "counts": count_parts(mask),
        "size": size,
        "timings": timings,
        "total_ms": round((time.time() - t0) * 1000),
    })


@app.get("/api/results/{job}/{name}")
def result_file(job: str, name: str):
    if not job.isalnum() or name not in {"model.glb", "model.obj", "mask.png"}:
        raise HTTPException(404)
    path = RESULTS_DIR / job / name
    if not path.exists():
        raise HTTPException(404)
    return FileResponse(path, filename=f"floorplan_{name}")


app.mount("/", StaticFiles(directory=APP_DIR / "static", html=True), name="static")
