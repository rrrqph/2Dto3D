"""
Floorplan to Room - web app
---------------------------
Upload a 2D floor plan (.png / .jpg / .jpeg) -> segmentation with the trained
U-Net (ResNet34) -> cleaned mask -> 3D model (.glb / .obj) shown in the browser.

Run (inside ~/floorplan with .venv active):
    pip install fastapi uvicorn python-multipart trimesh shapely mapbox-earcut
    uvicorn app.app:app --port 8000
Then open http://localhost:8000
"""
import io
import os
import time
import uuid
import base64
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import trimesh
import segmentation_models_pytorch as smp
from PIL import Image, ImageOps
from shapely.geometry import Polygon, MultiPolygon
from shapely.ops import unary_union
from torchvision.transforms import functional as TF
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

# ------------------------------------------------------------------
# Config
# ------------------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent
MODEL_PATH = Path(os.environ.get(
    "MODEL_PATH", PROJECT_DIR / "floorplan_v2_training" / "UNet_ResNet34_best.pth"))
RESULTS_DIR = APP_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

NUM_CLASSES = 5
BG, FLOOR, WALL, DOOR, WINDOW = range(5)
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
RESOLUTIONS = {"fast": 512, "standard": 640, "fine": 832}   # long side used for the model

# Colours for the 2D mask (match the UI)
MASK_COLORS = np.array([
    [239, 232, 220],   # background
    [230, 217, 195],   # floor
    [58, 50, 42],      # wall
    [180, 119, 79],    # door
    [143, 163, 166],   # window
], dtype=np.uint8)

DEVICE = (
    torch.device("cuda") if torch.cuda.is_available()
    else torch.device("mps") if torch.backends.mps.is_available()
    else torch.device("cpu")
)

# ------------------------------------------------------------------
# Model
# ------------------------------------------------------------------
_model = None
_model_info = {}


def get_model():
    global _model, _model_info
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model not found: {MODEL_PATH}. Train it with "
                "floorplan_v2_pretrained_mac.ipynb first, or set MODEL_PATH.")
        ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
        model = smp.Unet(encoder_name=ckpt.get("encoder", "resnet34"), encoder_weights=None,
                         in_channels=3, classes=ckpt.get("num_classes", NUM_CLASSES))
        model.load_state_dict(ckpt["model_state_dict"])
        _model = model.to(DEVICE).eval()
        _model_info = {"epoch": ckpt.get("epoch"), "val_miou": ckpt.get("best_val_miou")}
    return _model


# ------------------------------------------------------------------
# Image -> mask (same steps as the notebook)
# ------------------------------------------------------------------
def load_floorplan(data: bytes) -> Image.Image:
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data)))
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        bg.alpha_composite(img)
        return bg.convert("RGB")
    return img.convert("RGB")


@torch.no_grad()
def predict(model, image: Image.Image, long_side: int) -> np.ndarray:
    """Class mask (H, W) at the image's own resolution."""
    W, H = image.size
    s = long_side / max(W, H)
    work = image.resize((max(1, round(W * s)), max(1, round(H * s))),
                        Image.BOX if s < 1 else Image.BICUBIC)
    w, h = work.size
    pw, ph = (32 - w % 32) % 32, (32 - h % 32) % 32
    padded = Image.new("RGB", (w + pw, h + ph), (255, 255, 255))
    padded.paste(work, (0, 0))
    x = TF.normalize(TF.to_tensor(padded), MEAN, STD)[None].to(DEVICE)
    probs = torch.softmax(model(x)[:, :, :h, :w], 1)
    probs = F.interpolate(probs, size=(H, W), mode="bilinear", align_corners=False)
    return probs.argmax(1)[0].cpu().numpy().astype(np.uint8)


def _fill_with_neighbors(mask, blob):
    ring = cv2.dilate(blob.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & ~blob
    vals = mask[ring]
    vals = vals[vals != mask[blob][0]]
    mask[blob] = np.bincount(vals, minlength=NUM_CLASSES).argmax() if vals.size else BG


def clean_mask(mask, wall_min_frac=0.0003, opening_min_frac=0.00015, close_px=3):
    """Remove small blobs (text, symbols) and close small wall gaps."""
    out = mask.copy()
    area = out.size
    min_area = {WALL: wall_min_frac * area, DOOR: opening_min_frac * area,
                WINDOW: opening_min_frac * area}
    for cls in (WALL, DOOR, WINDOW):
        n, lab, stats, _ = cv2.connectedComponentsWithStats((out == cls).astype(np.uint8), connectivity=8)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < min_area[cls]:
                _fill_with_neighbors(out, lab == i)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (close_px, close_px))
    wall = cv2.morphologyEx((out == WALL).astype(np.uint8), cv2.MORPH_CLOSE, k).astype(bool)
    out[wall & (out != DOOR) & (out != WINDOW)] = WALL

    # Stray floor: floor patches that touch no wall, door or window (e.g. a scan
    # border mistaken for floor) are not part of the building -> background.
    structure = np.isin(out, (WALL, DOOR, WINDOW)).astype(np.uint8)
    near = cv2.dilate(structure, np.ones((11, 11), np.uint8)).astype(bool)
    n, lab = cv2.connectedComponents((out == FLOOR).astype(np.uint8), connectivity=8)
    for i in range(1, n):
        blob = lab == i
        if not (blob & near).any():
            out[blob] = BG
    return out


def count_parts(mask):
    def comps(binary, min_px):
        n, _, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=4)
        return int(sum(stats[i, cv2.CC_STAT_AREA] >= min_px for i in range(1, n)))
    area = mask.size
    return {
        "rooms": comps(mask == FLOOR, 0.004 * area),
        "doors": comps(mask == DOOR, 0.0002 * area),
        "windows": comps(mask == WINDOW, 0.0002 * area),
    }


# ------------------------------------------------------------------
# Mask -> 3D
# ------------------------------------------------------------------
def mask_polygons(binary: np.ndarray, scale: float, min_area_px: float = 6.0, eps: float = 0.8):
    """Binary mask -> shapely (Multi)Polygon in metres. Image y is flipped
    (x, -y) so that the final Y-up rotation keeps the plan un-mirrored."""
    binary = binary.astype(np.uint8)
    if binary.max() == 0:
        return None
    contours, hierarchy = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return None
    hierarchy = hierarchy[0]
    polys = []

    def to_xy(c):
        c = cv2.approxPolyDP(c, eps, True).reshape(-1, 2).astype(float)
        return [(x * scale, -y * scale) for x, y in c]

    for i, c in enumerate(contours):
        if hierarchy[i][3] != -1 or cv2.contourArea(c) < min_area_px or len(c) < 3:
            continue
        shell = to_xy(c)
        if len(shell) < 3:
            continue
        holes = []
        child = hierarchy[i][2]
        while child != -1:
            hc = contours[child]
            if cv2.contourArea(hc) >= min_area_px and len(hc) >= 3:
                h = to_xy(hc)
                if len(h) >= 3:
                    holes.append(h)
            child = hierarchy[child][0]
        p = Polygon(shell, holes).buffer(0)
        if not p.is_empty:
            polys.append(p)
    if not polys:
        return None
    return unary_union(polys)


def extrude(geom, z0: float, z1: float):
    """Extrude (Multi)Polygon between heights z0..z1 -> trimesh or None."""
    if geom is None or geom.is_empty or z1 <= z0:
        return None
    parts = list(geom.geoms) if isinstance(geom, MultiPolygon) else [geom]
    meshes = []
    for p in parts:
        if p.area <= 1e-6:
            continue
        try:
            m = trimesh.creation.extrude_polygon(p, z1 - z0)
            m.apply_translation([0, 0, z0])
            meshes.append(m)
        except Exception:
            continue
    return trimesh.util.concatenate(meshes) if meshes else None


def build_3d(mask: np.ndarray, wall_height: float, plan_width_m: float, mesh_long_side: int = 640):
    """Clean class mask -> trimesh.Scene (Y-up, metres) with named parts."""
    H, W = mask.shape
    s = min(1.0, mesh_long_side / max(H, W))
    m = cv2.resize(mask, (max(1, round(W * s)), max(1, round(H * s))), interpolation=cv2.INTER_NEAREST)

    # Scale: the building's width (non-background bbox) = plan_width_m
    ys, xs = np.nonzero(m != BG)
    if len(xs) == 0:
        raise ValueError("No floor plan detected in the image.")
    building_px = max(1, xs.max() - xs.min() + 1)
    scale = plan_width_m / building_px            # metres per pixel

    sill, head = min(0.9, wall_height * 0.35), min(2.1, wall_height * 0.8)
    door_head = min(2.1, wall_height * 0.8)

    # Doors are labelled with their swing arc. The lintel (beam above the door)
    # should only sit in the wall opening, so keep door pixels that fill a gap
    # in a wall line: close walls+windows along x and y with a door-sized kernel.
    k = max(3, int(round(1.4 / scale)))           # ~1.4 m in pixels
    structure = np.isin(m, (WALL, WINDOW)).astype(np.uint8)
    bridged = (cv2.morphologyEx(structure, cv2.MORPH_CLOSE, np.ones((1, k), np.uint8)) |
               cv2.morphologyEx(structure, cv2.MORPH_CLOSE, np.ones((k, 1), np.uint8)))
    door_in_wall = (m == DOOR) & bridged.astype(bool) & ~structure.astype(bool)

    floor_geom = mask_polygons(cv2.morphologyEx((m != BG).astype(np.uint8), cv2.MORPH_CLOSE,
                                                np.ones((3, 3), np.uint8)), scale, min_area_px=40)
    wall_geom = mask_polygons(m == WALL, scale)
    win_geom = mask_polygons(m == WINDOW, scale)
    door_geom = mask_polygons(door_in_wall, scale, min_area_px=3)

    def join(*meshes):
        meshes = [x for x in meshes if x is not None]
        return trimesh.util.concatenate(meshes) if meshes else None

    glass_geom = win_geom.buffer(-0.02) if win_geom is not None else None
    parts = {
        "floor": extrude(floor_geom, -0.05, 0.0),
        "walls": extrude(wall_geom, 0.0, wall_height),
        "window_frame": join(extrude(win_geom, 0.0, sill), extrude(win_geom, head, wall_height)),
        "glass": extrude(glass_geom, sill, head),
        "door_lintel": extrude(door_geom, door_head, wall_height),
    }

    rot = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], float)  # Z-up -> Y-up
    scene = trimesh.Scene()
    for name, mesh in parts.items():
        if mesh is None or len(mesh.faces) == 0:
            continue
        mesh.apply_transform(rot)
        scene.add_geometry(mesh, node_name=name, geom_name=name)
    if len(scene.geometry) == 0:
        raise ValueError("Could not build a 3D model from this plan.")
    # centre on the origin, floor at y = 0
    b = scene.bounds
    scene.apply_translation([-(b[0][0] + b[1][0]) / 2, 0, -(b[0][2] + b[1][2]) / 2])
    return scene, {"width_m": round(float(b[1][0] - b[0][0]), 2),
                   "depth_m": round(float(b[1][2] - b[0][2]), 2)}


def png_b64(arr_or_img) -> str:
    img = Image.fromarray(arr_or_img) if isinstance(arr_or_img, np.ndarray) else arr_or_img
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


# ------------------------------------------------------------------
# API
# ------------------------------------------------------------------
app = FastAPI(title="Floorplan to Room")


@app.get("/api/status")
def status():
    try:
        get_model()
        return {"ready": True, "device": DEVICE.type, **_model_info}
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
