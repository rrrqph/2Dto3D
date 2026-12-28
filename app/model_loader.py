"""
Load model terlatih + preprocessing input + inferensi + pembersihan mask.

Dipakai oleh app.py. Langkah yang sama seperti di notebook/evaluasi:
EXIF rotation -> transparansi jadi putih -> RGB -> resize (rasio tetap) -> pad 32 ->
normalisasi ImageNet -> U-Net -> softmax -> probabilitas di-upscale ke ukuran asli -> argmax.
"""
import io
import os
import threading
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import segmentation_models_pytorch as smp
from PIL import Image, ImageOps
from torchvision.transforms import functional as TF

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = Path(os.environ.get("MODEL_PATH", ROOT / "outputs" / "models" / "UNet_ResNet34_best.pth"))

NUM_CLASSES = 5
BG, FLOOR, WALL, DOOR, WINDOW = range(5)
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
RESOLUTIONS = {"fast": 512, "standard": 640, "fine": 832}   # sisi terpanjang input model

DEVICE = (
    torch.device("cuda") if torch.cuda.is_available()
    else torch.device("mps") if torch.backends.mps.is_available()
    else torch.device("cpu")
)
_lock = threading.Lock()

_model = None
_model_info = {}


def get_model():
    """Muat model sekali (thread-safe). Return model PyTorch dalam mode eval."""
    global _model, _model_info
    with _lock:
        if _model is None:
            if not MODEL_PATH.exists():
                raise FileNotFoundError(
                    f"Model tidak ditemukan: {MODEL_PATH}. Unduh dari GitHub Release "
                    "atau latih dengan notebooks/floorplan_v2_pretrained.ipynb, atau set MODEL_PATH.")
            ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
            model = smp.Unet(encoder_name=ckpt.get("encoder", "resnet34"), encoder_weights=None,
                             in_channels=3, classes=ckpt.get("num_classes", NUM_CLASSES))
            model.load_state_dict(ckpt["model_state_dict"])
            _model = model.to(DEVICE).eval()
            _model_info = {"epoch": ckpt.get("epoch"), "val_miou": ckpt.get("best_val_miou")}
    return _model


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


