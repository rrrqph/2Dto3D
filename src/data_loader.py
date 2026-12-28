"""
Dataset dan DataLoader: load gambar + mask, augmentasi, crop acak.

Training : skala acak -> crop acak 384x384 -> rotasi/flip -> degradasi (JPEG, blur, noise)
Val/test : skala tetap (0.625) -> pad ke 640x640, tanpa augmentasi
(Disimpan di file .py agar DataLoader num_workers > 0 bisa berjalan di macOS.)
"""
import io, random
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFilter, ImageEnhance
from torchvision.transforms import functional as TF

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
ROTATIONS = [None, Image.ROTATE_90, Image.ROTATE_180, Image.ROTATE_270]


def pad_to(image, mask, width, height):
    """Pad kanan/bawah: gambar putih, mask background (0)."""
    w, h = image.size
    if w >= width and h >= height:
        return image, mask
    nw, nh = max(w, width), max(h, height)
    img = Image.new("RGB", (nw, nh), (255, 255, 255)); img.paste(image, (0, 0))
    m = Image.new("L", (nw, nh), 0); m.paste(mask, (0, 0))
    return img, m


def rescale(image, mask, s):
    w, h = image.size
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    return image.resize((nw, nh), Image.BILINEAR), mask.resize((nw, nh), Image.NEAREST)


def degrade(image):
    """Meniru foto / screenshot / JPG."""
    if random.random() < 0.5:
        image = ImageEnhance.Brightness(image).enhance(random.uniform(0.85, 1.15))
    if random.random() < 0.5:
        image = ImageEnhance.Contrast(image).enhance(random.uniform(0.75, 1.25))
    if random.random() < 0.25:
        image = image.filter(ImageFilter.GaussianBlur(random.uniform(0.3, 1.0)))
    if random.random() < 0.2:
        image = image.convert("L").convert("RGB")
    if random.random() < 0.25:
        arr = np.asarray(image).astype(np.int16)
        arr += np.random.normal(0, random.uniform(2, 8), arr.shape).astype(np.int16)
        image = Image.fromarray(arr.clip(0, 255).astype(np.uint8))
    if random.random() < 0.5:
        buf = io.BytesIO()
        image.save(buf, "JPEG", quality=random.randint(35, 95))
        buf.seek(0)
        image = Image.open(buf).convert("RGB")
    return image


class FloorPlanDataset(torch.utils.data.Dataset):
    def __init__(self, metadata_csv, split, train, crop_size=384,
                 train_scale=(0.45, 0.8), eval_scale=0.625, eval_size=640):
        meta = pd.read_csv(metadata_csv)
        self.meta = meta[meta["split"] == split].reset_index(drop=True)
        self.train, self.crop = train, crop_size
        self.train_scale, self.eval_scale, self.eval_size = train_scale, eval_scale, eval_size
        if len(self.meta) == 0:
            raise ValueError(f"Tidak ada data untuk split '{split}'")

    def __len__(self):
        return len(self.meta)

    def _random_crop(self, image, mask):
        image, mask = pad_to(image, mask, self.crop, self.crop)
        w, h = image.size
        for _ in range(4):   # crop acak; hanya hindari crop yang 100% background
            x = random.randint(0, w - self.crop)
            y = random.randint(0, h - self.crop)
            box = (x, y, x + self.crop, y + self.crop)
            m = mask.crop(box)
            if np.asarray(m).max() > 0:
                break
        return image.crop(box), m

    def __getitem__(self, i):
        row = self.meta.iloc[i]
        image = Image.open(row["image_path"]).convert("RGB")
        mask = Image.open(row["mask_path"]).convert("L")
        if self.train:
            image, mask = rescale(image, mask, random.uniform(*self.train_scale))
            image, mask = self._random_crop(image, mask)
            rot = random.choice(ROTATIONS)
            if rot is not None:
                image, mask = image.transpose(rot), mask.transpose(rot)
            if random.random() < 0.5:
                image = image.transpose(Image.FLIP_LEFT_RIGHT)
                mask = mask.transpose(Image.FLIP_LEFT_RIGHT)
            image = degrade(image)
        else:
            image, mask = rescale(image, mask, self.eval_scale)
            image, mask = pad_to(image, mask, self.eval_size, self.eval_size)
            if image.size != (self.eval_size, self.eval_size):   # gambar terlalu besar
                image, mask = image.crop((0, 0, self.eval_size, self.eval_size)), mask.crop((0, 0, self.eval_size, self.eval_size))
        x = TF.normalize(TF.to_tensor(image), MEAN, STD)
        y = torch.from_numpy(np.array(mask, dtype=np.uint8).copy()).long()
        return x, y

def make_dataset(cfg: dict, split: str) -> "FloorPlanDataset":
    from src.utils import ROOT
    t = cfg["train"]
    return FloorPlanDataset(
        ROOT / cfg["data"]["processed_dir"] / "metadata.csv", split, train=(split == "train"),
        crop_size=t["crop_size"], train_scale=tuple(t["train_scale"]),
        eval_scale=t["eval_scale"], eval_size=t["eval_size"])


def make_loader(cfg: dict, split: str, num_workers=None) -> torch.utils.data.DataLoader:
    t = cfg["train"]
    ds = make_dataset(cfg, split)
    nw = t["num_workers"] if num_workers is None else num_workers
    kw = dict(batch_size=t["batch_size"] if split == "train" else t["eval_batch_size"],
              shuffle=(split == "train"), num_workers=nw)
    if nw > 0:
        kw["persistent_workers"] = True
    return torch.utils.data.DataLoader(ds, **kw)


def class_weights(cfg: dict, num_classes: int = 5) -> np.ndarray:
    """Bobot kelas = 1 / sqrt(frekuensi piksel) dari mask train, dinormalisasi ke rata-rata 1."""
    meta = make_dataset(cfg, "train").meta
    counts = np.zeros(num_classes, dtype=np.int64)
    for p in meta["mask_path"]:
        counts += np.bincount(np.array(Image.open(p)).ravel(), minlength=num_classes)[:num_classes]
    freq = counts / counts.sum()
    w = 1.0 / np.sqrt(np.maximum(freq, 1e-8))
    return w / w.mean()
