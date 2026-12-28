"""
Preprocessing CubiCasa5K -> dataset segmentasi 5 kelas.

Input : data/raw/cubicasa5k/  (hasil ekstrak cubicasa5k.zip)
Output: data/processed/{images,masks}/{train,val,test}/  + metadata.csv

Langkah utama
- Gambar input = scan asli F1_scaled.png (bukan render SVG)
- Label = render model.svg ke mask 5 kelas (background, floor, wall, door, window)
- Kanvas SVG disamakan dengan ukuran gambar (koordinat SVG = piksel F1_scaled.png)
- Sisi terpanjang maks. MAX_LONG_SIDE, rasio aspek dipertahankan
- Crop ke area berlabel + margin, agar denah lain yang tidak dilabeli tidak dipelajari sebagai background

Jalankan dari root repo:
    python -m src.preprocess                 # dataset penuh
    python -m src.preprocess --limit 30      # uji cepat
"""
import argparse
import copy
import csv
import io
import json
import re
import sys
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import cairosvg
import numpy as np
from PIL import Image
from tqdm.auto import tqdm

from src.utils import load_config, ROOT

ALPHA_THRESHOLD = 32


CLASS_IDS = {
    "background": 0,
    "floor": 1,
    "wall": 2,
    "door": 3,
    "window": 4,
}

SELECTORS = {
    "floor": ["Floor-1"],
    "wall": ["Wall"],
    "door": ["Door"],
    "window": ["Window"],
}

# Kelas yang boleh tidak ada pada suatu gambar.
OPTIONAL_CLASSES = {"door", "window"}


def flatten_to_rgb(img):
    """Gabungkan transparansi ke latar PUTIH lalu ubah ke RGB.
    Dipakai juga saat inference, agar .png/.jpg/.jpeg diproses sama."""
    if img.mode in ("RGBA", "LA") or (
        img.mode == "P" and "transparency" in img.info
    ):
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        bg.alpha_composite(img)
        return bg.convert("RGB")
    return img.convert("RGB")


def find_matching_elements(root, names):
    wanted = set(names)
    matches = []

    for element in root.iter():
        element_id = element.attrib.get("id", "")
        classes = set(element.attrib.get("class", "").split())

        if element_id in wanted or classes.intersection(wanted):
            matches.append(element)

    return matches


def svg_dimensions(root):
    def parse_length(value):
        if not value:
            return None

        # Mendukung dimensi seperti 864, 864.5, 864px, 864.5px.
        match = re.match(
            r"^\s*([0-9]*\.?[0-9]+)",
            value
        )
        return float(match.group(1)) if match else None

    width = parse_length(root.attrib.get("width"))
    height = parse_length(root.attrib.get("height"))

    viewbox = root.attrib.get("viewBox")

    if viewbox:
        try:
            values = [
                float(v)
                for v in re.split(r"[\s,]+", viewbox.strip())
            ]

            if len(values) == 4:
                width = width or values[2]
                height = height or values[3]

        except ValueError:
            pass

    if not width or not height:
        raise ValueError("Dimensi SVG tidak dapat ditentukan.")

    return width, height


def remove_marker_styles(root):
    """
    Menghapus deklarasi marker-start, marker-mid, dan marker-end
    dari atribut style pada salinan SVG.

    Marker dekoratif dapat menyebabkan error CairoSVG.
    Geometri utama elemen tetap dipertahankan.
    """
    removed_count = 0

    for element in root.iter():
        style = element.attrib.get("style")

        if not style:
            continue

        declarations = style.split(";")
        kept = []

        for declaration in declarations:
            if not declaration.strip():
                continue

            if ":" not in declaration:
                kept.append(declaration)
                continue

            property_name = declaration.split(":", 1)[0].strip().lower()

            if property_name.startswith("marker-"):
                removed_count += 1
            else:
                kept.append(declaration)

        if kept:
            element.set("style", "; ".join(kept))
        else:
            element.attrib.pop("style", None)

    return removed_count


def render_svg(root, width, height):
    """
    Render normal terlebih dahulu.
    Jika CairoSVG gagal karena marker, coba lagi dengan
    menghapus deklarasi marker-* dari salinan SVG.

    Root asli tidak dimodifikasi oleh fungsi ini.
    """
    data = ET.tostring(root, encoding="utf-8")

    try:
        png_bytes = cairosvg.svg2png(
            bytestring=data,
            output_width=width,
            output_height=height,
        )

    except (TypeError, ValueError) as original_error:
        repaired_root = copy.deepcopy(root)
        removed = remove_marker_styles(repaired_root)

        if removed == 0:
            # Tidak ada marker style yang dapat diperbaiki.
            raise original_error

        repaired_data = ET.tostring(
            repaired_root,
            encoding="utf-8"
        )

        try:
            png_bytes = cairosvg.svg2png(
                bytestring=repaired_data,
                output_width=width,
                output_height=height,
            )
        except Exception as repair_error:
            raise RuntimeError(
                "Render SVG gagal, termasuk setelah perbaikan "
                f"marker. Error awal: {original_error!r}; "
                f"error setelah perbaikan: {repair_error!r}"
            ) from repair_error

    return np.array(
        Image.open(io.BytesIO(png_bytes)).convert("RGBA")
    )


# ------------------------------------------------------------
# 3. MEMBUAT MASK SETIAP KELAS
# ------------------------------------------------------------

def render_class(root_original, class_name, width, height):
    """
    Menghasilkan mask biner untuk satu kelas.

    Jika Door atau Window memang tidak ada, hasilnya berupa
    mask kosong (False semua), bukan error.
    """
    selectors = SELECTORS[class_name]
    matched = find_matching_elements(root_original, selectors)

    if not matched:
        if class_name in OPTIONAL_CLASSES:
            return np.zeros((height, width), dtype=bool)

        raise ValueError(
            f"Tidak ditemukan selector {class_name}: {selectors}"
        )

    root = copy.deepcopy(root_original)

    ns = "http://www.w3.org/2000/svg"

    selector_css = []

    for name in selectors:
        selector_css.extend([f"#{name}", f".{name}"])

    target = ", ".join(
        f"{selector}, {selector} *"
        for selector in selector_css
    )

    style = ET.Element(f"{{{ns}}}style")
    style.text = f"""
        * {{
            fill: none !important;
            stroke: none !important;
        }}

        {target} {{
            fill: #ffffff !important;
            stroke: #ffffff !important;
            visibility: visible !important;
        }}
    """

    root.insert(0, style)

    rgba = render_svg(root, width, height)

    return rgba[:, :, 3] >= ALPHA_THRESHOLD


def create_mask(root, width, height):
    masks = {}

    for name in ["floor", "wall", "door", "window"]:
        masks[name] = render_class(
            root, name, width, height
        )

    mask = np.zeros((height, width), dtype=np.uint8)

    # Urutan prioritas jika beberapa kelas bertumpang tindih.
    for name in ["floor", "wall", "door", "window"]:
        mask[masks[name]] = CLASS_IDS[name]

    return mask


# ------------------------------------------------------------
# 4. MEMETAKAN SPLIT KE FILE SVG
# ------------------------------------------------------------

def resolve_svg_path(line):
    line = line.strip().replace("\\", "/")

    if not line:
        return None

    candidate = Path(line)

    candidates = [
        DATA_ROOT / candidate,
        DATA_ROOT / candidate / "model.svg",
        DATA_ROOT / candidate.parent / "model.svg",
    ]

    for path in candidates:
        if path.is_file() and path.name.lower().endswith(".svg"):
            return path

        if path.is_dir() and (path / "model.svg").exists():
            return path / "model.svg"

    sample_name = candidate.name
    matches = list(
        DATA_ROOT.glob(f"**/{sample_name}/model.svg")
    )

    if len(matches) == 1:
        return matches[0]

    if candidate.name == "model.svg":
        matches = [
            path for path in DATA_ROOT.glob("**/model.svg")
            if str(path).endswith(str(candidate))
        ]

        if len(matches) == 1:
            return matches[0]

    return None


def read_split_file(path):
    return [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


# ------------------------------------------------------------
# 5. PERSIAPAN FOLDER OUTPUT
# ------------------------------------------------------------


def extract_dataset(zip_path: Path, raw_dir: Path) -> Path:
    """Ekstrak cubicasa5k.zip (sekali) dan kembalikan folder yang berisi train.txt."""
    root = raw_dir / "cubicasa5k"
    if (root / "train.txt").exists():
        return root
    if (root / "cubicasa5k" / "train.txt").exists():
        return root / "cubicasa5k"
    if not zip_path.exists():
        sys.exit(f"Dataset tidak ditemukan: {zip_path}. Lihat data/README.md")
    print("Mengekstrak", zip_path, "...")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(raw_dir)
    for cand in (raw_dir / "cubicasa5k", raw_dir / "cubicasa5k" / "cubicasa5k"):
        if (cand / "train.txt").exists():
            return cand
    sys.exit("train.txt tidak ditemukan setelah ekstrak.")


def main():
    global DATA_ROOT, OUTPUT_ROOT, MAX_LONG_SIDE, SOURCE_IMAGE, DEBUG_LIMIT, CROP_MARGIN, SPLIT_FILES
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "config" / "config.yaml"))
    ap.add_argument("--limit", type=int, default=None, help="jumlah denah per split (uji cepat)")
    args = ap.parse_args()
    cfg = load_config(args.config)["data"]

    DATA_ROOT = extract_dataset(ROOT / cfg["raw_zip"], ROOT / cfg["raw_dir"])
    OUTPUT_ROOT = ROOT / cfg["processed_dir"]
    MAX_LONG_SIDE = cfg["max_long_side"]
    SOURCE_IMAGE = cfg["source_image"]
    CROP_MARGIN = cfg["crop_margin"]
    DEBUG_LIMIT = args.limit


    SPLIT_FILES = {
        "train": DATA_ROOT / "train.txt",
        "val": DATA_ROOT / "val.txt",
        "test": DATA_ROOT / "test.txt",
    }

    for split_file in SPLIT_FILES.values():
        if not split_file.exists():
            raise FileNotFoundError(
                f"File split tidak ditemukan: {split_file}\n"
                "Periksa DATA_ROOT."
            )


    # ------------------------------------------------------------
    # 2. UTILITAS XML / SVG
    # ------------------------------------------------------------


    for split in ["train", "val", "test"]:
        (OUTPUT_ROOT / "images" / split).mkdir(
            parents=True, exist_ok=True
        )
        (OUTPUT_ROOT / "masks" / split).mkdir(
            parents=True, exist_ok=True
        )

    metadata = []
    failures = []
    seen_svg_paths = {}
    missing_optional_log = []


    # ------------------------------------------------------------
    # 6. PREPROCESSING
    # ------------------------------------------------------------

    for split, split_path in SPLIT_FILES.items():
        entries = read_split_file(split_path)
        if DEBUG_LIMIT:
            entries = entries[:DEBUG_LIMIT]

        print(f"\n{split}: {len(entries)} baris di {split_path}")

        for index, entry in enumerate(
            tqdm(entries, desc=f"Processing {split}")
        ):
            svg_path = resolve_svg_path(entry)

            if svg_path is None or not svg_path.exists():
                failures.append({
                    "split": split,
                    "entry": entry,
                    "reason": "SVG path tidak ditemukan",
                })
                continue

            resolved_path = str(svg_path.resolve())

            if resolved_path in seen_svg_paths:
                failures.append({
                    "split": split,
                    "entry": entry,
                    "reason": (
                        "SVG duplikat; sebelumnya berada di "
                        + seen_svg_paths[resolved_path]
                    ),
                })
                continue

            try:
                tree = ET.parse(svg_path)
                root = tree.getroot()

                # ------------------------------------------------
                # INPUT = SCAN ASLI (F1_scaled.png), BUKAN render SVG
                # ------------------------------------------------
                img_path = svg_path.parent / SOURCE_IMAGE
                if not img_path.exists():
                    raise FileNotFoundError(f"{SOURCE_IMAGE} tidak ada: {img_path}")

                img = flatten_to_rgb(Image.open(img_path))
                src_w, src_h = img.size

                # model.svg memakai koordinat PIKSEL dari F1_scaled.png (sama
                # seperti loader resmi CubiCasa5K). Ukuran di header SVG sering
                # TIDAK sama dengan ukuran gambar, jadi kanvas SVG disamakan
                # dengan ukuran gambar (bukan di-stretch).
                native_w, native_h = svg_dimensions(root)
                size_mismatch = (round(native_w), round(native_h)) != (src_w, src_h)
                root.set("width", str(src_w))
                root.set("height", str(src_h))
                root.set("viewBox", f"0 0 {src_w} {src_h}")
                root.attrib.pop("preserveAspectRatio", None)

                # Hanya diperkecil (tidak diperbesar), rasio aspek tetap.
                scale = min(1.0, MAX_LONG_SIDE / max(src_w, src_h))
                render_w = max(1, int(round(src_w * scale)))
                render_h = max(1, int(round(src_h * scale)))
                if (render_w, render_h) != (src_w, src_h):
                    img = img.resize((render_w, render_h), Image.BOX)

                # Catat kelas opsional yang memang tidak ada.
                missing_classes = []

                for class_name in sorted(OPTIONAL_CLASSES):
                    if not find_matching_elements(
                        root, SELECTORS[class_name]
                    ):
                        missing_classes.append(class_name)

                if missing_classes:
                    missing_optional_log.append({
                        "split": split,
                        "entry": entry,
                        "missing_classes": ",".join(missing_classes),
                    })

                image_canvas = np.array(img, dtype=np.uint8)

                # Mask dari SVG, ukuran sama persis dengan gambar.
                mask_canvas = create_mask(root, render_w, render_h)

                # Potong ke area yang dianotasi (+ margin kecil). Banyak scan
                # berisi lantai kedua / tampak bangunan yang TIDAK dilabeli;
                # tanpa crop, model belajar bahwa denah itu = background.
                ys, xs = np.nonzero(mask_canvas)
                if len(xs) > 0:
                    margin = int(CROP_MARGIN * max(render_w, render_h))
                    cx0 = max(0, xs.min() - margin)
                    cx1 = min(render_w, xs.max() + margin + 1)
                    cy0 = max(0, ys.min() - margin)
                    cy1 = min(render_h, ys.max() + margin + 1)
                    image_canvas = image_canvas[cy0:cy1, cx0:cx1]
                    mask_canvas = mask_canvas[cy0:cy1, cx0:cx1]
                    render_h, render_w = mask_canvas.shape

                unique_labels = set(
                    np.unique(mask_canvas).tolist()
                )

                if not unique_labels.issubset({0, 1, 2, 3, 4}):
                    raise ValueError(
                        f"ID mask tidak valid: {unique_labels}"
                    )

                sample_id = f"{split}_{index:05d}"

                image_path = (
                    OUTPUT_ROOT / "images" / split
                    / f"{sample_id}.png"
                )
                mask_path = (
                    OUTPUT_ROOT / "masks" / split
                    / f"{sample_id}.png"
                )

                Image.fromarray(image_canvas).save(image_path)
                Image.fromarray(mask_canvas, mode="L").save(mask_path)

                metadata.append({
                    "sample_id": sample_id,
                    "split": split,
                    "source_svg": str(svg_path),
                    "image_path": str(image_path),
                    "mask_path": str(mask_path),
                    "width": render_w,
                    "svg_size_mismatch": size_mismatch,
                    "height": render_h,
                    "unique_labels": ",".join(
                        map(str, sorted(unique_labels))
                    ),
                })

                # Tandai sebagai sudah diproses hanya jika berhasil.
                seen_svg_paths[resolved_path] = split

            except Exception as e:
                failures.append({
                    "split": split,
                    "entry": entry,
                    "reason": repr(e),
                })


    # ------------------------------------------------------------
    # 7. SIMPAN METADATA DAN LOG
    # ------------------------------------------------------------

    metadata_path = OUTPUT_ROOT / "metadata.csv"

    with open(metadata_path, "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "sample_id", "split", "source_svg",
            "image_path", "mask_path",
            "width", "height", "unique_labels",
            "svg_size_mismatch",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(metadata)

    with open(
        OUTPUT_ROOT / "class_mapping.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(CLASS_IDS, f, indent=2)

    with open(
        OUTPUT_ROOT / "preprocessing_failures.csv",
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=["split", "entry", "reason"]
        )
        writer.writeheader()
        writer.writerows(failures)

    with open(
        OUTPUT_ROOT / "missing_optional_classes.csv",
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=["split", "entry", "missing_classes"]
        )
        writer.writeheader()
        writer.writerows(missing_optional_log)


    # ------------------------------------------------------------
    # 8. RINGKASAN
    # ------------------------------------------------------------

    print("\n" + "=" * 60)
    print("PREPROCESSING SELESAI")
    print("=" * 60)

    for split in ["train", "val", "test"]:
        count = sum(row["split"] == split for row in metadata)
        failed_count = sum(row["split"] == split for row in failures)
        print(
            f"{split:>5}: {count:>5} berhasil | "
            f"{failed_count:>4} gagal"
        )

    print(f"\nTotal berhasil              : {len(metadata)}")
    print(f"Total gagal                 : {len(failures)}")
    print(f"Sampel dengan kelas opsional kosong: {len(missing_optional_log)}")
    print(f"Output                      : {OUTPUT_ROOT}")
    print(f"Metadata                    : {metadata_path}")
    print(f"Log kegagalan               : {OUTPUT_ROOT / 'preprocessing_failures.csv'}")
    print(f"Log kelas opsional kosong   : {OUTPUT_ROOT / 'missing_optional_classes.csv'}")

    if failures:
        print("\nMasih ada file gagal. Periksa preprocessing_failures.csv.")
    else:
        print("\nSemua entri split berhasil diproses.")


if __name__ == "__main__":
    main()
