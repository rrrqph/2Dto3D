# Rekonstruksi Denah 2D menjadi Ruang 3D — Deep Learning Final Project

Upload denah lantai 2D (PNG, JPG, atau JPEG). Model **U-Net dengan encoder ResNet34 pretrained**
menyegmentasi denah menjadi **background, lantai, dinding, pintu, dan jendela**, lalu aplikasi
membangun **model 3D** yang dapat diputar di browser dan diunduh sebagai `.glb` / `.obj`.

| Hasil test (400 denah CubiCasa5K) | |
|---|---|
| **mIoU** | **0,865** |
| **F1 / Dice (macro)** | **0,926** |
| **Pixel accuracy** | **97,1 %** |

📄 Laporan: [`report/final_report.pdf`](report/final_report.pdf) · 🎬 Video demo: [LINK VIDEO] · 🌐 Demo online: [LINK]

![Tampilan aplikasi](report/app_screenshot.jpg)

---

## 1. Struktur repository

```
2Dto3D/
│
├── README.md                          ← halaman ini
├── requirements.txt                   ← library Python untuk notebook + aplikasi
├── Dockerfile                         ← resep deployment Railway
├── .gitignore                         ← file yang tidak di-upload (dataset, model, cache)
├── LICENSE                            ← MIT (kode) + catatan CC BY-NC 4.0 (dataset/model)
│
├── notebooks/                         ── KODE MODEL (jalankan berurutan)
│   ├── README.md                      ← penjelasan isi tiap notebook
│   ├── 01_preprocess.ipynb            ← [1] CubiCasa5K → scan + mask 5 kelas
│   ├── floorplan_v2_pretrained.ipynb  ← [2] training, evaluasi, inferensi model final
│   └── floorplan_data.py              ← Dataset + augmentasi (dibuat sel 3 notebook [2])
│
├── data/                              ── DATASET (tidak di-upload)
│   └── README.md                      ← sumber, lisensi, cara unduh, daftar kelas
│
├── outputs/                           ── HASIL EKSPERIMEN
│   ├── README.md
│   ├── baseline_EXP001/               ← model pembanding (U-Net custom)
│   │   ├── result.csv                 ← ringkasan: best val mIoU 0,164, 40 epoch, 248 menit
│   │   ├── history.csv                ← loss, mIoU, akurasi, precision, recall, F1 per epoch
│   │   ├── loss_curve.png             ← kurva training vs validation loss
│   │   ├── confusion_matrix_test.csv  ← confusion matrix test (jumlah piksel)
│   │   └── confusion_matrix_test.png  ← confusion matrix test (ternormalisasi)
│   ├── final_ResNet34/                ← model final (U-Net + ResNet34)
│   │   ├── history.csv                ← loss, mIoU, pixel acc, LR, IoU per kelas per epoch
│   │   ├── training_curves.png        ← kurva loss + IoU validasi per kelas
│   │   ├── class_weights.json         ← bobot kelas untuk loss
│   │   ├── test_metrics.csv           ← IoU dan F1 per kelas di test set
│   │   └── confusion_matrix_test.png  ← confusion matrix test (ternormalisasi)
│   ├── figures/
│   │   ├── architecture.png           ← diagram pipeline + arsitektur U-Net
│   │   └── sample_predictions.jpg     ← contoh input | label | prediksi
│   └── models/                        ← kosong; file .pth ada di GitHub Release v1.0
│
├── app/                               ── APLIKASI WEB (yang ter-deploy)
│   ├── README.md
│   ├── app.py                         ← server FastAPI (endpoint /api/...)
│   ├── model_loader.py                ← load model, prediksi, pembersihan mask
│   ├── reconstruct.py                 ← mask → model 3D (.glb / .obj)
│   ├── requirements.txt               ← library khusus aplikasi
│   └── static/
│       ├── index.html                 ← tampilan web (UI beige)
│       └── vendor/three/              ← library three.js untuk tampilan 3D
│
└── report/                            ── LAPORAN
    ├── README.md
    ├── final_report.pdf               ← laporan final (Bahasa Indonesia)
    └── app_screenshot.jpg             ← tangkapan layar aplikasi
```

**Alur proyek:**

```
cubicasa5k.zip ─[01_preprocess]─▶ scan + mask ─[floorplan_v2_pretrained]─▶ UNet_ResNet34_best.pth ─[app/]─▶ model 3D di browser
                                                         │
                                                         └─▶ outputs/final_ResNet34/ (history, kurva, confusion matrix)
```

## 2. Dataset

**CubiCasa5K**: 5.000 denah hasil pindai dengan anotasi SVG (split 4.200 / 400 / 400).

- Sumber: https://github.com/CubiCasa/CubiCasa5k
- Unduh: https://zenodo.org/records/2613548 (`cubicasa5k.zip`, 5,5 GB)
- Lisensi: CC BY-NC 4.0 (non-komersial)

Dataset **tidak disertakan**. Detail: [`data/README.md`](data/README.md).

## 3. Instalasi

Diuji dengan Python 3.12 di MacBook Air M3 (GPU MPS).

```bash
git clone https://github.com/rrrqph/2Dto3D.git
cd 2Dto3D
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
brew install cairo          # dibutuhkan cairosvg di macOS
```

## 4. Cara menjalankan

### Aplikasi (pakai model terlatih)

1. Unduh `UNet_ResNet34_best.pth` dari [Release v1.0](https://github.com/rrrqph/2Dto3D/releases/tag/v1.0) ke `outputs/models/`.
2. `uvicorn app.app:app --port 8000`
3. Buka http://localhost:8000

### Training ulang

1. Taruh `cubicasa5k.zip` di folder `notebooks/`.
2. Jalankan `notebooks/01_preprocess.ipynb` → folder `floorplan_segmentation_real/`.
3. Jalankan `notebooks/floorplan_v2_pretrained.ipynb` → folder `floorplan_v2_training/`
   (model terbaik, `history.csv`, kurva, confusion matrix).

## 5. Metode

![Pipeline dan arsitektur](outputs/figures/architecture.png)

**Preprocessing:** input = scan asli `F1_scaled.png`; mask di-render dari `model.svg` dengan kanvas
SVG disamakan dengan ukuran gambar; sisi terpanjang ≤ 1.024 px; crop ke area berlabel (+2% margin).

| Pengaturan | Nilai |
|---|---|
| Arsitektur | U-Net, encoder ResNet34 pretrained ImageNet |
| Input training | crop acak 384×384 setelah skala acak 0,45–0,80 |
| Augmentasi | rotasi 90°, flip, kecerahan, kontras, blur, grayscale, noise, kompresi JPEG |
| Evaluasi | skala 0,625, pad ke 640 |
| Loss | cross-entropy berbobot ([`class_weights.json`](outputs/final_ResNet34/class_weights.json)) + Dice |
| Optimizer | AdamW, LR 3e-4, weight decay 1e-4, batch 8 |
| Scheduler | ReduceLROnPlateau pada val mIoU (faktor 0,5, patience 3) |
| Epoch | 40 (model terbaik: epoch 40, val mIoU 0,871) |

## 6. Hasil

**Baseline vs final**

| Model | Best val mIoU | Catatan |
|---|---|---|
| Baseline EXP_001 (U-Net custom, LR 0,0005, WD 0,0001, batch 8) | 0,164 (epoch 30) | hampir semua piksel diprediksi lantai |
| **Final: U-Net + ResNet34 pretrained** | **0,871** (epoch 40) | test mIoU 0,865 |

| Baseline EXP_001 | Final ResNet34 |
|---|---|
| ![](outputs/baseline_EXP001/confusion_matrix_test.png) | ![](outputs/final_ResNet34/confusion_matrix_test.png) |

**Test set — model final**

| Kelas | IoU | F1 / Dice | Recall |
|---|---|---|---|
| Background | 0,972 | 0,986 | 0,98 |
| Floor | 0,924 | 0,960 | 0,96 |
| Wall | 0,806 | 0,892 | 0,92 |
| Door | 0,835 | 0,910 | 0,94 |
| Window | 0,789 | 0,882 | 0,90 |
| **Macro** | **0,865** | **0,926** | |

Recall = diagonal confusion matrix ternormalisasi.

![Kurva training](outputs/final_ResNet34/training_curves.png)

![Contoh prediksi](outputs/figures/sample_predictions.jpg)

## 7. Aplikasi

**FastAPI** + **HTML/CSS/JavaScript** dengan **three.js**. Detail: [`app/README.md`](app/README.md).

- Input PNG/JPG/JPEG; pengaturan resolusi, clean mask, tinggi dinding, lebar bangunan.
- Output: model 3D interaktif, mask terdeteksi, jumlah ruangan/pintu/jendela, unduhan `.glb` / `.obj`.

## 8. Deployment

Railway dengan `Dockerfile` (PyTorch CPU). Model diunduh saat start dari GitHub Release lewat
variabel `MODEL_URL`. Cek: `https://<domain>/api/status` → `"ready": true`.

## 9. Referensi dan lisensi

Kalervo dkk. (2019) CubiCasa5K · Ronneberger dkk. (2015) U-Net · He dkk. (2016) ResNet ·
Iakubovskii (2019) segmentation-models-pytorch · three.js (MIT). Daftar lengkap di laporan.

**Kode:** MIT License. **Dataset dan bobot model:** CC BY-NC 4.0.
