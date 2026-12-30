# 2D Floor Plan to 3D Room Reconstruction — Deep Learning Final Project

Upload a 2D floor plan (PNG, JPG or JPEG). A **U-Net with a pretrained ResNet34 encoder**
segments the plan into **background, floor, wall, door and window**, and the app then builds a
**3D model** you can rotate in the browser and download as `.glb` / `.obj`.

| Test results (400 CubiCasa5K plans) | |
|---|---|
| **mIoU** | **0.865** |
| **F1 / Dice (macro)** | **0.926** |
| **Pixel accuracy** | **97.1%** |

🌐 Live demo: [LINK]

![App screenshot](outputs/figures/app_screenshot.jpg)

---

## 1. Repository structure

```
2Dto3D/
├── README.md
├── requirements.txt
├── Dockerfile
├── .gitignore
├── LICENSE
├── notebooks/
│   ├── README.md
│   ├── 00_model_comparison.ipynb
│   ├── 01_preprocess.ipynb
│   ├── floorplan_v2_pretrained.ipynb
│   └── floorplan_data.py
├── data/
│   └── README.md
├── outputs/
│   ├── README.md
│   ├── baseline_EXP001/
│   │   ├── result.csv
│   │   ├── history.csv
│   │   ├── loss_curve.png
│   │   ├── confusion_matrix_test.csv
│   │   └── confusion_matrix_test.png
│   ├── final_ResNet34/
│   │   ├── history.csv
│   │   ├── training_curves.png
│   │   ├── class_weights.json
│   │   ├── test_metrics.csv
│   │   ├── test_per_class.csv
│   │   └── confusion_matrix_test.png
│   └── figures/
│       ├── architecture.png
│       ├── sample_predictions.jpg
│       └── app_screenshot.jpg
├── app/
│   ├── README.md
│   ├── app.py
│   ├── model_loader.py
│   ├── reconstruct.py
│   ├── requirements.txt
│   └── static/
│       ├── index.html
│       └── vendor/three/
└── report/
    ├── README.md
    ├── final_report.pdf
    └── presentation.pdf
```

**Project flow:**

```
cubicasa5k.zip ─[01_preprocess]─▶ scans + masks ─[floorplan_v2_pretrained]─▶ UNet_ResNet34_best.pth ─[app/]─▶ 3D model in the browser
                                                           │
                                                           └─▶ outputs/final_ResNet34/ (history, curves, confusion matrix)
```

## 2. Dataset

**CubiCasa5K**: 5,000 scanned floor plans with SVG annotations (split 4,200 / 400 / 400).

- Source: https://github.com/CubiCasa/CubiCasa5k
- Download: https://zenodo.org/records/2613548 (`cubicasa5k.zip`, 5.5 GB)
- License: CC BY-NC 4.0 (non-commercial)

The dataset is **not included**. Details: [`data/README.md`](data/README.md).

## 3. Installation

Tested with Python 3.12 on a MacBook Air M3 (MPS GPU).

```bash
git clone https://github.com/rrrqph/2Dto3D.git
cd 2Dto3D
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
brew install cairo          # needed by cairosvg on macOS
```

## 4. How to run

### App (with the trained model)

1. Download `UNet_ResNet34_best.pth` from [Release v1.0](https://github.com/rrrqph/2Dto3D/releases/tag/v1.0) into a new `outputs/models/` folder.
2. `uvicorn app.app:app --port 8000`
3. Open http://localhost:8000

### Retraining

1. Put `cubicasa5k.zip` in the `notebooks/` folder.
2. Run `notebooks/01_preprocess.ipynb` → `floorplan_segmentation_real/` folder.
3. Run `notebooks/floorplan_v2_pretrained.ipynb` → `floorplan_v2_training_run2/` folder
   (best model, `history.csv`, curves, confusion matrix, `test_metrics.csv`, `test_per_class.csv`).

## 5. Method

![Pipeline and architecture](outputs/figures/architecture.png)

**Preprocessing:** input = original scan `F1_scaled.png`; masks are rendered from `model.svg` with the
SVG canvas set to the image size; longest side ≤ 1,024 px; cropped to the labelled area (+2% margin).

| Setting | Value |
|---|---|
| Architecture | U-Net, ResNet34 encoder pretrained on ImageNet |
| Training input | random 384×384 crops after random scaling 0.45–0.80 |
| Augmentation | 90° rotation, flip, brightness, contrast, blur, grayscale, noise, JPEG compression |
| Evaluation | scale 0.625, padded to 640 |
| Loss | weighted cross-entropy ([`class_weights.json`](outputs/final_ResNet34/class_weights.json)) + Dice |
| Optimizer | AdamW, LR 3e-4, weight decay 1e-4, batch 8 |
| Scheduler | ReduceLROnPlateau on val mIoU (factor 0.5, patience 3) |
| Epochs | max 50, early stopping patience 8 (stopped at epoch 48; best model: epoch 40, val mIoU 0.871) |

## 6. Results

**Initial comparison of three architectures** (Colab, 256×256 render data, notebook `00_model_comparison.ipynb`)

| Model | Parameters | Test mIoU |
|---|---|---|
| U-Net from scratch | 7.8 M | **0.976** |
| U-Net + ResNet18 (pretrained) | 14.3 M | 0.973 |
| U-Net + MobileNetV3-Large (pretrained) | 3.8 M | 0.905 |

U-Net from scratch was chosen first and tuned (EXP 1–8). On real scans it failed (val mIoU 0.164), so the
model switched to the second-best option, a pretrained ResNet encoder, deepened from ResNet18 to ResNet34.

**Baseline vs final**

| Model | Best val mIoU | Notes |
|---|---|---|
| Baseline EXP_001 (custom U-Net, LR 0.0005, WD 0.0001, batch 8) | 0.164 (epoch 30) | predicts almost every pixel as floor |
| **Final: U-Net + pretrained ResNet34** | **0.871** (epoch 40) | test mIoU 0.865 |

| Baseline EXP_001 | Final ResNet34 |
|---|---|
| ![](outputs/baseline_EXP001/confusion_matrix_test.png) | ![](outputs/final_ResNet34/confusion_matrix_test.png) |

**Test set — final model**

| Class | IoU | Precision | Recall | F1 / Dice |
|---|---|---|---|---|
| Background | 0.972 | 0.990 | 0.982 | 0.986 |
| Floor | 0.924 | 0.960 | 0.961 | 0.960 |
| Wall | 0.806 | 0.864 | 0.922 | 0.892 |
| Door | 0.835 | 0.887 | 0.935 | 0.910 |
| Window | 0.789 | 0.863 | 0.902 | 0.882 |
| **Macro** | **0.865** | **0.913** | **0.940** | **0.926** |

Pixel accuracy 0.971 · test loss 0.202.

![Training curves](outputs/final_ResNet34/training_curves.png)

![Sample predictions](outputs/figures/sample_predictions.jpg)

## 7. App

**FastAPI** + **HTML/CSS/JavaScript** with **three.js**. Details: [`app/README.md`](app/README.md).

- Input: PNG/JPG/JPEG; settings for resolution, mask clean-up, wall height and building width.
- Output: interactive 3D model, detected mask, room/door/window counts, `.glb` / `.obj` download.

## 8. Deployment

Railway with the `Dockerfile` (CPU PyTorch). The model is downloaded at start-up from the GitHub
Release via the `MODEL_URL` variable. Check: `https://<domain>/api/status` → `"ready": true`.

## 9. References and license

Kalervo et al. (2019) CubiCasa5K · Ronneberger et al. (2015) U-Net · He et al. (2016) ResNet ·
Iakubovskii (2019) segmentation-models-pytorch · three.js (MIT).

**Code:** MIT License. **Dataset and model weights:** CC BY-NC 4.0.
