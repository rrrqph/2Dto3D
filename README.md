# Deep Learning Final Project — 2D Floor Plan to 3D Room

Upload a 2D floor plan (PNG, JPG or JPEG). A U-Net with a pretrained ResNet34 encoder
segments it into **background, floor, wall, door and window**. The app then cleans the mask
and builds a 3D model you can rotate in the browser and download as `.glb` or `.obj`.

**Test results (CubiCasa5K, 400 unseen plans):** mIoU **0.865**, pixel accuracy **97.1 %**

**Live demo:** https://2dto3d-production.up.railway.app

---

## Dataset: CubiCasa5K

This project uses the CubiCasa5K dataset.

- **Original source:** https://github.com/CubiCasa/CubiCasa5k
- **Dataset download:** https://zenodo.org/records/2613548 (`cubicasa5k.zip`, 5.5 GB)
- **License:** Creative Commons Attribution-NonCommercial 4.0 (CC BY-NC 4.0)

The dataset is **not included** in this repository. Please download it from the official source.
Because the model is trained on CC BY-NC 4.0 data, this project and its trained model are for
non-commercial use.

**Citation:** Kalervo, A., Ylioinas, J., Häikiö, M., Karhu, A., & Kannala, J. (2019).
*CubiCasa5K: A Dataset and an Improved Multi-Task Model for Floorplan Image Analysis.*
Scandinavian Conference on Image Analysis (SCIA).

---

## Contents

1. [Project structure](#1-project-structure)
   · [Files not stored in this repository](#files-not-stored-in-this-repository)
2. [Setup (MacBook, Apple Silicon)](#2-setup-macbook-apple-silicon)
3. [Step 1 — Preprocessing](#3-step-1--preprocessing-01_preprocessipynb)
4. [Step 2 — Training](#4-step-2--training-floorplan_v2_pretrainedipynb)
5. [Results](#5-results)
6. [Step 3 — The web app](#6-step-3--the-web-app)
7. [How the 3D model is built](#7-how-the-3d-model-is-built)
8. [What was improved](#8-what-was-improved)
9. [Deployment (Railway)](#9-deployment-railway)
10. [Troubleshooting](#10-troubleshooting)

---

## 1. Project structure

```
floorplan/
├── .venv/                                  Python environment
├── cubicasa5k.zip                          CubiCasa5K dataset (download, see above)
│
├── 01_preprocess.ipynb                 STEP 1 – builds the training data
├── floorplan_v2_pretrained.ipynb       STEP 2 – trains + evaluates the model
│
├── Dockerfile                              deployment (Railway)
├── app/                                    STEP 3 – web app
│   ├── app.py                              backend (FastAPI)
│   ├── requirements.txt
│   └── static/
│       ├── index.html                      frontend (UI + 3D viewer)
│       └── vendor/three/                   three.js (bundled, MIT licence)
│
│   ── created automatically ──
├── cubicasa5k/                             extracted dataset
├── floorplan_segmentation_real/            preprocessed images + masks + metadata.csv
├── floorplan_v2_training/
│   ├── UNet_ResNet34_best.pth              trained model (used by the app)
│   ├── history.csv                         per-epoch metrics
│   ├── training_curves.png
│   └── confusion_matrix_test.png
├── floorplan_data.py                       dataset code (written by the notebook)
└── app/results/                            3D files made by the app (safe to delete)
```

---

## Files not stored in this repository

| What | Size | Where |
|---|---|---|
| CubiCasa5K `cubicasa5k.zip` | 5.5 GB | [Zenodo](https://zenodo.org/records/2613548): put it in the project folder |
| Preprocessed data `floorplan_segmentation_real/` | several GB | Created by `01_preprocess.ipynb` |
| Trained model `UNet_ResNet34_best.pth` | ~98 MB | [Release v1.0](https://github.com/rrrqph/2Dto3D/releases/tag/v1.0): put it in `floorplan_v2_training/` |

---

## 2. Setup (MacBook, Apple Silicon)

Tested on a MacBook Air M3 with VS Code. Training uses the Apple GPU (**MPS**).

**Once:**

```bash
# Homebrew (skip if installed), then Python 3.12 and the cairo library
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
brew install python@3.12 cairo

# project + virtual environment
mkdir -p ~/floorplan && cd ~/floorplan
python3.12 -m venv .venv
source .venv/bin/activate

# packages
pip install torch torchvision cairosvg pandas matplotlib tqdm pillow opencv-python ipykernel
pip install segmentation-models-pytorch
pip install fastapi uvicorn python-multipart trimesh shapely mapbox-earcut

# check: should print MPS: True
python -c "import torch, cairosvg; print('MPS:', torch.backends.mps.is_available())"
```

**VS Code:** install the **Python** and **Jupyter** extensions (Microsoft), open the `floorplan`
folder, choose **Trust** if VS Code shows *Restricted Mode*, and select the **`.venv`** kernel in
each notebook.

**Long runs:** keep the Mac plugged in with the lid open, and in a terminal run

```bash
caffeinate -dims -t 10800      # stay awake for 3 hours, then sleep normally
```

If the Mac sleeps, training only pauses; it continues where it stopped.

---

## 3. Step 1 — Preprocessing (`01_preprocess.ipynb`)

Put `cubicasa5k.zip` in `~/floorplan`, open the notebook and **Run All** (about 1–2 hours).

What it does:

| Step | Detail |
|---|---|
| Extract | Unzips `cubicasa5k.zip` the first time. |
| Input image | The **real scan** `F1_scaled.png` of each plan (not a drawing of the labels). |
| Labels | Rendered from `model.svg` into a 5-class mask. |
| Alignment | `model.svg` uses pixel coordinates of `F1_scaled.png`. The SVG canvas is set to the image size, so the mask lines up even when the SVG header size differs from the image. |
| Resolution | Longest side up to **1024 px**, aspect ratio kept (`MAX_LONG_SIDE`). |
| Crop | Each scan is cropped to the labelled area + 2 % margin (`CROP_MARGIN`), so unlabelled drawings (second floors, elevations) are not learned as background. |
| Output | `floorplan_segmentation_real/` with images, masks and `metadata.csv`. |

**Classes**

| ID | Class |
|---|---|
| 0 | Background |
| 1 | Floor |
| 2 | Wall |
| 3 | Door (including the swing arc) |
| 4 | Window |

**Split:** 4,200 train · 400 validation · 400 test.

The last cell shows scans with the mask on top. **Check that walls, doors and windows line up**
before training. Set `DEBUG_LIMIT = 30` for a quick test, and back to `None` for the full run.

---

## 4. Step 2 — Training (`floorplan_v2_pretrained.ipynb`)

Open the notebook and **Run All**. With `MAX_EPOCHS = 40` this took about 5–6 hours on the M3
(about 7–11 minutes per epoch). For a quick test, set `MAX_EPOCHS = 1`.

**Model**

| Setting | Value |
|---|---|
| Architecture | U-Net, `segmentation_models_pytorch` |
| Encoder | ResNet34, pretrained on ImageNet |
| Normalisation | BatchNorm (from the encoder) |
| Output | 5 classes |

**Training setup**

| Setting | Value |
|---|---|
| Training input | random **384 × 384** crops |
| Random scale before crop | 0.45 – 0.80 |
| Validation / test / app scale | 0.625 (≈ 640 px long side), padded to 640 × 640 |
| Augmentation | rotation (90°), flip, brightness, contrast, blur, grayscale, noise, **JPEG compression** |
| Loss | weighted cross-entropy (weights = 1/√frequency) **+ Dice loss** |
| Optimizer | AdamW, LR **3e-4**, weight decay **1e-4** |
| Batch size | 8 (validation 4) |
| LR scheduler | ReduceLROnPlateau on val mIoU (factor 0.5, patience 3) |
| Gradient clipping | max norm 1.0 |
| Early stopping | patience 8, max 40 epochs |
| Data loading | 4 worker processes (`floorplan_data.py`) |

The notebook saves the best model (highest validation mIoU) to
`floorplan_v2_training/UNet_ResNet34_best.pth`, then plots curves, evaluates the test set,
shows sample predictions and can test your own image (last cell, `TEST_IMAGE`).

---

## 5. Results

Best model: **epoch 40**. Test set: 400 plans not used in training.

| Class | Test IoU |
|---|---|
| Background | 0.972 |
| Floor | 0.924 |
| Wall | 0.806 |
| Door | 0.835 |
| Window | 0.789 |
| **Mean IoU** | **0.865** |
| **Pixel accuracy** | **0.971** |

Validation and test mIoU are almost the same (≈ 0.865), so the model generalises to new plans.
Walls and windows score lowest because they are thin: one pixel off at an edge costs more IoU.

Output files: `training_curves.png`, `confusion_matrix_test.png`, `history.csv`.

---

## 6. Step 3 — The web app

### Run

```bash
cd ~/floorplan
source .venv/bin/activate
uvicorn app.app:app --port 8000
```

Open **http://localhost:8000**. Stop with **Ctrl + C**.
The page shows **"Model ready · mIoU 0.86"** at the top right when the model is found.
Another model file: `MODEL_PATH=/path/model.pth uvicorn app.app:app --port 8000`

### Using it

1. Drop or browse a plan (PNG, JPG, JPEG, up to 25 MB).
2. Set the options and press **Reconstruct**.
3. Rotate and zoom the 3D view (switch **3D / Top**), compare the original with the detected
   mask, and download **.glb** or **.obj**.

| Setting | What it does |
|---|---|
| Resolution | Fast / **Standard** / Fine: long side 512 / **640** / 832 px. Standard matches training. |
| Clean mask | Removes text and small noise, closes small wall gaps, removes stray floor patches. |
| Wall height | Height of the 3D walls (1.5 – 6 m, default 2.8). |
| Plan width | Real width of the building in metres. Sets the scale of the 3D model. |

### Languages and libraries

| Part | Language | Libraries |
|---|---|---|
| Backend `app/app.py` | Python | FastAPI, Uvicorn, PyTorch, segmentation-models-pytorch, Pillow, OpenCV, Shapely, trimesh |
| Frontend `app/static/index.html` | HTML, CSS, JavaScript | three.js (OrbitControls, GLTFLoader), bundled locally |
| Training | Python (Jupyter) | PyTorch, segmentation-models-pytorch, cairosvg, pandas, matplotlib |

### API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/status` | Model loaded? Device, best epoch, val mIoU |
| POST | `/api/reconstruct` | Form fields: `file`, `resolution` (`fast`/`standard`/`fine`), `clean` (`true`/`false`), `wall_height` (m), `plan_width` (m). Returns the mask (PNG, base64), counts of rooms/doors/windows, size in metres, timings and file links. |
| GET | `/api/results/{id}/{file}` | `model.glb`, `model.obj` or `mask.png` |

### UI design

Minimal, beige theme: warm beige background, cream panels, dark-brown text.

- **Fonts:** Cormorant Garamond (title and heading), Manrope (everything else)
- **Mask colours:** floor cream, wall dark brown, door terracotta, window grey-blue
- **3D look:** off-white walls with thin dark edges, glass windows, soft shadows

To change text (title, heading, captions), edit `app/static/index.html`, save, and reload the
browser with **Cmd + Shift + R**. No server restart is needed.

---

## 7. How the 3D model is built

```
image ─► load (EXIF rotation, transparency → white, RGB)
      ─► model at the chosen resolution ─► probabilities upscaled to full size ─► mask
      ─► clean mask ─► shapes ─► 3D (trimesh) ─► .glb / .obj
```

**Clean mask**
- Small wall / door / window blobs (mostly text and symbols) are replaced by the surrounding class.
- Small gaps in walls are closed.
- Floor patches that touch no wall, door or window (e.g. a scan border) become background.

**Mask → 3D** (all sizes in metres; scale = plan width ÷ building width in pixels)

| Part | Built as |
|---|---|
| Floor | building outline, 5 cm thick |
| Walls | wall pixels → polygons → raised to the wall height |
| Doors | openings in the wall, with a beam above 2.1 m. Only the part of the door inside the wall line is used, so the swing arc does not create floating shapes. |
| Windows | wall below 0.9 m and above 2.1 m, glass in between |

The model is centred and turned Y-up so it opens correctly in three.js, Blender and other 3D tools.

---

## 8. What was improved

| Area | Before | After |
|---|---|---|
| Training images | Drawings rendered from the SVG labels | **Real scans** (`F1_scaled.png`) |
| Usable plans | 1,166 of 5,000 (strict size check rejected the rest) | **All 5,000** (SVG drawn on an image-sized canvas) |
| Unlabelled drawings | Taught as background | Cropped away |
| Resolution | Whole plan squashed to 256 × 256 | Up to 1024 px stored, 384 crops, 640 evaluation |
| Floor vs background | Mostly predicted as floor | Solved (IoU 0.97 / 0.92) |
| Model | Custom U-Net from scratch, GroupNorm | U-Net + **pretrained ResNet34**, BatchNorm |
| Loss | Weighted cross-entropy | Weighted cross-entropy **+ Dice** |
| Robustness | Only clean PNGs worked | JPEG / blur / noise augmentation; PNG, JPG and JPEG handled the same way |
| Platform | Google Colab (GPU limits) | VS Code on MacBook M3 (MPS GPU) |
| 3D output | — | Walls, door openings, windows with glass, `.glb` / `.obj` export |
| UI | Demo page | Beige minimalist web app with a live 3D viewer |

---

## 9. Deployment (Railway)

The app runs on [Railway](https://railway.com) with the repository's `Dockerfile`:
CPU-only PyTorch, the app code, and the model downloaded from the GitHub Release at start-up.

1. **Model:** upload `UNet_ResNet34_best.pth` to a GitHub Release (tag `v1.0`), and copy its link:
   `https://github.com/rrrqph/2Dto3D/releases/download/v1.0/UNet_ResNet34_best.pth`
2. **Railway:** **New Project → Deploy from GitHub repo →** this repository. Railway builds the `Dockerfile`.
3. **Variables:** add `MODEL_URL` = the link from step 1.
4. **Settings → Public Networking → Generate Domain** (port `8000`).
5. Open `(https://2dto3d-production.up.railway.app)`. It should show `"ready": true`.

Notes:
- Runs on CPU: each plan takes a few seconds. The first request after a restart is slower
  because the model downloads.
- Vercel is not used: PyTorch makes the app far larger than Vercel's 500 MB function limit,
  and the app saves result files, which Vercel's serverless functions can't keep.

---

## 10. Troubleshooting

| Problem | Fix |
|---|---|
| `cairosvg` / "no library called cairo" | `brew install cairo`, then restart the kernel |
| VS Code only offers "Install Python" | Install the Python + Jupyter extensions; click **Restricted Mode → Trust** |
| `MPS: False` | Select the `.venv` kernel; use the Apple Silicon (arm64) Python 3.12 |
| DataLoader / worker error | Set `NUM_WORKERS = 0` in the training notebook |
| Out of memory | `BATCH_SIZE = 4`, `EVAL_BATCH_SIZE = 2` |
| Training is very slow | The Mac was asleep: run `caffeinate -dims`, keep the lid open |
| App says "Model not found" | Train first, or set `MODEL_PATH` (locally) / `MODEL_URL` (Railway) |
| 3D model has the wrong size | Set **Plan width** to the building's real width |
| Changes to the app don't show | Ctrl + C, restart `uvicorn`, reload with Cmd + Shift + R |
| `zsh: unknown file attribute` | A `# comment (…)` line was pasted into the terminal; harmless |
| `uvicorn: command not found` after moving the folder | A `.venv` breaks when moved: move the folder back, or recreate `.venv` |

---

**Dataset:** CubiCasa5K (Kalervo et al., 2019), CC BY-NC 4.0. **3D viewer:** three.js (MIT licence).
**Pretrained encoder:** ResNet34 (ImageNet) via segmentation-models-pytorch.
