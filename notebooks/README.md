# Notebooks

Jalankan dari folder `notebooks/`, berurutan. Taruh `cubicasa5k.zip` di folder ini dulu
(lihat [`../data/README.md`](../data/README.md)).

## 0. `00_model_comparison.ipynb` — Perbandingan tiga arsitektur (Google Colab)

EDA, preprocessing versi awal (gambar render SVG 256×256), lalu training dan evaluasi tiga model:
U-Net dari nol, U-Net + ResNet18, dan U-Net + MobileNetV3-Large. Hasil test mIoU: 0,976 / 0,973 / 0,905.

## 1. `01_preprocess.ipynb` — Preprocessing

| Sel | Isi |
|---|---|
| 0 | Judul |
| 1 | Setup lokal: cek library, ekstrak `cubicasa5k.zip` |
| 2 | CubiCasa5K → dataset segmentasi 5 kelas: render mask dari `model.svg`, resize, crop ke area berlabel, simpan per split |
| 3 | Cek kesejajaran mask dengan scan asli (wajib sebelum training) |

**Hasil:** folder `floorplan_segmentation_real/`

| File | Isi |
|---|---|
| `images/{train,val,test}/` | scan denah |
| `masks/{train,val,test}/` | mask 5 kelas (nilai 0–4) |
| `metadata.csv` | path, split, ukuran tiap sampel |
| `class_mapping.json` | ID → nama kelas |
| `preprocessing_failures.csv` | sampel yang gagal diproses |
| `missing_optional_classes.csv` | sampel tanpa pintu/jendela |

## 2. `floorplan_v2_pretrained.ipynb` — Training dan evaluasi model final

| Sel | Isi |
|---|---|
| 0 | Judul |
| 1 | Setup: library, device (MPS/CUDA/CPU), folder output |
| 2 | Konfigurasi: hyperparameter |
| 3 | Menulis `floorplan_data.py` (Dataset + augmentasi) |
| 4 | Dataset dan DataLoader |
| 5 | Class weights dari mask train (1/√frekuensi) |
| 6 | Model: U-Net + ResNet34 pretrained ImageNet |
| 7 | Loss (CE berbobot + Dice) dan metrik (IoU, mIoU, pixel accuracy, precision, recall, F1) |
| 8 | Training maks. 50 epoch, early stopping patience 8 (berhenti di epoch 48, model terbaik epoch 40) → `UNet_ResNet34_best.pth`, `history.csv` |
| 9 | Kurva training → `training_curves.png` |
| 10 | Evaluasi test set: best val mIoU, test loss, pixel accuracy, precision, recall, F1, mIoU → `test_metrics.csv`, `test_per_class.csv`, `confusion_matrix_test.png` |
| 11 | Contoh prediksi validasi (input, label, prediksi) |
| 12 | Inferensi gambar sendiri (.png/.jpg/.jpeg) + pembersihan mask |
| 13 | Cek jumlah sampel gagal preprocessing |

**Hasil:** folder `floorplan_v2_training_run2/`, disalin ke [`../outputs/final_ResNet34/`](../outputs/final_ResNet34/).
Model `.pth` diunggah ke GitHub Release v1.0.

## `floorplan_data.py`

Dibuat otomatis oleh sel 3 notebook training. Disimpan sebagai file `.py` agar DataLoader dengan
`num_workers > 0` bisa berjalan di macOS. Berisi `FloorPlanDataset`, augmentasi (rotasi, flip,
kecerahan, kontras, blur, grayscale, noise, kompresi JPEG), crop acak 384 px, dan skala evaluasi 0,625.
