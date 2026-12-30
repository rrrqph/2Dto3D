# Outputs

Hasil asli dari notebook yang sudah dijalankan.

| Folder | Isi |
|---|---|
| `baseline_EXP001/` | Baseline U-Net custom (EXP_001: LR 0,0005, WD 0,0001, batch 8). `history.csv` per epoch, `result.csv` ringkasan (best val mIoU 0,164 di epoch 30, 248 menit), `confusion_matrix_test.csv/.png`, `loss_curve.png`. |
| `final_ResNet34/` | Model final U-Net + ResNet34 pretrained. `history.csv` per epoch (loss, mIoU, pixel accuracy, precision, recall, F1, IoU per kelas), `class_weights.json`, `training_curves.png`, `confusion_matrix_test.png`, `test_metrics.csv` (ringkasan test), `test_per_class.csv` (IoU, precision, recall, F1 per kelas). |
| `figures/` | Diagram arsitektur, contoh prediksi, dan screenshot aplikasi. |
| Model `.pth` | **Tidak di-commit** (±93–98 MB). Unduh dari [GitHub Release v1.0](https://github.com/rrrqph/2Dto3D/releases/tag/v1.0). |

Model yang tersedia di Release:

| File | Keterangan |
|---|---|
| `UNet_ResNet34_best.pth` | **Model final**, dipakai aplikasi |
| `EXP_001_best.pth` | Checkpoint baseline EXP_001 |
| `UNet_RealImg_EXP001.pth` | Checkpoint baseline EXP_001 |
