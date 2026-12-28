# Outputs

| Folder | Isi |
|---|---|
| `models/` | `UNet_ResNet34_best.pth` (±98 MB, **tidak di-commit**). Unduh dari [GitHub Release v1.0](https://github.com/rrrqph/2Dto3D/releases/tag/v1.0) atau latih ulang dengan `python -m src.train`. |
| `logs/` | `test_results.csv` (hasil test final), `training_log_epoch1-31.txt`; `history.csv` dan `test_metrics.csv` dibuat oleh `src.train` / `src.evaluate`. |
| `plots/` | arsitektur, kurva training, metrik test, contoh prediksi, confusion matrix. |
