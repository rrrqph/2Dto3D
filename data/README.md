# Data — CubiCasa5K

Dataset **tidak disimpan** di repository ini (5,5 GB). Unduh dari sumber resmi:

- Sumber: https://github.com/CubiCasa/CubiCasa5k
- Unduh: https://zenodo.org/records/2613548 → `cubicasa5k.zip`
- Lisensi: **CC BY-NC 4.0** (non-komersial)
- Sitasi: Kalervo, A., Ylioinas, J., Häikiö, M., Karhu, A., & Kannala, J. (2019).
  *CubiCasa5K: A Dataset and an Improved Multi-Task Model for Floorplan Image Analysis.* SCIA 2019.

## Lokasi file

Notebook memakai folder kerjanya sendiri (`Path.cwd()`), jadi taruh `cubicasa5k.zip` di folder
**`notebooks/`**, lalu jalankan notebook dari folder itu:

```
notebooks/
├── cubicasa5k.zip                 ← taruh file unduhan di sini
├── cubicasa5k/                    ← dibuat 01_preprocess.ipynb (ekstrak)
├── floorplan_segmentation_real/   ← hasil 01_preprocess.ipynb
│   ├── images/{train,val,test}/   scan F1_scaled.png
│   ├── masks/{train,val,test}/    mask 5 kelas (PNG, nilai 0–4)
│   ├── metadata.csv
│   ├── class_mapping.json
│   ├── preprocessing_failures.csv
│   └── missing_optional_classes.csv
└── floorplan_v2_training/         ← hasil floorplan_v2_pretrained.ipynb (model, history, plot)
```

Semua folder di atas tidak di-commit (lihat `.gitignore`).

## Kelas

| ID | Kelas | Keterangan |
|---|---|---|
| 0 | Background | di luar bangunan |
| 1 | Floor | area di dalam bangunan |
| 2 | Wall | dinding |
| 3 | Door | pintu |
| 4 | Window | jendela |

Split resmi: **4.200 train · 400 val · 400 test**.
