# Data — CubiCasa5K

Dataset **tidak disimpan** di repository ini (5,5 GB). Unduh dari sumber resmi:

- Sumber: https://github.com/CubiCasa/CubiCasa5k
- Unduh: https://zenodo.org/records/2613548 → `cubicasa5k.zip`
- Lisensi: **CC BY-NC 4.0** (non-komersial)
- Sitasi: Kalervo, A., Ylioinas, J., Häikiö, M., Karhu, A., & Kannala, J. (2019).
  *CubiCasa5K: A Dataset and an Improved Multi-Task Model for Floorplan Image Analysis.* SCIA 2019.

## Struktur

```
data/
├── raw/
│   ├── cubicasa5k.zip          ← taruh file unduhan di sini
│   └── cubicasa5k/             ← dibuat otomatis saat preprocessing (ekstrak)
└── processed/                  ← hasil python -m src.preprocess
    ├── images/{train,val,test}/   scan F1_scaled.png, sisi terpanjang ≤ 1024 px
    ├── masks/{train,val,test}/    mask 5 kelas (PNG, nilai 0–4)
    ├── metadata.csv               path, split, ukuran, kelas yang ada
    ├── preprocessing_failures.csv
    └── missing_optional_classes.csv
```

## Kelas

| ID | Kelas | Keterangan |
|---|---|---|
| 0 | Background | di luar bangunan |
| 1 | Floor | area di dalam bangunan (termasuk teras) |
| 2 | Wall | dinding |
| 3 | Door | pintu, termasuk busur ayunan |
| 4 | Window | jendela |

Split resmi: **4.200 train · 400 val · 400 test**.
