# Aplikasi — Floorplan to Room (FastAPI)

Upload denah 2D (PNG/JPG/JPEG) → segmentasi U-Net ResNet34 → mask dibersihkan → model 3D
yang bisa diputar di browser dan diunduh sebagai `.glb` / `.obj`.

## Menjalankan (dari root repository)

```bash
pip install -r app/requirements.txt
# model: outputs/models/UNet_ResNet34_best.pth (GitHub Release) atau set MODEL_PATH
uvicorn app.app:app --port 8000
```
Buka http://localhost:8000.

## File

| File | Fungsi |
|---|---|
| `app.py` | endpoint FastAPI dan halaman web |
| `model_loader.py` | load model, preprocessing input, inferensi, pembersihan mask |
| `reconstruct.py` | mask → poligon → model 3D (trimesh), ekspor .glb/.obj |
| `static/index.html` | UI (HTML/CSS/JS) + penampil 3D three.js (dibundel di `static/vendor/`) |

## Endpoint

| Method | Path | Keterangan |
|---|---|---|
| GET | `/api/status` | model siap? device, epoch, val mIoU |
| POST | `/api/reconstruct` | form: `file`, `resolution` (`fast`/`standard`/`fine`), `clean` (`true`/`false`), `wall_height` (m), `plan_width` (m) |
| GET | `/api/results/{id}/{file}` | `model.glb`, `model.obj`, `mask.png` |

## Pengaturan di UI

- **Resolution**: sisi terpanjang input model 512 / **640** / 832 px (Standard = sama dengan training)
- **Clean mask**: hapus noise teks, tutup celah dinding, buang lantai yang terpisah
- **Wall height**: tinggi dinding 3D (m)
- **Plan width**: lebar bangunan sebenarnya (m), menentukan skala 3D

## Deployment

`Dockerfile` di root: PyTorch CPU + aplikasi; model diunduh dari `MODEL_URL` (GitHub Release)
saat start. Bisa dijalankan di Railway/Render. Vercel tidak cocok (batas fungsi 500 MB).
