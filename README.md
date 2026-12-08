# Lintara (TrafficMind AI)

Sistem pemantauan dan prediksi kemacetan lalu lintas *real-time* berbasis **Computer Vision (YOLO11 Nano + OpenCV)** dan **Machine Learning (Random Forest Classifier)** menggunakan siaran langsung CCTV publik Indonesia (ATCS & Tol).

## Arsitektur & Algoritma

1. **Deteksi Kendaraan (YOLO11 Nano)** — Mengidentifikasi mobil, sepeda motor, bus, dan truk secara *asynchronous* di *background worker thread* agar streaming video tetap lancar.
2. **Filter Akurasi & Anti-False Positive** — Kombinasi *class-specific confidence threshold*, *Cross-Class NMS* (`IoU > 0.45`), koreksi rasio aspek geometri motor vs mobil, serta **MOG2 Background Subtractor** untuk menekan objek statis pinggir jalan.
3. **Analisis Dua Arah (*Spatial Lane Partitioning*)** — Memisahkan kepadatan Jalur Kiri dan Jalur Kanan untuk mendeteksi kemacetan satu arah (*asymmetric bottleneck*).
4. **Analisis Gerak & Standar MKJI** — Menghitung rasio gerak piksel (`cv2.absdiff`), persentase okupansi ruang jalan (*road occupancy*), serta beban kendaraan menggunakan koefisien Ekivalensi Mobil Penumpang (EMP/PCU: Mobil `1.0`, Motor `0.25`, Bus `1.8`, Truk `2.0`).
5. **Prediksi Kemacetan 15 Menit ke Depan (Random Forest)** — Model *ensemble* 150 pohon keputusan dengan 14 fitur masukan (jumlah kendaraan, kecepatan aktual, okupansi, debit aliran, panjang antrean, lag kecepatan `5m`/`10m`/`15m`, waktu, dan kondisi hujan) yang dilatih menggunakan dataset rekaman CCTV riil dengan *time-based split* (80/20).

## Struktur Proyek

```text
├── index.html                           # Antarmuka peta interaktif & viewer CCTV
├── app.js                               # Logika peta, pencarian lokasi, rute, & HUD CCTV
├── all_cctv_registry.json               # Katalog titik CCTV ATCS & jalan tol Indonesia
├── requirements.txt                     # Dependensi Python
├── backend/
│   ├── main.py                          # Server FastAPI, streaming MJPEG, & inferensi ML
│   ├── collect_real_dataset.py          # Perekam dataset riil dari live stream HLS (.m3u8)
│   ├── cctv_logger.py                   # Scheduler perekaman berkala + auto-retrain
│   ├── train_random_forest.py           # Pelatihan & evaluasi Random Forest (time-based split)
│   ├── yolo11n.pt                       # Model deteksi objek YOLO11 Nano
│   ├── random_forest_traffic.pkl        # Model Random Forest terlatih
│   └── model_metrics.json               # Metrik evaluasi akurasi & feature importance terbaru
├── dataset/
│   ├── road_network/road_segments.geojson
│   └── traffic_prediction/
│       ├── real_cctv_dataset.csv        # Dataset hasil rekaman CCTV riil
│       ├── training_data.csv            # Split training kronologis (80% awal)
│       └── testing_data.csv             # Split testing kronologis (20% akhir)
└── database/
    └── schema.sql                       # Skema relasional (referensi penyimpanan)
```

## Cara Menjalankan

### 1. Instalasi Dependensi
```bash
pip install -r requirements.txt
```

### 2. Jalankan Server Aplikasi
```bash
python backend/main.py
```
Buka browser ke `http://localhost:8080/`.

### 3. Rekam Dataset CCTV Riil Tambahan (Opsional)
```bash
# Perekaman cepat multi-kamera
python backend/collect_real_dataset.py --rounds 6 --cameras 55 --interval 5

# Atau perekaman berkala tiap 5 menit sekaligus auto-retrain
python backend/cctv_logger.py --cameras 20 --interval-min 5 --auto-retrain
```

### 4. Latih Ulang Model Random Forest
```bash
python backend/train_random_forest.py
```

## Endpoint API Utama

| Method | Endpoint | Deskripsi |
| :--- | :--- | :--- |
| `GET` | `/api/v1/cctv/{cam_id}` | Detail metrik lalu lintas & prediksi 15 menit pada kamera tertentu |
| `GET` | `/api/v1/cctv/{cam_id}/stream` | Live MJPEG stream dengan deteksi YOLO11 *asynchronous* |
| `GET` | `/api/v1/predict` | Inferensi langsung Random Forest (14 fitur masukan) |
| `GET` | `/api/v1/dataset/status` | Statistik dataset CCTV riil & akurasi model aktif |
| `POST` | `/api/v1/dataset/retrain` | Melatih ulang Random Forest dari CSV terbaru & *hot-reload* ke memori |
| `GET` | `/api/v1/traffic-analytics` | Ringkasan jaringan CCTV & performa mesin prediksi |
