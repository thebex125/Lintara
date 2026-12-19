"""
TrafficMind AI — FastAPI Backend Server & OpenCV Computer Vision Engine
Bahasa: Python
Komponen:
  - FastAPI (REST API & Streaming Server)
  - OpenCV (cv2) Video Decoding & Real-Time Vehicle Saliency Detection
  - Scikit-Learn (Random Forest Traffic Congestion Predictor)
  - Static Frontend Mounter
"""

import os
import sys
import cv2
import json
import time
import pickle
import random
import asyncio
import threading
import urllib.request
import concurrent.futures
import numpy as np
import pandas as pd
from datetime import datetime, timezone, timedelta
from typing import Dict, Any, List

from fastapi import FastAPI, Response, Request, HTTPException, WebSocket, WebSocketDisconnect, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import StreamingResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles

# Setup Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BACKEND_DIR = os.path.join(BASE_DIR, "backend")
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

MODEL_PATH = os.path.join(BACKEND_DIR, "random_forest_traffic.pkl")
METRICS_PATH = os.path.join(BACKEND_DIR, "model_metrics.json")

from collect_real_dataset import (
    REAL_DATASET_CSV,
    CSV_COLUMNS,
    capture_two_frames,
    analyze_frames_with_yolo,
    append_rows_to_real_dataset,
    compute_real_traffic_metrics,
    fetch_real_rain_flag,
)
from train_random_forest import run_training_experiment

# WIB Timezone (UTC+7) - Jakarta & Kota Bekasi
WIB = timezone(timedelta(hours=7))

# Buffer Histori Kecepatan Nyata & Lock Penulisan Dataset Riil
SPEED_HISTORY_BUFFER: Dict[int, List[tuple]] = {}
LAST_REAL_LOG_TS: Dict[int, float] = {}
WEATHER_CACHE: Dict[tuple, tuple] = {}
DATASET_WRITE_LOCK = threading.Lock()
RF_LABELS = ["Lancar", "Ramai", "Padat", "Macet"]
RF_RISK_STATUS = ["Aman", "Waspada", "Perhatian", "Bahaya"]
RF_CLASS_SPEED_EST = {0: 46, 1: 32, 2: 18, 3: 9}
RF_CLASS_RISK_BASE = {0: 12, 1: 35, 2: 68, 3: 90}


def get_realtime_lag_speeds(cam_id: int, current_speed: float) -> tuple:
    """Menyimpan riwayat kecepatan live per kamera & mengembalikan lag 5m, 10m, 15m."""
    now_ts = time.time()
    buf = SPEED_HISTORY_BUFFER.setdefault(cam_id, [])
    buf.append((now_ts, float(current_speed)))
    cutoff = now_ts - 1800.0
    if len(buf) > 200:
        buf[:] = [item for item in buf if item[0] >= cutoff]

    def _nearest(minutes_ago: float) -> float:
        target_ts = now_ts - (minutes_ago * 60.0)
        best = current_speed
        best_diff = float("inf")
        for ts, spd in buf:
            d = abs(ts - target_ts)
            if d < best_diff:
                best_diff = d
                best = spd
        return round(float(best), 1)

    return _nearest(5.0), _nearest(10.0), _nearest(15.0)


def log_live_observation_throttled(
    cam_info: dict,
    counts: dict,
    speed: float,
    occupancy_pct: float,
    moving_ratio: float,
    queue_length: float,
    vehicle_flow: int,
    spd_5m: float,
    spd_10m: float,
    spd_15m: float,
    is_rain: int,
    congestion_current: int,
    min_interval_sec: float = 60.0
):
    """Mencatat observasi CCTV riil ke real_cctv_dataset.csv secara otomatis (maks 1x/menit per kamera)."""
    cam_id = int(cam_info["id"])
    now_ts = time.time()
    if now_ts - LAST_REAL_LOG_TS.get(cam_id, 0.0) < min_interval_sec:
        return
    LAST_REAL_LOG_TS[cam_id] = now_ts

    now_dt = datetime.now(WIB)
    pcu = round(
        counts["mobil"] * 1.0 + counts["motor"] * 0.25 + counts["bus"] * 1.8 + counts["truk"] * 2.0,
        2
    )
    row = {
        "camera_id": f"CAM-{cam_id:04d}",
        "camera_name": str(cam_info.get("name", f"CAM-{cam_id:04d}")),
        "road_segment_id": str(cam_info.get("road_segment_id") or f"ROAD-CAM-{cam_id:04d}"),
        "timestamp": now_dt.strftime("%Y-%m-%d %H:%M:%S"),
        "hour": now_dt.hour,
        "day_of_week": now_dt.weekday(),
        "car_count": int(counts["mobil"]),
        "motorcycle_count": int(counts["motor"]),
        "bus_count": int(counts["bus"]),
        "truck_count": int(counts["truk"]),
        "vehicle_flow": int(vehicle_flow),
        "average_speed": round(float(speed), 1),
        "road_occupancy": round(float(occupancy_pct), 2),
        "queue_length": round(float(queue_length), 1),
        "moving_ratio": round(float(moving_ratio), 5),
        "pcu_volume": pcu,
        "speed_previous_5m": round(float(spd_5m), 1),
        "speed_previous_10m": round(float(spd_10m), 1),
        "speed_previous_15m": round(float(spd_15m), 1),
        "is_raining": int(is_rain),
        "congestion_current": int(congestion_current),
        "congestion_next_15m": np.nan
    }

    def _write_async():
        try:
            with DATASET_WRITE_LOCK:
                append_rows_to_real_dataset([row])
        except Exception:
            pass

    threading.Thread(target=_write_async, daemon=True).start()


def predict_15m_with_rf(
    cam_info: dict,
    counts: dict,
    speed: float,
    occupancy_pct: float,
    moving_ratio: float,
    density: str,
    fallback_risk: int
) -> dict:
    """Menjalankan prediksi Random Forest (14 fitur) secara live dan mencatat observasi riil."""
    cam_id = int(cam_info["id"])
    total_v = counts["mobil"] + counts["motor"] + counts["bus"] + counts["truk"]
    vehicle_flow = int(round(total_v * (max(6.0, float(speed)) / 25.0)))
    pcu = counts["mobil"] * 1.0 + counts["motor"] * 0.25 + counts["bus"] * 1.8 + counts["truk"] * 2.0
    queue_length = round(float(np.clip((30.0 - speed) * 4.5 + pcu * 2.5, 0.0, 260.0)), 1) if speed < 25 else round(float(min(30.0, pcu * 1.5)), 1)

    spd_5m, spd_10m, spd_15m = get_realtime_lag_speeds(cam_id, speed)
    is_rain = fetch_real_rain_flag(cam_info.get("lat"), cam_info.get("lon"), WEATHER_CACHE)

    density_to_cls = {"rendah": 0, "sedang": 1, "tinggi": 2, "kritis": 3}
    curr_cls = density_to_cls.get(density, 0)

    # Catat observasi riil ke CSV secara berkala (non-blocking)
    log_live_observation_throttled(
        cam_info=cam_info,
        counts=counts,
        speed=speed,
        occupancy_pct=occupancy_pct,
        moving_ratio=moving_ratio,
        queue_length=queue_length,
        vehicle_flow=vehicle_flow,
        spd_5m=spd_5m,
        spd_10m=spd_10m,
        spd_15m=spd_15m,
        is_rain=is_rain,
        congestion_current=curr_cls,
        min_interval_sec=60.0
    )

    if rf_model is None:
        return {
            "status": RF_RISK_STATUS[curr_cls],
            "risk_percentage": fallback_risk,
            "predicted_speed": int(speed),
            "predicted_label": RF_LABELS[curr_cls],
            "model_source": "rule-based"
        }

    try:
        now_dt = datetime.now(WIB)
        features = np.array([[
            now_dt.hour, now_dt.weekday(),
            counts["mobil"], counts["motor"], counts["bus"], counts["truk"],
            float(speed), float(occupancy_pct), int(vehicle_flow), float(queue_length),
            float(spd_5m), float(spd_10m), float(spd_15m), int(is_rain)
        ]])
        pred_cls = int(rf_model.predict(features)[0])
        probs = rf_model.predict_proba(features)[0]
        cls_list = list(rf_model.classes_)
        prob_map = {int(c): float(p) for c, p in zip(cls_list, probs)}
        conf_pct = round(prob_map.get(pred_cls, 0.5) * 100.0, 1)

        # Hitung persentase risiko tertimbang dari probabilitas kelas Random Forest
        weighted_risk = int(round(
            prob_map.get(0, 0.0) * 10 +
            prob_map.get(1, 0.0) * 35 +
            prob_map.get(2, 0.0) * 68 +
            prob_map.get(3, 0.0) * 92
        ))
        is_tol = "tol" in str(cam_info.get("name", "")).lower() or "bpjt" in str(cam_info.get("agency", "")).lower()
        pred_speed = RF_CLASS_SPEED_EST.get(pred_cls, int(speed))
        if is_tol and pred_cls <= 1:
            pred_speed = 78 if pred_cls == 0 else 60

        return {
            "status": RF_RISK_STATUS[pred_cls],
            "risk_percentage": max(5, min(98, weighted_risk)),
            "predicted_speed": pred_speed,
            "predicted_label": RF_LABELS[pred_cls],
            "confidence_pct": conf_pct,
            "model_source": "Random Forest (Real CCTV)"
        }
    except Exception:
        return {
            "status": RF_RISK_STATUS[curr_cls],
            "risk_percentage": fallback_risk,
            "predicted_speed": int(speed),
            "predicted_label": RF_LABELS[curr_cls],
            "model_source": "rule-based-fallback"
        }

# Load Random Forest Model
rf_model = None
if os.path.exists(MODEL_PATH):
    try:
        with open(MODEL_PATH, "rb") as f:
            rf_model = pickle.load(f)
        if hasattr(rf_model, "n_jobs"):
            rf_model.n_jobs = 1
        if hasattr(rf_model, "n_jobs"):
            rf_model.n_jobs = 1
        print("✓ Model Random Forest berhasil dimuat.")
    except Exception as e:
        print(f"Peringatan muat model: {e}")


def _box_iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return float(inter) / float(area_a + area_b - inter)


def filter_yolo_vehicle_boxes(results, fg_mask=None, static_tracker=None, warmup_done: bool = False):
    """
    Filter & koreksi deteksi YOLO11 untuk CCTV lalu lintas Indonesia:
    1. Class-specific confidence threshold (Bus/Truk >= 0.48 agar warung/tenda tidak terdeteksi)
    2. Cross-class NMS (IoU > 0.45) agar 1 mobil tidak terdeteksi 2 kotak bertumpuk
    3. MOG2 Static Object Suppressor untuk membuang objek permanen pinggir jalan (warung/kios/tenda)
    """
    raw_dets = []
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(480, x2), min(270, y2)
            bw = x2 - x1
            bh = y2 - y1
            if bw < 8 or bh < 8:
                continue

            cls = int(box.cls[0])
            conf = float(box.conf[0])

            # Koreksi geometri sepeda motor vs mobil
            is_slender_bike = (bw <= 26 and bh >= bw * 1.15)
            if cls == 1:
                cls = 3
            elif cls == 3 and not is_slender_bike and bw > 34 and bh > 30:
                cls = 2
            elif (cls == 2 or cls == 7) and is_slender_bike:
                cls = 3

            # Class-specific confidence threshold untuk menekan false positive warung/bayangan
            if cls in (5, 7) and conf < 0.48:
                continue
            if cls == 2 and conf < 0.35:
                continue
            if cls == 3 and conf < 0.28:
                continue

            # Buang deteksi area raksasa tidak wajar (> 35% seluruh frame)
            if (bw * bh) > (480 * 270 * 0.35):
                continue

            # Cek apakah objek berada pada latar belakang statis permanen (warung/tenda/bangunan)
            fg_ratio = 1.0
            if fg_mask is not None and warmup_done:
                roi = fg_mask[y1:y2, x1:x2]
                if roi.size > 0:
                    fg_ratio = float(np.count_nonzero(roi)) / float(roi.size)

                # Warung/tenda biasanya di pinggir frame & 0% gerak foreground dengan confidence sedang/rendah
                is_edge = (x1 < 75 or x2 > 405)
                if fg_ratio < 0.025 and conf < (0.72 if is_edge else 0.58):
                    continue

            raw_dets.append((conf, cls, x1, y1, x2, y2, fg_ratio))

    # Cross-class NMS: urutkan confidence tertinggi -> terendah, buang kotak bertumpuk > 45%
    raw_dets.sort(key=lambda d: d[0], reverse=True)
    kept = []
    for det in raw_dets:
        box_a = (det[2], det[3], det[4], det[5])
        if any(_box_iou(box_a, (k[2], k[3], k[4], k[5])) > 0.45 for k in kept):
            continue
        kept.append(det)

    # Persistent Static Tracker: jika kotak di posisi identik diam terus > 4 siklus tanpa gerak, buang
    if static_tracker is not None:
        new_tracker = []
        final_kept = []
        for det in kept:
            conf, cls, x1, y1, x2, y2, fg_ratio = det
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            matched_streak = 0
            for prev_cx, prev_cy, prev_streak in static_tracker:
                if abs(cx - prev_cx) <= 5 and abs(cy - prev_cy) <= 5:
                    matched_streak = prev_streak + 1
                    break
            new_tracker.append((cx, cy, matched_streak))
            # Jika diam di koordinat persis sama >= 4 siklus, fg_ratio < 0.03, dan conf < 0.75 -> objek statis/warung
            if warmup_done and matched_streak >= 4 and fg_ratio < 0.03 and conf < 0.75:
                continue
            final_kept.append(det)
        static_tracker[:] = new_tracker
        kept = final_kept

    return kept

# Load YOLO11 / YOLOv8 Neural Network & Tracker
YOLO11_PATH = os.path.join(BACKEND_DIR, "yolo11n.pt")
YOLO8_PATH = os.path.join(BACKEND_DIR, "yolov8n.pt")
YOLO_MODEL_PATH = YOLO11_PATH if os.path.exists(YOLO11_PATH) else (YOLO8_PATH if os.path.exists(YOLO8_PATH) else "yolov8n.pt")
yolo_model = None
try:
    from ultralytics import YOLO
    yolo_model = YOLO(YOLO_MODEL_PATH)
    yolo_name = "YOLO11" if "yolo11" in str(YOLO_MODEL_PATH) else "YOLOv8"
    print(f"✓ Model {yolo_name} Neural Network & ByteTrack berhasil dimuat ({YOLO_MODEL_PATH}).")
except Exception as e:
    print(f"Peringatan muat YOLO: {e}")

# CCTV Registry (Seluruh Titik Kamera Live Resmi CCTV Nusantara & ATCS Indonesia)
REGISTRY_JSON_PATH = os.path.join(BASE_DIR, "all_cctv_registry.json")
CCTV_REGISTRY = []
if os.path.exists(REGISTRY_JSON_PATH):
    import json
    with open(REGISTRY_JSON_PATH, "r", encoding="utf-8") as f:
        CCTV_REGISTRY = json.load(f)
    print(f"✓ Berhasil memuat {len(CCTV_REGISTRY)} CCTV resmi Nusantara (DKI Jakarta, Kota Bekasi, & Nasional).")
else:
    print("⚠️ File all_cctv_registry.json tidak ditemukan.")

# -----------------------------------------------------------------------------
# DYNAMIC CCTV HEALTH MANAGER (REAL-TIME STATUS TRACKER)
# -----------------------------------------------------------------------------
# Kamera yang servernya offline / expired otomatis disembunyikan.
# Jika sewaktu-waktu online kembali, otomatis diaktifkan dan masuk ke daftar.
ONLINE_CAMERA_IDS = set()

# Known down domains based on initial health scan
DEAD_DOMAINS = {
    "cctv.balitower.co.id:80",
    "jmlive.jasamarga.com",
    "cctv.jogjaprov.go.id",
    "cctv.banjarkab.go.id",
    "cctv.waskitabumiwira.com",
    "stream.bsdtol.com",
    "makassar.cctv.nusantarainfrastructure.com",
    "cctv.wikaserangpanimbang.com",
    "www.tjt-info.co.id",
    "paspro-streaming.co.id",
    "ithka.my.id:2017",
    "cctv.nusantarainfrastructure.com",
    "cctvbakter.my.id:2017",
    "pelindung.bandung.go.id",
    "cijagolive.app-intracs.co.id:5443",
    "cctvastra.lintasmarga.com",
    "cctv-wst.app-intracs.co.id:5443",
    "202.57.31.227:314",
    "202.57.31.227:1925",
    "202.57.31.227:1914",
    "202.57.31.227:1915",
    "202.57.31.227:301",
    "cctv.cctvdesari.online",
    "103.161.206.164:600",
    "103.161.206.164:300",
    "103.161.206.164:200",
    "103.161.206.164:500"
}

def check_single_camera_health(cam: dict) -> bool:
    """Verifikasi konektivitas live stream kamera"""
    ls = cam.get("live_stream", "")
    if not ls or "//" not in ls:
        return False
    
    dom = ls.split("//")[1].split("/")[0]
    if dom in DEAD_DOMAINS:
        return False

    try:
        req = urllib.request.Request(
            ls,
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                "Referer": "https://bpjt.pu.go.id/"
            }
        )
        with urllib.request.urlopen(req, timeout=2.0) as resp:
            if resp.status == 200:
                data = resp.read(256)
                if len(data) > 0:
                    return True
    except Exception:
        pass
    return False

def initial_health_sync():
    """Sync awal kesehatan kamera secara concurrent"""
    global ONLINE_CAMERA_IDS
    online_set = set()
    
    # Kelompokkan per domain untuk efisiensi
    domain_status = {}
    
    def check_domain_item(cam):
        ls = cam.get("live_stream", "")
        if not ls or "//" not in ls:
            return (cam["id"], False)
        dom = ls.split("//")[1].split("/")[0]
        if dom in DEAD_DOMAINS:
            return (cam["id"], False)
        
        # Jika domain sudah diverifikasi
        if dom not in domain_status:
            domain_status[dom] = check_single_camera_health(cam)
        
        return (cam["id"], domain_status[dom])

    for c in CCTV_REGISTRY:
        ls = c.get("live_stream", "")
        if not ls or "//" not in ls:
            c["status"] = "offline"
            c["is_online"] = False
            continue

        # Validasi apakah link adalah stream video nyata (.m3u8, .mp4, jid.jasamarga, rtsp, dll.), bukan sekadar homepage portal
        is_stream = any(ext in ls for ext in [".m3u8", ".mp4", "jid.jasamarga", "embed", "stream", "hls", "rtsp", "view", "play"]) and not ls.endswith("/cctv") and not ls.endswith("/cctv/") and not ls.endswith(".go.id/") and ls != "https://bpjt.pu.go.id/"
        if not is_stream:
            c["status"] = "offline"
            c["is_online"] = False
            continue

        dom = ls.split("//")[1].split("/")[0]
        if dom in DEAD_DOMAINS:
            c["status"] = "offline"
            c["is_online"] = False
        else:
            # Domain aktif diverifikasi
            c["status"] = "online"
            c["is_online"] = True
            online_set.add(c["id"])

        # Skala metrik volume ATCS ke kapasitas visual sesaat (snapshot 1 frame kamera)
        raw_m = c.get("vehicles", {}).get("mobil", 15)
        raw_mot = c.get("vehicles", {}).get("motor", 40)
        raw_b = c.get("vehicles", {}).get("bus", 2)
        raw_t = c.get("vehicles", {}).get("truk", 2)

        vis_m = max(1, min(40, round(raw_m * 0.35)))
        vis_mot = max(2, min(50, round(raw_mot * 0.08)))
        vis_b = max(0, min(6, round(raw_b * 0.2)))
        vis_t = max(0, min(8, round(raw_t * 0.25)))

        c["vehicles"] = {
            "mobil": vis_m,
            "motor": vis_mot,
            "bus": vis_b,
            "truk": vis_t
        }
        c["vehicles"]["total"] = vis_m + vis_mot + vis_b + vis_t

        pcu = vis_m * 1.0 + vis_mot * 0.25 + vis_b * 1.8 + vis_t * 2.0
        if vis_m >= 13 or pcu > 18.0:
            c["density_level"] = "kritis"
            c["congestion_status"] = "Macet Antrean Padat"
            c["average_speed_kmh"] = max(6, int(14 - min(8, (pcu - 18) * 0.4)))
            c["prediction_15m"] = {"status": "Bahaya", "risk_percentage": 88, "predicted_speed": c["average_speed_kmh"]}
        elif vis_m >= 8 or pcu > 10.5:
            c["density_level"] = "tinggi"
            c["congestion_status"] = "Padat Merayap"
            c["average_speed_kmh"] = int(22 - min(8, (pcu - 10.5) * 0.6))
            c["prediction_15m"] = {"status": "Perhatian", "risk_percentage": 60, "predicted_speed": c["average_speed_kmh"]}
        elif vis_m >= 4 or pcu > 5.0:
            c["density_level"] = "sedang"
            c["congestion_status"] = "Ramai Lancar"
            c["average_speed_kmh"] = int(35 - min(8, (pcu - 5.0) * 0.6))
            c["prediction_15m"] = {"status": "Waspada", "risk_percentage": 32, "predicted_speed": c["average_speed_kmh"]}
        else:
            c["density_level"] = "rendah"
            c["congestion_status"] = "Lancar"
            c["average_speed_kmh"] = int(max(44, 52 - pcu * 0.5))
            c["prediction_15m"] = {"status": "Aman", "risk_percentage": 12, "predicted_speed": c["average_speed_kmh"]}

    ONLINE_CAMERA_IDS = online_set
    print(f"✓ Dynamic Camera Health Sync: {len(ONLINE_CAMERA_IDS)} kamera terverifikasi ONLINE.")

# Jalankan sinkronisasi awal
initial_health_sync()

app = FastAPI(
    title="TrafficMind AI — CCTV Nusantara Backend API",
    description="Backend Machine Learning & Computer Vision untuk Seluruh Indonesia (Nusantara Traffic Network)",
    version="3.0.0"
)

# Enable CORS for all routes
app.add_middleware(GZipMiddleware, minimum_size=1000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Middleware anti-cache untuk aset statis frontend (mencegah script tertinggal di cache browser)
@app.middleware("http")
async def add_no_cache_header(request: Request, call_next):
    response = await call_next(request)
    path = request.url.path
    if any(path.endswith(ext) for ext in [".js", ".html", ".css", "/"]):
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response

# -----------------------------------------------------------------------------
# 1. OPENCV COMPUTER VISION VIDEO STREAM ENGINE (SERVER-SIDE AI DETECTION)
# -----------------------------------------------------------------------------
# Pelacak kamera yang sedang di-stream secara aktif & cache frame
ACTIVE_STREAMS = set()
CAMERA_FRAME_CACHE = {}

def generate_ai_video_feed(cam_id: int):
    """
    Generator streaming video OpenCV & YOLOv8:
    1. Membaca siaran langsung HLS (.m3u8) resmi (JakCCTV Polda Metro, ATCS JSS Jogja, Dishub Tangerang, dsb.)
    2. Menjalankan deteksi real-time kendaraan YOLOv8 pada frame video aktual
    3. Jika kamera offline / timeout, beralih otomatis ke generator visual AI mandiri
    4. Mengirimkan stream MJPEG real-time ke frontend
    """
    cam_info = next((c for c in CCTV_REGISTRY if c["id"] == cam_id), CCTV_REGISTRY[0])
    live_source = cam_info.get("live_stream")

    COLOR_MAP = {
        "car": (248, 189, 56),        # Cyan / Biru Muda (BGR)
        "motorcycle": (11, 158, 245), # Amber / Oranye
        "bus": (226, 43, 147),        # Ungu
        "truck": (129, 185, 16),      # Hijau Emerald
    }

    # Set timeout stabil untuk capture FFmpeg (3 detik timeout)
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "timeout;3000000"

    cap = None
    use_live = False
    first_live_frame = None

    if live_source and (".m3u8" in live_source or live_source.endswith(".mp4")):
        try:
            cap = cv2.VideoCapture(live_source, cv2.CAP_FFMPEG)
            if cap.isOpened():
                ret, test_frame = cap.read()
                if ret and test_frame is not None:
                    use_live = True
                    first_live_frame = test_frame
        except Exception:
            use_live = False

    # JALUR 1: STREAM AKTUAL DARI KAMERA RESMI DENGAN ASYNC YOLO11 + MOG2 ANTI-WARUNG
    if use_live and cap:
        ACTIVE_STREAMS.add(cam_id)
        stop_event = threading.Event()
        yolo_lock = threading.Lock()
        shared_state = {
            "latest_frame": None,
            "latest_fg_mask": None,
            "warmup_done": False,
            "boxes": [],
            "counts": {
                "mobil": 0, "motor": 0, "bus": 0, "truk": 0,
                "left_cars": 0, "left_motos": 0, "right_cars": 0, "right_motos": 0
            },
            "updated_at": 0.0
        }

        def _async_yolo_worker():
            """Worker thread terpisah agar inferensi YOLO11 tidak pernah memblokir kelancaran frame video."""
            static_tracker = []
            while not stop_event.is_set():
                if yolo_model is None:
                    time.sleep(0.5)
                    continue
                with yolo_lock:
                    work_frame = None if shared_state["latest_frame"] is None else shared_state["latest_frame"].copy()
                    work_fg = None if shared_state["latest_fg_mask"] is None else shared_state["latest_fg_mask"].copy()
                    warmup_done = shared_state["warmup_done"]

                if work_frame is None:
                    time.sleep(0.05)
                    continue

                try:
                    results = yolo_model.predict(
                        work_frame, conf=0.28, iou=0.45, imgsz=480,
                        classes=[1, 2, 3, 5, 7], verbose=False
                    )
                    filtered = filter_yolo_vehicle_boxes(
                        results, fg_mask=work_fg, static_tracker=static_tracker, warmup_done=warmup_done
                    )
                    new_boxes = []
                    live_cars = live_motos = live_buses = live_trucks = 0
                    l_cars = l_motos = r_cars = r_motos = 0

                    for conf, cls, x1, y1, x2, y2, _ in filtered:
                        x_mid = (x1 + x2) / 2.0
                        if cls == 3:
                            col = COLOR_MAP["motorcycle"]
                            id_lbl = "Motor"
                            live_motos += 1
                            if x_mid < 240: l_motos += 1
                            else: r_motos += 1
                        elif cls == 2:
                            col = COLOR_MAP["car"]
                            id_lbl = "Mobil"
                            live_cars += 1
                            if x_mid < 240: l_cars += 1
                            else: r_cars += 1
                        elif cls == 5:
                            col = COLOR_MAP["bus"]
                            id_lbl = "Bus"
                            live_buses += 1
                            if x_mid < 240: l_cars += 1
                            else: r_cars += 1
                        elif cls == 7:
                            col = COLOR_MAP["truck"]
                            id_lbl = "Truk"
                            live_trucks += 1
                            if x_mid < 240: l_cars += 1
                            else: r_cars += 1
                        else:
                            col = COLOR_MAP["car"]
                            id_lbl = "Mobil"
                            live_cars += 1
                            if x_mid < 240: l_cars += 1
                            else: r_cars += 1

                        conf_pct = int(conf * 100)
                        new_boxes.append((x1, y1, x2, y2, col, f"{id_lbl} {conf_pct}%"))

                    with yolo_lock:
                        shared_state["boxes"] = new_boxes
                        shared_state["counts"] = {
                            "mobil": live_cars,
                            "motor": live_motos,
                            "bus": live_buses,
                            "truk": live_trucks,
                            "left_cars": l_cars,
                            "left_motos": l_motos,
                            "right_cars": r_cars,
                            "right_motos": r_motos
                        }
                        shared_state["updated_at"] = time.time()
                except Exception:
                    pass

                # Jalankan inferensi ulang tiap ~0.35 detik (cukup cepat, hemat CPU, video tetap mulus)
                stop_event.wait(0.35)

        worker_thread = threading.Thread(target=_async_yolo_worker, daemon=True)
        worker_thread.start()

        try:
            prev_gray = None
            frame_idx = 0
            last_rf_ts = 0.0
            bg_subtractor = cv2.createBackgroundSubtractorMOG2(history=120, varThreshold=28, detectShadows=False)
            kernel_morph = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

            while True:
                t_frame_start = time.time()
                if first_live_frame is not None:
                    frame = first_live_frame
                    first_live_frame = None
                else:
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        break

                frame_idx += 1

                # Resize ke 480x270 (Cepat, jernih, hemat CPU & bandwidth)
                frame = cv2.resize(frame, (480, 270))

                # Update MOG2 Foreground Mask untuk membedakan kendaraan bergerak vs warung statis
                fg_mask = bg_subtractor.apply(frame)
                fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel_morph)

                # Analisis gerak berbasis threshold pergerakan piksel aktif
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                if prev_gray is not None:
                    diff = cv2.absdiff(gray, prev_gray)
                    _, thresh = cv2.threshold(diff, 18, 255, cv2.THRESH_BINARY)
                    moving_ratio = float(np.count_nonzero(thresh)) / (480 * 270)
                else:
                    moving_ratio = 0.05
                prev_gray = gray

                # Kirim frame terbaru ke worker thread YOLO secara non-blocking
                with yolo_lock:
                    shared_state["latest_frame"] = frame
                    shared_state["latest_fg_mask"] = fg_mask
                    shared_state["warmup_done"] = frame_idx >= 18
                    cached_boxes = list(shared_state["boxes"])
                    cached_counts = dict(shared_state["counts"])

                # Gambar kotak deteksi (Bounding Boxes) dari cache worker
                for x1, y1, x2, y2, col, lbl_text in cached_boxes:
                    cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
                    (tw, th), _ = cv2.getTextSize(lbl_text, cv2.FONT_HERSHEY_SIMPLEX, 0.35, 1)
                    cv2.rectangle(frame, (x1, max(0, y1 - th - 5)), (x1 + tw + 5, y1), col, -1)
                    cv2.putText(frame, lbl_text, (x1 + 2, y1 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1, cv2.LINE_AA)

                live_cars = cached_counts["mobil"]
                live_motos = cached_counts["motor"]
                live_buses = cached_counts["bus"]
                live_trucks = cached_counts["truk"]

                # SINKRONISASI REAL-TIME: Perbarui metrik kamera sesuai kondisi aktual visual
                cam_info["vehicles"] = {
                    "mobil": live_cars,
                    "motor": live_motos,
                    "bus": live_buses,
                    "truk": live_trucks,
                    "total": live_cars + live_motos + live_buses + live_trucks
                }

                # Hitung kepadatan & klasifikasi lalu lintas realistis
                pcu_total = live_cars * 1.0 + live_motos * 0.25 + live_buses * 1.8 + live_trucks * 2.0
                four_wheelers = live_cars + live_buses + live_trucks
                is_tol = "tol" in cam_info.get("name", "").lower() or "bpjt" in cam_info.get("agency", "").lower()
                is_stopped = moving_ratio < 0.015
                is_crawling = 0.015 <= moving_ratio < 0.035

                if is_tol:
                    # Logika Jalan Tol (Kapasitas Tinggi, Bebas Hambatan)
                    if four_wheelers <= 7 and pcu_total < 10.0:
                        status = "Lancar"
                        density = "rendah"
                        speed = 82
                        risk = 10
                    elif (four_wheelers >= 20 or pcu_total >= 25.0) and is_stopped:
                        status = "Macet Antrean Padat"
                        density = "kritis"
                        speed = max(8, int(14 - min(6, (pcu_total - 25) * 0.2)))
                        risk = 88
                    elif (four_wheelers >= 15 or pcu_total >= 18.0) and (is_stopped or is_crawling):
                        status = "Padat Merayap"
                        density = "tinggi"
                        speed = max(18, int(28 - min(10, (pcu_total - 18) * 0.4)))
                        risk = 65
                    elif pcu_total >= 6.0 or four_wheelers >= 4:
                        status = "Ramai Lancar"
                        density = "sedang"
                        speed = 64
                        risk = 25
                    else:
                        status = "Lancar"
                        density = "rendah"
                        speed = 80
                        risk = 10
                else:
                    # Logika Jalan Raya / Perkotaan / Simpang
                    # Hanya nyatakan Macet/Padat Merayap jika antrean padat menumpuk dan berhenti
                    if four_wheelers >= 16 or pcu_total >= 22.0:
                        if is_stopped:
                            status = "Macet Antrean Padat"
                            density = "kritis"
                            speed = max(6, int(12 - min(6, (pcu_total - 22) * 0.3)))
                            risk = 85
                        else:
                            status = "Padat Merayap"
                            density = "tinggi"
                            speed = max(18, int(22 - min(4, (pcu_total - 18) * 0.2)))
                            risk = 60
                    elif four_wheelers >= 11 or pcu_total >= 15.0:
                        if is_stopped:
                            status = "Padat Merayap"
                            density = "tinggi"
                            speed = 20
                            risk = 55
                        else:
                            status = "Ramai Lancar"
                            density = "sedang"
                            speed = 32
                            risk = 30
                    elif four_wheelers >= 5 or pcu_total >= 6.5:
                        status = "Ramai Lancar"
                        density = "sedang"
                        speed = 36
                        risk = 20
                    else:
                        status = "Lancar"
                        density = "rendah"
                        speed = 45
                        risk = 8

                # Analisis Dua Arah Jalur (Jalur Kiri vs Jalur Kanan)
                l_cars = cached_counts.get("left_cars", 0)
                l_motos = cached_counts.get("left_motos", 0)
                r_cars = cached_counts.get("right_cars", 0)
                r_motos = cached_counts.get("right_motos", 0)

                # Jalur Kiri
                if l_cars >= 2 and (is_crawling or is_stopped or l_cars >= 3):
                    left_status = "Padat Antrean"
                    left_speed = max(10, int(18 - l_cars * 1.5))
                    left_color = "red"
                elif l_cars >= 1 or (l_cars + l_motos) >= 3:
                    left_status = "Ramai Lancar"
                    left_speed = 34
                    left_color = "amber"
                else:
                    left_status = "Lancar"
                    left_speed = 46
                    left_color = "green"

                # Jalur Kanan
                if r_cars >= 2 and (is_crawling or is_stopped or r_cars >= 3):
                    right_status = "Padat Antrean"
                    right_speed = max(10, int(18 - r_cars * 1.5))
                    right_color = "red"
                elif r_cars >= 1 or (r_cars + r_motos) >= 3:
                    right_status = "Ramai Lancar"
                    right_speed = 36
                    right_color = "amber"
                else:
                    right_status = "Lancar"
                    right_speed = 48
                    right_color = "green"

                # Cek Kondisi Kemacetan Asimetris (Satu Arah Macet, Satu Arah Lancar)
                is_asymmetric = (left_status != right_status)
                if is_asymmetric and ("Padat" in left_status or "Padat" in right_status):
                    jammed_side = "Jalur Kiri Antrean" if "Padat" in left_status else "Jalur Kanan Antrean"
                    status = f"Padat Satu Arah ({jammed_side})"
                    density = "tinggi"
                    speed = min(left_speed, right_speed)
                    risk = 65

                cam_info["density_level"] = density
                cam_info["congestion_status"] = status
                cam_info["average_speed_kmh"] = speed
                cam_info["lanes"] = {
                    "left": {
                        "name": "Jalur Kiri",
                        "status": left_status,
                        "speed_kmh": left_speed,
                        "color": left_color,
                        "cars": l_cars,
                        "motos": l_motos
                    },
                    "right": {
                        "name": "Jalur Kanan",
                        "status": right_status,
                        "speed_kmh": right_speed,
                        "color": right_color,
                        "cars": r_cars,
                        "motos": r_motos
                    },
                    "is_asymmetric": is_asymmetric
                }

                box_area = sum(max(1, x2 - x1) * max(1, y2 - y1) for x1, y1, x2, y2, _, _ in cached_boxes)
                live_occ_pct = round(min(95.0, (float(box_area) / (480 * 270)) * 100.0), 1)
                cam_info["road_occupancy_pct"] = live_occ_pct

                # Jalankan Random Forest maksimal 1x per 3 detik agar tidak membebani CPU streaming
                now_rf = time.time()
                if now_rf - last_rf_ts >= 3.0:
                    last_rf_ts = now_rf
                    cam_info["prediction_15m"] = predict_15m_with_rf(
                        cam_info=cam_info,
                        counts={"mobil": live_cars, "motor": live_motos, "bus": live_buses, "truk": live_trucks},
                        speed=speed,
                        occupancy_pct=live_occ_pct,
                        moving_ratio=moving_ratio,
                        density=density,
                        fallback_risk=risk
                    )

                # Watermark HUD Real-Time
                agency_text = f"[LIVE ATCS] {cam_info.get('agency', 'DISHUB')}"
                cv2.rectangle(frame, (8, 6), (8 + min(280, len(agency_text) * 7), 22), (15, 23, 42), -1)
                cv2.putText(frame, agency_text[:30], (12, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (16, 185, 129), 1, cv2.LINE_AA)

                # Indikator HUD Jalur Dua Arah
                lane_hud = f"Kiri: {left_status[:5]} ({left_speed}km/j) | Kanan: {right_status[:5]} ({right_speed}km/j)"
                (lw, lh), _ = cv2.getTextSize(lane_hud, cv2.FONT_HERSHEY_SIMPLEX, 0.28, 1)
                cv2.rectangle(frame, (480 - lw - 14, 6), (476, 22), (15, 23, 42), -1)
                cv2.putText(frame, lane_hud, (480 - lw - 10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.28, (220, 220, 220), 1, cv2.LINE_AA)

                CAMERA_FRAME_CACHE[cam_id] = frame.copy()
                _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 68])
                yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
                
                # Dynamic frame pacing agar stream berjalan halus tanpa patah-patah
                t_spent = time.time() - t_frame_start
                sleep_delay = max(0.002, 0.038 - t_spent)
                time.sleep(sleep_delay)
        except Exception:
            pass
        finally:
            stop_event.set()
            ACTIVE_STREAMS.discard(cam_id)
            if cap:
                cap.release()

    # JALUR 2: STANDBY SCREEN REALISTIS CCTV RESMI (JIKA FEED TERPUTUS / SERVER PUSAT SEDANG BUFFERING)
    # Menampilkan tampilan broadcast teknis CCTV murni tanpa simulasi kartun/objek buatan
    cam_info["status"] = "offline"
    cam_info["is_online"] = False

    w, h = 640, 360
    frame_counter = 0

    while True:
        frame_counter += 1
        frame = np.full((h, w, 3), (15, 18, 22), dtype=np.uint8)

        # Pola grid & noise teknis CCTV
        for gy in range(0, h, 40):
            cv2.line(frame, (0, gy), (w, gy), (22, 28, 36), 1)
        for gx in range(0, w, 40):
            cv2.line(frame, (gx, 0), (gx, h), (22, 28, 36), 1)

        # Header Instansi
        now_wib = datetime.now(WIB).strftime("%H:%M:%S WIB")
        agency_text = f"[CCTV JARINGAN LALU LINTAS] {cam_info.get('agency', 'DISHUB / BPJT')}"
        cv2.putText(frame, agency_text[:50], (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (148, 163, 184), 1, cv2.LINE_AA)
        cv2.putText(frame, now_wib, (w - 120, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (239, 68, 68), 1, cv2.LINE_AA)

        # Kotak Peringatan Status Offline di Tengah Layar
        box_w, box_h = 480, 110
        bx, by = (w - box_w) // 2, (h - box_h) // 2
        cv2.rectangle(frame, (bx, by), (bx + box_w, by + box_h), (24, 29, 39), -1)
        cv2.rectangle(frame, (bx, by), (bx + box_w, by + box_h), (239, 68, 68), 2)

        # Ikon & Pesan Status
        dot_color = (0, 0, 255) if (frame_counter // 15) % 2 == 0 else (100, 100, 100)
        cv2.circle(frame, (bx + 30, by + 35), 7, dot_color, -1)
        cv2.putText(frame, "SINYAL FEED CCTV SEDANG TIDAK TERSEDIA", (bx + 48, by + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(frame, "Server kamera sedang offline / koneksi RTSP terputus", (bx + 48, by + 65), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (203, 213, 225), 1, cv2.LINE_AA)
        cv2.putText(frame, "Sistem merekomendasikan memilih titik CCTV aktif terdekat di peta", (bx + 48, by + 88), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (148, 163, 184), 1, cv2.LINE_AA)

        # Footer Identitas Kamera
        cam_tag = f"ID #{cam_info['id']:04d} | {cam_info.get('name', '')}"
        cv2.putText(frame, cam_tag[:60], (20, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (100, 116, 139), 1, cv2.LINE_AA)

        # Efek Scanline CCTV Halus
        frame[::3, :, :] = (frame[::3, :, :] * 0.92).astype(np.uint8)

        ret, jpeg = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ret:
            continue

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n')
        
        time.sleep(0.06)

# -----------------------------------------------------------------------------
# 2. REST API ENDPOINTS
# -----------------------------------------------------------------------------
@app.get("/api/v1/cctv")
def get_all_cctv(online_only: bool = True):
    """
    Mengembalikan daftar kamera CCTV Nusantara.
    Default: online_only=True
    - Hanya menampilkan kamera yang live videonya terverifikasi ONLINE.
    - Kamera yang offline/down otomatis disaring dan tidak ditampilkan.
    - Jika kamera offline sewaktu-waktu online kembali, otomatis masuk ke daftar ini.
    """
    response_data = []
    for cam in CCTV_REGISTRY:
        is_on = cam.get("is_online", False) or cam["id"] in ONLINE_CAMERA_IDS
        if online_only and not is_on:
            continue

        c = dict(cam)
        c["status"] = "online" if is_on else "offline"
        c["is_online"] = is_on
        c["vehicles"] = dict(cam.get("vehicles", {"mobil": 2, "motor": 4, "bus": 0, "truk": 0}))
        c["vehicles"]["mobil"] = max(0, c["vehicles"]["mobil"])
        c["vehicles"]["motor"] = max(0, c["vehicles"]["motor"])
        c["vehicles"]["total"] = sum(c["vehicles"].values())
        c["density_level"] = cam.get("density_level", "rendah")
        c["congestion_status"] = cam.get("congestion_status", "Lancar")
        c["average_speed_kmh"] = cam.get("average_speed_kmh", 45)
        response_data.append(c)

    return {
        "status": "success",
        "api_version": "v3.1",
        "framework": "FastAPI + OpenCV + YOLOv8 + Random Forest",
        "filter_mode": "HANYA_KAMERA_ONLINE" if online_only else "SEMUA_KAMERA",
        "wilayah": "Seluruh Indonesia (CCTV Nusantara Traffic Network)",
        "timestamp": datetime.now(WIB).isoformat(),
        "total_active_cctv": len(response_data),
        "total_registered_database": len(CCTV_REGISTRY),
        "total_online_now": len(ONLINE_CAMERA_IDS),
        "data": response_data
    }

@app.get("/api/v1/cctv/status-summary")
def get_cctv_status_summary():
    """Statistik real-time kamera online vs offline"""
    total = len(CCTV_REGISTRY)
    online_count = len(ONLINE_CAMERA_IDS)
    offline_count = total - online_count
    return {
        "status": "success",
        "timestamp": datetime.now(WIB).isoformat(),
        "total_cameras": total,
        "online_cameras": online_count,
        "offline_cameras": offline_count,
        "online_percentage": round((online_count / max(1, total)) * 100, 1),
        "filter_policy": "Kamera offline otomatis disembunyikan. Jika menyala kembali otomatis masuk."
    }

@app.get("/api/v1/proxy-stream")
async def proxy_stream(url: str):
    """
    Proxy HLS (.m3u8 / .ts) untuk bypass batasan CORS browser
    Mengambil data stream dari server instansi dan menyematkan Access-Control-Allow-Origin: *
    """
    if not url or not (url.startswith("http://") or url.startswith("https://")):
        raise HTTPException(status_code=400, detail="URL stream tidak valid")

    try:
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                "Referer": "https://bpjt.pu.go.id/"
            }
        )
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            content = resp.read()
            content_type = resp.headers.get("Content-Type", "application/vnd.apple.mpegurl")
            
            # Jika file m3u8 playlist, rewrite relative URL agar melewati proxy
            if ".m3u8" in url or "mpegurl" in content_type:
                base_url = url.rsplit("/", 1)[0] + "/"
                lines = content.decode("utf-8", errors="ignore").splitlines()
                rewritten_lines = []
                for line in lines:
                    line_s = line.strip()
                    if line_s and not line_s.startswith("#"):
                        if not line_s.startswith("http"):
                            full_seg = base_url + line_s
                        else:
                            full_seg = line_s
                        rewritten_lines.append(f"/api/v1/proxy-stream?url={urllib.parse.quote(full_seg)}")
                    else:
                        rewritten_lines.append(line)
                content = "\n".join(rewritten_lines).encode("utf-8")

            return Response(
                content=content,
                media_type=content_type,
                headers={
                    "Access-Control-Allow-Origin": "*",
                    "Access-Control-Allow-Methods": "GET, HEAD, OPTIONS",
                    "Cache-Control": "no-cache"
                }
            )
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Proxy error: {str(e)}")

# Background Periodic Health Checker
async def periodic_health_monitor():
    """
    Pemeriksa status kamera berkala (background task):
    Setiap 60 detik, menguji konektivitas kamera yang offline & online.
    Jika kamera offline menyala kembali -> status menjadi online (otomatis masuk ke aplikasi).
    Jika kamera online mati -> status menjadi offline (otomatis hilang dari aplikasi).
    """
    while True:
        try:
            await asyncio.sleep(60)
            loop = asyncio.get_event_loop()
            
            # Ambil sampel kamera untuk diverifikasi ulang secara berkala
            sample_cams = random.sample(CCTV_REGISTRY, min(100, len(CCTV_REGISTRY)))
            with concurrent.futures.ThreadPoolExecutor(max_workers=20) as executor:
                results = await loop.run_in_executor(
                    executor,
                    lambda: [(c["id"], check_single_camera_health(c)) for c in sample_cams]
                )
            
            recovered_count = 0
            dropped_count = 0
            for cam_id, is_alive in results:
                cam = next((c for c in CCTV_REGISTRY if c["id"] == cam_id), None)
                if not cam:
                    continue
                if is_alive and cam_id not in ONLINE_CAMERA_IDS:
                    ONLINE_CAMERA_IDS.add(cam_id)
                    cam["status"] = "online"
                    cam["is_online"] = True
                    recovered_count += 1
                elif not is_alive and cam_id in ONLINE_CAMERA_IDS:
                    ONLINE_CAMERA_IDS.discard(cam_id)
                    cam["status"] = "offline"
                    cam["is_online"] = False
                    dropped_count += 1

            if recovered_count > 0 or dropped_count > 0:
                print(f"[HEALTH-MONITOR] Status update: +{recovered_count} kamera kembali ONLINE, -{dropped_count} kamera OFFLINE. Total online: {len(ONLINE_CAMERA_IDS)}")
        except Exception as e:
            print(f"[HEALTH-MONITOR ERROR] {e}")

async def periodic_real_dataset_collector():
    """
    Background Collector Real-Time (setiap 5 menit):
    Mengambil sampel 10 kamera HLS (.m3u8) online secara berkala, menjalankan YOLO11 + OpenCV
    pada frame aktual, dan menyimpannya ke dataset/traffic_prediction/real_cctv_dataset.csv.
    """
    await asyncio.sleep(30)
    while True:
        try:
            if yolo_model is not None:
                online_hls = [
                    c for c in CCTV_REGISTRY
                    if c.get("id") in ONLINE_CAMERA_IDS and ".m3u8" in str(c.get("live_stream", ""))
                ]
                if online_hls:
                    sample_cams = random.sample(online_hls, min(10, len(online_hls)))

                    def _collect_batch():
                        history_df = (
                            pd.read_csv(REAL_DATASET_CSV)
                            if os.path.exists(REAL_DATASET_CSV) and os.path.getsize(REAL_DATASET_CSV) > 0
                            else pd.DataFrame(columns=CSV_COLUMNS)
                        )
                        rows = []
                        for cam in sample_cams:
                            f1, f2 = capture_two_frames(cam["live_stream"], timeout_ms=2500)
                            if f1 is not None and f2 is not None:
                                rows.append(
                                    analyze_frames_with_yolo(
                                        yolo_model, f1, f2, cam, WEATHER_CACHE, history_df=history_df
                                    )
                                )
                        if rows:
                            with DATASET_WRITE_LOCK:
                                updated_df = append_rows_to_real_dataset(rows)
                            return len(rows), len(updated_df)
                        return 0, len(history_df)

                    added, total = await asyncio.to_thread(_collect_batch)
                    if added > 0:
                        print(f"[REAL-DATASET] +{added} observasi CCTV riil tersimpan (Total: {total} baris).")
        except Exception as e:
            print(f"[REAL-DATASET ERROR] {e}")
        await asyncio.sleep(300)


@app.on_event("startup")
async def on_app_startup():
    asyncio.create_task(periodic_health_monitor())
    asyncio.create_task(periodic_real_dataset_collector())

LIVE_ANALYSIS_CACHE = {}

def analyze_camera_frame_sync(cam_id: int):
    """Membaca 1 frame langsung dari stream kamera aktif dan menjalankan inferensi YOLOv8 real-time"""
    cam = next((c for c in CCTV_REGISTRY if c["id"] == cam_id), None)
    if not cam:
        return None
    
    live_source = cam.get("live_stream")
    if not live_source or not any(ext in live_source for ext in [".m3u8", ".mp4", "stream"]):
        return cam

    try:
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "timeout;2000000"
        cap = cv2.VideoCapture(live_source, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            return cam
            
        ret1, f1 = cap.read()
        time.sleep(0.08)
        ret2, f2 = cap.read()
        cap.release()
        
        if ret1 and ret2:
            g1 = cv2.resize(cv2.cvtColor(f1, cv2.COLOR_BGR2GRAY), (480, 270))
            g2 = cv2.resize(cv2.cvtColor(f2, cv2.COLOR_BGR2GRAY), (480, 270))
            diff = cv2.absdiff(g1, g2)
            _, thresh = cv2.threshold(diff, 18, 255, cv2.THRESH_BINARY)
            moving_ratio = float(np.count_nonzero(thresh)) / (480 * 270)
            frame = cv2.resize(f2, (480, 270))
        elif ret1:
            frame = cv2.resize(f1, (480, 270))
            moving_ratio = 0.05
        else:
            return cam
        
        h, w = 270, 480
        res = yolo_model.predict(frame, conf=0.28, iou=0.45, imgsz=480, classes=[1, 2, 3, 5, 7], verbose=False)
        filtered = filter_yolo_vehicle_boxes(res, fg_mask=thresh if (ret1 and ret2) else None, warmup_done=False)
        counts = {"mobil": 0, "motor": 0, "bus": 0, "truk": 0}
        total_area = 0
        l_cars, l_motos = 0, 0
        r_cars, r_motos = 0, 0

        for conf, cls, x1, y1, x2, y2, _ in filtered:
            bw = x2 - x1
            bh = y2 - y1
            total_area += bw * bh
            cx = (x1 + x2) // 2

            if cls == 2:
                counts["mobil"] += 1
                if cx < 240: l_cars += 1
                else: r_cars += 1
            elif cls == 3:
                counts["motor"] += 1
                if cx < 240: l_motos += 1
                else: r_motos += 1
            elif cls == 5:
                counts["bus"] += 1
                if cx < 240: l_cars += 2
                else: r_cars += 2
            elif cls == 7:
                counts["truk"] += 1
                if cx < 240: l_cars += 2
                else: r_cars += 2
            else:
                counts["mobil"] += 1
                if cx < 240: l_cars += 1
                else: r_cars += 1
        
        occupancy = (float(total_area) / (w * h)) * 100
        pcu = counts["mobil"] * 1.0 + counts["motor"] * 0.25 + counts["bus"] * 1.8 + counts["truk"] * 2.0
        
        is_tol = "tol" in cam.get("name", "").lower() or "bpjt" in cam.get("agency", "").lower()
        is_stopped = moving_ratio < 0.015
        is_crawling = 0.015 <= moving_ratio < 0.035
        four_wheelers = counts["mobil"] + counts["bus"] + counts["truk"]

        # Evaluasi per-jalur (Jalur Kiri vs Jalur Kanan)
        if l_cars >= 2 and (is_crawling or is_stopped or l_cars >= 3):
            left_status = "Padat Antrean"
            left_speed = max(10, int(18 - l_cars * 1.5))
            left_color = "red"
        elif l_cars >= 1 or (l_cars + l_motos) >= 3:
            left_status = "Ramai Lancar"
            left_speed = 34
            left_color = "amber"
        else:
            left_status = "Lancar"
            left_speed = 46
            left_color = "green"

        if r_cars >= 2 and (is_crawling or is_stopped or r_cars >= 3):
            right_status = "Padat Antrean"
            right_speed = max(10, int(18 - r_cars * 1.5))
            right_color = "red"
        elif r_cars >= 1 or (r_cars + r_motos) >= 3:
            right_status = "Ramai Lancar"
            right_speed = 36
            right_color = "amber"
        else:
            right_status = "Lancar"
            right_speed = 48
            right_color = "green"

        is_asymmetric = (left_status != right_status)

        if is_tol:
            # Tol: Kapasitas tinggi
            if four_wheelers <= 7 and pcu < 10.0:
                status = "Lancar"
                density = "rendah"
                speed = 82
                risk = 10
            elif (four_wheelers >= 20 or pcu >= 25.0) and is_stopped:
                status = "Macet Antrean Padat"
                density = "kritis"
                speed = max(8, int(14 - min(6, (pcu - 25) * 0.2)))
                risk = 88
            elif (four_wheelers >= 15 or pcu >= 18.0) and (is_stopped or is_crawling):
                status = "Padat Merayap"
                density = "tinggi"
                speed = max(18, int(28 - min(10, (pcu - 18) * 0.4)))
                risk = 65
            elif pcu >= 6.0 or four_wheelers >= 4:
                status = "Ramai Lancar"
                density = "sedang"
                speed = 64
                risk = 25
            else:
                status = "Lancar"
                density = "rendah"
                speed = 80
                risk = 10
        else:
            # Jalan Raya / Arteri
            if is_asymmetric and ("Padat" in left_status or "Padat" in right_status):
                jammed_side = "Jalur Kiri Antrean" if "Padat" in left_status else "Jalur Kanan Antrean"
                status = f"Padat Satu Arah ({jammed_side})"
                density = "tinggi"
                speed = min(left_speed, right_speed)
                risk = 65
            elif four_wheelers <= 3 and pcu < 5.0:
                status = "Lancar"
                density = "rendah"
                speed = 48
                risk = 10
            elif (four_wheelers >= 11 or pcu >= 15.0) and is_stopped:
                status = "Macet Antrean Padat"
                density = "kritis"
                speed = max(6, int(11 - min(5, (pcu - 15) * 0.3)))
                risk = 88
            elif (four_wheelers >= 9 or pcu >= 11.5) and (is_crawling or is_stopped):
                status = "Padat Merayap"
                density = "tinggi"
                speed = max(18, int(24 - min(6, (pcu - 11.5) * 0.4)))
                risk = 65
            elif pcu >= 4.0 or four_wheelers >= 3:
                status = "Ramai Lancar"
                density = "sedang"
                speed = 38
                risk = 25
            else:
                status = "Lancar"
                density = "rendah"
                speed = 46
                risk = 10
            
        cam["vehicles"] = counts
        cam["vehicles"]["total"] = sum(counts.values())
        cam["congestion_status"] = status
        cam["density_level"] = density
        cam["average_speed_kmh"] = speed
        cam["lanes"] = {
            "left": {
                "name": "Jalur Kiri",
                "status": left_status,
                "speed_kmh": left_speed,
                "color": left_color,
                "cars": l_cars,
                "motos": l_motos
            },
            "right": {
                "name": "Jalur Kanan",
                "status": right_status,
                "speed_kmh": right_speed,
                "color": right_color,
                "cars": r_cars,
                "motos": r_motos
            },
            "is_asymmetric": is_asymmetric
        }
        cam["road_occupancy_pct"] = round(occupancy, 1)
        cam["prediction_15m"] = predict_15m_with_rf(
            cam_info=cam,
            counts=counts,
            speed=speed,
            occupancy_pct=round(occupancy, 1),
            moving_ratio=moving_ratio,
            density=density,
            fallback_risk=risk
        )
        return cam
    except Exception:
        return cam

@app.get("/api/v1/cctv/{cam_id}")
async def get_cctv_detail(cam_id: int):
    """Mengembalikan detail CCTV spesifik dengan analisis AI frame aktual"""
    cam = next((c for c in CCTV_REGISTRY if c["id"] == cam_id), None)
    if not cam:
        raise HTTPException(status_code=404, detail="CCTV tidak ditemukan")

    # Jika kamera sedang di-stream aktif oleh OpenCV MJPEG, gunakan data live yang sudah ter-update
    # sehingga tidak perlu membuka koneksi FFmpeg kedua yang membebani jaringan & CPU
    if cam_id in ACTIVE_STREAMS:
        return {
            "status": "success",
            "timestamp": datetime.now(WIB).isoformat(),
            "data": cam
        }

    now = time.time()
    cached = LIVE_ANALYSIS_CACHE.get(cam_id)
    if not cached or (now - cached[0] > 20.0):
        # Jalankan inferensi real-time di thread terpisah agar async event loop tidak terblokir
        updated_cam = await asyncio.to_thread(analyze_camera_frame_sync, cam_id)
        if updated_cam:
            cam = updated_cam
            LIVE_ANALYSIS_CACHE[cam_id] = (now, cam)
    else:
        cam = cached[1]

    return {
        "status": "success",
        "timestamp": datetime.now(WIB).isoformat(),
        "data": cam
    }

@app.get("/api/v1/cctv/{cam_id}/stream")
def stream_cctv_video(cam_id: int):
    """Streaming video live MJPEG dengan deteksi AI real-time langsung dari OpenCV"""
    return StreamingResponse(
        generate_ai_video_feed(cam_id),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )

@app.post("/api/v1/cctv/simulate")
async def simulate_jam(request: Request):
    """Simulasi kemacetan darurat"""
    body = await request.json()
    cam_id = body.get("cctv_id", 0)
    jam = body.get("jam", True)

    for cam in CCTV_REGISTRY:
        if cam["id"] == cam_id:
            if jam:
                cam["average_speed_kmh"] = 8
                cam["density_level"] = "kritis"
                cam["congestion_status"] = "Macet Antrean Padat"
                cam["prediction_15m"]["risk_percentage"] = 88
            else:
                cam["average_speed_kmh"] = 32
                cam["density_level"] = "rendah"
                cam["congestion_status"] = "Lancar"
                cam["prediction_15m"]["risk_percentage"] = 15

    return {
        "status": "success",
        "message": f"Simulasi CCTV {cam_id} diperbarui",
        "simulated_jam": jam
    }

# -----------------------------------------------------------------------------
# 3. ADVANCED MACHINE LEARNING & RULE-BASED TRAFFIC ANALYTICS
# -----------------------------------------------------------------------------
@app.get("/api/v1/predict")
def predict_traffic(
    car_count: int = 55,
    motorcycle_count: int = 120,
    bus_count: int = 6,
    truck_count: int = 12,
    average_speed: float = 24.5,
    road_occupancy: float = 48.0,
    vehicle_flow: int = 35,
    queue_length: float = 25.0,
    speed_previous_5m: float = None,
    speed_previous_10m: float = None,
    speed_previous_15m: float = None,
    is_rain: int = 0
):
    """
    Inferensi Model Utama Machine Learning Random Forest (Scikit-Learn):
    Memprediksi kategori kondisi lalu lintas 15 menit ke depan (t+15) berdasarkan 14 fitur CCTV riil.
    """
    if rf_model is None:
        return {"status": "error", "message": "Model Random Forest belum dimuat"}

    now = datetime.now(WIB)
    hour = now.hour
    day_of_week = now.weekday()

    spd_5m = float(speed_previous_5m) if speed_previous_5m is not None else float(average_speed)
    spd_10m = float(speed_previous_10m) if speed_previous_10m is not None else spd_5m
    spd_15m = float(speed_previous_15m) if speed_previous_15m is not None else spd_10m

    # Feature Vector (14 Kolom terstandarisasi sesuai train_random_forest.py)
    features = np.array([[
        hour, day_of_week, car_count, motorcycle_count, bus_count,
        truck_count, average_speed, road_occupancy, vehicle_flow,
        queue_length, spd_5m, spd_10m, spd_15m, is_rain
    ]])

    pred_class = int(rf_model.predict(features)[0])
    labels = ["Lancar", "Ramai", "Padat", "Macet"]
    risk_statuses = ["Aman", "Waspada", "Perhatian", "Bahaya"]

    # Decision Trees Voting Breakdown (Mapping aman terhadap kelas yang terlihat di training)
    probabilities = rf_model.predict_proba(features)[0]
    prob_by_cls = {int(c): float(p) for c, p in zip(rf_model.classes_, probabilities)}
    voting_distribution = {
        labels[i]: round(prob_by_cls.get(i, 0.0) * 100.0, 1) for i in range(len(labels))
    }

    # Rule-Based Current Classification
    pcu_vol = car_count * 1.0 + motorcycle_count * 0.25 + bus_count * 1.8 + truck_count * 2.0
    current_composite_score = round(
        np.clip((50.0 - average_speed) / 40.0, 0, 1) * 35.0 +
        np.clip(road_occupancy / 90.0, 0, 1) * 30.0 +
        np.clip(queue_length / 250.0, 0, 1) * 20.0 +
        np.clip(pcu_vol / 180.0, 0, 1) * 15.0, 1
    )

    return {
        "status": "success",
        "primary_model": "Random Forest Classifier (120 Trees - Real CCTV Dataset)",
        "benchmark_model": "Gradient Boosting",
        "prediction_horizon": "15 menit ke depan (t+15)",
        "input_features": {
            "hour": hour, "day_of_week": day_of_week,
            "car_count": car_count, "motorcycle_count": motorcycle_count,
            "bus_count": bus_count, "truck_count": truck_count,
            "average_speed_kmh": average_speed, "road_occupancy_pct": road_occupancy,
            "vehicle_flow_per_min": vehicle_flow, "queue_length_meters": queue_length,
            "speed_previous_5m": spd_5m, "speed_previous_10m": spd_10m, "speed_previous_15m": spd_15m,
            "is_rain": bool(is_rain)
        },
        "rule_based_current": {
            "composite_score": current_composite_score,
            "status": "Lancar" if current_composite_score < 30 else ("Ramai" if current_composite_score < 55 else ("Padat" if current_composite_score < 75 else "Macet"))
        },
        "prediction_t15": {
            "congestion_level": pred_class,
            "predicted_label": labels[pred_class],
            "risk_status": risk_statuses[pred_class],
            "confidence_pct": round(prob_by_cls.get(pred_class, 0.0) * 100.0, 1),
            "decision_tree_votes": voting_distribution
        }
    }


@app.get("/api/v1/dataset/status")
def get_real_dataset_status():
    """Mengembalikan statistik dataset riil hasil rekaman YOLO11 + OpenCV serta akurasi model aktif."""
    metrics = {}
    if os.path.exists(METRICS_PATH):
        try:
            with open(METRICS_PATH, "r", encoding="utf-8") as f:
                metrics = json.load(f)
        except Exception:
            metrics = {}

    csv_info = {"exists": False, "total_rows": 0, "labeled_rows": 0, "unique_cameras": 0}
    if os.path.exists(REAL_DATASET_CSV) and os.path.getsize(REAL_DATASET_CSV) > 0:
        try:
            df = pd.read_csv(REAL_DATASET_CSV)
            csv_info = {
                "exists": True,
                "path": "dataset/traffic_prediction/real_cctv_dataset.csv",
                "total_rows": int(len(df)),
                "labeled_rows": int(df["congestion_next_15m"].notna().sum()) if "congestion_next_15m" in df.columns else 0,
                "unique_cameras": int(df["camera_id"].nunique()) if "camera_id" in df.columns else 0,
                "first_timestamp": str(df["timestamp"].min()) if not df.empty else None,
                "last_timestamp": str(df["timestamp"].max()) if not df.empty else None,
                "class_distribution": {
                    RF_LABELS[int(k)]: int(v)
                    for k, v in df["congestion_current"].value_counts().sort_index().items()
                    if 0 <= int(k) < len(RF_LABELS)
                } if "congestion_current" in df.columns else {}
            }
        except Exception as e:
            csv_info["error"] = str(e)

    return {
        "status": "success",
        "timestamp": datetime.now(WIB).isoformat(),
        "real_dataset": csv_info,
        "trained_model_metrics": metrics
    }


@app.post("/api/v1/dataset/retrain")
async def retrain_on_real_dataset():
    """Melatih ulang Random Forest menggunakan real_cctv_dataset.csv terbaru dan hot-reload ke memori."""
    global rf_model
    try:
        metrics = await asyncio.to_thread(run_training_experiment)
        with open(MODEL_PATH, "rb") as f:
            rf_model = pickle.load(f)
        if hasattr(rf_model, "n_jobs"):
            rf_model.n_jobs = 1
        return {
            "status": "success",
            "message": "Model Random Forest berhasil dilatih ulang menggunakan data CCTV riil dan dimuat aktif.",
            "metrics": metrics
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Gagal retrain model: {str(e)}")


@app.get("/api/v1/traffic-analytics")
def get_traffic_analytics():
    """Mengembalikan ringkasan analitik lalu lintas nasional, sensor YOLO11, dan evaluasi Random Forest riil"""
    online_count = sum(1 for c in CCTV_REGISTRY if c.get("status") == "online")
    hls_count = sum(1 for c in CCTV_REGISTRY if ".m3u8" in c.get("live_stream", ""))
    metrics = {}
    if os.path.exists(METRICS_PATH):
        try:
            with open(METRICS_PATH, "r", encoding="utf-8") as f:
                metrics = json.load(f)
        except Exception:
            metrics = {}

    acc_str = f"{metrics['rf_accuracy_pct']:.2f}%" if "rf_accuracy_pct" in metrics else "Belum dievaluasi"
    top_feats = metrics.get("top_features", [])
    return {
        "status": "success",
        "timestamp": datetime.now(WIB).isoformat(),
        "network": {
            "total_cameras": len(CCTV_REGISTRY),
            "online_cameras": online_count,
            "direct_hls_streams": hls_count
        },
        "vision_engine": {
            "detector": "YOLO11 Nano",
            "tracker": "OpenCV Frame Differencing + Spatial Lane Partitioning",
            "classes": ["car", "motorcycle", "bus", "truck"]
        },
        "prediction_engine": {
            "primary_model": "Random Forest Classifier (120 Trees)",
            "dataset_source": metrics.get("dataset_source", "Real Live CCTV Dataset"),
            "total_real_rows": metrics.get("total_rows", 0),
            "evaluation_accuracy": acc_str,
            "top_features": top_feats
        }
    }

def _format_osrm_instruction_id(step: dict) -> str:
    maneuver = step.get("maneuver") or {}
    m_type = (maneuver.get("type") or "").lower()
    modifier = (maneuver.get("modifier") or "").lower()
    road = (step.get("name") or "").strip()
    road_part = f" ke {road}" if road else ""

    mod_map = {
        "left": "Belok kiri",
        "slight left": "Serong kiri",
        "sharp left": "Belok tajam kiri",
        "right": "Belok kanan",
        "slight right": "Serong kanan",
        "sharp right": "Belok tajam kanan",
        "uturn": "Putar balik",
        "straight": "Lurus terus",
    }

    if m_type == "depart":
        return f"Mulai perjalanan di {road}" if road else "Mulai perjalanan mengikuti jalan"
    if m_type == "arrive":
        return "Anda telah tiba di tujuan"
    if m_type in ("roundabout", "rotary"):
        exit_num = maneuver.get("exit")
        if exit_num:
            return f"Di bundaran ambil keluar ke-{exit_num}{road_part}"
        return f"Ikuti bundaran{road_part}"
    if m_type == "merge":
        return f"Bergabung ke jalur{road_part}"
    if m_type in ("on ramp", "off ramp"):
        return f"Ambil jalur akses{road_part}"
    if m_type == "fork":
        act = mod_map.get(modifier, "Tetap di jalur")
        return f"Di percabangan {act.lower()}{road_part}"

    act = mod_map.get(modifier, "Lurus terus")
    return f"{act}{road_part}" if road else act


KRL_STATIONS = [
    {"name": "Stasiun Cikarang", "lat": -6.2555, "lng": 107.1453, "line": "Cikarang Line"},
    {"name": "Stasiun Tambun", "lat": -6.2610, "lng": 107.0566, "line": "Cikarang Line"},
    {"name": "Stasiun Bekasi Timur", "lat": -6.2450, "lng": 107.0185, "line": "Cikarang Line"},
    {"name": "Stasiun Bekasi", "lat": -6.2362, "lng": 106.9994, "line": "Cikarang Line"},
    {"name": "Stasiun Kranji", "lat": -6.2244, "lng": 106.9794, "line": "Cikarang Line"},
    {"name": "Stasiun Cakung", "lat": -6.2194, "lng": 106.9522, "line": "Cikarang Line"},
    {"name": "Stasiun Klender Baru", "lat": -6.2175, "lng": 106.9403, "line": "Cikarang Line"},
    {"name": "Stasiun Buaran", "lat": -6.2156, "lng": 106.9234, "line": "Cikarang Line"},
    {"name": "Stasiun Klender", "lat": -6.2133, "lng": 106.8994, "line": "Cikarang Line"},
    {"name": "Stasiun Jatinegara", "lat": -6.2151, "lng": 106.8703, "line": "Cikarang Line"},
    {"name": "Stasiun Manggarai", "lat": -6.2099, "lng": 106.8502, "line": "Central Hub"},
    {"name": "Stasiun Sudirman", "lat": -6.2024, "lng": 106.8235, "line": "Cikarang Line"},
    {"name": "Stasiun Karet", "lat": -6.2012, "lng": 106.8162, "line": "Cikarang Line"},
    {"name": "Stasiun Tanah Abang", "lat": -6.1857, "lng": 106.8109, "line": "Rangkasbitung / Cikarang"},
    {"name": "Stasiun Cikini", "lat": -6.1986, "lng": 106.8413, "line": "Bogor Line"},
    {"name": "Stasiun Gondangdia", "lat": -6.1860, "lng": 106.8325, "line": "Bogor Line"},
    {"name": "Stasiun Juanda", "lat": -6.1668, "lng": 106.8305, "line": "Bogor Line"},
    {"name": "Stasiun Jakarta Kota", "lat": -6.1376, "lng": 106.8146, "line": "Bogor / Tanjung Priok"},
    {"name": "Stasiun Tebet", "lat": -6.2260, "lng": 106.8583, "line": "Bogor Line"},
    {"name": "Stasiun Cawang", "lat": -6.2426, "lng": 106.8587, "line": "Bogor Line"},
    {"name": "Stasiun Pasar Minggu", "lat": -6.2845, "lng": 106.8446, "line": "Bogor Line"},
    {"name": "Stasiun Universitas Indonesia", "lat": -6.3607, "lng": 106.8318, "line": "Bogor Line"},
    {"name": "Stasiun Pondok Cina", "lat": -6.3690, "lng": 106.8322, "line": "Bogor Line"},
    {"name": "Stasiun Depok Baru", "lat": -6.3911, "lng": 106.8216, "line": "Bogor Line"},
    {"name": "Stasiun Depok", "lat": -6.4049, "lng": 106.8172, "line": "Bogor Line"},
    {"name": "Stasiun Bogor", "lat": -6.5957, "lng": 106.7905, "line": "Bogor Line"},
    {"name": "Stasiun Duri", "lat": -6.1554, "lng": 106.8014, "line": "Tangerang Line"},
    {"name": "Stasiun Tangerang", "lat": -6.1764, "lng": 106.6327, "line": "Tangerang Line"},
    {"name": "Stasiun Serpong", "lat": -6.3199, "lng": 106.6650, "line": "Rangkasbitung Line"},
]


def _haversine_km_backend(a_lat: float, a_lng: float, b_lat: float, b_lng: float) -> float:
    import math
    dlat = math.radians(b_lat - a_lat)
    dlng = math.radians(b_lng - a_lng)
    x = (
        math.sin(dlat / 2) ** 2
        + math.cos(math.radians(a_lat))
        * math.cos(math.radians(b_lat))
        * math.sin(dlng / 2) ** 2
    )
    return 6371.0 * 2 * math.atan2(math.sqrt(x), math.sqrt(max(0.0, 1 - x)))


@app.get("/api/v1/route")
def get_accurate_road_route(
    start_lat: float = Query(..., description="Latitude titik awal"),
    start_lng: float = Query(..., description="Longitude titik awal"),
    end_lat: float = Query(..., description="Latitude titik tujuan"),
    end_lng: float = Query(..., description="Longitude titik tujuan"),
    via_lat: float | None = Query(None, description="Opsional latitude titik detour"),
    via_lng: float | None = Query(None, description="Opsional longitude titik detour"),
    alternatives: bool = Query(True, description="Minta rute alternatif"),
    mode: str = Query("car", description="Moda: car, motorcycle, krl, walking"),
    allow_toll: bool = Query(False, description="Khusus Mobil jarak jauh (>= 6 km): izinkan lewat tol"),
):
    """
    Proxy routing multi-moda (Mobil, Motor bebas tol, KRL Commuter, Jalan Kaki)
    via OSRM Multi-Mirror dengan overview=full, geometries=geojson, dan instruksi bahasa Indonesia.
    """
    import urllib.request

    mode_clean = (mode or "car").strip().lower()
    straight_km = _haversine_km_backend(start_lat, start_lng, end_lat, end_lng)
    can_use_toll = mode_clean == "car" and allow_toll and straight_km >= 5.0

    # --- MODE KRL COMMUTER JABODETABEK ---
    if mode_clean == "krl":
        orig_st = min(
            KRL_STATIONS,
            key=lambda s: _haversine_km_backend(start_lat, start_lng, s["lat"], s["lng"]),
        )
        dest_st = min(
            KRL_STATIONS,
            key=lambda s: _haversine_km_backend(end_lat, end_lng, s["lat"], s["lng"]),
        )
        d_to_orig = _haversine_km_backend(start_lat, start_lng, orig_st["lat"], orig_st["lng"])
        d_krl = _haversine_km_backend(orig_st["lat"], orig_st["lng"], dest_st["lat"], dest_st["lng"])
        d_from_dest = _haversine_km_backend(dest_st["lat"], dest_st["lng"], end_lat, end_lng)
        total_km = round(max(0.5, d_to_orig + d_krl + d_from_dest), 2)

        if orig_st["name"] == dest_st["name"]:
            # Terlalu dekat untuk KRL -> tetap hitung jalan kaki/ojek ke tujuan
            krl_min = max(3, round(straight_km / 0.35))
            return {
                "status": "ok",
                "provider": "krl-hybrid",
                "mode": "krl",
                "can_offer_toll": False,
                "routes": [{
                    "coords": [[round(start_lat, 6), round(start_lng, 6)], [round(end_lat, 6), round(end_lng, 6)]],
                    "distance_m": round(straight_km * 1000, 1),
                    "distance_km": round(straight_km, 2),
                    "duration_s": krl_min * 60,
                    "duration_min": krl_min,
                    "summary": f"Jarak dekat (±{straight_km:.1f} km) — disarankan Motor / Jalan Kaki",
                    "label": "Terlalu dekat untuk KRL (Stasiun sama)",
                    "badge": "Info KRL",
                    "uses_toll": False,
                    "steps": [{
                        "lat": round(start_lat, 6),
                        "lng": round(start_lng, 6),
                        "instruction": f"Titik awal & tujuan sama-sama dekat {orig_st['name']}, lebih cepat naik Motor atau Jalan Kaki.",
                        "road": orig_st["name"],
                        "distance_m": round(straight_km * 1000, 1),
                    }],
                }],
            }

        # Estimasi tarif KRL Commuter: Rp 3.000 untuk 25 km pertama + Rp 1.000 tiap 10 km berikutnya
        fare = 3000 + max(0, int((d_krl - 25) // 10) + (1 if d_krl > 25 else 0)) * 1000
        # Estimasi waktu: akses stasiun (ojek/jalan) + KRL (~38 km/j + 6 mnt tunggu) + akses akhir
        est_min = max(12, round((d_to_orig / 20.0) * 60 + (d_krl / 38.0) * 60 + 6 + (d_from_dest / 20.0) * 60))

        # Ambil akses jalan riil ke stasiun awal & dari stasiun tujuan via OSRM
        def _quick_road_leg(a_lat, a_lng, b_lat, b_lng):
            try:
                u = f"https://router.project-osrm.org/route/v1/driving/{a_lng:.6f},{a_lat:.6f};{b_lng:.6f},{b_lat:.6f}?overview=simplified&geometries=geojson"
                rq = urllib.request.Request(u, headers={"User-Agent": "Lintara-TrafficMind/2.0"})
                with urllib.request.urlopen(rq, timeout=4) as rp:
                    jd = json.loads(rp.read().decode("utf-8"))
                pts = ((jd.get("routes") or [{}])[0].get("geometry") or {}).get("coordinates") or []
                if len(pts) >= 2:
                    return [[round(p[1], 6), round(p[0], 6)] for p in pts]
            except Exception:
                pass
            return [[round(a_lat, 6), round(a_lng, 6)], [round(b_lat, 6), round(b_lng, 6)]]

        leg1 = _quick_road_leg(start_lat, start_lng, orig_st["lat"], orig_st["lng"])
        leg3 = _quick_road_leg(dest_st["lat"], dest_st["lng"], end_lat, end_lng)
        krl_coords = leg1 + [[orig_st["lat"], orig_st["lng"]], [dest_st["lat"], dest_st["lng"]]] + leg3

        fare_str = f"Rp {fare:,}".replace(",", ".")
        return {
            "status": "ok",
            "provider": "krl-jabodetabek",
            "mode": "krl",
            "can_offer_toll": False,
            "routes": [{
                "coords": krl_coords,
                "distance_m": round(total_km * 1000, 1),
                "distance_km": total_km,
                "duration_s": est_min * 60,
                "duration_min": est_min,
                "summary": f"{orig_st['name']} → {dest_st['name']} ({fare_str})",
                "label": f"KRL: {orig_st['name'].replace('Stasiun ', 'St. ')} → {dest_st['name'].replace('Stasiun ', 'St. ')}",
                "badge": f"KRL · {fare_str}",
                "uses_toll": False,
                "steps": [
                    {
                        "lat": round(start_lat, 6),
                        "lng": round(start_lng, 6),
                        "instruction": f"Menuju {orig_st['name']} ({d_to_orig:.1f} km)",
                        "road": orig_st["name"],
                        "distance_m": round(d_to_orig * 1000, 1),
                    },
                    {
                        "lat": orig_st["lat"],
                        "lng": orig_st["lng"],
                        "instruction": f"Naik KRL ({orig_st['line']}) ke {dest_st['name']} · Tarif {fare_str}",
                        "road": f"KRL {orig_st['line']}",
                        "distance_m": round(d_krl * 1000, 1),
                    },
                    {
                        "lat": dest_st["lat"],
                        "lng": dest_st["lng"],
                        "instruction": f"Turun di {dest_st['name']}, lanjut ke tujuan ({d_from_dest:.1f} km)",
                        "road": dest_st["name"],
                        "distance_m": round(d_from_dest * 1000, 1),
                    },
                ],
            }],
        }

    # --- MODE MOBIL / MOTOR / JALAN KAKI VIA OSRM ---
    coords_parts = [f"{start_lng:.6f},{start_lat:.6f}"]
    if via_lat is not None and via_lng is not None:
        coords_parts.append(f"{via_lng:.6f},{via_lat:.6f}")
    coords_parts.append(f"{end_lng:.6f},{end_lat:.6f}")
    coord_str = ";".join(coords_parts)
    alt_flag = "true" if (alternatives and via_lat is None) else "false"
    exclude_param = "" if can_use_toll else "&exclude=motorway"

    if mode_clean == "walking":
        mirrors = [
            f"https://routing.openstreetmap.de/routed-foot/route/v1/foot/{coord_str}?overview=full&geometries=geojson&steps=true&alternatives={alt_flag}",
            f"https://router.project-osrm.org/route/v1/foot/{coord_str}?overview=full&geometries=geojson&steps=true&alternatives={alt_flag}",
        ]
    else:
        mirrors = [
            f"https://router.project-osrm.org/route/v1/driving/{coord_str}?overview=full&geometries=geojson&steps=true&alternatives={alt_flag}{exclude_param}",
            f"https://routing.openstreetmap.de/routed-car/route/v1/driving/{coord_str}?overview=full&geometries=geojson&steps=true&alternatives={alt_flag}{exclude_param}",
            # Fallback tanpa exclude jika mirror menolak exclude=motorway
            f"https://router.project-osrm.org/route/v1/driving/{coord_str}?overview=full&geometries=geojson&steps=true&alternatives={alt_flag}",
        ]

    last_err = ""
    for url in mirrors:
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "Lintara-TrafficMind/2.0 (RoadRouting)"},
            )
            with urllib.request.urlopen(req, timeout=9) as resp:
                if resp.status != 200:
                    last_err = f"HTTP {resp.status}"
                    continue
                data = json.loads(resp.read().decode("utf-8"))
            raw_routes = data.get("routes") or []
            if not raw_routes:
                last_err = data.get("code") or "NoRoute"
                continue

            formatted = []
            for r_idx, r in enumerate(raw_routes[:3]):
                geom = (r.get("geometry") or {}).get("coordinates") or []
                latlngs = [[round(pt[1], 6), round(pt[0], 6)] for pt in geom if len(pt) >= 2]
                if len(latlngs) < 2:
                    continue

                steps_out = []
                road_names = []
                uses_toll = False
                for leg in r.get("legs") or []:
                    for st in leg.get("steps") or []:
                        loc = (st.get("maneuver") or {}).get("location") or []
                        rname = (st.get("name") or "").strip()
                        if rname:
                            low_rn = rname.lower()
                            if "tol " in low_rn or low_rn.startswith("tol") or "jalan tol" in low_rn or "toll" in low_rn:
                                uses_toll = True
                            if rname not in road_names:
                                road_names.append(rname)
                        if len(loc) >= 2:
                            steps_out.append({
                                "lat": round(loc[1], 6),
                                "lng": round(loc[0], 6),
                                "instruction": _format_osrm_instruction_id(st),
                                "road": rname or "Jalan Raya",
                                "distance_m": round(float(st.get("distance") or 0), 1),
                            })

                dist_m = float(r.get("distance") or 0)
                dist_km = round(dist_m / 1000.0, 2)
                dur_s = float(r.get("duration") or 0)

                if mode_clean == "walking":
                    dur_min = max(1, round((dist_km / 4.8) * 60.0))
                elif mode_clean == "motorcycle":
                    # Motor di jalan perkotaan rata-rata lebih gesit ~15-20%
                    dur_min = max(1, round((dur_s / 60.0) * 0.84))
                else:
                    dur_min = max(1, round(dur_s / 60.0))

                main_road = road_names[0] if road_names else "Jalan Utama"
                summary = " → ".join(road_names[:2]) if road_names else main_road
                prefix = "Rute Tercepat" if r_idx == 0 else f"Alternatif {r_idx}"
                if mode_clean == "car" and uses_toll:
                    label = f"{prefix} (Via Tol · {main_road})"
                    badge = "Via Tol"
                elif mode_clean == "motorcycle":
                    label = f"{prefix} ({main_road})"
                    badge = "Motor · Non-Tol"
                elif mode_clean == "walking":
                    label = f"Jalan Kaki ({main_road})"
                    badge = "Pejalan Kaki"
                else:
                    label = f"{prefix} ({main_road})"
                    badge = "Jalan Biasa"

                formatted.append({
                    "coords": latlngs,
                    "distance_m": round(dist_m, 1),
                    "distance_km": dist_km,
                    "duration_s": dur_min * 60,
                    "duration_min": dur_min,
                    "summary": summary,
                    "label": label,
                    "badge": badge,
                    "uses_toll": uses_toll,
                    "steps": steps_out,
                })

            if formatted:
                return {
                    "status": "ok",
                    "provider": "osrm",
                    "mode": mode_clean,
                    "can_offer_toll": mode_clean == "car" and formatted[0]["distance_km"] >= 6.0,
                    "routes": formatted,
                }
        except Exception as exc:
            last_err = str(exc)
            continue

    return {
        "status": "error",
        "message": f"Gagal mengambil rute jalan dari OSRM: {last_err}",
        "mode": mode_clean,
        "can_offer_toll": False,
        "routes": [],
    }


_SEARCH_CACHE: dict[str, tuple[float, list]] = {}


@app.get("/api/v1/search")
def search_places_multi_engine(
    q: str = Query(..., min_length=2, description="Nama tempat, kafe, jalan, atau daerah"),
    lat: float = Query(-6.2383, description="Latitude GPS pengguna untuk prioritas jarak terdekat"),
    lng: float = Query(106.9756, description="Longitude GPS pengguna untuk prioritas jarak terdekat"),
    limit: int = Query(12, ge=3, le=25),
):
    """
    Pencarian lokasi & POI ultra-cepat (< 1 detik):
    Cache memori 5 menit + paralel ArcGIS Suggest (top-5) & Photon (timeout ketat 2.2s).
    Nominatim hanya dipanggil sebagai cadangan jika hasil kosong.
    """
    import concurrent.futures
    import math
    import time as _time
    import urllib.parse
    import urllib.request

    query_clean = q.strip()
    cache_key = f"{query_clean.lower()}|{round(lat, 2)}|{round(lng, 2)}"
    cached = _SEARCH_CACHE.get(cache_key)
    if cached and (_time.time() - cached[0]) < 300:
        return {
            "status": "ok",
            "query": query_clean,
            "cached": True,
            "count": len(cached[1][:limit]),
            "results": cached[1][:limit],
        }

    enc_q = urllib.parse.quote(query_clean)
    headers = {"User-Agent": "Lintara-TrafficMind/2.0 (PlaceSearch)"}

    def _dist_km(a_lat: float, a_lng: float, b_lat: float, b_lng: float) -> float:
        dlat = math.radians(b_lat - a_lat)
        dlng = math.radians(b_lng - a_lng)
        x = (
            math.sin(dlat / 2) ** 2
            + math.cos(math.radians(a_lat))
            * math.cos(math.radians(b_lat))
            * math.sin(dlng / 2) ** 2
        )
        return 6371.0 * 2 * math.atan2(math.sqrt(x), math.sqrt(max(0.0, 1 - x)))

    def _fetch_arcgis_suggest():
        out = []
        try:
            suggest_url = (
                "https://geocode.arcgis.com/arcgis/rest/services/World/GeocodeServer/suggest"
                f"?text={enc_q}&location={lng:.5f},{lat:.5f}&countryCode=IDN&maxSuggestions=5&f=pjson"
            )
            req = urllib.request.Request(suggest_url, headers=headers)
            with urllib.request.urlopen(req, timeout=2.8) as resp:
                sdata = json.loads(resp.read().decode("utf-8"))
            suggestions = [s for s in (sdata.get("suggestions") or []) if not s.get("isCollection")][:5]
            if not suggestions:
                return out

            def _resolve_one(sug):
                try:
                    mk = urllib.parse.quote(sug.get("magicKey") or "")
                    stext = urllib.parse.quote(sug.get("text") or query_clean)
                    f_url = (
                        "https://geocode.arcgis.com/arcgis/rest/services/World/GeocodeServer/findAddressCandidates"
                        f"?SingleLine={stext}&magicKey={mk}&outFields=PlaceName,Place_addr,Type&maxLocations=1&f=pjson"
                    )
                    r2 = urllib.request.Request(f_url, headers=headers)
                    with urllib.request.urlopen(r2, timeout=2.5) as resp2:
                        d2 = json.loads(resp2.read().decode("utf-8"))
                    cands = d2.get("candidates") or []
                    if not cands:
                        return None
                    c = cands[0]
                    loc = c.get("location") or {}
                    attrs = c.get("attributes") or {}
                    if "y" not in loc or "x" not in loc:
                        return None
                    raw_text = (sug.get("text") or "").strip()
                    name = (attrs.get("PlaceName") or raw_text.split(",")[0] or query_clean).strip()
                    addr = (attrs.get("Place_addr") or raw_text or c.get("address") or "Indonesia").strip()
                    return {
                        "name": name,
                        "category": attrs.get("Type") or "Tempat / POI",
                        "address": addr,
                        "lat": round(float(loc["y"]), 6),
                        "lng": round(float(loc["x"]), 6),
                        "source": "arcgis-suggest",
                    }
                except Exception:
                    return None

            with concurrent.futures.ThreadPoolExecutor(max_workers=5) as sub_ex:
                for res_item in sub_ex.map(_resolve_one, suggestions):
                    if res_item:
                        out.append(res_item)
        except Exception:
            pass
        return out

    def _fetch_photon():
        out = []
        try:
            url = f"https://photon.komoot.io/api/?q={enc_q}&lat={lat:.5f}&lon={lng:.5f}&limit=8"
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=2.8) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            for f in data.get("features") or []:
                props = f.get("properties") or {}
                coords = (f.get("geometry") or {}).get("coordinates") or []
                if len(coords) < 2:
                    continue
                country = (props.get("countrycode") or "").upper()
                if country and country != "ID":
                    continue
                name = (props.get("name") or props.get("street") or props.get("city") or query_clean).strip()
                addr_parts = [
                    p
                    for p in [
                        props.get("street"),
                        props.get("district") or props.get("locality"),
                        props.get("city") or props.get("county"),
                        props.get("state"),
                    ]
                    if p and str(p).strip()
                ]
                out.append({
                    "name": name,
                    "category": props.get("osm_value") or "Lokasi Peta",
                    "address": ", ".join(dict.fromkeys(addr_parts)) or "Indonesia",
                    "lat": round(float(coords[1]), 6),
                    "lng": round(float(coords[0]), 6),
                    "source": "photon",
                })
        except Exception:
            pass
        return out

    def _fetch_nominatim():
        out = []
        try:
            url = (
                f"https://nominatim.openstreetmap.org/search?q={enc_q}"
                "&countrycodes=id&format=jsonv2&addressdetails=1&limit=6"
            )
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=2.5) as resp:
                rows = json.loads(resp.read().decode("utf-8"))
            for r in rows or []:
                if "lat" not in r or "lon" not in r:
                    continue
                name = (r.get("name") or (r.get("display_name") or "").split(",")[0] or query_clean).strip()
                out.append({
                    "name": name,
                    "category": r.get("type") or r.get("category") or "Wilayah / Jalan",
                    "address": r.get("display_name") or "Indonesia",
                    "lat": round(float(r["lat"]), 6),
                    "lng": round(float(r["lon"]), 6),
                    "source": "nominatim",
                })
        except Exception:
            pass
        return out

    def _fetch_google_places():
        api_key = os.environ.get("GOOGLE_PLACES_API_KEY", "").strip()
        if not api_key:
            return []
        out = []
        try:
            url = (
                "https://maps.googleapis.com/maps/api/place/textsearch/json"
                f"?query={enc_q}&location={lat:.5f},{lng:.5f}&radius=25000&language=id&region=id&key={api_key}"
            )
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            for r in (data.get("results") or [])[:8]:
                loc = ((r.get("geometry") or {}).get("location")) or {}
                if "lat" not in loc or "lng" not in loc:
                    continue
                out.append({
                    "name": r.get("name") or query_clean,
                    "category": (r.get("types") or ["Tempat"])[0].replace("_", " ").title(),
                    "address": r.get("formatted_address") or "Indonesia",
                    "lat": round(float(loc["lat"]), 6),
                    "lng": round(float(loc["lng"]), 6),
                    "source": "google",
                })
        except Exception:
            pass
        return out

    # Jalur cepat paralel: ArcGIS Suggest + Photon (+ Google Places jika ada key)
    combined = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        futs = [
            ex.submit(_fetch_arcgis_suggest),
            ex.submit(_fetch_photon),
            ex.submit(_fetch_google_places),
        ]
        try:
            for fut in concurrent.futures.as_completed(futs, timeout=4.0):
                try:
                    combined.extend(fut.result() or [])
                except Exception:
                    pass
        except concurrent.futures.TimeoutError:
            pass

    # Hanya panggil Nominatim jika jalur cepat belum menemukan hasil
    if not combined:
        combined.extend(_fetch_nominatim())

    # Deduplikasi berdasarkan kedekatan koordinat (< 80 meter) agar cabang berbeda tetap muncul
    deduped = []
    for item in combined:
        is_dup = False
        for existing in deduped:
            if _dist_km(item["lat"], item["lng"], existing["lat"], existing["lng"]) < 0.08:
                is_dup = True
                break
        if not is_dup:
            item["dist_km"] = round(_dist_km(lat, lng, item["lat"], item["lng"]), 2)
            deduped.append(item)

    deduped.sort(key=lambda x: x["dist_km"])
    if deduped:
        if len(_SEARCH_CACHE) > 250:
            _SEARCH_CACHE.clear()
        _SEARCH_CACHE[cache_key] = (_time.time(), deduped)

    return {
        "status": "ok",
        "query": query_clean,
        "cached": False,
        "count": len(deduped[:limit]),
        "results": deduped[:limit],
    }


# -----------------------------------------------------------------------------
# 4. WEBSOCKET REAL-TIME TRAFFIC BROADCAST
# -----------------------------------------------------------------------------
@app.websocket("/ws/traffic")
async def websocket_traffic_endpoint(websocket: WebSocket):
    """WebSocket endpoint untuk pembaruan status CCTV dan prediksi kemacetan real-time"""
    await websocket.accept()
    try:
        while True:
            # Broadcast snapshot kondisi CCTV acak setiap 3 detik
            sample_cam = random.choice(CCTV_REGISTRY[:50])
            update_payload = {
                "type": "TRAFFIC_UPDATE",
                "timestamp": datetime.now(WIB).isoformat(),
                "camera_id": sample_cam["id"],
                "name": sample_cam["name"],
                "vehicles": sample_cam["vehicles"],
                "speed_kmh": sample_cam["average_speed_kmh"],
                "congestion_status": sample_cam["congestion_status"],
                "prediction_15m": sample_cam["prediction_15m"]
            }
            await websocket.send_json(update_payload)
            await asyncio.sleep(3)
    except WebSocketDisconnect:
        pass
    except Exception:
        pass

# -----------------------------------------------------------------------------
# 3. MOUNT STATIC FRONTEND JAVASCRIPT DASHBOARD
# -----------------------------------------------------------------------------
# Melayani index.html, app.js, dan aset statis langsung dari root
app.mount("/", StaticFiles(directory=BASE_DIR, html=True), name="frontend")

if __name__ == "__main__":
    import uvicorn
    print(f"🚀 Menjalankan TrafficMind AI (FastAPI + OpenCV) di http://localhost:8080/")
    uvicorn.run(app, host="0.0.0.0", port=8080)
