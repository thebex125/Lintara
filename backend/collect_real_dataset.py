"""
TrafficMind AI — Real-Time CCTV Dataset Collector (100% Data Riil dari Live HLS CCTV)
Mengambil frame langsung dari kamera CCTV publik (.m3u8) menggunakan OpenCV + YOLO11 Nano,
menghitung metrik fisik lalu lintas (PCU MKJI, Road Occupancy, Motion Ratio, Queue Length),
menyimpan ke dataset/traffic_prediction/real_cctv_dataset.csv, dan menyusun label deret waktu nyata.
"""

import os
import sys
import time
import json
import argparse
import urllib.request
from datetime import datetime, timezone, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
REGISTRY_PATH = os.path.join(BASE_DIR, "all_cctv_registry.json")
DATASET_DIR = os.path.join(BASE_DIR, "dataset", "traffic_prediction")
REAL_DATASET_CSV = os.path.join(DATASET_DIR, "real_cctv_dataset.csv")
MODEL_PATH = os.path.join(BACKEND_DIR, "yolo11n.pt")

WIB = timezone(timedelta(hours=7))

CSV_COLUMNS = [
    "camera_id", "camera_name", "road_segment_id", "timestamp",
    "hour", "day_of_week",
    "car_count", "motorcycle_count", "bus_count", "truck_count",
    "vehicle_flow", "average_speed", "road_occupancy", "queue_length",
    "moving_ratio", "pcu_volume",
    "speed_previous_5m", "speed_previous_10m", "speed_previous_15m",
    "is_raining", "congestion_current", "congestion_next_15m"
]


def fetch_real_rain_flag(lat: float, lon: float, weather_cache: dict) -> int:
    """Ambil status hujan aktual dari Open-Meteo (gratis tanpa API key), cache 15 menit per grid 0.1 derajat."""
    if not lat or not lon:
        return 0
    key = (round(float(lat), 1), round(float(lon), 1))
    now = time.time()
    cached = weather_cache.get(key)
    if cached and (now - cached[0] < 900):
        return cached[1]
    try:
        url = (
            f"https://api.open-meteo.com/v1/forecast?"
            f"latitude={key[0]}&longitude={key[1]}&current=rain,precipitation"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "TrafficMindAI/1.0"})
        with urllib.request.urlopen(req, timeout=2.5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            cur = data.get("current", {})
            is_rain = 1 if (float(cur.get("rain", 0) or 0) > 0.1 or float(cur.get("precipitation", 0) or 0) > 0.1) else 0
            weather_cache[key] = (now, is_rain)
            return is_rain
    except Exception:
        weather_cache[key] = (now, 0)
        return 0


def compute_real_traffic_metrics(
    counts: dict,
    occupancy_pct: float,
    moving_ratio: float,
    is_tol: bool,
    box_y_span_ratio: float
) -> dict:
    """
    Menghitung parameter fisik lalu lintas secara deterministik dari hasil deteksi visual YOLO11 & OpenCV:
    - PCU (Standar MKJI)
    - Estimasi kecepatan (km/jam) dari moving_ratio & saturasi okupansi
    - Panjang antrean visual (meter) & debit aliran (vehicle_flow)
    - Label kondisi saat ini (0: Lancar, 1: Ramai, 2: Padat, 3: Macet)
    """
    cars = counts["mobil"]
    motos = counts["motor"]
    buses = counts["bus"]
    trucks = counts["truk"]

    pcu = round(cars * 1.0 + motos * 0.25 + buses * 1.8 + trucks * 2.0, 2)
    four_wheelers = cars + buses + trucks
    total_vehicles = cars + motos + buses + trucks

    free_flow = 80.0 if is_tol else 48.0
    is_stopped = moving_ratio < 0.015
    is_crawling = 0.015 <= moving_ratio < 0.035

    # Estimasi kecepatan deterministik berdasarkan gerak piksel aktual + beban PCU + okupansi
    motion_factor = float(np.clip(moving_ratio / 0.06, 0.15, 1.0))
    occ_penalty = occupancy_pct * (0.55 if is_tol else 0.48)
    pcu_penalty = pcu * (0.75 if is_tol else 1.1)

    if total_vehicles == 0:
        speed = free_flow
    else:
        raw_speed = free_flow * (0.45 + 0.55 * motion_factor) - occ_penalty * 0.45 - pcu_penalty * 0.35
        if is_stopped and (four_wheelers >= 10 or pcu >= 14.0):
            raw_speed = min(raw_speed, 12.0)
        elif is_crawling and (four_wheelers >= 7 or pcu >= 10.0):
            raw_speed = min(raw_speed, 22.0)
        speed = float(np.clip(raw_speed, 6.0, free_flow))

    # Estimasi debit lalu lintas (kendaraan melintas per menit)
    vehicle_flow = int(round(total_vehicles * (speed / 25.0)))

    # Estimasi panjang antrean visual (meter) berbasis sebaran vertikal bounding box saat lambat
    if speed < 24.0 and total_vehicles >= 3:
        queue_length = round(float(np.clip(box_y_span_ratio * 180.0 + pcu * 3.5, 12.0, 300.0)), 1)
    elif total_vehicles >= 5:
        queue_length = round(float(np.clip(pcu * 1.8, 4.0, 45.0)), 1)
    else:
        queue_length = 0.0

    # Klasifikasi 4 kelas (0=Lancar, 1=Ramai, 2=Padat, 3=Macet) berbasis aturan MKJI + gerak piksel
    if is_tol:
        if (four_wheelers >= 18 or pcu >= 24.0) and is_stopped:
            congestion_cls = 3
        elif (four_wheelers >= 12 or pcu >= 16.0 or occupancy_pct >= 32.0) and (is_stopped or is_crawling):
            congestion_cls = 2
        elif pcu >= 6.0 or four_wheelers >= 4 or occupancy_pct >= 14.0:
            congestion_cls = 1
        else:
            congestion_cls = 0
    else:
        if (four_wheelers >= 11 or pcu >= 15.0 or occupancy_pct >= 38.0) and is_stopped:
            congestion_cls = 3
        elif (four_wheelers >= 8 or pcu >= 10.5 or occupancy_pct >= 24.0) and (is_stopped or is_crawling or speed <= 22.0):
            congestion_cls = 2
        elif pcu >= 3.5 or four_wheelers >= 3 or occupancy_pct >= 10.0 or total_vehicles >= 6:
            congestion_cls = 1
        else:
            congestion_cls = 0

    return {
        "pcu_volume": pcu,
        "average_speed": round(speed, 1),
        "vehicle_flow": vehicle_flow,
        "queue_length": queue_length,
        "congestion_current": congestion_cls
    }


DEAD_DOMAINS = {
    "cctv.balitower.co.id:80", "jmlive.jasamarga.com", "cctv.jogjaprov.go.id",
    "cctv.banjarkab.go.id", "cctv.waskitabumiwira.com", "stream.bsdtol.com",
    "makassar.cctv.nusantarainfrastructure.com", "cctv.wikaserangpanimbang.com",
    "www.tjt-info.co.id", "paspro-streaming.co.id", "ithka.my.id:2017",
    "cctv.nusantarainfrastructure.com", "cctvbakter.my.id:2017",
    "pelindung.bandung.go.id", "cijagolive.app-intracs.co.id:5443",
    "cctvastra.lintasmarga.com", "cctv-wst.app-intracs.co.id:5443",
    "cctv.cctvdesari.online",
}


def quick_http_m3u8_check(stream_url: str, timeout: float = 1.8) -> bool:
    """Cek cepat apakah playlist .m3u8 merespons HTTP 200 dengan header #EXTM3U."""
    if not stream_url or "//" not in stream_url:
        return False
    dom = stream_url.split("//")[1].split("/")[0]
    if dom in DEAD_DOMAINS:
        return False
    try:
        req = urllib.request.Request(stream_url, headers={"User-Agent": "TrafficMindAI/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return False
            body = resp.read(512).decode("utf-8", errors="ignore")
            return "#EXTM3U" in body
    except Exception:
        return False


def capture_two_frames(stream_url: str, timeout_ms: int = 3000):
    """Membaca 2 frame aktual berurutan dari stream HLS CCTV untuk deteksi objek & gerak."""
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
        f"timeout;{timeout_ms * 1000}|rw_timeout;{timeout_ms * 1000}|stimeout;{timeout_ms * 1000}"
    )
    cap = None
    try:
        cap = cv2.VideoCapture()
        cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, timeout_ms)
        cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, timeout_ms)
        if not cap.open(stream_url, cv2.CAP_FFMPEG):
            return None, None
        ret1, f1 = cap.read()
        if not ret1 or f1 is None:
            return None, None
        # Baca beberapa frame agar ada jeda gerak nyata (~0.25-0.4 detik)
        f2 = None
        for _ in range(4):
            ret_next, frame_next = cap.read()
            if ret_next and frame_next is not None:
                f2 = frame_next
            time.sleep(0.04)
        if f2 is None:
            f2 = f1
        return cv2.resize(f1, (480, 270)), cv2.resize(f2, (480, 270))
    except Exception:
        return None, None
    finally:
        if cap is not None:
            cap.release()


def probe_working_hls_cameras(registry: list, max_cameras: int = 50, max_candidates: int = 260) -> tuple:
    """
    Memilih kamera HLS (.m3u8) lintas wilayah/instansi yang benar-benar aktif mengirim frame video.
    Mengembalikan (working_cams, initial_captures) agar frame yang sudah terambil langsung dipakai di Siklus 1.
    """
    hls_cams = [
        c for c in registry
        if ".m3u8" in str(c.get("live_stream", ""))
        and "//" in str(c.get("live_stream", ""))
        and str(c.get("live_stream", "")).split("//")[1].split("/")[0] not in DEAD_DOMAINS
    ]

    # Ambil kandidat tersebar merata & acak ringan agar tiap sesi menemukan variasi lokasi baru
    import random as _rnd
    step = max(1, len(hls_cams) // max_candidates)
    offset = _rnd.randint(0, max(0, step - 1))
    candidates = hls_cams[offset::step][:max_candidates]
    _rnd.shuffle(candidates)

    # Tahap 1: Filter cepat HTTP .m3u8 secara paralel
    http_ok = []
    with ThreadPoolExecutor(max_workers=32) as pool:
        futs = {pool.submit(quick_http_m3u8_check, c["live_stream"], 2.0): c for c in candidates}
        for fut in as_completed(futs):
            if fut.result():
                http_ok.append(futs[fut])

    if not http_ok:
        return [], []

    # Tahap 2: Verifikasi baca frame OpenCV secara paralel & simpan hasil tangkapan awal
    working = []
    initial_captures = []
    test_pool_cams = http_ok[:max(max_cameras * 2, 80)]
    pool = ThreadPoolExecutor(max_workers=14)
    try:
        futs = {pool.submit(capture_two_frames, c["live_stream"], 2800): c for c in test_pool_cams}
        for fut in as_completed(futs, timeout=35):
            try:
                f1, f2 = fut.result(timeout=1)
                if f1 is not None and f2 is not None:
                    cam = futs[fut]
                    working.append(cam)
                    initial_captures.append((cam, f1, f2))
                    if len(working) >= max_cameras:
                        break
            except Exception:
                continue
    except Exception:
        pass
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    return working[:max_cameras], initial_captures[:max_cameras]


def analyze_frames_with_yolo(yolo_model, f1, f2, cam: dict, weather_cache: dict, history_df: pd.DataFrame = None) -> dict:
    """Menjalankan inferensi YOLO11 + cv2.absdiff pada 2 frame CCTV aktual dan mengembalikan 1 baris dataset."""
    h, w = 270, 480
    g1 = cv2.cvtColor(f1, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(f2, cv2.COLOR_BGR2GRAY)
    diff = cv2.absdiff(g1, g2)
    _, thresh = cv2.threshold(diff, 18, 255, cv2.THRESH_BINARY)
    moving_ratio = round(float(np.count_nonzero(thresh)) / (w * h), 5)

    res = yolo_model.predict(f2, conf=0.28, iou=0.45, imgsz=480, classes=[1, 2, 3, 5, 7], verbose=False)
    counts = {"mobil": 0, "motor": 0, "bus": 0, "truk": 0}
    total_area = 0
    y_min_box, y_max_box = h, 0

    raw_dets = []
    for r in res:
        for b in r.boxes:
            cls = int(b.cls[0])
            conf = float(b.conf[0])
            x1, y1, x2, y2 = map(int, b.xyxy[0])
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            bw = max(1, x2 - x1)
            bh = max(1, y2 - y1)
            if bw < 8 or bh < 8 or (bw * bh) > (w * h * 0.35):
                continue

            is_slender_bike = (bw <= 26 and bh >= bw * 1.15)
            if cls == 1:
                cls = 3
            elif cls == 3 and not is_slender_bike and bw > 34 and bh > 30:
                cls = 2
            elif (cls == 2 or cls == 7) and is_slender_bike:
                cls = 3

            # Class-specific confidence threshold (tekan false positive warung/tenda pada Bus/Truk)
            if cls in (5, 7) and conf < 0.48:
                continue
            if cls == 2 and conf < 0.35:
                continue
            if cls == 3 and conf < 0.28:
                continue

            raw_dets.append((conf, cls, x1, y1, x2, y2))

    # Cross-class NMS agar 1 kendaraan tidak dihitung ganda
    raw_dets.sort(key=lambda d: d[0], reverse=True)
    kept_dets = []
    for det in raw_dets:
        _, _, ax1, ay1, ax2, ay2 = det
        dup = False
        for _, _, bx1, by1, bx2, by2 in kept_dets:
            ix1, iy1 = max(ax1, bx1), max(ay1, by1)
            ix2, iy2 = min(ax2, bx2), min(ay2, by2)
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            if inter > 0:
                ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
                if float(inter) / float(max(1, ua)) > 0.45:
                    dup = True
                    break
        if not dup:
            kept_dets.append(det)

    for conf, cls, x1, y1, x2, y2 in kept_dets:
        bw = max(1, x2 - x1)
        bh = max(1, y2 - y1)
        total_area += bw * bh
        y_min_box = min(y_min_box, y1)
        y_max_box = max(y_max_box, y2)

        if cls == 2:
            counts["mobil"] += 1
        elif cls == 3:
            counts["motor"] += 1
        elif cls == 5:
            counts["bus"] += 1
        elif cls == 7:
            counts["truk"] += 1
        else:
            counts["mobil"] += 1

    occupancy_pct = round(min(95.0, (float(total_area) / (w * h)) * 100.0), 2)
    box_y_span_ratio = float(max(0, y_max_box - y_min_box)) / h if y_max_box > y_min_box else 0.0
    is_tol = "tol" in str(cam.get("name", "")).lower() or "bpjt" in str(cam.get("agency", "")).lower()

    metrics = compute_real_traffic_metrics(
        counts=counts,
        occupancy_pct=occupancy_pct,
        moving_ratio=moving_ratio,
        is_tol=is_tol,
        box_y_span_ratio=box_y_span_ratio
    )

    now = datetime.now(WIB)
    cam_id_str = f"CAM-{int(cam['id']):04d}"
    road_id_str = str(cam.get("road_segment_id") or f"ROAD-CAM-{int(cam['id']):04d}")
    cur_speed = metrics["average_speed"]

    # Ambil kecepatan historis (lag features) aktual dari observasi kamera yang sama sebelumnya
    spd_5m = cur_speed
    spd_10m = cur_speed
    spd_15m = cur_speed
    if history_df is not None and not history_df.empty:
        cam_hist = history_df[history_df["camera_id"] == cam_id_str]
        if not cam_hist.empty:
            hist_speeds = cam_hist["average_speed"].tolist()
            spd_5m = float(hist_speeds[-1])
            spd_10m = float(hist_speeds[-2]) if len(hist_speeds) >= 2 else spd_5m
            spd_15m = float(hist_speeds[-3]) if len(hist_speeds) >= 3 else spd_10m

    is_raining = fetch_real_rain_flag(cam.get("lat"), cam.get("lon"), weather_cache)

    return {
        "camera_id": cam_id_str,
        "camera_name": str(cam.get("name", cam_id_str)),
        "road_segment_id": road_id_str,
        "timestamp": now.strftime("%Y-%m-%d %H:%M:%S"),
        "hour": now.hour,
        "day_of_week": now.weekday(),
        "car_count": counts["mobil"],
        "motorcycle_count": counts["motor"],
        "bus_count": counts["bus"],
        "truck_count": counts["truk"],
        "vehicle_flow": metrics["vehicle_flow"],
        "average_speed": cur_speed,
        "road_occupancy": occupancy_pct,
        "queue_length": metrics["queue_length"],
        "moving_ratio": moving_ratio,
        "pcu_volume": metrics["pcu_volume"],
        "speed_previous_5m": round(spd_5m, 1),
        "speed_previous_10m": round(spd_10m, 1),
        "speed_previous_15m": round(spd_15m, 1),
        "is_raining": is_raining,
        "congestion_current": metrics["congestion_current"],
        "congestion_next_15m": np.nan
    }


def backfill_future_targets(df: pd.DataFrame) -> pd.DataFrame:
    """
    Mengisi kolom target congestion_next_15m berdasarkan observasi riil berikutnya dari kamera yang sama.
    - Jika ada observasi riil >= 10 menit sesudahnya pada kamera yang sama, pakai status observasi terdekat ke +15 menit.
    - Jika kamera baru punya beberapa observasi berurutan (interval pendek), pakai observasi berikutnya (shift -1)
      sebagai target prediksi jangka pendek nyata agar dataset langsung bisa dipakai training tanpa label palsu.
    """
    if df.empty:
        return df

    df = df.copy()
    df["_ts"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.sort_values(by=["camera_id", "_ts"]).reset_index(drop=True)

    next_targets = []
    for cam_id, grp in df.groupby("camera_id", sort=False):
        times = grp["_ts"].tolist()
        conds = grp["congestion_current"].tolist()
        n = len(grp)
        for i in range(n):
            target_val = np.nan
            t0 = times[i]
            # Cari observasi nyata 10..25 menit ke depan
            best_diff = float("inf")
            for j in range(i + 1, n):
                dt_min = (times[j] - t0).total_seconds() / 60.0
                if 10.0 <= dt_min <= 25.0:
                    diff15 = abs(dt_min - 15.0)
                    if diff15 < best_diff:
                        best_diff = diff15
                        target_val = conds[j]
            # Fallback ke observasi riil berikutnya jika interval perekaman masih < 10 menit
            if pd.isna(target_val) and (i + 1) < n:
                target_val = conds[i + 1]
            next_targets.append((grp.index[i], target_val))

    for idx, val in next_targets:
        df.at[idx, "congestion_next_15m"] = val

    df = df.drop(columns=["_ts"]).sort_values(by=["timestamp", "camera_id"]).reset_index(drop=True)
    return df


def append_rows_to_real_dataset(new_rows: list) -> pd.DataFrame:
    """Menambahkan baris observasi riil ke real_cctv_dataset.csv dan memperbarui target kronologis."""
    os.makedirs(DATASET_DIR, exist_ok=True)
    new_df = pd.DataFrame(new_rows, columns=CSV_COLUMNS)

    if os.path.exists(REAL_DATASET_CSV) and os.path.getsize(REAL_DATASET_CSV) > 0:
        existing_df = pd.read_csv(REAL_DATASET_CSV)
        combined = pd.concat([existing_df, new_df], ignore_index=True)
    else:
        combined = new_df

    combined = backfill_future_targets(combined)
    combined.to_csv(REAL_DATASET_CSV, index=False)
    return combined


def run_collection(rounds: int = 6, max_cameras: int = 55, interval_sec: int = 5, max_candidates: int = 260):
    os.environ["OPENCV_LOG_LEVEL"] = "SILENT"
    try:
        cv2.setLogLevel(0)
    except Exception:
        pass
    print("=" * 72)
    print("TrafficMind AI — Perekaman Dataset Riil dari Live CCTV (YOLO11 + OpenCV)")
    print("=" * 72)

    if not os.path.exists(REGISTRY_PATH):
        raise FileNotFoundError(f"Registry tidak ditemukan: {REGISTRY_PATH}")

    with open(REGISTRY_PATH, "r", encoding="utf-8") as f:
        registry = json.load(f)

    print(f"[1/3] Memuat model YOLO11 ({MODEL_PATH})...")
    yolo_model = YOLO(MODEL_PATH)

    print(f"[2/3] Memverifikasi stream CCTV HLS (.m3u8) aktif (target {max_cameras} kamera dari {max_candidates} kandidat)...")
    active_cams, initial_captures = probe_working_hls_cameras(
        registry, max_cameras=max_cameras, max_candidates=max_candidates
    )
    print(f"      Terverifikasi {len(active_cams)} kamera CCTV HLS live siap direkam.")
    if not active_cams:
        print("Gagal menemukan kamera HLS yang merespons saat ini.")
        sys.exit(1)

    weather_cache = {}
    history_df = pd.read_csv(REAL_DATASET_CSV) if os.path.exists(REAL_DATASET_CSV) and os.path.getsize(REAL_DATASET_CSV) > 0 else pd.DataFrame(columns=CSV_COLUMNS)

    print(f"[3/3] Memulai perekaman {rounds} siklus (interval {interval_sec} detik)...")
    for r_idx in range(1, rounds + 1):
        round_rows = []
        t0 = time.time()

        if r_idx == 1 and initial_captures:
            captured = initial_captures
            initial_captures = []
        else:
            captured = []
            pool = ThreadPoolExecutor(max_workers=16)
            try:
                fut_map = {pool.submit(capture_two_frames, c["live_stream"], 2200): c for c in active_cams}
                for fut in as_completed(fut_map, timeout=16):
                    try:
                        cam = fut_map[fut]
                        f1, f2 = fut.result(timeout=1)
                        if f1 is not None and f2 is not None:
                            captured.append((cam, f1, f2))
                    except Exception:
                        continue
            except Exception:
                pass
            finally:
                pool.shutdown(wait=False, cancel_futures=True)
            # Pertahankan kamera yang stabil merespons cepat untuk siklus berikutnya
            if r_idx == 2 and len(captured) >= 6:
                active_cams = [c for c, _, _ in captured]

        for cam, f1, f2 in captured:
            row = analyze_frames_with_yolo(yolo_model, f1, f2, cam, weather_cache, history_df=history_df)
            round_rows.append(row)

        if round_rows:
            history_df = append_rows_to_real_dataset(round_rows)
            labeled_cnt = int(history_df["congestion_next_15m"].notna().sum())
            dist = history_df["congestion_current"].value_counts().sort_index().to_dict()
            print(
                f"  Siklus {r_idx}/{rounds}: +{len(round_rows)} rekaman riil "
                f"({time.time()-t0:.1f}s) | Total: {len(history_df)} baris "
                f"(terlabel: {labeled_cnt}, {history_df['camera_id'].nunique()} kamera) | Kelas: {dist}"
            )

        if r_idx < rounds and interval_sec > 0:
            time.sleep(interval_sec)

    print(f"\nSelesai! Dataset riil tersimpan di: {REAL_DATASET_CSV}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Kolektor Dataset Riil TrafficMind AI dari Live CCTV")
    parser.add_argument("--rounds", type=int, default=6, help="Jumlah siklus perekaman")
    parser.add_argument("--cameras", type=int, default=55, help="Jumlah maksimal kamera HLS aktif per siklus")
    parser.add_argument("--interval", type=int, default=5, help="Jeda antar siklus (detik)")
    parser.add_argument("--max-candidates", type=int, default=260, help="Jumlah kandidat kamera HLS yang dipindai")
    args = parser.parse_args()
    run_collection(
        rounds=args.rounds,
        max_cameras=args.cameras,
        interval_sec=args.interval,
        max_candidates=args.max_candidates
    )
    sys.stdout.flush()
    os._exit(0)
