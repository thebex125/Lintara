"""
TrafficMind AI — Random Forest Training on REAL Chronological CCTV Dataset
Sumber Data  : dataset/traffic_prediction/real_cctv_dataset.csv (100% rekaman YOLO11 + OpenCV)
Split        : Time-Based Split 80% Waktu Awal (training_data.csv) / 20% Waktu Akhir (testing_data.csv)
Evaluasi     : Accuracy, Precision, Recall, F1-Score, Confusion Matrix, & Feature Importances
"""

import os
import json
import pickle
from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, "dataset", "traffic_prediction")
REAL_CSV = os.path.join(DATASET_DIR, "real_cctv_dataset.csv")
FULL_CSV = os.path.join(DATASET_DIR, "traffic_prediction_dataset.csv")
TRAIN_CSV = os.path.join(DATASET_DIR, "training_data.csv")
TEST_CSV = os.path.join(DATASET_DIR, "testing_data.csv")
MODEL_EXPORT_BACKEND = os.path.join(BASE_DIR, "backend", "random_forest_traffic.pkl")
MODEL_EXPORT_MODELS = os.path.join(BASE_DIR, "models", "random_forest_traffic.pkl")
METRICS_EXPORT_PATH = os.path.join(BASE_DIR, "backend", "model_metrics.json")

WIB = timezone(timedelta(hours=7))

# Label Kategori Kemacetan
LABELS = ["Lancar", "Ramai", "Padat", "Macet"]
ALL_CLASSES = [0, 1, 2, 3]

# 14 Fitur Input Model (selaras dengan live inferensi YOLO11 + OpenCV di main.py)
FEATURES = [
    'hour', 'day_of_week', 'car_count', 'motorcycle_count', 'bus_count', 'truck_count',
    'average_speed', 'road_occupancy', 'vehicle_flow', 'queue_length',
    'speed_previous_5m', 'speed_previous_10m', 'speed_previous_15m', 'is_raining'
]


def prepare_real_splits() -> tuple:
    """Membaca real_cctv_dataset.csv dan memisahkan 80% train / 20% test secara kronologis."""
    if not os.path.exists(REAL_CSV) or os.path.getsize(REAL_CSV) == 0:
        raise FileNotFoundError(
            f"Dataset riil belum ditemukan di {REAL_CSV}. "
            "Jalankan backend/collect_real_dataset.py terlebih dahulu."
        )

    df = pd.read_csv(REAL_CSV)
    # Urutkan kronologis mutlak agar tidak ada kebocoran temporal
    df = df.sort_values(by=["timestamp", "camera_id"]).reset_index(drop=True)

    # Gunakan baris yang memiliki label masa depan riil (congestion_next_15m)
    labeled_df = df.dropna(subset=["congestion_next_15m"]).copy()
    if len(labeled_df) < 10:
        # Jika baru terekam 1 siklus (belum ada t+1), fallback sementara ke congestion_current
        labeled_df = df.dropna(subset=["congestion_current"]).copy()
        labeled_df["congestion_next_15m"] = labeled_df["congestion_current"]

    labeled_df["congestion_next_15m"] = labeled_df["congestion_next_15m"].astype(int)

    # Simpan salinan terstandarisasi ke full, train (80% awal), dan test (20% akhir)
    labeled_df.to_csv(FULL_CSV, index=False)

    split_idx = max(1, int(len(labeled_df) * 0.80))
    if split_idx >= len(labeled_df):
        split_idx = len(labeled_df) - 1

    train_df = labeled_df.iloc[:split_idx].copy()
    test_df = labeled_df.iloc[split_idx:].copy()

    train_df.to_csv(TRAIN_CSV, index=False)
    test_df.to_csv(TEST_CSV, index=False)
    return labeled_df, train_df, test_df


def run_training_experiment():
    print("=" * 75)
    print("TRAFFICMIND AI — RANDOM FOREST TRAINING (100% REAL LIVE CCTV DATASET)")
    print("=" * 75)

    full_df, train_df, test_df = prepare_real_splits()

    X_train = train_df[FEATURES].fillna(0)
    y_train = train_df['congestion_next_15m'].astype(int)

    X_test = test_df[FEATURES].fillna(0)
    y_test = test_df['congestion_next_15m'].astype(int)

    print(f"Sumber Dataset             : {REAL_CSV}")
    print(f"Total Observasi Riil Valid : {len(full_df)} baris ({full_df['camera_id'].nunique()} kamera unik)")
    print(f"Rentang Waktu Rekaman      : {full_df['timestamp'].min()} s.d. {full_df['timestamp'].max()}")
    print(f"Data Training (80% Awal)   : {X_train.shape[0]} baris")
    print(f"Data Testing  (20% Akhir)  : {X_test.shape[0]} baris")
    print(f"Jumlah Fitur Masukan       : {len(FEATURES)} fitur")

    # 1. Model Utama: Random Forest Classifier
    print("\n[1/3] Melatih Random Forest (150 Trees, Max Depth 10, Regularized)...")
    rf = RandomForestClassifier(
        n_estimators=150,
        max_depth=10,
        min_samples_split=4,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    )
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)
    acc_rf = float(accuracy_score(y_test, y_pred_rf))

    # 2. Model Pembanding: Gradient Boosting (hanya jika >= 2 kelas unik di training)
    acc_gb = None
    if y_train.nunique() >= 2:
        print("[2/3] Melatih Model Pembanding Gradient Boosting...")
        gb = GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.08,
            max_depth=5,
            random_state=42
        )
        gb.fit(X_train, y_train)
        y_pred_gb = gb.predict(X_test)
        acc_gb = float(accuracy_score(y_test, y_pred_gb))
    else:
        print("[2/3] Gradient Boosting dilewati sementara (kelas target training masih tunggal).")

    # 3. Laporan Evaluasi
    print("\n" + "=" * 75)
    print("HASIL EVALUASI TIME-BASED TEST SET (DATA CCTV RIIL)")
    print("=" * 75)
    print(f"Akurasi Random Forest (Model Utama)   : {acc_rf * 100:.2f}%")
    if acc_gb is not None:
        print(f"Akurasi Gradient Boosting (Pembanding): {acc_gb * 100:.2f}%")

    print("\n--- Classification Report (Random Forest) ---")
    print(classification_report(
        y_test, y_pred_rf,
        labels=ALL_CLASSES,
        target_names=LABELS,
        zero_division=0
    ))

    print("--- Confusion Matrix (Baris: Aktual, Kolom: Prediksi) ---")
    cm = confusion_matrix(y_test, y_pred_rf, labels=ALL_CLASSES)
    header = f"{'Aktual / Prediksi':<18} | " + " | ".join(f"{l:>8}" for l in LABELS)
    print(header)
    print("-" * len(header))
    for i, row in enumerate(cm):
        row_str = f"{LABELS[i]:<18} | " + " | ".join(f"{val:8d}" for val in row)
        print(row_str)

    print("\n--- Feature Importance Ranking ---")
    importances = rf.feature_importances_
    indices = np.argsort(importances)[::-1]
    top_features = []
    for i in range(len(FEATURES)):
        f_name = FEATURES[indices[i]]
        f_val = float(importances[indices[i]])
        bar = "#" * int(f_val * 40)
        print(f"  {i+1:02d}. {f_name:<20} : {f_val*100:5.2f}% {bar}")
        if i < 5:
            top_features.append(f"{f_name} ({f_val*100:.1f}%)")

    # 4. Simpan Model & Metadata Evaluasi
    os.makedirs(os.path.dirname(MODEL_EXPORT_MODELS), exist_ok=True)
    with open(MODEL_EXPORT_BACKEND, "wb") as f:
        pickle.dump(rf, f)
    with open(MODEL_EXPORT_MODELS, "wb") as f:
        pickle.dump(rf, f)

    metrics_payload = {
        "dataset_source": "100% Real Live CCTV (YOLO11 + OpenCV Frame Differencing)",
        "dataset_file": "dataset/traffic_prediction/real_cctv_dataset.csv",
        "trained_at": datetime.now(WIB).isoformat(),
        "total_rows": int(len(full_df)),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "unique_cameras": int(full_df["camera_id"].nunique()),
        "time_range": {
            "start": str(full_df["timestamp"].min()),
            "end": str(full_df["timestamp"].max())
        },
        "class_distribution": {
            LABELS[int(k)]: int(v)
            for k, v in full_df["congestion_next_15m"].value_counts().sort_index().items()
            if 0 <= int(k) < len(LABELS)
        },
        "rf_accuracy_pct": round(acc_rf * 100.0, 2),
        "gb_accuracy_pct": round(acc_gb * 100.0, 2) if acc_gb is not None else None,
        "top_features": top_features,
        "features_used": FEATURES
    }
    with open(METRICS_EXPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print("\nModel Random Forest (data riil) berhasil disimpan ke:")
    print(f"  - {MODEL_EXPORT_BACKEND}")
    print(f"  - {MODEL_EXPORT_MODELS}")
    print(f"  - {METRICS_EXPORT_PATH}")

    return metrics_payload


if __name__ == "__main__":
    run_training_experiment()
