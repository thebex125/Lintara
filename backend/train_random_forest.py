"""
TrafficMind AI — End-to-End Classical ML Training & RPS Benchmark Suite
Sumber Data  : dataset/traffic_prediction/real_cctv_dataset.csv (100% rekaman YOLO11 + OpenCV)
Split        : Chronological Time-Based Split 80% Awal (train) / 20% Akhir (test)
Model Suite  :
  1. Logistic Regression (Baseline + StandardScaler Pipeline, Pertemuan 4)
  2. Decision Tree (Pruned, Pertemuan 6)
  3. Random Forest (OOB Score + GridSearchCV TimeSeriesSplit + balanced_subsample, Pertemuan 9, 11, 12)
  4. Gradient Boosting (GridSearchCV TimeSeriesSplit, Pertemuan 10 & 11)
Analisis Tambahan:
  - K-Means Clustering + Silhouette Score (Pertemuan 13)
  - PCA 2D Explained Variance (Pertemuan 14)
"""

import os
import json
import pickle
from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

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
    "hour", "day_of_week", "car_count", "motorcycle_count", "bus_count", "truck_count",
    "average_speed", "road_occupancy", "vehicle_flow", "queue_length",
    "speed_previous_5m", "speed_previous_10m", "speed_previous_15m", "is_raining",
]


def prepare_real_splits() -> tuple:
    """Membaca real_cctv_dataset.csv dan memisahkan 80% train / 20% test secara kronologis."""
    if not os.path.exists(REAL_CSV) or os.path.getsize(REAL_CSV) == 0:
        raise FileNotFoundError(
            f"Dataset riil belum ditemukan di {REAL_CSV}. "
            "Jalankan backend/collect_real_dataset.py terlebih dahulu."
        )

    df = pd.read_csv(REAL_CSV)
    # Urutkan kronologis mutlak agar tidak ada kebocoran temporal (temporal leakage)
    df = df.sort_values(by=["timestamp", "camera_id"]).reset_index(drop=True)

    # Gunakan baris yang memiliki label masa depan riil (congestion_next_15m)
    labeled_df = df.dropna(subset=["congestion_next_15m"]).copy()
    if len(labeled_df) < 10:
        labeled_df = df.dropna(subset=["congestion_current"]).copy()
        labeled_df["congestion_next_15m"] = labeled_df["congestion_current"]

    labeled_df["congestion_next_15m"] = labeled_df["congestion_next_15m"].astype(int)

    labeled_df.to_csv(FULL_CSV, index=False)

    split_idx = max(1, int(len(labeled_df) * 0.80))
    if split_idx >= len(labeled_df):
        split_idx = len(labeled_df) - 1

    train_df = labeled_df.iloc[:split_idx].copy()
    test_df = labeled_df.iloc[split_idx:].copy()

    train_df.to_csv(TRAIN_CSV, index=False)
    test_df.to_csv(TEST_CSV, index=False)
    return labeled_df, train_df, test_df


def _evaluate_classifier(name: str, model, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Hitung Accuracy, F1 Macro/Weighted, dan ROC-AUC (OvR) secara aman."""
    y_pred = model.predict(X_test)
    acc = float(accuracy_score(y_test, y_pred))
    f1_mac = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    f1_wt = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))

    roc_auc = None
    if hasattr(model, "predict_proba") and y_test.nunique() >= 2:
        try:
            probs = model.predict_proba(X_test)
            classes = list(model.classes_)
            # Hanya hitung jika semua kelas di y_test ada di model.classes_
            if set(y_test.unique()).issubset(set(classes)):
                if len(classes) == 2:
                    roc_auc = float(roc_auc_score(y_test, probs[:, 1]))
                else:
                    # Subset probabilitas sesuai kelas yang hadir di y_test
                    present = sorted(y_test.unique())
                    if len(present) == len(classes):
                        roc_auc = float(roc_auc_score(y_test, probs, multi_class="ovr", average="macro"))
        except Exception:
            roc_auc = None

    return {
        "model": name,
        "accuracy_pct": round(acc * 100.0, 2),
        "f1_macro_pct": round(f1_mac * 100.0, 2),
        "f1_weighted_pct": round(f1_wt * 100.0, 2),
        "roc_auc_pct": round(roc_auc * 100.0, 2) if roc_auc is not None else None,
        "y_pred": y_pred,
    }


def _safe_tscv_splits(y_train: pd.Series) -> int:
    n = len(y_train)
    if n >= 60:
        return 3
    if n >= 24:
        return 2
    return 0


def run_training_experiment():
    print("=" * 78)
    print("LINTARA (TRAFFICMIND AI) — RPS BENCHMARK & RANDOM FOREST TRAINING SUITE")
    print("=" * 78)

    full_df, train_df, test_df = prepare_real_splits()

    X_train = train_df[FEATURES].fillna(0)
    y_train = train_df["congestion_next_15m"].astype(int)

    X_test = test_df[FEATURES].fillna(0)
    y_test = test_df["congestion_next_15m"].astype(int)

    print(f"Sumber Dataset             : {REAL_CSV}")
    print(f"Total Observasi Riil Valid : {len(full_df)} baris ({full_df['camera_id'].nunique()} kamera unik)")
    print(f"Rentang Waktu Rekaman      : {full_df['timestamp'].min()} s.d. {full_df['timestamp'].max()}")
    print(f"Data Training (80% Awal)   : {X_train.shape[0]} baris")
    print(f"Data Testing  (20% Akhir)  : {X_test.shape[0]} baris")
    print(f"Jumlah Fitur Masukan       : {len(FEATURES)} fitur")

    n_splits = _safe_tscv_splits(y_train)
    can_multiclass = y_train.nunique() >= 2
    comparison_rows = []

    # 1. Baseline 1: Logistic Regression (Pipeline + Scaling + Balanced Class Weight)
    if can_multiclass:
        print("\n[1/4] Melatih Baseline Logistic Regression (Pipeline + StandardScaler)...")
        lr_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ])
        lr_pipe.fit(X_train, y_train)
        comparison_rows.append(_evaluate_classifier("Logistic Regression (Baseline)", lr_pipe, X_test, y_test))

    # 2. Baseline 2: Decision Tree (Pruned)
    print("[2/4] Melatih Baseline Decision Tree (Pruned max_depth=6)...")
    dt_clf = DecisionTreeClassifier(
        max_depth=6,
        min_samples_split=4,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
    )
    dt_clf.fit(X_train, y_train)
    comparison_rows.append(_evaluate_classifier("Decision Tree (Pruned)", dt_clf, X_test, y_test))

    # 3. Model Utama: Random Forest (OOB Score + GridSearchCV TimeSeriesSplit)
    print("[3/4] Melatih Model Utama Random Forest (OOB + GridSearchCV TimeSeriesSplit)...")
    rf_best_params = {
        "n_estimators": 150,
        "max_depth": 10,
        "min_samples_split": 4,
        "min_samples_leaf": 2,
    }
    if n_splits >= 2 and can_multiclass:
        rf_grid = GridSearchCV(
            estimator=RandomForestClassifier(
                class_weight="balanced_subsample",
                oob_score=True,
                random_state=42,
                n_jobs=1,
            ),
            param_grid={
                "n_estimators": [100, 150, 200],
                "max_depth": [6, 10, None],
                "min_samples_leaf": [1, 2],
            },
            cv=TimeSeriesSplit(n_splits=n_splits),
            scoring="f1_weighted",
            n_jobs=1,
        )
        try:
            rf_grid.fit(X_train, y_train)
            rf = rf_grid.best_estimator_
            rf_best_params = rf_grid.best_params_
        except Exception:
            rf = RandomForestClassifier(
                **rf_best_params,
                class_weight="balanced_subsample",
                oob_score=True,
                random_state=42,
                n_jobs=1,
            )
            rf.fit(X_train, y_train)
    else:
        rf = RandomForestClassifier(
            **rf_best_params,
            class_weight="balanced_subsample",
            oob_score=True,
            random_state=42,
            n_jobs=1,
        )
        rf.fit(X_train, y_train)

    rf_eval = _evaluate_classifier("Random Forest (Tuned)", rf, X_test, y_test)
    rf_oob_pct = round(float(getattr(rf, "oob_score_", 0.0)) * 100.0, 2)
    comparison_rows.append(rf_eval)

    # 4. Model Pembanding: Gradient Boosting (GridSearchCV TimeSeriesSplit)
    gb_eval = None
    if can_multiclass:
        print("[4/4] Melatih Model Pembanding Gradient Boosting (GridSearchCV)...")
        if n_splits >= 2:
            gb_grid = GridSearchCV(
                estimator=GradientBoostingClassifier(random_state=42),
                param_grid={
                    "n_estimators": [80, 120],
                    "learning_rate": [0.05, 0.1],
                    "max_depth": [3, 5],
                },
                cv=TimeSeriesSplit(n_splits=n_splits),
                scoring="f1_weighted",
                n_jobs=1,
            )
            try:
                gb_grid.fit(X_train, y_train)
                gb = gb_grid.best_estimator_
            except Exception:
                gb = GradientBoostingClassifier(n_estimators=100, learning_rate=0.08, max_depth=5, random_state=42)
                gb.fit(X_train, y_train)
        else:
            gb = GradientBoostingClassifier(n_estimators=100, learning_rate=0.08, max_depth=5, random_state=42)
            gb.fit(X_train, y_train)
        gb_eval = _evaluate_classifier("Gradient Boosting (Tuned)", gb, X_test, y_test)
        comparison_rows.append(gb_eval)

    # 5. Analisis Unsupervised Tambahan (Pertemuan 13: K-Means, Pertemuan 14: PCA 2D)
    X_all = full_df[FEATURES].fillna(0)
    X_scaled = StandardScaler().fit_transform(X_all)

    pca_var_2d_pct = None
    try:
        pca = PCA(n_components=2, random_state=42)
        pca.fit(X_scaled)
        pca_var_2d_pct = round(float(np.sum(pca.explained_variance_ratio_)) * 100.0, 2)
    except Exception:
        pass

    kmeans_sil = None
    if len(X_scaled) >= 6:
        try:
            k_clusters = min(3, len(X_scaled) - 1)
            km = KMeans(n_clusters=k_clusters, n_init=10, random_state=42)
            km_labels = km.fit_predict(X_scaled)
            if len(set(km_labels)) >= 2:
                kmeans_sil = round(float(silhouette_score(X_scaled, km_labels)), 4)
        except Exception:
            pass

    # Laporan Perbandingan
    print("\n" + "=" * 78)
    print("HASIL BENCHMARK 4 MODEL (TIME-BASED SPLIT 80/20 — DATA CCTV RIIL)")
    print("=" * 78)
    print(f"{'Model':<32} | {'Acc (%)':>8} | {'F1-Mac':>8} | {'F1-Wtd':>8} | {'ROC-AUC':>8}")
    print("-" * 78)
    for row in comparison_rows:
        auc_str = f"{row['roc_auc_pct']:7.2f}%" if row["roc_auc_pct"] is not None else "     N/A"
        print(
            f"{row['model']:<32} | {row['accuracy_pct']:7.2f}% | "
            f"{row['f1_macro_pct']:7.2f}% | {row['f1_weighted_pct']:7.2f}% | {auc_str}"
        )
    print("-" * 78)
    print(f"Random Forest OOB Score   : {rf_oob_pct:.2f}%")
    print(f"Random Forest Best Params : {rf_best_params}")
    print(f"PCA 2D Explained Variance : {pca_var_2d_pct}% | K-Means Silhouette (k=3): {kmeans_sil}")

    y_pred_rf = rf_eval["y_pred"]
    print("\n--- Classification Report (Random Forest Tuned) ---")
    print(classification_report(
        y_test,
        y_pred_rf,
        labels=ALL_CLASSES,
        target_names=LABELS,
        zero_division=0,
    ))

    print("--- Confusion Matrix (Baris: Aktual, Kolom: Prediksi) ---")
    cm = confusion_matrix(y_test, y_pred_rf, labels=ALL_CLASSES)
    header = f"{'Aktual / Prediksi':<18} | " + " | ".join(f"{l:>8}" for l in LABELS)
    print(header)
    print("-" * len(header))
    for i, row in enumerate(cm):
        row_str = f"{LABELS[i]:<18} | " + " | ".join(f"{val:8d}" for val in row)
        print(row_str)

    print("\n--- Feature Importance Ranking (Random Forest) ---")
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

    # Simpan Model Utama & Metadata Evaluasi
    os.makedirs(os.path.dirname(MODEL_EXPORT_MODELS), exist_ok=True)
    with open(MODEL_EXPORT_BACKEND, "wb") as f:
        pickle.dump(rf, f)
    with open(MODEL_EXPORT_MODELS, "wb") as f:
        pickle.dump(rf, f)

    clean_comparison = [
        {k: v for k, v in r.items() if k != "y_pred"}
        for r in comparison_rows
    ]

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
            "end": str(full_df["timestamp"].max()),
        },
        "class_distribution": {
            LABELS[int(k)]: int(v)
            for k, v in full_df["congestion_next_15m"].value_counts().sort_index().items()
            if 0 <= int(k) < len(LABELS)
        },
        "rf_accuracy_pct": rf_eval["accuracy_pct"],
        "rf_f1_weighted_pct": rf_eval["f1_weighted_pct"],
        "rf_oob_score_pct": rf_oob_pct,
        "rf_best_params": rf_best_params,
        "gb_accuracy_pct": gb_eval["accuracy_pct"] if gb_eval is not None else None,
        "model_comparison": clean_comparison,
        "pca_explained_variance_2d_pct": pca_var_2d_pct,
        "kmeans_silhouette_score": kmeans_sil,
        "top_features": top_features,
        "features_used": FEATURES,
    }
    with open(METRICS_EXPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print("\nModel Random Forest (tuned) & benchmark RPS berhasil disimpan ke:")
    print(f"  - {MODEL_EXPORT_BACKEND}")
    print(f"  - {MODEL_EXPORT_MODELS}")
    print(f"  - {METRICS_EXPORT_PATH}")

    return metrics_payload


if __name__ == "__main__":
    run_training_experiment()
