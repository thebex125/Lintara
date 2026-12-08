"""
TrafficMind AI — Real-Time Continuous CCTV Logger
Menjalankan perekaman berkala dari kamera CCTV HLS (.m3u8) aktif menggunakan YOLO11 + OpenCV
ke dataset/traffic_prediction/real_cctv_dataset.csv, lalu melatih ulang Random Forest secara opsional.
"""

import time
import argparse
from collect_real_dataset import run_collection
from train_random_forest import run_training_experiment


def main():
    parser = argparse.ArgumentParser(description="Continuous Real CCTV Logger & Auto-Retrainer")
    parser.add_argument("--cameras", type=int, default=20, help="Jumlah kamera HLS aktif per siklus")
    parser.add_argument("--interval-min", type=float, default=5.0, help="Jeda antar siklus perekaman (menit)")
    parser.add_argument("--cycles", type=int, default=0, help="Jumlah siklus (0 = jalan terus sampai Ctrl+C)")
    parser.add_argument("--auto-retrain", action="store_true", help="Latih ulang Random Forest tiap 3 siklus")
    args = parser.parse_args()

    cycle = 0
    print(f"Memulai Continuous Real CCTV Logger (interval {args.interval_min} menit, {args.cameras} kamera)...")
    try:
        while args.cycles == 0 or cycle < args.cycles:
            cycle += 1
            print(f"\n--- Siklus Perekaman Riil #{cycle} ---")
            run_collection(rounds=1, max_cameras=args.cameras, interval_sec=0)

            if args.auto_retrain and cycle % 3 == 0:
                print("\nMenjalankan auto-retrain Random Forest pada dataset riil terbaru...")
                run_training_experiment()

            if args.cycles == 0 or cycle < args.cycles:
                time.sleep(max(1.0, args.interval_min * 60.0))
    except KeyboardInterrupt:
        print("\nLogger dihentikan oleh pengguna. Seluruh data riil telah aman tersimpan di CSV.")


if __name__ == "__main__":
    main()
