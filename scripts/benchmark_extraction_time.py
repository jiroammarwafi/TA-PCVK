"""
Benchmark Waktu Ekstraksi Fitur (A2) - Pemenuhan DoD Minggu 13.

Mengukur waktu komputasi ekstraksi fitur hybrid (SWT Haar Level-1 + PHOG 680-D)
per citra dan per tahap (SWT, Sobel Gradien, PHOG) pada dataset CK+ dan JAFFE.

Output:
- reports/a2-features/extraction_time.csv
- reports/a2-features/extraction_time.json
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
_A2_DIR = ROOT / "research" / "a2-feature-engineering"
if str(_A2_DIR) not in sys.path:
    sys.path.insert(0, str(_A2_DIR))

from features import (  # noqa: E402
    compute_gradients,
    extract_features,
    phog,
    swt_haar_level1,
)


def load_dataset(dataset_key: str) -> np.ndarray:
    """Muat array citra praproses uint8 (N, 128, 128)."""
    npz_path = ROOT / "data" / "a1-preprocessing" / f"{dataset_key}_preprocessed.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"File {npz_path} tidak ditemukan.")
    with np.load(npz_path, allow_pickle=True) as data:
        return data["X"]


def benchmark_dataset(
    X: np.ndarray,
    dataset_name: str,
    warmup: int = 10,
) -> Dict[str, Any]:
    """
    Ukur waktu ekstraksi per citra secara mendalam (tahap per tahap).
    """
    n_samples = len(X)
    print(f"\n[BENCHMARK] Dataset {dataset_name}: {n_samples} citra (128x128)")

    # 1. Warm-up JIT / CPU caching
    for i in range(min(warmup, n_samples)):
        _ = extract_features(X[i])

    t_swt_list: List[float] = []
    t_grad_list: List[float] = []
    t_phog_list: List[float] = []
    t_total_list: List[float] = []

    t_batch_start = time.perf_counter()

    for i in range(n_samples):
        img = X[i]

        t0 = time.perf_counter()
        subbands = swt_haar_level1(img)
        t1 = time.perf_counter()

        a1 = subbands["A1"]
        mag, ang = compute_gradients(a1)
        t2 = time.perf_counter()

        vec = phog(a1, L=3, K=8, norm="per_level")
        t3 = time.perf_counter()

        t_swt_list.append((t1 - t0) * 1000.0)      # ms
        t_grad_list.append((t2 - t1) * 1000.0)     # ms
        t_phog_list.append((t3 - t2) * 1000.0)     # ms
        t_total_list.append((t3 - t0) * 1000.0)    # ms

    t_batch_total = time.perf_counter() - t_batch_start
    throughput = n_samples / t_batch_total

    mean_total = float(np.mean(t_total_list))
    std_total = float(np.std(t_total_list))
    mean_swt = float(np.mean(t_swt_list))
    mean_grad = float(np.mean(t_grad_list))
    mean_phog = float(np.mean(t_phog_list))

    print(f"  Total Waktu Batch  : {t_batch_total:.2f} detik")
    print(f"  Throughput         : {throughput:.1f} citra/detik")
    print(f"  Rata-rata Total    : {mean_total:.3f} ± {std_total:.3f} ms / citra")
    print(f"    - SWT Haar L1    : {mean_swt:.3f} ms")
    print(f"    - Sobel Gradien  : {mean_grad:.3f} ms")
    print(f"    - PHOG L=3 K=8   : {mean_phog:.3f} ms")

    return {
        "dataset": dataset_name,
        "n_samples": n_samples,
        "mean_total_ms": round(mean_total, 3),
        "std_total_ms": round(std_total, 3),
        "mean_swt_ms": round(mean_swt, 3),
        "mean_grad_ms": round(mean_grad, 3),
        "mean_phog_ms": round(mean_phog, 3),
        "throughput_fps": round(throughput, 1),
        "total_batch_sec": round(t_batch_total, 3),
    }


def main() -> int:
    reports_dir = ROOT / "reports" / "a2-features"
    reports_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("  PENGUKURAN WAKTU EKSTRAKSI FITUR PER CITRA (DoD Minggu 13)")
    print("=" * 72)
    print(f"Processor : {platform.processor() or platform.machine()}")
    print(f"Python    : {sys.version.split()[0]} ({platform.system()} {platform.release()})")

    results = []
    for key, name in [("ck", "CK+"), ("jaffe", "JAFFE")]:
        X = load_dataset(key)
        res = benchmark_dataset(X, name)
        results.append(res)

    # Gabungan seluruh citra
    all_samples = sum(r["n_samples"] for r in results)
    all_time = sum(r["total_batch_sec"] for r in results)
    weighted_mean_ms = sum(r["mean_total_ms"] * r["n_samples"] for r in results) / all_samples
    overall_fps = all_samples / all_time

    results.append({
        "dataset": "Gabungan (CK+ & JAFFE)",
        "n_samples": all_samples,
        "mean_total_ms": round(weighted_mean_ms, 3),
        "std_total_ms": round(np.mean([r["std_total_ms"] for r in results[:2]]), 3),
        "mean_swt_ms": round(np.mean([r["mean_swt_ms"] for r in results[:2]]), 3),
        "mean_grad_ms": round(np.mean([r["mean_grad_ms"] for r in results[:2]]), 3),
        "mean_phog_ms": round(np.mean([r["mean_phog_ms"] for r in results[:2]]), 3),
        "throughput_fps": round(overall_fps, 1),
        "total_batch_sec": round(all_time, 3),
    })

    # Ekspor ke CSV
    df = pd.DataFrame(results)
    csv_path = reports_dir / "extraction_time.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n[SIMPAN] Tabel CSV : {csv_path}")

    # Ekspor ke JSON
    json_path = reports_dir / "extraction_time.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "environment": {
                    "python": sys.version.split()[0],
                    "os": f"{platform.system()} {platform.release()}",
                    "cpu": platform.processor() or platform.machine(),
                },
                "benchmarks": results,
            },
            f,
            indent=2,
        )
    print(f"[SIMPAN] Data JSON : {json_path}")

    # Tampilkan tabel ASCII ringkasan
    print("\n" + "=" * 72)
    print("  TABEL RESMI WAKTU EKSTRAKSI FITUR HYBRID (SWT + PHOG)")
    print("=" * 72)
    display_df = df[[
        "dataset",
        "n_samples",
        "mean_total_ms",
        "mean_swt_ms",
        "mean_phog_ms",
        "throughput_fps",
        "total_batch_sec",
    ]].rename(columns={
        "dataset": "Dataset",
        "n_samples": "N Citra",
        "mean_total_ms": "Total (ms/citra)",
        "mean_swt_ms": "SWT (ms)",
        "mean_phog_ms": "PHOG (ms)",
        "throughput_fps": "FPS",
        "total_batch_sec": "Waktu Batch (s)",
    })
    print(display_df.to_string(index=False))
    print("=" * 72)
    print("DoD Minggu 13 (Tabel Waktu Ekstraksi) terpenuhi.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
