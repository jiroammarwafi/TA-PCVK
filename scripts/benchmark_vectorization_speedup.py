"""
Benchmark Komparasi Vektorisasi Ekstraksi Fitur (A2 M14).

Mengukur dan mendokumentasikan peningkatan kecepatan (speedup) sebelum vs
sesudah penerapan vektorisasi pada tahap pembentukan piramida PHOG.

Output:
- reports/a2-features/vectorization_speedup.csv
- reports/a2-features/vectorization_speedup.json
"""

from pathlib import Path
import json
import platform
import sys
import time

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "research" / "a2-feature-engineering"))

import features


def phog_loop(
    img: np.ndarray,
    L: int = 3,
    K: int = 8,
    angle_range=(0.0, 360.0),
    norm: str = "per_level",
    eps: float = 1e-7,
) -> np.ndarray:
    """Implementasi PHOG sebelum vektorisasi (nested cell loop)."""
    h, w = img.shape
    magnitude, angle_deg = features.compute_gradients(img)

    min_ang, max_ang = angle_range
    ang_span = max_ang - min_ang
    bin_width = ang_span / K

    rel_angle = np.clip(angle_deg - min_ang, 0.0, ang_span - 1e-9)
    bin_idx = np.floor(rel_angle / bin_width).astype(np.int32)
    bin_idx = np.clip(bin_idx, 0, K - 1)

    max_cells = 2 ** L
    cell_h = h / max_cells
    cell_w = w / max_cells

    finest_grid = np.zeros((max_cells, max_cells, K), dtype=np.float64)
    for i in range(max_cells):
        r0 = int(round(i * cell_h))
        r1 = int(round((i + 1) * cell_h))
        for j in range(max_cells):
            c0 = int(round(j * cell_w))
            c1 = int(round((j + 1) * cell_w))
            c_bins = bin_idx[r0:r1, c0:c1].ravel()
            c_mags = magnitude[r0:r1, c0:c1].ravel()
            finest_grid[i, j] = np.bincount(c_bins, weights=c_mags, minlength=K)

    level_features = []
    for l in range(L + 1):
        cells_l = 2 ** l
        step = max_cells // cells_l
        hists_l = []

        for i in range(cells_l):
            for j in range(cells_l):
                block = finest_grid[i * step:(i + 1) * step, j * step:(j + 1) * step]
                cell_hist = block.sum(axis=(0, 1))
                hists_l.append(cell_hist)

        v_l = np.concatenate(hists_l).astype(np.float32)
        if norm == "per_level":
            norm_val = np.linalg.norm(v_l)
            if norm_val > eps:
                v_l = v_l / norm_val
        level_features.append(v_l)

    phog_vec = np.concatenate(level_features).astype(np.float32)
    if norm == "global":
        norm_val = np.linalg.norm(phog_vec)
        if norm_val > eps:
            phog_vec = phog_vec / norm_val
    return phog_vec


def run_speedup_benchmark():
    reports_dir = REPO_ROOT / "reports" / "a2-features"
    reports_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("  BENCHMARK SPEEDUP VEKTORISASI EKSTRAKSI FITUR (A2 M14)")
    print("=" * 72)
    print(f"Processor : {platform.processor()}")
    print(f"Python    : {platform.python_version()} ({platform.system()} {platform.release()})")

    datasets = [
        ("CK+", REPO_ROOT / "data" / "a1-preprocessing" / "ck_preprocessed.npz"),
        ("JAFFE", REPO_ROOT / "data" / "a1-preprocessing" / "jaffe_preprocessed.npz"),
    ]

    all_results = []

    for name, path in datasets:
        if not path.exists():
            print(f"[SKIP] Dataset {name} tidak ditemukan di {path}")
            continue

        with np.load(path) as data:
            images = data["X"]

        n_samples = len(images)
        print(f"\n[BENCHMARK] Dataset {name}: {n_samples} citra (128x128)")

        # 1. Warm-up
        for _ in range(5):
            _ = features.extract_features(images[0])
            _ = phog_loop(images[0])

        # 2. Benchmark Loop Implementation
        t0 = time.perf_counter()
        for img in images:
            decomp = features.swt_haar_level1(img)
            _ = phog_loop(decomp["A1"])
        total_time_loop = time.perf_counter() - t0
        mean_loop_ms = (total_time_loop / n_samples) * 1000.0
        fps_loop = n_samples / total_time_loop

        # 3. Benchmark Vectorized Implementation
        t0 = time.perf_counter()
        for img in images:
            decomp = features.swt_haar_level1(img)
            _ = features.phog(decomp["A1"])
        total_time_vec = time.perf_counter() - t0
        mean_vec_ms = (total_time_vec / n_samples) * 1000.0
        fps_vec = n_samples / total_time_vec

        speedup = total_time_loop / total_time_vec
        latency_reduction_pct = ((mean_loop_ms - mean_vec_ms) / mean_loop_ms) * 100.0

        print(f"  Metode Non-Vektor (Loop) : {mean_loop_ms:.3f} ms/citra ({fps_loop:.1f} FPS) - total {total_time_loop:.2f}s")
        print(f"  Metode Tervektorisasi    : {mean_vec_ms:.3f} ms/citra ({fps_vec:.1f} FPS) - total {total_time_vec:.2f}s")
        print(f"  Speedup Factor           : {speedup:.2f}x (Efisiensi +{latency_reduction_pct:.1f}%)")

        all_results.append({
            "dataset": name,
            "n_samples": int(n_samples),
            "latency_loop_ms": round(float(mean_loop_ms), 3),
            "latency_vectorized_ms": round(float(mean_vec_ms), 3),
            "fps_loop": round(float(fps_loop), 1),
            "fps_vectorized": round(float(fps_vec), 1),
            "speedup_factor": round(float(speedup), 2),
            "latency_reduction_pct": round(float(latency_reduction_pct), 1),
        })

    # Summary Row Gabungan
    if len(all_results) == 2:
        total_n = sum(r["n_samples"] for r in all_results)
        weighted_loop = sum(r["latency_loop_ms"] * r["n_samples"] for r in all_results) / total_n
        weighted_vec = sum(r["latency_vectorized_ms"] * r["n_samples"] for r in all_results) / total_n
        total_speedup = weighted_loop / weighted_vec
        total_red = ((weighted_loop - weighted_vec) / weighted_loop) * 100.0
        all_results.append({
            "dataset": "Gabungan (CK+ & JAFFE)",
            "n_samples": int(total_n),
            "latency_loop_ms": round(float(weighted_loop), 3),
            "latency_vectorized_ms": round(float(weighted_vec), 3),
            "fps_loop": round(float(1000.0 / weighted_loop), 1),
            "fps_vectorized": round(float(1000.0 / weighted_vec), 1),
            "speedup_factor": round(float(total_speedup), 2),
            "latency_reduction_pct": round(float(total_red), 1),
        })

    df = pd.DataFrame(all_results)
    csv_path = reports_dir / "vectorization_speedup.csv"
    json_path = reports_dir / "vectorization_speedup.json"

    df.to_csv(csv_path, index=False)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    print("\n" + "=" * 72)
    print("  TABEL RESMI EFISIENSI VEKTORISASI EKSTRAKSI FITUR (A2 M14)")
    print("=" * 72)
    print(df.to_string(index=False))
    print("=" * 72)
    print(f"[SIMPAN] CSV : {csv_path}")
    print(f"[SIMPAN] JSON: {json_path}")


if __name__ == "__main__":
    run_speedup_benchmark()
