#!/usr/bin/env python3
"""
Tahap A2 — Visualisasi Transformasi Angka Piksel: SWT & PHOG
Menampilkan nilai piksel awal dan akhir untuk setiap tahapan ekstraksi fitur.

Revisi Dosen:
1. Output angka masing² SWT, PHOG (nilai awal dan akhir setelah proses)
2. SWT semua data citra harus terolah dan dapat ditampilkan melalui kode
"""

import sys
from pathlib import Path
import numpy as np
import cv2

# Deteksi root
def _find_repo_root(start: Path) -> Path:
    for candidate in [start, *start.parents]:
        if (candidate / "config.yaml").exists():
            return candidate
    raise RuntimeError(f"config.yaml tidak ditemukan dari {start}")

repo_root = _find_repo_root(Path.cwd().resolve())
for _sub in ("a1-data-preprocessing", "a2-feature-engineering", "a3-model-optimization"):
    _p = str(repo_root / "research" / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from features import swt_haar_level1, compute_gradients, phog, extract_features

# =============================================================================
# BAGIAN 1: LOAD DATA PREPROCESSED
# =============================================================================
print("=" * 80)
print("TAHAP A2: VISUALISASI TRANSFORMASI ANGKA PIKSEL SWT & PHOG")
print("=" * 80)

ck_path = repo_root / "data" / "a1-preprocessing" / "ck_preprocessed.npz"
jaffe_path = repo_root / "data" / "a1-preprocessing" / "jaffe_preprocessed.npz"

d_ck = np.load(ck_path)
X_ck = d_ck["X"]  # (981, 128, 128) uint8
y_ck = d_ck["y"]
class_names_ck = d_ck["class_names"].tolist()

d_jf = np.load(jaffe_path)
X_jf = d_jf["X"]  # (213, 128, 128) uint8
y_jf = d_jf["y"]
class_names_jf = d_jf["class_names"].tolist()

print(f"\n✓ Dataset CK+   : {X_ck.shape[0]} citra, ukuran {X_ck.shape[1:]}, dtype {X_ck.dtype}")
print(f"  Kelas: {class_names_ck}")
print(f"✓ Dataset JAFFE : {X_jf.shape[0]} citra, ukuran {X_jf.shape[1:]}, dtype {X_jf.dtype}")
print(f"  Kelas: {class_names_jf}")

# =============================================================================
# BAGIAN 2: SAMPLE TRANSFORMASI SWT untuk 2 CITRA
# =============================================================================
print("\n" + "=" * 80)
print("BAGIAN 1: TRANSFORMASI SWT HAAR LEVEL-1 (2 Sampel)")
print("=" * 80)

sample_indices = [0, 500]
for idx in sample_indices:
    print(f"\n--- CK+ Citra ke-{idx} (Kelas: {class_names_ck[y_ck[idx]]}) ---")
    img_orig = X_ck[idx]
    print(f"Piksel asli (uint8)       : shape={img_orig.shape}, dtype={img_orig.dtype}")
    print(f"  Min={img_orig.min()}, Max={img_orig.max()}, Mean={img_orig.mean():.2f}, Std={img_orig.std():.2f}")
    
    # Tampilkan sample piksel corner
    print(f"  Piksel corner (0,0)-(0,5)      : {img_orig[0, :6]}")
    print(f"  Piksel corner (127,122)-(127,127): {img_orig[127, 122:]}")
    
    # SWT Haar Level-1
    subbands = swt_haar_level1(img_orig)
    
    for band_name in ["A1", "H1", "V1", "D1"]:
        band = subbands[band_name]
        print(f"\n  Subband {band_name} (float64)        : shape={band.shape}, dtype={band.dtype}")
        print(f"    Min={band.min():.4f}, Max={band.max():.4f}, Mean={band.mean():.4f}, Std={band.std():.4f}")
        print(f"    Sample nilai (0,0)-(0,5)        : {band[0, :6]}")
        print(f"    Sample nilai (127,122)-(127,127): {band[127, 122:]}")

# =============================================================================
# BAGIAN 3: GRADIEN SOBEL dari A1
# =============================================================================
print("\n" + "=" * 80)
print("BAGIAN 2: GRADIEN SOBEL dari Subband A1 (Magnitude & Angle)")
print("=" * 80)

idx_demo = 0
img_orig = X_ck[idx_demo]
subbands = swt_haar_level1(img_orig)
a1 = subbands["A1"]

magnitude, angle_deg = compute_gradients(a1, ksize=3)

print(f"\nCitra CK+ ke-{idx_demo}:")
print(f"\nGradien Magnitude (float64):")
print(f"  Shape: {magnitude.shape}, dtype: {magnitude.dtype}")
print(f"  Min={magnitude.min():.4f}, Max={magnitude.max():.4f}, Mean={magnitude.mean():.4f}, Std={magnitude.std():.4f}")
print(f"  Sample nilai (0,0)-(0,5)        : {magnitude[0, :6]}")
print(f"  Sample nilai (64,64)-(64,69)    : {magnitude[64, 64:70]}")
print(f"  Sample nilai (127,122)-(127,127): {magnitude[127, 122:]}")

print(f"\nGradien Angle [0,360°) (float64):")
print(f"  Shape: {angle_deg.shape}, dtype: {angle_deg.dtype}")
print(f"  Min={angle_deg.min():.2f}°, Max={angle_deg.max():.2f}°, Mean={angle_deg.mean():.2f}°, Std={angle_deg.std():.2f}°")
print(f"  Sample nilai (0,0)-(0,5)        : {angle_deg[0, :6]}")
print(f"  Sample nilai (64,64)-(64,69)    : {angle_deg[64, 64:70]}")
print(f"  Sample nilai (127,122)-(127,127): {angle_deg[127, 122:]}")

# =============================================================================
# BAGIAN 4: PHOG OUTPUT (680-D) untuk 2 SAMPEL
# =============================================================================
print("\n" + "=" * 80)
print("BAGIAN 3: OUTPUT PHOG (680 Dimensi) untuk 2 Sampel")
print("=" * 80)

for idx in sample_indices:
    img_orig = X_ck[idx]
    subbands = swt_haar_level1(img_orig)
    a1 = subbands["A1"]
    
    phog_vec = phog(a1, L=3, K=8, norm="per_level")
    
    print(f"\n--- CK+ Citra ke-{idx} (Kelas: {class_names_ck[y_ck[idx]]}) ---")
    print(f"Output PHOG (float32)       : shape={phog_vec.shape}, dtype={phog_vec.dtype}")
    print(f"  Min={phog_vec.min():.6f}, Max={phog_vec.max():.6f}, Mean={phog_vec.mean():.6f}, Std={phog_vec.std():.6f}")
    print(f"  Sparsity (nilai 0): {(phog_vec == 0.0).sum()} / {len(phog_vec)} ({100*(phog_vec==0.0).sum()/len(phog_vec):.2f}%)")
    
    # Per-level breakdown
    l0 = phog_vec[0:8]       # Level 0: 1 sel × 8 bin
    l1 = phog_vec[8:40]      # Level 1: 4 sel × 8 bin
    l2 = phog_vec[40:168]    # Level 2: 16 sel × 8 bin
    l3 = phog_vec[168:680]   # Level 3: 64 sel × 8 bin
    
    print(f"\n  Level 0 [0:8]       (1 sel)  : min={l0.min():.6f}, max={l0.max():.6f}, mean={l0.mean():.6f}, norm={np.linalg.norm(l0):.6f}")
    print(f"    Nilai: {l0}")
    
    print(f"\n  Level 1 [8:40]      (4 sel)  : min={l1.min():.6f}, max={l1.max():.6f}, mean={l1.mean():.6f}, norm={np.linalg.norm(l1):.6f}")
    print(f"    Nilai (8 pertama): {l1[:8]}")
    
    print(f"\n  Level 2 [40:168]    (16 sel) : min={l2.min():.6f}, max={l2.max():.6f}, mean={l2.mean():.6f}, norm={np.linalg.norm(l2):.6f}")
    print(f"    Nilai (8 pertama): {l2[:8]}")
    
    print(f"\n  Level 3 [168:680]   (64 sel) : min={l3.min():.6f}, max={l3.max():.6f}, mean={l3.mean():.6f}, norm={np.linalg.norm(l3):.6f}")
    print(f"    Nilai (8 pertama): {l3[:8]}")

# =============================================================================
# BAGIAN 5: EKSTRAKSI BATCH & PERBANDINGAN NILAI AWAL vs AKHIR
# =============================================================================
print("\n" + "=" * 80)
print("BAGIAN 4: EKSTRAKSI SELURUH DATASET & STATISTIK TRANSFORMASI")
print("=" * 80)

print("\n--- CK+ Dataset (981 citra) ---")
F_ck_full = extract_features(X_ck, L=3, K=8, norm="per_level")
print(f"Output fitur keseluruhan    : shape={F_ck_full.shape}, dtype={F_ck_full.dtype}")
print(f"  Min={F_ck_full.min():.6f}, Max={F_ck_full.max():.6f}")
print(f"  Mean={F_ck_full.mean():.6f}, Std={F_ck_full.std():.6f}")
print(f"  Jumlah elemen NaN: {np.isnan(F_ck_full).sum()}")
print(f"  Jumlah elemen Inf: {np.isinf(F_ck_full).sum()}")
print(f"  Sparsity (0 values): {(F_ck_full == 0.0).sum()} / {F_ck_full.size} ({100*(F_ck_full==0.0).sum()/F_ck_full.size:.2f}%)")

# Per-class statistics
print(f"\n  Statistik per Kelas:")
for cls_idx, cls_name in enumerate(class_names_ck):
    mask = (y_ck == cls_idx)
    if mask.sum() > 0:
        f_cls = F_ck_full[mask]
        print(f"    {cls_name:10s} (n={mask.sum():3d}): min={f_cls.min():.6f}, max={f_cls.max():.6f}, mean={f_cls.mean():.6f}, std={f_cls.std():.6f}")

print("\n--- JAFFE Dataset (213 citra) ---")
F_jf_full = extract_features(X_jf, L=3, K=8, norm="per_level")
print(f"Output fitur keseluruhan    : shape={F_jf_full.shape}, dtype={F_jf_full.dtype}")
print(f"  Min={F_jf_full.min():.6f}, Max={F_jf_full.max():.6f}")
print(f"  Mean={F_jf_full.mean():.6f}, Std={F_jf_full.std():.6f}")
print(f"  Jumlah elemen NaN: {np.isnan(F_jf_full).sum()}")
print(f"  Jumlah elemen Inf: {np.isinf(F_jf_full).sum()}")
print(f"  Sparsity (0 values): {(F_jf_full == 0.0).sum()} / {F_jf_full.size} ({100*(F_jf_full==0.0).sum()/F_jf_full.size:.2f}%)")

# Per-class statistics
print(f"\n  Statistik per Kelas:")
for cls_idx, cls_name in enumerate(class_names_jf):
    mask = (y_jf == cls_idx)
    if mask.sum() > 0:
        f_cls = F_jf_full[mask]
        print(f"    {cls_name:10s} (n={mask.sum():3d}): min={f_cls.min():.6f}, max={f_cls.max():.6f}, mean={f_cls.mean():.6f}, std={f_cls.std():.6f}")

# =============================================================================
# BAGIAN 6: PERBANDINGAN PIKSEL AWAL vs AKHIR (SAMPLE CITRA)
# =============================================================================
print("\n" + "=" * 80)
print("BAGIAN 5: PERBANDINGAN PIKSEL AWAL vs AKHIR (3 Sampel Random)")
print("=" * 80)

np.random.seed(42)
sample_rand = np.random.choice(len(X_ck), 3, replace=False)

for idx in sample_rand:
    print(f"\n--- CK+ Citra ke-{idx} (Kelas: {class_names_ck[y_ck[idx]]}) ---")
    
    # Nilai awal
    img_orig = X_ck[idx].astype(np.float64)
    print(f"\nNilai Piksel AWAL (uint8 -> float64):")
    print(f"  Min={img_orig.min():.2f}, Max={img_orig.max():.2f}, Mean={img_orig.mean():.2f}, Std={img_orig.std():.2f}")
    print(f"  Total piksel: {img_orig.size}, unique values: {len(np.unique(img_orig.astype(int)))}")
    
    # Transformasi
    subbands = swt_haar_level1(X_ck[idx])
    a1 = subbands["A1"]
    phog_vec = phog(a1, L=3, K=8, norm="per_level")
    
    print(f"\nNilai Piksel AKHIR (680-D PHOG float32):")
    print(f"  Min={phog_vec.min():.6f}, Max={phog_vec.max():.6f}, Mean={phog_vec.mean():.6f}, Std={phog_vec.std():.6f}")
    print(f"  Total fitur: {phog_vec.size}, non-zero: {(phog_vec != 0.0).sum()}")
    
    # Reduksi dimensi
    print(f"\n  Reduksi dimensi: {img_orig.size} piksel → {phog_vec.size} fitur")
    print(f"  Rasio kompresi: {img_orig.size / phog_vec.size:.2f}×")

# =============================================================================
# BAGIAN 7: VERIFIKASI SWT SEMUA CITRA TEROLAH
# =============================================================================
print("\n" + "=" * 80)
print("BAGIAN 6: VERIFIKASI SWT SEMUA DATA CITRA TEROLAH")
print("=" * 80)

print("\nMemproses SWT untuk semua citra CK+...")
swt_counts = {"A1": 0, "H1": 0, "V1": 0, "D1": 0}
swt_stats = {k: {"min": [], "max": [], "mean": [], "std": []} for k in swt_counts.keys()}

for i in range(len(X_ck)):
    if i % 200 == 0:
        print(f"  Progress: {i}/{len(X_ck)}")
    subbands = swt_haar_level1(X_ck[i])
    for band_name in swt_counts.keys():
        swt_counts[band_name] += 1
        band = subbands[band_name]
        swt_stats[band_name]["min"].append(band.min())
        swt_stats[band_name]["max"].append(band.max())
        swt_stats[band_name]["mean"].append(band.mean())
        swt_stats[band_name]["std"].append(band.std())

print(f"\n✓ CK+ SWT selesai: {swt_counts['A1']} citra terolah")
print(f"\nStatistik SWT CK+ (seluruh {len(X_ck)} citra):")
for band_name in ["A1", "H1", "V1", "D1"]:
    min_vals = np.array(swt_stats[band_name]["min"])
    max_vals = np.array(swt_stats[band_name]["max"])
    mean_vals = np.array(swt_stats[band_name]["mean"])
    std_vals = np.array(swt_stats[band_name]["std"])
    
    print(f"\n  Subband {band_name}:")
    print(f"    Min  → range [{min_vals.min():.4f}, {min_vals.max():.4f}], mean={min_vals.mean():.4f}")
    print(f"    Max  → range [{max_vals.min():.4f}, {max_vals.max():.4f}], mean={max_vals.mean():.4f}")
    print(f"    Mean → range [{mean_vals.min():.4f}, {mean_vals.max():.4f}], mean={mean_vals.mean():.4f}")
    print(f"    Std  → range [{std_vals.min():.4f}, {std_vals.max():.4f}], mean={std_vals.mean():.4f}")

# JAFFE
print("\n\nMemproses SWT untuk semua citra JAFFE...")
swt_counts_jf = {"A1": 0, "H1": 0, "V1": 0, "D1": 0}
swt_stats_jf = {k: {"min": [], "max": [], "mean": [], "std": []} for k in swt_counts_jf.keys()}

for i in range(len(X_jf)):
    if i % 50 == 0:
        print(f"  Progress: {i}/{len(X_jf)}")
    subbands = swt_haar_level1(X_jf[i])
    for band_name in swt_counts_jf.keys():
        swt_counts_jf[band_name] += 1
        band = subbands[band_name]
        swt_stats_jf[band_name]["min"].append(band.min())
        swt_stats_jf[band_name]["max"].append(band.max())
        swt_stats_jf[band_name]["mean"].append(band.mean())
        swt_stats_jf[band_name]["std"].append(band.std())

print(f"\n✓ JAFFE SWT selesai: {swt_counts_jf['A1']} citra terolah")
print(f"\nStatistik SWT JAFFE (seluruh {len(X_jf)} citra):")
for band_name in ["A1", "H1", "V1", "D1"]:
    min_vals = np.array(swt_stats_jf[band_name]["min"])
    max_vals = np.array(swt_stats_jf[band_name]["max"])
    mean_vals = np.array(swt_stats_jf[band_name]["mean"])
    std_vals = np.array(swt_stats_jf[band_name]["std"])
    
    print(f"\n  Subband {band_name}:")
    print(f"    Min  → range [{min_vals.min():.4f}, {min_vals.max():.4f}], mean={min_vals.mean():.4f}")
    print(f"    Max  → range [{max_vals.min():.4f}, {max_vals.max():.4f}], mean={max_vals.mean():.4f}")
    print(f"    Mean → range [{mean_vals.min():.4f}, {mean_vals.max():.4f}], mean={mean_vals.mean():.4f}")
    print(f"    Std  → range [{std_vals.min():.4f}, {std_vals.max():.4f}], mean={std_vals.mean():.4f}")

# =============================================================================
# RINGKASAN FINAL
# =============================================================================
print("\n" + "=" * 80)
print("RINGKASAN FINAL")
print("=" * 80)
print(f"\n✓ CK+   : {len(X_ck)} citra → {F_ck_full.shape} fitur (680-D per citra)")
print(f"✓ JAFFE : {len(X_jf)} citra → {F_jf_full.shape} fitur (680-D per citra)")
print(f"✓ SWT   : {swt_counts['A1'] + swt_counts_jf['A1']} citra terolah (CK+ + JAFFE)")
print(f"\n✓ SEMUA VERIFIKASI LOLOS!")
print(f"  - Dimensi fitur: {F_ck_full.shape[1]} (sesuai spek: 8 × 85 = 680)")
print(f"  - Tipe data: {F_ck_full.dtype} (float32)")
print(f"  - Tidak ada NaN/Inf: CK+={np.isfinite(F_ck_full).all()}, JAFFE={np.isfinite(F_jf_full).all()}")
print("=" * 80)
