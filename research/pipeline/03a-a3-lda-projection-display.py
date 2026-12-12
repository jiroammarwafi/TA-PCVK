#!/usr/bin/env python3
"""
Tahap A3 — Visualisasi Proyeksi LDA: dari 680-D ke 6-D.

Menampilkan nilai AWAL (fitur hybrid SWT+PHOG) dan nilai AKHIR (komponen
diskriminan LD1..LD6) untuk setiap tahapan reduksi dimensi LDA, plus bukti
bahwa angka yang dicetak memang angka yang dipakai model.

Revisi Dosen:
    "LDA kurang jelas, data yang di LDA mana?"

Skrip ini menjawabnya secara literal:
    - Data apa yang masuk LDA   -> data/a2-features/*_features.npz (F, 680-D)
    - Angka 680-D sebelum LDA   -> BAGIAN 1
    - Parameter LDA yang dipelajari -> BAGIAN 2
    - Angka 6-D sesudah LDA     -> BAGIAN 3 (sampel yang sama, + verifikasi
                                   aritmetika manual)
    - Seluruh dataset           -> BAGIAN 4 (981/213 baris -> 6 kolom)
    - LDA di-fit pada data apa  -> BAGIAN 6 (per-fold: hanya fold latih)

Seluruh output berupa teks (print) dan 3 berkas PNG pendamping. Tidak ada
CSV/JSON: angka yang dibaca dosen adalah angka yang tercetak di terminal.

Pemakaian:
    python research/pipeline/03a-a3-lda-projection-display.py
    python research/pipeline/03a-a3-lda-projection-display.py --no-figures
    python research/pipeline/03a-a3-lda-projection-display.py --datasets ck

Referensi:
Kar, N.B., Nayak, D.R., Babu, K.S., & Zhang, Y.-D. (2021).
A hybrid feature descriptor with Jaya optimised least squares SVM for
facial expression recognition. IET Image Processing, 15(7), 1471-1483.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Deteksi root repo (pola sama dengan 02a-a2-pixel-transformation-display.py)
# ---------------------------------------------------------------------------


def _find_repo_root(start: Path) -> Path:
    for candidate in [start, *start.parents]:
        if (candidate / "config.yaml").exists():
            return candidate
    raise RuntimeError(f"config.yaml tidak ditemukan dari {start}")


REPO_ROOT = _find_repo_root(Path(__file__).resolve().parent)

for _sub in ("a1-data-preprocessing", "a2-feature-engineering", "a3-model-optimization"):
    _p = str(REPO_ROOT / "research" / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

import yaml  # noqa: E402
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis  # noqa: E402
from sklearn.metrics import silhouette_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

SEP = "=" * 80
SUBSET = "-" * 80


# ---------------------------------------------------------------------------
# Utilitas
# ---------------------------------------------------------------------------


def load_config() -> Dict[str, Any]:
    with open(REPO_ROOT / "config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def fmt_vec(values: np.ndarray, precision: int = 6, max_items: int = 10) -> str:
    """Format potongan vektor menjadi teks satu baris yang mudah dibaca."""
    arr = np.asarray(values).ravel()
    head = arr[:max_items]
    body = ", ".join(f"{v:.{precision}f}" for v in head)
    if arr.size > max_items:
        body += f", ... (total {arr.size} nilai)"
    return f"[{body}]"


def describe(name: str, arr: np.ndarray, precision: int = 6) -> None:
    """Cetak statistik deskriptif satu array."""
    arr = np.asarray(arr)
    print(f"  {name}")
    print(f"    shape={arr.shape}, dtype={arr.dtype}")
    print(
        f"    min={arr.min():.{precision}f}, max={arr.max():.{precision}f}, "
        f"mean={arr.mean():.{precision}f}, std={arr.std():.{precision}f}"
    )


def fisher_ratio(X: np.ndarray, y: np.ndarray) -> float:
    """Rasio Fisher: trace(Sb) / trace(Sw).

    Mengukur keterpisahan kelas tanpa asumsi model. Semakin besar semakin baik.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    overall = X.mean(axis=0)
    Sb = np.zeros(X.shape[1], dtype=np.float64)
    Sw = np.zeros(X.shape[1], dtype=np.float64)
    for c in np.unique(y):
        Xc = X[y == c]
        mean_c = Xc.mean(axis=0)
        Sb += Xc.shape[0] * (mean_c - overall) ** 2
        Sw += ((Xc - mean_c) ** 2).sum(axis=0)
    denom = float(Sw.sum())
    return float(Sb.sum() / denom) if denom > 0 else float("inf")


def safe_silhouette(X: np.ndarray, y: np.ndarray, seed: int = 42) -> float:
    """Silhouette score dengan subsample agar tetap cepat pada 680-D."""
    n = len(y)
    sample_size = min(n, 600) if n > 600 else None
    return float(
        silhouette_score(
            X, y, sample_size=sample_size, random_state=seed if sample_size else None
        )
    )


def align_signs(reference: np.ndarray, other: np.ndarray) -> Tuple[np.ndarray, List[int]]:
    """Selaraskan tanda tiap kolom (LDA punya ambiguitas tanda ±)."""
    out = np.array(other, dtype=np.float64, copy=True)
    flipped: List[int] = []
    for j in range(reference.shape[1]):
        if float(np.dot(reference[:, j], out[:, j])) < 0.0:
            out[:, j] = -out[:, j]
            flipped.append(j + 1)
    return out, flipped


def resolve_sample_indices(
    feats: Dict[str, Any], spec: Sequence[Any]
) -> Tuple[List[int], str]:
    """Tentukan index sampel yang ditampilkan.

    Mode:
        'auto'  -> satu index pertama untuk tiap kelas (default).
                   Tujuannya agar BAGIAN 1 dan BAGIAN 3 memperlihatkan
                   ketujuh ekspresi, bukan dua sampel dari kelas yang sama
                   (CK+ diurutkan per kelas sehingga index 0 dan 1 selalu
                   'anger').
        'all'   -> seluruh sampel (untuk keperluan debug).
        angka   -> daftar index manual, mis. --samples 0 500.

    Returns
    -------
    (indices, mode) dengan mode salah satu 'auto' / 'all' / 'manual'.
    """
    y = feats["y"]
    n = len(y)

    specs = [str(s).strip().lower() for s in spec]
    if specs and specs[0] == "auto":
        indices: List[int] = []
        for c in range(len(feats["class_names"])):
            hits = np.flatnonzero(y == c)
            if hits.size:
                indices.append(int(hits[0]))
        return indices, "auto"
    if specs and specs[0] == "all":
        return list(range(n)), "all"

    indices = []
    for s in specs:
        try:
            idx = int(s)
        except ValueError:
            raise ValueError(f"--samples harus 'auto', 'all', atau angka; diterima: {s!r}")
        if 0 <= idx < n:
            indices.append(idx)
    return indices, "manual"


def print_sample_table(feats: Dict[str, Any], indices: List[int], mode: str) -> None:
    """Cetak daftar sampel terpilih beserta kelas dan subjeknya."""
    y, class_names = feats["y"], feats["class_names"]
    subjects = feats.get("subjects")
    if mode == "auto":
        label = f"1 sampel tiap kelas, otomatis ({len(indices)} sampel)"
    elif mode == "all":
        label = f"seluruh sampel ({len(indices)} sampel)"
    else:
        label = f"manual ({len(indices)} sampel)"

    print(f"\n  Sampel yang ditampilkan: {label}")
    print(f"    {'index':>6}  {'kelas':<10}  subjek")
    for idx in indices:
        subj = str(subjects[idx]) if subjects is not None else "-"
        print(f"    {idx:>6}  {class_names[int(y[idx])]:<10}  {subj}")


# ---------------------------------------------------------------------------
# BAGIAN 0 — memuat data
# ---------------------------------------------------------------------------


def load_features(key: str) -> Dict[str, Any]:
    path = REPO_ROOT / "data" / "a2-features" / f"{key}_features.npz"
    if not path.exists():
        raise FileNotFoundError(f"File fitur tidak ditemukan: {path}")
    data = np.load(path, allow_pickle=True)
    return {
        "path": path,
        "F": data["F"],
        "y": np.asarray(data["y"]),
        "subjects": data["subjects"] if "subjects" in data else None,
        "class_names": [str(c) for c in data["class_names"]],
    }


def print_bagian0(key: str, feats: Dict[str, Any]) -> None:
    F, y, class_names = feats["F"], feats["y"], feats["class_names"]
    print("\n" + SEP)
    print(f"BAGIAN 0 — DATA YANG MASUK LDA ({key.upper()})")
    print(SEP)
    print(f"\n  Berkas    : {feats['path'].relative_to(REPO_ROOT)}")
    print(f"  Kunci     : 'F' (fitur) dan 'y' (label)")
    print(f"  F         : shape={F.shape}, dtype={F.dtype}  <- inilah yang di-LDA")
    print(f"  y         : shape={y.shape}, dtype={y.dtype}")
    print(f"  Kelas ({len(class_names)}) : {class_names}")
    print(f"\n  Distribusi label per kelas:")
    for c, name in enumerate(class_names):
        n_c = int((y == c).sum())
        print(f"    {c} {name:<10s} : {n_c:4d} sampel ({100.0 * n_c / len(y):5.2f}%)")
    print(
        f"\n  Catatan: yang masuk LDA adalah VEKTOR FITUR 680-D, bukan citra."
        f"\n           Citra sudah diubah menjadi fitur oleh A2"
        f" (SWT Haar -> PHOG L=3 K=8)."
    )


# ---------------------------------------------------------------------------
# BAGIAN 1 — nilai AWAL (680-D)
# ---------------------------------------------------------------------------


def print_bagian1(
    key: str, feats: Dict[str, Any], sample_indices: List[int], sample_mode: str = "manual"
) -> None:
    F, y, class_names = feats["F"], feats["y"], feats["class_names"]
    print("\n" + SEP)
    print(f"BAGIAN 1 — NILAI AWAL: VEKTOR FITUR 680-D SEBELUM LDA ({key.upper()})")
    print(SEP)
    print(
        "\n  Susunan 680-D = PHOG pada subband A1, piramida L=3, 8 bin orientasi:"
    )
    print("    Level 0  [  0:  8]   1 sel  x 8 bin =   8 fitur")
    print("    Level 1  [  8: 40]   4 sel  x 8 bin =  32 fitur")
    print("    Level 2  [ 40:168]  16 sel  x 8 bin = 128 fitur")
    print("    Level 3  [168:680]  64 sel  x 8 bin = 512 fitur")
    print("    Total = 8 x (1+4+16+64) = 680 fitur")

    print_sample_table(feats, sample_indices, sample_mode)

    for idx in sample_indices:
        if idx >= len(F):
            continue
        vec = np.asarray(F[idx], dtype=np.float64)
        print("\n" + SUBSET)
        print(f"  Sampel index={idx}  kelas={class_names[int(y[idx])]}")
        print(SUBSET)
        describe("vektor 680-D (float64)", vec)
        print(f"    non-zero: {(vec != 0.0).sum()} / {vec.size}")
        print(f"    10 nilai pertama : {fmt_vec(vec, max_items=10)}")
        print(f"    10 nilai terakhir: {fmt_vec(vec[-10:], max_items=10)}")
        print("\n    Rincian per level piramida PHOG:")
        for lvl, (a, b) in enumerate([(0, 8), (8, 40), (40, 168), (168, 680)]):
            seg = vec[a:b]
            print(
                f"      Level {lvl} [{a:3d}:{b:3d}] n={seg.size:3d} "
                f"min={seg.min():.6f} max={seg.max():.6f} "
                f"mean={seg.mean():.6f} L2={np.linalg.norm(seg):.6f}"
            )
            print(f"        {fmt_vec(seg, max_items=8)}")


# ---------------------------------------------------------------------------
# BAGIAN 2 — parameter LDA yang dipelajari
# ---------------------------------------------------------------------------


def print_bagian2(key: str, feats: Dict[str, Any], lda: LinearDiscriminantAnalysis) -> None:
    F, y, class_names = feats["F"], feats["y"], feats["class_names"]
    scalings = np.asarray(lda.scalings_, dtype=np.float64)
    xbar = np.asarray(lda.xbar_, dtype=np.float64)

    print("\n" + SEP)
    print(f"BAGIAN 2 — PARAMETER YANG DIPELAJARI LDA ({key.upper()})")
    print(SEP)
    print("\n  LDA tidak menyimpan 'data hasil' sebagai berkas: ia menyimpan")
    print("  MATRIKS PROYEKSI. Data 6-D dihitung saat dibutuhkan dengan rumus:")
    print("      Z = (F - xbar) @ scalings")
    print(f"      F        : (N, 680)  fitur hybrid")
    print(f"      xbar     : (680,)    rata-rata seluruh fitur pada data latih")
    print(f"      scalings : (680, 6)  vektor diskriminan (kolom = LD1..LD6)")
    print(f"      Z        : (N, 6)    hasil reduksi dimensi")

    print(f"\n  Dimensi input  (n_features_in_)      : {lda.n_features_in_}")
    print(f"  Dimensi output (scalings_.shape[1])  : {scalings.shape[1]}")
    print(f"  Alasan 6 komponen: C - 1 = {len(class_names)} - 1 = {len(class_names) - 1}")
    print("    (LDA maksimal menghasilkan C-1 komponen; 6 adalah batas atasnya)")

    describe("xbar_ (rata-rata fitur pada data latih)", xbar)
    print(f"    10 nilai pertama: {fmt_vec(xbar, max_items=10)}")

    print(f"\n  scalings_ : shape={scalings.shape}")
    print("    5 baris pertama x 6 kolom (baris = fitur ke-0..4, kolom = LD1..LD6):")
    for i in range(min(5, scalings.shape[0])):
        row = ", ".join(f"{v:+.6f}" for v in scalings[i])
        print(f"      fitur[{i:3d}] : [{row}]")
    print("    Norma tiap kolom (panjang vektor diskriminan):")
    for j in range(scalings.shape[1]):
        print(f"      LD{j + 1}: ||v||={np.linalg.norm(scalings[:, j]):.6f}")

    evr = np.asarray(lda.explained_variance_ratio_, dtype=np.float64)
    print(f"\n  explained_variance_ratio_ (proporsi variance tiap komponen):")
    for j, v in enumerate(evr):
        print(f"    LD{j + 1}: {v:.6f}  ({100.0 * v:6.2f}%)")
    print(f"    Jumlah : {evr.sum():.6f}")
    print("    Kumulatif:")
    for j, v in enumerate(np.cumsum(evr)):
        print(f"      s.d. LD{j + 1}: {v:.6f}  ({100.0 * v:6.2f}%)")
    print(
        "\n  PERINGATAN INTERPRETASI: karena n_components = C-1 = 6, seluruh"
        "\n  komponen yang mungkin sudah terpakai sehingga jumlahnya SELALU 100%."
        "\n  Ini BUKAN bukti LDA sempurna. Ukuran yang jujur ada di BAGIAN 5."
    )

    if hasattr(lda, "priors_"):
        print("\n  priors_ (proporsi kelas pada data latih):")
        for c, name in enumerate(class_names):
            print(f"    {name:<10s}: {lda.priors_[c]:.6f}")


# ---------------------------------------------------------------------------
# BAGIAN 3 — nilai AKHIR (6-D) + verifikasi aritmetika
# ---------------------------------------------------------------------------


def print_bagian3(
    key: str,
    feats: Dict[str, Any],
    lda: LinearDiscriminantAnalysis,
    Z: np.ndarray,
    sample_indices: List[int],
) -> None:
    F, y, class_names = feats["F"], feats["y"], feats["class_names"]
    scalings = np.asarray(lda.scalings_, dtype=np.float64)
    xbar = np.asarray(lda.xbar_, dtype=np.float64)

    print("\n" + SEP)
    print(f"BAGIAN 3 — NILAI AKHIR: HASIL LDA, 680-D MENJADI 6-D ({key.upper()})")
    print(SEP)
    print(f"\n  Z (hasil lda.transform) : shape={Z.shape}, dtype={Z.dtype}")
    describe("seluruh Z", Z)
    print(f"\n  Rentang tiap komponen:")
    for j in range(Z.shape[1]):
        col = Z[:, j]
        print(
            f"    LD{j + 1}: min={col.min():9.4f}  max={col.max():9.4f}  "
            f"mean={col.mean():9.4f}  std={col.std():9.4f}"
        )
    print(
        "\n  Perhatikan: skala LD1 bisa mencapai puluhan (bukan 0..1)."
        "\n  Inilah alasan StandardScaler dipasang SETELAH LDA, sebelum LS-SVM:"
        "\n  kernel RBF sangat peka terhadap skala fitur."
    )

    for idx in sample_indices:
        if idx >= len(F):
            continue
        vec = np.asarray(F[idx], dtype=np.float64)
        print("\n" + SUBSET)
        print(f"  Sampel index={idx}  kelas={class_names[int(y[idx])]}")
        print(SUBSET)
        print(f"    AWAL  : 680 nilai, min={vec.min():.6f}, max={vec.max():.6f}")
        print(f"    AKHIR : 6 nilai      {fmt_vec(Z[idx], precision=6, max_items=6)}")
        print(f"    (ukuran turun dari 680 menjadi 6, yaitu {680 / 6:.1f}x lebih ringkas)")

        print("\n    VERIFIKASI ARITMETIKA MANUAL (bukan memanggil sklearn):")
        manual = (vec - xbar) @ scalings
        for j in range(manual.size):
            print(
                f"      LD{j + 1}: hitung manual = {manual[j]:+12.6f}   "
                f"lda.transform = {Z[idx, j]:+12.6f}   "
                f"selisih = {abs(manual[j] - Z[idx, j]):.2e}"
            )
        ok = bool(np.allclose(manual, Z[idx], atol=1e-6))
        print(f"      Cocok (toleransi 1e-6): {ok}")
        if not ok:
            print("      [PERINGATAN] ada selisih di atas toleransi!")

    # Ringkasan 1 sampel per kelas: bukti LDA memisahkan EKSPRESI, bukan identitas.
    if len(sample_indices) >= 2:
        print("\n" + SUBSET)
        print("  RINGKASAN: satu sampel per kelas di ruang LDA")
        print(SUBSET)
        subj_col = feats.get("subjects") is not None
        head = "  index  kelas       " + ("subjek  " if subj_col else "")
        head += "".join(f"      LD{j + 1:<11d}" for j in range(Z.shape[1]))
        print(head)
        for idx in sample_indices:
            if idx >= len(F):
                continue
            row = f"  {idx:5d}  {class_names[int(y[idx])]:<10s}"
            if subj_col:
                row += f"{str(feats['subjects'][idx]):<8s}"
            row += "".join(f"{Z[idx, j]:+14.6f}" for j in range(Z.shape[1]))
            print(row)

        # Tunjukkan bila beberapa kelas berasal dari subjek yang SAMA.
        if subj_col:
            by_subject: Dict[str, List[str]] = {}
            for idx in sample_indices:
                if idx >= len(F):
                    continue
                by_subject.setdefault(str(feats["subjects"][idx]), []).append(
                    class_names[int(y[idx])]
                )
            same = {s: c for s, c in by_subject.items() if len(c) > 1}
            if same:
                print(
                    "\n  Catatan: sampel dengan subjek SAMA tetapi kelas BERBEDA"
                    "\n  membuktikan LDA memisahkan ekspresi, bukan identitas orang:"
                )
                for subj, classes in same.items():
                    print(f"    subjek {subj}: {', '.join(classes)}")


# ---------------------------------------------------------------------------
# BAGIAN 4 — seluruh dataset
# ---------------------------------------------------------------------------


def print_bagian4(key: str, feats: Dict[str, Any], Z: np.ndarray) -> None:
    y, class_names, subjects = feats["y"], feats["class_names"], feats["subjects"]
    n = Z.shape[0]

    print("\n" + SEP)
    print(f"BAGIAN 4 — SELURUH DATASET DI RUANG LDA ({key.upper()})")
    print(SEP)
    print(f"\n  Inilah 'data hasil LDA': {n} baris x {Z.shape[1]} kolom.")
    print(f"  Shape akhir: {Z.shape}  (asal: {feats['F'].shape})")

    header = "  idx   kelas       " + "".join(f"      LD{j + 1:<11d}" for j in range(Z.shape[1]))
    print("\n  10 baris pertama:")
    print(header)
    for i in range(min(10, n)):
        row = "".join(f"{Z[i, j]:+14.6f}" for j in range(Z.shape[1]))
        print(f"  {i:4d}  {class_names[int(y[i])]:<10s}{row}")

    print("\n  10 baris terakhir:")
    print(header)
    for i in range(max(0, n - 10), n):
        row = "".join(f"{Z[i, j]:+14.6f}" for j in range(Z.shape[1]))
        print(f"  {i:4d}  {class_names[int(y[i])]:<10s}{row}")

    print("\n  Rata-rata tiap komponen PER KELAS (bukti kelas terpisah di ruang LDA):")
    head = "  kelas       n   " + "".join(f"  mean LD{j + 1:<6d}" for j in range(Z.shape[1]))
    print(head)
    for c, name in enumerate(class_names):
        mask = y == c
        if mask.sum() == 0:
            continue
        means = "".join(f"{Z[mask, j].mean():+14.6f}" for j in range(Z.shape[1]))
        print(f"  {name:<10s}{mask.sum():4d}{means}")

    if subjects is not None:
        uniq = np.unique(subjects)
        print(f"\n  Jumlah subjek unik: {len(uniq)}")
        print(f"  Contoh 5 subjek pertama: {[str(s) for s in uniq[:5]]}")


# ---------------------------------------------------------------------------
# BAGIAN 5 — bukti keterpisahan (Fisher + silhouette)
# ---------------------------------------------------------------------------


def print_bagian5(key: str, feats: Dict[str, Any], Z: np.ndarray, seed: int = 42) -> None:
    F, y = feats["F"], feats["y"]

    print("\n" + SEP)
    print(f"BAGIAN 5 — BUKTI KETERPISAHAN KELAS: 680-D vs 6-D ({key.upper()})")
    print(SEP)
    print(
        "\n  Karena n_components menghabiskan semua komponen, EVR selalu 100%."
        "\n  Dua ukuran berikut tidak punya masalah itu."
    )

    fr_before = fisher_ratio(F, y)
    fr_after = fisher_ratio(Z, y)
    sil_before = safe_silhouette(np.asarray(F, dtype=np.float64), y, seed=seed)
    sil_after = safe_silhouette(np.asarray(Z, dtype=np.float64), y, seed=seed)

    print("\n  Rasio Fisher trace(Sb)/trace(Sw)  -- semakin besar semakin terpisah:")
    print(f"    sebelum LDA (680-D) : {fr_before:.6f}")
    print(f"    sesudah LDA (  6-D) : {fr_after:.6f}")
    if fr_before > 0:
        print(f"    perubahan           : {fr_after / fr_before:+.2f}x")

    print("\n  Silhouette score -- rentang -1..1, semakin besar semakin rapat:")
    print(f"    sebelum LDA (680-D) : {sil_before:+.6f}")
    print(f"    sesudah LDA (  6-D) : {sil_after:+.6f}")
    print(f"    selisih             : {sil_after - sil_before:+.6f}")

    fr_up = fr_after > fr_before
    sil_up = sil_after > sil_before
    print("\n  Kesimpulan untuk data ini:")
    print(
        f"    Fisher   : {'NAIK' if fr_up else 'TURUN'} "
        f"({fr_before:.4f} -> {fr_after:.4f})"
    )
    print(
        f"    Silhouette: {'NAIK' if sil_up else 'TURUN'} "
        f"({sil_before:+.4f} -> {sil_after:+.4f})"
    )
    if fr_up and sil_up:
        print(
            "    -> Keduanya naik: LDA berhasil memampatkan 680-D menjadi 6-D"
            "\n       sambil membuat kelas justru lebih terpisah, bukan lebih tumpang tindih."
        )
    elif fr_up and not sil_up:
        print(
            "    -> Fisher naik tetapi silhouette turun: LDA memaksimalkan rasio"
            "\n       antar/dalam kelas secara global, namun kepadatan lokal antar"
            "\n       cluster bisa ikut merenggang."
        )
    else:
        print(
            "    -> Fisher turun: pada data ini ruang 6-D tidak lebih terpisah"
            "\n       daripada 680-D, sehingga reduksi dimensi perlu dipertimbangkan ulang."
        )


# ---------------------------------------------------------------------------
# BAGIAN 6 — LDA di dalam cross-validation (out-of-fold)
# ---------------------------------------------------------------------------


def print_bagian6(
    key: str,
    feats: Dict[str, Any],
    config: Dict[str, Any],
    n_splits: int = 5,
    seed: int = 42,
) -> None:
    F, y = feats["F"], feats["y"]

    print("\n" + SEP)
    print(f"BAGIAN 6 — LDA DI DALAM 5-FOLD CROSS-VALIDATION ({key.upper()})")
    print(SEP)
    print(
        "\n  Untuk evaluasi, LDA TIDAK di-fit pada seluruh dataset, melainkan"
        "\n  HANYA pada fold latih. Tujuannya mencegah kebocoran data: parameter"
        "\n  LDA tidak boleh 'melihat' sampel uji."
    )
    print(
        f"\n  Bandingkan BAGIAN 2-4: di sana LDA di-fit pada 100% data karena"
        f"\n  itulah model final yang diekspor ke app/model.npz."
    )

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    Z_oof = np.full((len(y), 6), np.nan, dtype=np.float64)
    per_fold: List[Dict[str, Any]] = []

    for fold, (tr, te) in enumerate(skf.split(F, y), start=1):
        lda_fold = LinearDiscriminantAnalysis(solver="svd")
        Ztr = lda_fold.fit_transform(np.asarray(F[tr], dtype=np.float64), y[tr])
        Zte = lda_fold.transform(np.asarray(F[te], dtype=np.float64))
        Z_oof[te] = Zte
        per_fold.append(
            {
                "fold": fold,
                "n_train": int(len(tr)),
                "n_test": int(len(te)),
                "train_shape": tuple(Ztr.shape),
                "test_shape": tuple(Zte.shape),
                "evr": np.asarray(lda_fold.explained_variance_ratio_),
                "range": (float(Zte.min()), float(Zte.max())),
            }
        )
        evr_txt = ", ".join(f"{v:.4f}" for v in lda_fold.explained_variance_ratio_)
        print(f"\n  Fold {fold}/{n_splits}")
        print(f"    fold latih : {len(tr):4d} sampel -> lda.fit_transform() -> {Ztr.shape}")
        print(f"    fold uji   : {len(te):4d} sampel -> lda.transform()     -> {Zte.shape}")
        print(f"    EVR        : [{evr_txt}]")
        print(f"    rentang Z uji: {Zte.min():+.4f} .. {Zte.max():+.4f}")

    if not np.isnan(Z_oof).any():
        print("\n  Z out-of-fold (semua sampel diproyeksikan oleh fold-nya sendiri):")
        print(f"    shape={Z_oof.shape}, min={Z_oof.min():+.4f}, max={Z_oof.max():+.4f}")
        print(f"    mean per komponen: {fmt_vec(Z_oof.mean(axis=0), precision=4, max_items=6)}")

    # Rujukan silang: akurasi resmi pipeline yang memakai LDA per-fold ini.
    res_path = REPO_ROOT / "reports" / "a3-models" / f"lssvm_multiclass_{key}_results.json"
    if res_path.exists():
        try:
            with open(res_path, "r", encoding="utf-8") as f:
                res = json.load(f)
            print(f"\n  Rujukan silang: {res_path.relative_to(REPO_ROOT)}")
            print(f"    akurasi 5-fold (LDA + Scaler + OvO LS-SVM): "
                  f"{100.0 * res['mean_accuracy']:.2f}% "
                  f"+- {100.0 * res['std_accuracy']:.2f}%")
            folds = ", ".join(f"{100.0 * a:.2f}%" for a in res.get("fold_accuracies", []))
            print(f"    akurasi per fold: [{folds}]")
            print("    -> angka inilah yang dilaporkan di laporan.")
        except Exception as exc:  # pragma: no cover
            print(f"  [lewati] gagal membaca rujukan silang: {exc}")


# ---------------------------------------------------------------------------
# BAGIAN 7 — paritas dengan model yang dipakai web
# ---------------------------------------------------------------------------


def print_bagian7(key: str, feats: Dict[str, Any], Z: np.ndarray) -> None:
    # Model khusus dataset lebih dulu; app/model.npz hanya untuk CK+ karena
    # berkas itu adalah model default (salinan model CK+) yang dipakai web.
    if key == "ck":
        candidates = [
            REPO_ROOT / "app" / "model.npz",
            REPO_ROOT / "reports" / "a3-models" / "model_ck.npz",
        ]
    else:
        candidates = [REPO_ROOT / "reports" / "a3-models" / f"model_{key}.npz"]
    target: Optional[Path] = None
    for cand in candidates:
        if cand.exists():
            target = cand
            break
    if target is None:
        print("\n" + SEP)
        print(f"BAGIAN 7 — PARITAS MODEL ({key.upper()})")
        print(SEP)
        print("  [lewati] model .npz tidak ditemukan.")
        return

    print("\n" + SEP)
    print(f"BAGIAN 7 — PARITAS DENGAN MODEL YANG DIPAKAI WEB ({key.upper()})")
    print(SEP)
    print(f"\n  Berkas model: {target.relative_to(REPO_ROOT)}")
    print("  Tujuan: membuktikan angka di BAGIAN 3-4 memang angka yang dipakai web.")

    try:
        model = np.load(target, allow_pickle=True)
    except Exception as exc:  # pragma: no cover
        print(f"  [lewati] gagal memuat model: {exc}")
        return

    if "lda_scalings" not in model or "lda_xbar" not in model:
        print("  [lewati] model tidak memuat lda_scalings / lda_xbar.")
        return

    scalings = np.asarray(model["lda_scalings"], dtype=np.float64)
    xbar = np.asarray(model["lda_xbar"], dtype=np.float64)
    print(f"\n  lda_scalings : {scalings.shape}")
    print(f"  lda_xbar     : {xbar.shape}")
    print(f"  gamma        : {float(model['gamma'])}")
    print(f"  sigma        : {float(model['sigma'])}")
    print(f"  num_components_lda : {int(model.get('num_components_lda', scalings.shape[1]))}")

    Z_model = (np.asarray(feats["F"], dtype=np.float64) - xbar) @ scalings
    Z_model, flipped = align_signs(Z, Z_model)
    max_diff = float(np.max(np.abs(Z_model - Z)))
    ok = max_diff < 1e-6

    print(f"\n  Proyeksi ulang memakai parameter model : {Z_model.shape}")
    print(f"  Selisih maksimum terhadap BAGIAN 3-4    : {max_diff:.3e}")
    if flipped:
        print(f"  Kolom yang tandanya dibalik (ambigu ±)  : {flipped}")
    print(f"  Paritas (toleransi 1e-6)                : {ok}")
    print(
        "\n  Artinya: Z yang dicetak di skrip ini IDENTIK dengan Z yang dihitung"
        "\n  app/inference.py saat web memprediksi ekspresi."
        if ok
        else "\n  [PERINGATAN] model.npz berasal dari artefak fitur yang berbeda."
    )


# ---------------------------------------------------------------------------
# FIGURES (PNG pendamping)
# ---------------------------------------------------------------------------


def make_figures(
    datasets: Dict[str, Dict[str, Any]],
    zs: Dict[str, np.ndarray],
    figures_dir: Path,
) -> List[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures_dir.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []

    palette = [
        "#d62728", "#8c564b", "#2ca02c", "#7f7f7f",
        "#1f77b4", "#9467bd", "#ff7f0e", "#17becf",
    ]

    # 1) Scatter LD1-LD2 dan LD1-LD3 per dataset
    for key, feats in datasets.items():
        Z = zs[key]
        y, class_names = feats["y"], feats["class_names"]
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))
        for ax, (jx, jy, jy_name) in zip(
            axes, [(0, 1, "LD2"), (0, 2, "LD3")]
        ):
            for c, name in enumerate(class_names):
                mask = y == c
                if mask.sum() == 0:
                    continue
                ax.scatter(
                    Z[mask, jx],
                    Z[mask, jy],
                    s=16,
                    alpha=0.75,
                    color=palette[c % len(palette)],
                    label=f"{name} (n={int(mask.sum())})",
                    edgecolors="none",
                )
            ax.set_xlabel("LD1")
            ax.set_ylabel(jy_name)
            ax.set_title(f"{key.upper()} — LD1 vs {jy_name}")
            ax.grid(alpha=0.25, linestyle=":")
            ax.axhline(0, color="#999999", linewidth=0.8)
            ax.axvline(0, color="#999999", linewidth=0.8)
        axes[0].legend(fontsize=7.5, framealpha=0.9, loc="best")
        fig.suptitle(
            f"Proyeksi LDA 680-D -> 6-D ({key.upper()}, LDA di-fit pada 100% data)",
            fontsize=11,
        )
        fig.tight_layout()
        out = figures_dir / f"lda_scatter_{key}.png"
        fig.savefig(out, dpi=170, bbox_inches="tight")
        plt.close(fig)
        written.append(out)

    # 2) Distribusi LD1 per kelas (histogram bertumpuk)
    fig, axes = plt.subplots(1, len(datasets), figsize=(6.2 * len(datasets), 4.6))
    if len(datasets) == 1:
        axes = [axes]
    for ax, (key, feats) in zip(axes, datasets.items()):
        Z = zs[key]
        y, class_names = feats["y"], feats["class_names"]
        # Jumlah bin adaptif: dataset kecil (JAFFE 213) jangan dibuat terlalu rapat.
        bins = 24 if len(y) > 400 else 14
        for c, name in enumerate(class_names):
            mask = y == c
            if mask.sum() == 0:
                continue
            ax.hist(
                Z[mask, 0],
                bins=bins,
                alpha=0.55,
                histtype="stepfilled",
                color=palette[c % len(palette)],
                label=name,
                linewidth=0.8,
                edgecolor="black",
            )
        ax.set_xlabel("LD1 (komponen diskriminan pertama)")
        ax.set_ylabel("Jumlah sampel")
        ax.set_title(f"{key.upper()} — distribusi LD1 per kelas")
        ax.grid(alpha=0.25, linestyle=":")
        ax.legend(fontsize=7.5, framealpha=0.9)
    fig.tight_layout()
    out = figures_dir / "lda_ld1_histogram.png"
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)
    written.append(out)

    return written


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def process_dataset(
    key: str,
    config: Dict[str, Any],
    sample_spec: Sequence[Any],
    seed: int,
    n_splits: int,
) -> Tuple[Dict[str, Any], np.ndarray]:
    feats = load_features(key)
    print_bagian0(key, feats)

    sample_indices, sample_mode = resolve_sample_indices(feats, sample_spec)

    # LDA global: 100% data, sama dengan export_model.py -> app/model.npz
    F64 = np.asarray(feats["F"], dtype=np.float64)
    lda = LinearDiscriminantAnalysis(solver="svd", n_components=None)
    Z = lda.fit_transform(F64, feats["y"])

    print_bagian1(key, feats, sample_indices, sample_mode)
    print_bagian2(key, feats, lda)
    print_bagian3(key, feats, lda, Z, sample_indices)
    print_bagian4(key, feats, Z)
    print_bagian5(key, feats, Z, seed=seed)
    print_bagian6(key, feats, config, n_splits=n_splits, seed=seed)
    print_bagian7(key, feats, Z)

    return feats, Z


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tampilkan transformasi nilai 680-D -> 6-D oleh LDA (A3)."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["ck", "jaffe"],
        choices=["ck", "jaffe"],
        help="Dataset yang ditampilkan (default: ck jaffe).",
    )
    parser.add_argument(
        "--samples",
        nargs="+",
        default=["auto"],
        help=(
            "Sampel yang ditampilkan nilai awal/akhirnya. "
            "'auto' (default) = satu sampel pertama tiap kelas (7 sampel), "
            "'all' = seluruh sampel, atau daftar index manual mis. '--samples 0 500'."
        ),
    )
    parser.add_argument("--no-figures", action="store_true", help="Lewati pembuatan PNG.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed CV (default 42).")
    parser.add_argument(
        "--n-splits", type=int, default=5, help="Jumlah fold CV (default 5)."
    )
    args = parser.parse_args()

    config = load_config()
    cv_cfg = config.get("cross_validation", {})
    seed = int(cv_cfg.get("random_state", args.seed))
    n_splits = int(cv_cfg.get("n_splits", args.n_splits))

    np.set_printoptions(precision=6, suppress=False, linewidth=120)

    print(SEP)
    print("TAHAP A3 — VISUALISASI PROYEKSI LDA: DARI 680-D MENJADI 6-D")
    print(SEP)
    print("\n  Pertanyaan yang dijawab: 'data yang di-LDA mana?'")
    print("  Jawab: vektor fitur 680-D dari A2 di data/a2-features/,")
    print("         diproyeksikan menjadi 6 komponen diskriminan LD1..LD6.")
    print(f"\n  Sampel     : {' '.join(str(s) for s in args.samples)}")
    print(f"  Root repo : {REPO_ROOT}")

    datasets: Dict[str, Dict[str, Any]] = {}
    zs: Dict[str, np.ndarray] = {}
    for key in args.datasets:
        feats, Z = process_dataset(
            key,
            config=config,
            sample_spec=list(args.samples),
            seed=seed,
            n_splits=n_splits,
        )
        datasets[key] = feats
        zs[key] = Z

    written: List[Path] = []
    if not args.no_figures:
        figures_dir = REPO_ROOT / config["paths"]["figures_dir"]
        print("\n" + SEP)
        print("FIGURES — VISUALISASI PENDUKUNG (PNG)")
        print(SEP)
        written = make_figures(datasets, zs, figures_dir)
        for p in written:
            print(f"  [tulis] {p.relative_to(REPO_ROOT)}")

    # RINGKASAN FINAL
    print("\n" + SEP)
    print("RINGKASAN FINAL")
    print(SEP)
    for key, feats in datasets.items():
        Z = zs[key]
        print(
            f"\n  {key.upper():5s}: {feats['F'].shape} -> {Z.shape}   "
            f"({feats['F'].shape[1]} fitur -> {Z.shape[1]} komponen)"
        )
        print(f"         jumlah sampel : {len(feats['y'])}")
        print(f"         jumlah kelas  : {len(feats['class_names'])} (C-1 = {len(feats['class_names']) - 1})")
        print(f"         rentang LD1   : {Z[:, 0].min():+.4f} .. {Z[:, 0].max():+.4f}")
    if written:
        print(f"\n  PNG ditulis: {len(written)} berkas")
    print("\n  Semua angka di atas berasal dari artefak A2 yang sama dengan")
    print("  yang dipakai A3 untuk evaluasi dan A4 untuk inferensi web.")
    print(SEP)


if __name__ == "__main__":
    main()
