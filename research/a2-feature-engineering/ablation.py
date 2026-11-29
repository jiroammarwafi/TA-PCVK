"""
Studi Ablasi Fitur dan Reduksi Dimensi (A2 Minggu 14).

Menguji 4 konfigurasi representasi fitur dan reduksi dimensi:
1. Proposed Full : SWT A1 + PHOG (680-D) + LDA -> SVM-RBF
2. PHOG Saja     : Citra Asli + PHOG (680-D) + LDA -> SVM-RBF (Ablasi Wavelet)
3. SWT Saja      : Fitur Statistik Subband SWT (24-D) + LDA -> SVM-RBF (Ablasi PHOG)
4. Tanpa LDA     : SWT A1 + PHOG (680-D) langsung tanpa LDA -> SVM-RBF (Ablasi LDA)

Dievaluasi dengan 5-fold Stratified Cross-Validation pada CK+ dan JAFFE.
Menghasilkan:
- reports/a2-features/ablation_study.csv
- reports/a2-features/ablation_study.json
- reports/a2-features/figures/ablation_comparison.png
"""

from pathlib import Path
from typing import Dict, List, Tuple, Any
import json
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "research" / "a2-feature-engineering"))
sys.path.insert(0, str(REPO_ROOT / "research" / "a3-model-optimization"))

import features


def extract_swt_only_features(images: np.ndarray) -> np.ndarray:
    """
    Ekstraksi fitur representasi SWT saja (Ablasi PHOG).
    Untuk setiap subband (A1, H1, V1, D1) diekstraksi 6 deskriptor statistik/energi:
    - Mean
    - Standard Deviation
    - Skewness
    - Kurtosis
    - Energy (mean kuadrat amplitudo)
    - Shannon Entropy (dari distribusi nilai ternormalisasi)
    Total dimensi: 4 subband x 6 deskriptor = 24-D.
    """
    feature_list = []
    for img in images:
        decomp = features.swt_haar_level1(img)
        vec_img = []
        for key in ["A1", "H1", "V1", "D1"]:
            sub = decomp[key].ravel()
            mean_val = float(np.mean(sub))
            std_val = float(np.std(sub))
            skew_val = float(skew(sub))
            kurt_val = float(kurtosis(sub))
            energy_val = float(np.mean(sub ** 2))

            # Hitung entropy aproksimasi
            p = np.abs(sub)
            sum_p = np.sum(p)
            if sum_p > 1e-9:
                p = p / sum_p
                entropy_val = float(-np.sum(p * np.log2(p + 1e-12)))
            else:
                entropy_val = 0.0

            vec_img.extend([mean_val, std_val, skew_val, kurt_val, energy_val, entropy_val])
        feature_list.append(vec_img)
    return np.asarray(feature_list, dtype=np.float32)


def extract_phog_only_features(images: np.ndarray, L: int = 3, K: int = 8) -> np.ndarray:
    """
    Ekstraksi PHOG langsung dari citra grayscale mentah tanpa SWT (Ablasi Wavelet).
    Menghasilkan vektor 680-D langsung dari citra masukan.
    """
    feature_list = []
    for img in images:
        vec = features.phog(img, L=L, K=K)
        feature_list.append(vec)
    return np.asarray(feature_list, dtype=np.float32)


def evaluate_pipeline(
    X: np.ndarray,
    y: np.ndarray,
    use_lda: bool = True,
    n_splits: int = 5,
    random_state: int = 42,
    svm_c: float = 10.0,
    svm_gamma: str = "scale",
) -> Dict[str, Any]:
    """
    Evaluasi 5-fold Stratified Cross-Validation untuk pipeline model.
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    fold_accuracies = []
    y_true_all = []
    y_pred_all = []
    inference_times = []

    for train_idx, val_idx in skf.split(X, y):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        if use_lda:
            clf = Pipeline([
                ("lda", LinearDiscriminantAnalysis(solver="svd")),
                ("svm", SVC(kernel="rbf", C=svm_c, gamma=svm_gamma)),
            ])
        else:
            clf = SVC(kernel="rbf", C=svm_c, gamma=svm_gamma)

        clf.fit(X_train, y_train)

        t0 = time.perf_counter()
        y_val_pred = clf.predict(X_val)
        infer_latency = (time.perf_counter() - t0) / len(X_val)
        inference_times.append(infer_latency)

        acc = float(accuracy_score(y_val, y_val_pred))
        fold_accuracies.append(acc)
        y_true_all.extend(y_val.tolist())
        y_pred_all.extend(y_val_pred.tolist())

    y_true_all = np.array(y_true_all)
    y_pred_all = np.array(y_pred_all)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true_all, y_pred_all, average="macro", zero_division=0
    )

    return {
        "mean_accuracy": float(np.mean(fold_accuracies) * 100.0),
        "std_accuracy": float(np.std(fold_accuracies) * 100.0),
        "macro_precision": float(precision * 100.0),
        "macro_recall": float(recall * 100.0),
        "macro_f1": float(f1 * 100.0),
        "mean_inference_ms": float(np.mean(inference_times) * 1000.0),
    }


def run_ablation_study():
    reports_dir = REPO_ROOT / "reports" / "a2-features"
    figures_dir = reports_dir / "figures"
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 76)
    print("  STUDI ABLASI FITUR & REDUKSI DIMENSI (A2 MINGGU 14)")
    print("=" * 76)

    datasets = [
        ("CK+", REPO_ROOT / "data" / "a1-preprocessing" / "ck_preprocessed.npz", REPO_ROOT / "data" / "a2-features" / "ck_features.npz"),
        ("JAFFE", REPO_ROOT / "data" / "a1-preprocessing" / "jaffe_preprocessed.npz", REPO_ROOT / "data" / "a2-features" / "jaffe_features.npz"),
    ]

    all_ablation_results = []

    for name, raw_path, cache_path in datasets:
        if not raw_path.exists() or not cache_path.exists():
            print(f"[SKIP] Data {name} tidak lengkap.")
            continue

        print(f"\n[DATASET] Memproses studi ablasi pada {name}...")
        with np.load(raw_path) as raw_data:
            images = raw_data["X"]
            y = raw_data["y"]

        with np.load(cache_path) as feat_data:
            X_full = feat_data["F"]

        print(f"  Sampel: {len(y)}, Kelas: {len(np.unique(y))}")

        # Skenario 1: Full Proposed (SWT A1 + PHOG 680-D + LDA)
        print("  [1/4] Evaluasi Skenario 1: Full Proposed (SWT+PHOG 680-D + LDA)...")
        res_full = evaluate_pipeline(X_full, y, use_lda=True)
        res_full.update({
            "dataset": name,
            "scenario": "Proposed (SWT+PHOG + LDA)",
            "feature_dim": int(X_full.shape[1]),
            "use_lda": True,
            "description": "Pipeline Jurnal Utama (SWT A1 + PHOG L=3 K=8 + LDA)",
        })
        all_ablation_results.append(res_full)

        # Skenario 2: PHOG Saja (Tanpa SWT)
        print("  [2/4] Ekstraksi & Evaluasi Skenario 2: PHOG Saja (Tanpa SWT + LDA)...")
        X_phog = extract_phog_only_features(images)
        res_phog = evaluate_pipeline(X_phog, y, use_lda=True)
        res_phog.update({
            "dataset": name,
            "scenario": "PHOG Saja (+ LDA)",
            "feature_dim": int(X_phog.shape[1]),
            "use_lda": True,
            "description": "Ablasi Wavelet (PHOG diekstrak dari citra asli mentah)",
        })
        all_ablation_results.append(res_phog)

        # Skenario 3: SWT Saja (Tanpa PHOG)
        print("  [3/4] Ekstraksi & Evaluasi Skenario 3: SWT Saja (Deskriptor Subband + LDA)...")
        X_swt = extract_swt_only_features(images)
        res_swt = evaluate_pipeline(X_swt, y, use_lda=True)
        res_swt.update({
            "dataset": name,
            "scenario": "SWT Saja (+ LDA)",
            "feature_dim": int(X_swt.shape[1]),
            "use_lda": True,
            "description": "Ablasi PHOG (Statistik subband A1, H1, V1, D1 tanpa piramida)",
        })
        all_ablation_results.append(res_swt)

        # Skenario 4: Tanpa LDA (SWT A1 + PHOG 680-D langsung ke SVM-RBF)
        print("  [4/4] Evaluasi Skenario 4: Tanpa LDA (SWT+PHOG 680-D langsung ke SVM)...")
        res_nolda = evaluate_pipeline(X_full, y, use_lda=False)
        res_nolda.update({
            "dataset": name,
            "scenario": "Tanpa LDA (SWT+PHOG langsung)",
            "feature_dim": int(X_full.shape[1]),
            "use_lda": False,
            "description": "Ablasi Reduksi Dimensi (Fitur 680-D langsung ke classifier)",
        })
        all_ablation_results.append(res_nolda)

    # Simpan ke CSV & JSON
    df = pd.DataFrame(all_ablation_results)
    cols_order = [
        "dataset", "scenario", "feature_dim", "use_lda",
        "mean_accuracy", "std_accuracy", "macro_f1", "macro_precision", "macro_recall", "mean_inference_ms", "description"
    ]
    df = df[cols_order]

    csv_path = reports_dir / "ablation_study.csv"
    json_path = reports_dir / "ablation_study.json"

    df.to_csv(csv_path, index=False)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_ablation_results, f, indent=2)

    # Cetak Tabel Rapi
    print("\n" + "=" * 76)
    print("  TABEL HASIL STUDI ABLASI FITUR (BAB 4 READY)")
    print("=" * 76)
    display_df = df.copy()
    display_df["Akurasi (%)"] = display_df.apply(lambda r: f"{r['mean_accuracy']:.2f} ± {r['std_accuracy']:.2f}", axis=1)
    display_df["Macro F1 (%)"] = display_df["macro_f1"].apply(lambda v: f"{v:.2f}")
    display_df["Inferensi (ms)"] = display_df["mean_inference_ms"].apply(lambda v: f"{v:.3f}")
    
    print(display_df[["dataset", "scenario", "feature_dim", "Akurasi (%)", "Macro F1 (%)", "Inferensi (ms)"]].to_string(index=False))
    print("=" * 76)

    # Visualisasi Komparasi Bar Chart
    plot_path = figures_dir / "ablation_comparison.png"
    plt.figure(figsize=(10, 6))

    scenarios = ["Proposed (SWT+PHOG + LDA)", "PHOG Saja (+ LDA)", "SWT Saja (+ LDA)", "Tanpa LDA (SWT+PHOG langsung)"]
    labels_clean = ["Proposed Full\n(SWT+PHOG+LDA)", "PHOG Saja\n(Tanpa SWT)", "SWT Saja\n(Tanpa PHOG)", "Tanpa LDA\n(Langsung 680-D)"]
    x = np.arange(len(scenarios))
    width = 0.35

    ck_rows = df[df["dataset"] == "CK+"].set_index("scenario")
    jaffe_rows = df[df["dataset"] == "JAFFE"].set_index("scenario")

    ck_acc = [ck_rows.loc[s]["mean_accuracy"] if s in ck_rows.index else 0.0 for s in scenarios]
    jaffe_acc = [jaffe_rows.loc[s]["mean_accuracy"] if s in jaffe_rows.index else 0.0 for s in scenarios]

    plt.bar(x - width / 2, ck_acc, width, label="Dataset CK+", color="#1f77b4")
    plt.bar(x + width / 2, jaffe_acc, width, label="Dataset JAFFE", color="#ff7f0e")

    plt.title("Studi Ablasi: Perbandingan Akurasi Representasi Fitur & LDA (A2 M14)", fontsize=13, pad=12)
    plt.ylabel("Akurasi Rata-rata 5-Fold CV (%)", fontsize=11)
    plt.xticks(x, labels_clean, fontsize=9)
    plt.ylim(60, 105)
    plt.grid(axis="y", linestyle="--", alpha=0.6)
    plt.legend(loc="lower right")

    for i in range(len(scenarios)):
        if ck_acc[i] > 0:
            plt.text(x[i] - width / 2, ck_acc[i] + 0.8, f"{ck_acc[i]:.1f}%", ha="center", fontsize=8, fontweight="bold")
        if jaffe_acc[i] > 0:
            plt.text(x[i] + width / 2, jaffe_acc[i] + 0.8, f"{jaffe_acc[i]:.1f}%", ha="center", fontsize=8, fontweight="bold")

    plt.tight_layout()
    plt.savefig(plot_path, dpi=200)
    plt.close()

    print(f"\n[SIMPAN] Tabel CSV     : {csv_path}")
    print(f"[SIMPAN] Data JSON     : {json_path}")
    print(f"[SIMPAN] Grafik Bar    : {plot_path}")


if __name__ == "__main__":
    run_ablation_study()
