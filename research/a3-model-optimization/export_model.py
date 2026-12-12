"""
Skrip Ekspor Parameter Model Terlatih ke Format .npz (Divisi A3) - TA-PCVK.

Perbaikan Anti-Overfitting & Model Gabungan CK+ + JAFFE:
1. Menggunakan Regularized LDA: LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto")
   (Ledoit-Wolf shrinkage) untuk mencegah bobot LDA meledak (sebelumnya ±5500 -> kini ±55)
   dan meningkatkan generalisasi ke wajah baru (subject-independent) secara signifikan.
2. Melatih model gabungan CK+ (981 citra) + JAFFE (213 citra) = 1.194 citra, 8 kelas
   (anger, contempt, disgust, fear, happy, neutral, sadness, surprise) -> 7 komponen LDA.
3. Hyperparameter (C*, sigma*) dituning dengan Algoritma Jaya pada validasi
   Subject-Independent (StratifiedGroupKFold) agar optimal untuk wajah baru saat demo.
4. Mengekspor seluruh bobot (LDA + StandardScaler + OvO LS-SVM) ke format .npz
   dan menyalin model gabungan + inference.py ke folder app/ untuk Divisi A4.

Referensi:
Kar, N.B., Nayak, D.R., Babu, K.S., & Zhang, Y.-D. (2021).
A hybrid feature descriptor with Jaya optimised least squares SVM for facial expression recognition.
"""

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

from baseline import load_config
from inference import FERInferenceEngine
from lssvm import OneVsOneLSSVMClassifier
from optimizers import JayaOptimizer


def make_regularized_lda(shrinkage: Any = "auto") -> LinearDiscriminantAnalysis:
    """
    Membangun LDA teregularisasi (Ledoit-Wolf shrinkage) untuk mencegah overfitting
    pada ruang fitur berdimensi tinggi (680-D).
    """
    return LinearDiscriminantAnalysis(solver="eigen", shrinkage=shrinkage)


def extract_lda_arrays(
    lda: LinearDiscriminantAnalysis, n_features: int, n_components: int
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Mengekstrak matriks proyeksi (680, n_components) dan vektor pusat xbar (680,)
    secara akurat untuk solver 'svd' maupun 'eigen'.

    Catatan:
    - Untuk solver='svd', transform(X) = (X - lda.xbar_) @ lda.scalings_[:, :n_comp]
    - Untuk solver='eigen', transform(X) = X @ lda.scalings_[:, :n_comp] (xbar = 0)
    """
    scalings = np.real(lda.scalings_[:, :n_components]).astype(np.float64)
    if hasattr(lda, "xbar_") and lda.xbar_ is not None:
        xbar = np.asarray(lda.xbar_, dtype=np.float64)
    else:
        xbar = np.zeros(n_features, dtype=np.float64)
    return scalings, xbar


def load_combined_dataset(
    ck_path: Path, jaffe_path: Path
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """
    Menggabungkan fitur 680-D dari CK+ (981 citra, 7 kelas) dan JAFFE (213 citra, 7 kelas)
    menjadi satu dataset terpadu (1.194 citra, 8 kelas: termasuk 'contempt' dan 'neutral').
    """
    ck = np.load(ck_path)
    jf = np.load(jaffe_path)

    ck_classes = [str(c) for c in ck["class_names"]]
    jf_classes = [str(c) for c in jf["class_names"]]
    unified_classes = sorted(set(ck_classes) | set(jf_classes))
    c2i = {c: idx for idx, c in enumerate(unified_classes)}

    y_ck = np.array([c2i[ck_classes[int(i)]] for i in ck["y"]], dtype=np.int64)
    y_jf = np.array([c2i[jf_classes[int(i)]] for i in jf["y"]], dtype=np.int64)

    X_all = np.vstack([ck["F"].astype(np.float64), jf["F"].astype(np.float64)])
    y_all = np.concatenate([y_ck, y_jf])
    subjects_all = np.array(
        [f"ck_{s}" for s in ck["subjects"]] + [f"jaffe_{s}" for s in jf["subjects"]]
    )
    sources_all = np.array(["ck"] * len(y_ck) + ["jaffe"] * len(y_jf))

    return X_all, y_all, subjects_all, sources_all, unified_classes


def tune_hyperparameters_jaya(
    X: np.ndarray,
    y: np.ndarray,
    subjects: np.ndarray,
    shrinkage: Any = "auto",
    pop_size: int = 8,
    max_iter: int = 15,
    random_state: int = 42,
) -> Tuple[float, float, float]:
    """
    Menala (C*, sigma*) menggunakan Algoritma Jaya dengan inner 3-fold
    Subject-Independent CV (StratifiedGroupKFold) agar optimal pada wajah baru.
    """
    sgkf = StratifiedGroupKFold(n_splits=3)
    precomputed_folds = []

    # Precompute LDA + Scaler per fold agar evaluasi fitness Jaya sangat cepat
    for tr_idx, va_idx in sgkf.split(X, y, groups=subjects):
        lda = make_regularized_lda(shrinkage=shrinkage)
        X_tr_l = lda.fit_transform(X[tr_idx], y[tr_idx])
        X_va_l = lda.transform(X[va_idx])

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr_l)
        X_va_s = scaler.transform(X_va_l)
        precomputed_folds.append((X_tr_s, y[tr_idx], X_va_s, y[va_idx]))

    def fitness(params: np.ndarray) -> float:
        C_val = float(2.0 ** params[0])
        sigma_val = float(2.0 ** params[1])
        accs = []
        for X_tr_s, y_tr, X_va_s, y_va in precomputed_folds:
            clf = OneVsOneLSSVMClassifier(gamma=C_val, sigma=sigma_val, kernel="rbf")
            clf.fit(X_tr_s, y_tr)
            accs.append(clf.score(X_va_s, y_va))
        return float(np.mean(accs))

    # Batas pencarian: C in [2^-2, 2^5], sigma in [2^1, 2^4] (hindari sigma terlalu sempit)
    bounds = [(-2.0, 5.0), (1.0, 4.0)]
    jaya = JayaOptimizer(
        bounds=bounds,
        pop_size=pop_size,
        max_iter=max_iter,
        random_state=random_state,
        maximize=True,
    )
    res = jaya.optimize(fitness)
    best_C = float(2.0 ** res.best_params[0])
    best_sigma = float(2.0 ** res.best_params[1])
    return best_C, best_sigma, float(res.best_fitness)


def evaluate_model_cv(
    X: np.ndarray,
    y: np.ndarray,
    subjects: np.ndarray,
    sources: np.ndarray,
    gamma: float,
    sigma: float,
    shrinkage: Any = "auto",
) -> Dict[str, Any]:
    """
    Mengevaluasi pipeline Regularized LDA + StandardScaler + OvO LS-SVM
    pada dua protokol:
    1. 5-Fold Stratified CV (acak)
    2. 5-Fold Subject-Independent CV (wajah orang baru)
    """
    report: Dict[str, Any] = {}

    for proto_name, splitter in [
        ("stratified_5fold", StratifiedKFold(n_splits=5, shuffle=True, random_state=42)),
        ("subject_independent_5fold", StratifiedGroupKFold(n_splits=5)),
    ]:
        all_true, all_pred, all_src, all_conf = [], [], [], []
        split_iter = (
            splitter.split(X, y, groups=subjects)
            if proto_name == "subject_independent_5fold"
            else splitter.split(X, y)
        )

        for tr_idx, te_idx in split_iter:
            lda = make_regularized_lda(shrinkage=shrinkage)
            X_tr_l = lda.fit_transform(X[tr_idx], y[tr_idx])
            X_te_l = lda.transform(X[te_idx])

            sc = StandardScaler()
            X_tr_s = sc.fit_transform(X_tr_l)
            X_te_s = sc.transform(X_te_l)

            clf = OneVsOneLSSVMClassifier(gamma=gamma, sigma=sigma, kernel="rbf")
            clf.fit(X_tr_s, y[tr_idx])

            _, scores = clf.decision_function(X_te_s)
            preds = clf.predict(X_te_s)
            exp_s = np.exp(scores - np.max(scores, axis=1, keepdims=True))
            probs = exp_s / np.sum(exp_s, axis=1, keepdims=True)

            all_true.append(y[te_idx])
            all_pred.append(preds)
            all_src.append(sources[te_idx])
            all_conf.append(probs.max(axis=1))

        y_t = np.concatenate(all_true)
        y_p = np.concatenate(all_pred)
        s_a = np.concatenate(all_src)
        c_a = np.concatenate(all_conf)

        m_ck = s_a == "ck"
        m_jf = s_a == "jaffe"

        report[proto_name] = {
            "overall_acc": round(float(np.mean(y_p == y_t) * 100.0), 2),
            "ck_acc": round(float(np.mean(y_p[m_ck] == y_t[m_ck]) * 100.0), 2),
            "jaffe_acc": round(float(np.mean(y_p[m_jf] == y_t[m_jf]) * 100.0), 2),
            "mean_confidence": round(float(np.mean(c_a) * 100.0), 2),
            "median_confidence": round(float(np.median(c_a) * 100.0), 2),
        }

    return report


def export_arrays_to_npz(
    X: np.ndarray,
    y: np.ndarray,
    class_names: List[str],
    output_path: Path,
    gamma: float,
    sigma: float,
    shrinkage: Any = "auto",
    dataset_label: str = "custom",
) -> Path:
    """
    Melatih pipeline Regularized LDA -> StandardScaler -> OvO LS-SVM
    pada (X, y) dan menyimpannya ke .npz terkompresi beserta verifikasi paritas 100%.
    """
    # TAHAP 7 — Pelatihan Model Final & Ekspor ke .npz untuk Web A4
    # 1. Proyeksi Regularized LDA (Ledoit-Wolf shrinkage -> cegah overfitting)
    lda = make_regularized_lda(shrinkage=shrinkage)
    X_lda = lda.fit_transform(X, y)
    n_comp = X_lda.shape[1]
    lda_scalings, lda_xbar = extract_lda_arrays(lda, X.shape[1], n_comp)

    # 2. Standarisasi Fitur LDA (mean=0, std=1)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_lda)

    # 3. Classifier OvO LS-SVM
    clf = OneVsOneLSSVMClassifier(gamma=gamma, sigma=sigma, kernel="rbf")
    clf.fit(X_scaled, y)

    # 4. Kumpulkan seluruh array untuk ekspor .npz
    export_dict: Dict[str, Any] = {
        "lda_scalings": lda_scalings,
        "lda_xbar": lda_xbar,
        "scaler_mean": scaler.mean_.astype(np.float64),
        "scaler_scale": scaler.scale_.astype(np.float64),
        "class_names": np.array(class_names),
        "gamma": float(gamma),
        "sigma": float(sigma),
        "kernel": "rbf",
        "lda_solver": "eigen",
        "lda_shrinkage": str(shrinkage),
        "dataset": dataset_label,
        "num_classes": len(class_names),
        "num_features_raw": X.shape[1],
        "num_components_lda": n_comp,
    }

    for (c1, c2), bin_clf in clf.classifiers_.items():
        prefix = f"pair_{c1}_{c2}_"
        export_dict[f"{prefix}alpha"] = bin_clf.alpha_.astype(np.float64)
        export_dict[f"{prefix}b"] = float(bin_clf.b_)
        export_dict[f"{prefix}X"] = bin_clf.X_train_.astype(np.float64)
        export_dict[f"{prefix}y"] = bin_clf.y_train_encoded_.astype(np.float64)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **export_dict)
    print(
        f"[EXPORT] {dataset_label} -> {output_path} "
        f"(ukuran: {output_path.stat().st_size / 1024:.1f} KB | "
        f"{len(class_names)} kelas | {n_comp} fitur LDA | "
        f"C={gamma:.2f}, sigma={sigma:.2f} | "
        f"lda_scalings range=[{lda_scalings.min():.1f}, {lda_scalings.max():.1f}])"
    )

    # 5. Verifikasi paritas engine inferensi murni NumPy terhadap model asli
    engine = FERInferenceEngine(output_path)
    engine_preds, _, probs = engine.predict(X)
    orig_preds = clf.predict(X_scaled)
    np.testing.assert_array_equal(
        engine_preds,
        orig_preds,
        err_msg="Paritas engine inferensi tidak cocok dengan model asli!",
    )
    acc = float(np.mean(engine_preds == y)) * 100.0
    mean_conf = float(np.mean(probs.max(axis=1))) * 100.0
    print(
        f"[VERIFIKASI] Paritas 100% cocok! In-sample Acc: {acc:.2f}% | "
        f"Mean Conf: {mean_conf:.2f}%"
    )
    return output_path


def train_and_export_model(
    features_path: Path,
    output_path: Path,
    gamma: float = 10.0,
    sigma: float = 4.0,
    config: Optional[Dict[str, Any]] = None,
    shrinkage: Any = "auto",
) -> Path:
    """Melatih & mengekspor pipeline pada satu dataset .npz."""
    data = np.load(features_path)
    X = data["F"].astype(np.float64)
    y = data["y"]
    class_names = [str(c) for c in data["class_names"]]
    return export_arrays_to_npz(
        X, y, class_names, output_path, gamma=gamma, sigma=sigma,
        shrinkage=shrinkage, dataset_label=features_path.stem
    )


def main():
    config = load_config()
    repo_root = Path(__file__).resolve().parents[2]

    ck_feat_path = repo_root / config["paths"]["ck_features"]
    jaffe_feat_path = repo_root / config["paths"]["jaffe_features"]
    reports_models_dir = repo_root / config["paths"]["a3_reports_dir"]
    app_dir = repo_root / "app"

    # 1. Muat & gabungkan CK+ + JAFFE (1.194 citra, 8 kelas, 128 subjek)
    X_comb, y_comb, subj_comb, src_comb, classes_comb = load_combined_dataset(
        ck_feat_path, jaffe_feat_path
    )
    print(
        f"[DATASET GABUNGAN] {X_comb.shape[0]} citra | {X_comb.shape[1]} fitur | "
        f"{len(classes_comb)} kelas: {classes_comb}"
    )

    # 2. Tuning hyperparameter (C*, sigma*) pakai Jaya pada Subject-Independent 3-Fold CV
    print("\n[JAYA TUNING] Mencari (C*, sigma*) optimal untuk generalisasi wajah baru...")
    best_C, best_sigma, best_inner_acc = tune_hyperparameters_jaya(
        X_comb, y_comb, subj_comb, shrinkage="auto", pop_size=8, max_iter=15, random_state=42
    )
    print(
        f"[JAYA SELESAI] Best C={best_C:.4f}, Best sigma={best_sigma:.4f} "
        f"(Inner Subject-Independent 3-Fold Acc: {best_inner_acc * 100:.2f}%)"
    )

    # 3. Evaluasi lengkap model gabungan (5-Fold Acak & 5-Fold Subject-Independent)
    print("\n[EVALUASI] Menjalankan 5-Fold Stratified CV & 5-Fold Subject-Independent CV...")
    cv_report = evaluate_model_cv(
        X_comb, y_comb, subj_comb, src_comb,
        gamma=best_C, sigma=best_sigma, shrinkage="auto"
    )
    for proto, stats in cv_report.items():
        print(
            f"  {proto:26s} | Overall={stats['overall_acc']:5.2f}% | "
            f"CK+={stats['ck_acc']:5.2f}% | JAFFE={stats['jaffe_acc']:5.2f}% | "
            f"MeanConf={stats['mean_confidence']:5.2f}% (Med={stats['median_confidence']:5.2f}%)"
        )

    # Simpan laporan evaluasi model gabungan ke JSON
    eval_json_path = reports_models_dir / "model_combined_evaluation.json"
    with open(eval_json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset": "CK+ + JAFFE (Combined 8 classes)",
                "num_samples": int(X_comb.shape[0]),
                "num_classes": len(classes_comb),
                "class_names": classes_comb,
                "lda_config": {"solver": "eigen", "shrinkage": "auto", "n_components": 7},
                "jaya_best_params": {
                    "gamma_C": round(best_C, 4),
                    "sigma": round(best_sigma, 4),
                    "inner_subject_independent_acc": round(best_inner_acc * 100.0, 2),
                },
                "cv_evaluation": cv_report,
            },
            f,
            indent=2,
        )
    print(f"[LAPORAN] Evaluasi model gabungan disimpan ke: {eval_json_path}")

    # 4. Ekspor model gabungan + model per dataset (semua dengan Regularized LDA)
    print("\n[EKSPOR MODEL]")
    comb_model_path = reports_models_dir / "model_combined.npz"
    export_arrays_to_npz(
        X_comb, y_comb, classes_comb, comb_model_path,
        gamma=best_C, sigma=best_sigma, shrinkage="auto", dataset_label="CK+ + JAFFE"
    )

    ck_model_path = reports_models_dir / "model_ck.npz"
    train_and_export_model(
        ck_feat_path, ck_model_path, gamma=best_C, sigma=best_sigma, config=config, shrinkage="auto"
    )

    jaffe_model_path = reports_models_dir / "model_jaffe.npz"
    train_and_export_model(
        jaffe_feat_path, jaffe_model_path, gamma=best_C, sigma=best_sigma, config=config, shrinkage="auto"
    )

    # 5. Jadikan model gabungan CK+ + JAFFE sebagai default di reports/a3-models/model.npz dan app/model.npz
    default_model_path = reports_models_dir / "model.npz"
    shutil.copyfile(comb_model_path, default_model_path)
    print(f"\n[DEFAULT] Model gabungan disalin ke: {default_model_path}")

    app_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(comb_model_path, app_dir / "model.npz")
    shutil.copyfile(
        Path(__file__).resolve().parent / "inference.py",
        app_dir / "inference.py",
    )
    print(f"[A4 HANDOFF] app/model.npz (CK++JAFFE 8 kelas) & app/inference.py berhasil diperbarui!")


if __name__ == "__main__":
    main()
