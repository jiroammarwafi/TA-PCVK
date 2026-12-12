"""
Unit test suite untuk skrip display proyeksi LDA (Divisi A3).

Memverifikasi bahwa `research/pipeline/03a-a3-lda-projection-display.py`
menampilkan angka yang benar-benar konsisten dengan pipeline A3/A4.

Cakupan:
1. Modul dapat dimuat dan fungsi utilitasnya bekerja.
2. LDA memproyeksikan 680-D menjadi tepat `C-1` komponen.
3. Proyeksi manual `(F - xbar) @ scalings` sama dengan `lda.transform`.
4. Paritas parameter LDA terhadap `app/model.npz` (model yang dipakai web).
5. Fisher ratio naik setelah reduksi LDA.
6. Skrip berjalan end-to-end (`--no-figures`) tanpa error.
"""

from pathlib import Path
import importlib.util
import subprocess
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "research" / "pipeline" / "03a-a3-lda-projection-display.py"
FEATURES_CK = REPO_ROOT / "data" / "a2-features" / "ck_features.npz"
MODEL_CK = REPO_ROOT / "app" / "model.npz"


def _load_module():
    spec = importlib.util.spec_from_file_location("lda_display", str(SCRIPT_PATH))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def lda_display():
    if not SCRIPT_PATH.exists():
        pytest.skip("skrip 03a-a3-lda-projection-display.py tidak tersedia")
    return _load_module()


@pytest.fixture(scope="module")
def ck_features():
    if not FEATURES_CK.exists():
        pytest.skip("artefak ck_features.npz tidak tersedia")
    data = np.load(FEATURES_CK, allow_pickle=True)
    return np.asarray(data["F"], dtype=np.float64), np.asarray(data["y"])


def test_skrip_ada_dan_dapat_dimuat(lda_display):
    assert callable(lda_display.main)
    assert callable(lda_display.fisher_ratio)
    assert callable(lda_display.align_signs)


def test_lda_menghasilkan_c_minus_1_komponen(lda_display, ck_features):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

    F, y = ck_features
    n_classes = len(np.unique(y))
    Z = LinearDiscriminantAnalysis(solver="svd").fit_transform(F, y)
    assert Z.shape == (len(F), n_classes - 1) == (981, 6)


def test_proyeksi_manual_sama_dengan_transform(lda_display, ck_features):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

    F, y = ck_features
    lda = LinearDiscriminantAnalysis(solver="svd")
    Z = lda.fit_transform(F, y)
    manual = (F - lda.xbar_) @ lda.scalings_
    assert np.allclose(manual, Z, atol=1e-8)


def test_paritas_parameter_dengan_model_web(lda_display, ck_features):
    if not MODEL_CK.exists():
        pytest.skip("app/model.npz tidak tersedia")

    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

    F, y = ck_features
    lda = LinearDiscriminantAnalysis(solver="svd")
    Z = lda.fit_transform(F, y)

    model = np.load(MODEL_CK, allow_pickle=True)
    scalings = np.asarray(model["lda_scalings"], dtype=np.float64)
    xbar = np.asarray(model["lda_xbar"], dtype=np.float64)

    assert scalings.shape == (680, 6)
    assert xbar.shape == (680,)

    Z_model = (F - xbar) @ scalings
    Z_model, _ = lda_display.align_signs(Z, Z_model)
    assert np.max(np.abs(Z_model - Z)) < 1e-6


def test_fisher_ratio_naik_setelah_lda(lda_display, ck_features):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

    F, y = ck_features
    Z = LinearDiscriminantAnalysis(solver="svd").fit_transform(F, y)
    assert lda_display.fisher_ratio(Z, y) > lda_display.fisher_ratio(F, y)


def test_align_signs_menyejajarkan_kolom_terbalik(lda_display):
    rng = np.random.default_rng(0)
    reference = rng.normal(size=(50, 6))
    other = reference.copy()
    other[:, 2] *= -1.0
    other[:, 4] *= -1.0

    aligned, flipped = lda_display.align_signs(reference, other)
    assert np.allclose(aligned, reference)
    assert flipped == [3, 5]


def test_resolve_sample_indices_auto_satu_per_kelas(lda_display, ck_features):
    F, y = ck_features
    feats = {"y": y, "class_names": [str(c) for c in np.unique(y)], "subjects": None}
    indices, mode = lda_display.resolve_sample_indices(feats, ["auto"])

    assert mode == "auto"
    assert len(indices) == len(np.unique(y)) == 7
    # setiap index harus mewakili kelas yang berbeda
    assert len({int(y[i]) for i in indices}) == 7
    # CK+ diurutkan per kelas: index 0 adalah anger, index 135 contempt
    assert indices[0] == 0
    assert indices[1] == 135


def test_resolve_sample_indices_manual_dan_all(lda_display, ck_features):
    F, y = ck_features
    feats = {"y": y, "class_names": ["a"] * 7, "subjects": None}

    manual, mode = lda_display.resolve_sample_indices(feats, ["0", "500"])
    assert mode == "manual"
    assert manual == [0, 500]

    allidx, mode_all = lda_display.resolve_sample_indices(feats, ["all"])
    assert mode_all == "all"
    assert len(allidx) == len(y)


def test_skrip_berjalan_end_to_end_tanpa_figures():
    if not SCRIPT_PATH.exists():
        pytest.skip("skrip tidak tersedia")
    if not FEATURES_CK.exists():
        pytest.skip("artefak ck_features.npz tidak tersedia")

    result = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--no-figures", "--datasets", "ck"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(REPO_ROOT),
    )
    assert result.returncode == 0, result.stderr[-2000:]
    out = result.stdout
    assert "BAGIAN 0 — DATA YANG MASUK LDA" in out
    assert "BAGIAN 3 — NILAI AKHIR" in out
    assert "Cocok (toleransi 1e-6): True" in out
    assert "(981, 680) -> (981, 6)" in out
    # default 'auto' harus menampilkan ketujuh kelas, bukan dua sampel anger
    assert "1 sampel tiap kelas, otomatis (7 sampel)" in out
    for kelas in ["anger", "contempt", "disgust", "fear", "happy", "sadness", "surprise"]:
        assert f"kelas={kelas}" in out, f"kelas {kelas} tidak muncul di output"
