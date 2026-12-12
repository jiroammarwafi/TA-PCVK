"""
Unit test suite untuk praproses A1 (Divisi A1).

Memverifikasi bahwa implementasi praproses hanya ada di satu tempat
(`research/a1-data-preprocessing/face_detect.py`) dan dipakai bersama oleh
notebook A1 serta aplikasi web.

Cakupan:
1. `preprocess_image()` menghasilkan citra 128x128 uint8.
2. Deteksi dilakukan pada resolusi kerja minimal 128 (CK+ 48x48).
3. `preprocess_face()` (alias lama) identik dengan `preprocess_image()`.
4. Aplikasi web (`app.main.crop_and_preprocess_face`) memakai fungsi yang sama
   sehingga citranya identik dengan artefak A1.
5. Artefak `data/a1-preprocessing/*.npz` dapat direproduksi persis dari citra
   mentah (test di-skip bila dataset tidak tersedia).
"""

from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "research" / "a1-data-preprocessing"))
sys.path.insert(0, str(REPO_ROOT))

import face_detect  # noqa: E402

DATASET_DIR = REPO_ROOT.parent / "dataset"
CK_DIR = DATASET_DIR / "ck+"
JAFFE_DIR = DATASET_DIR / "jaffe"
A1_DIR = REPO_ROOT / "data" / "a1-preprocessing"


def _random_gray(h=128, w=128, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.random((h, w)) * 255).astype(np.uint8)


def test_preprocess_image_menghasilkan_128_uint8():
    out, info = face_detect.preprocess_image(
        _random_gray(200, 160), return_info=True
    )
    assert out.shape == (128, 128)
    assert out.dtype == np.uint8
    assert out.min() >= 0 and out.max() <= 255
    assert set(info) >= {"face_detected", "n_faces", "work_shape", "output_shape"}


def test_citra_kecil_dinaikkan_ke_resolusi_kerja():
    kecil = _random_gray(48, 48, seed=1)
    _, info = face_detect.preprocess_image(kecil, return_info=True)
    assert info["work_shape"] == (128, 128), (
        "CK+ 48x48 harus dideteksi pada resolusi kerja 128x128"
    )


def test_alias_preprocess_face_identik():
    img = _random_gray(96, 96, seed=2)
    a = face_detect.preprocess_image(img)
    b = face_detect.preprocess_face(img)
    assert np.array_equal(a, b)


def test_grayscale_dan_bgr_memberi_hasil_sama():
    gray = _random_gray(128, 128, seed=3)
    bgr = np.dstack([gray, gray, gray])
    assert np.array_equal(
        face_detect.preprocess_image(gray), face_detect.preprocess_image(bgr)
    )


def test_aplikasi_web_memakai_fungsi_yang_sama():
    """Wrapper di app/main.py tidak boleh punya logika praproses sendiri."""
    from app import main as app_main

    img = _random_gray(240, 320, seed=4)
    app_out, app_info = app_main.crop_and_preprocess_face(img)
    ref_out, ref_info = face_detect.preprocess_image(img, size=128, return_info=True)

    assert np.array_equal(app_out, ref_out)
    assert app_info["face_detected"] == ref_info["face_detected"]
    assert app_info["n_faces"] == ref_info["n_faces"]


@pytest.mark.skipif(not CK_DIR.exists(), reason="dataset CK+ tidak tersedia")
def test_artefak_ck_dapat_direproduksi_persis():
    import cv2

    data = np.load(A1_DIR / "ck_preprocessed.npz", allow_pickle=True)
    X = data["X"]
    files = sorted(p for p in CK_DIR.rglob("*.png"))

    for i in range(min(10, len(X))):
        raw = cv2.imread(str(files[i]), cv2.IMREAD_COLOR)
        pp = face_detect.preprocess_image(raw, size=128)
        assert np.array_equal(pp, X[i]), (
            f"citra #{i} ({files[i].name}) tidak identik dengan artefak A1"
        )


@pytest.mark.skipif(not JAFFE_DIR.exists(), reason="dataset JAFFE tidak tersedia")
def test_artefak_jaffe_dapat_direproduksi_persis():
    import cv2

    data = np.load(A1_DIR / "jaffe_preprocessed.npz", allow_pickle=True)
    X = data["X"]
    files = sorted(
        p for p in JAFFE_DIR.rglob("*") if p.suffix.lower() in {".png", ".tif", ".tiff"}
    )

    for i in range(min(10, len(X))):
        raw = cv2.imread(str(files[i]), cv2.IMREAD_COLOR)
        pp = face_detect.preprocess_image(raw, size=128)
        assert np.array_equal(pp, X[i]), (
            f"citra #{i} ({files[i].name}) tidak identik dengan artefak A1"
        )
