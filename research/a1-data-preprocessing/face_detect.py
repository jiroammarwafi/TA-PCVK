"""
Deteksi wajah Viola-Jones untuk praproses (A1) dan aplikasi web (A4).

Replikasi Jurnal:
Kar, N.B., Nayak, D.R., Babu, K.S., & Zhang, Y.-D. (2021).
"A hybrid feature descriptor with Jaya optimised least squares SVM for
facial expression recognition", IET Image Processing, 15(7), 1471-1483.
DOI: 10.1049/ipr2.12118

Jurnal, bagian 4.1 (hal. 1475):
    "... Then, Viola and Jones algorithm [3] has been utilised for
    identification of the face area. Thereafter, the detected face area is
    cropped and standardised to obtain 128 x 128 size output images."

Modul ini menyediakan:
1. load_cascade()        -> pemuat Haar cascade frontalface (cached)
2. detect_faces(gray)    -> daftar bounding box wajah
3. crop_face(gray)       -> potong area wajah persegi + margin
4. detect_and_crop_face(img) -> langkah deteksi+crop pipeline A1
5. preprocess_image(img) -> grayscale -> Viola-Jones -> crop -> resize -> equalize

Modul ini adalah **satu-satunya sumber** implementasi praproses: notebook A1
(`01-a1-preprocessing.ipynb`) dan aplikasi web (`app/main.py`) sama-sama
memanggil `preprocess_image()` dari sini, sehingga citra yang dilihat model
saat latih dan saat inferensi dihasilkan oleh kode yang identik.

Catatan penting:
- OpenCV 5 menghapus `cv2.CascadeClassifier` beserta berkas XML-nya, sehingga
  modul ini mensyaratkan `opencv-python` 4.x (lihat requirements.txt).
- `fallback=True` membuat citra tanpa wajah terdeteksi tetap diproses apa adanya
  (langsung resize). Ini menjaga agar dataset yang sudah ter-crop rapat
  (CK+ ter-align landmark, JAFFE pre-cropped) tidak rusak bila detektor gagal.
- Deteksi dilakukan pada resolusi kerja minimal 128x128. CK+ asli hanya 48x48;
  deteksi langsung pada 48x48 hanya berhasil ~77%, sedangkan pada 128x128
  mencapai ~99.7%.
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

DEFAULT_MARGIN = 0.0
CASCADE_FILE = "haarcascade_frontalface_default.xml"

# Resolusi kerja minimum untuk deteksi wajah (lihat catatan di atas).
WORK_SIZE = 128

# Ukuran keluaran standar pipeline (jurnal: 128 x 128).
OUTPUT_SIZE = 128

_cascade_cache: Optional[cv2.CascadeClassifier] = None


def load_cascade() -> cv2.CascadeClassifier:
    """Muat Haar cascade frontalface sekali saja (di-cache pada level modul)."""
    global _cascade_cache
    if _cascade_cache is None:
        path = cv2.data.haarcascades + CASCADE_FILE
        cascade = cv2.CascadeClassifier(path)
        if cascade.empty():
            raise RuntimeError(
                f"Haar cascade gagal dimuat dari '{path}'. "
                "Pastikan opencv-python versi 4.x terpasang (OpenCV 5 menghapus "
                "CascadeClassifier dan berkas XML-nya)."
            )
        _cascade_cache = cascade
    return _cascade_cache


def detect_faces(
    gray: np.ndarray,
    scale_factor: float = 1.1,
    min_neighbors: int = 5,
    min_size: int = 20,
) -> List[Tuple[int, int, int, int]]:
    """Deteksi wajah Viola-Jones pada citra grayscale.

    Returns:
        Daftar (x, y, w, h), terurut dari wajah terbesar. Kosong bila tidak ada.
    """
    cascade = load_cascade()
    faces = cascade.detectMultiScale(
        gray,
        scaleFactor=scale_factor,
        minNeighbors=min_neighbors,
        minSize=(min_size, min_size),
    )
    boxes = [tuple(int(v) for v in b) for b in faces]
    boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
    return boxes


def detect_faces_multiscale(
    gray: np.ndarray,
    working_sides: Sequence[int] = (0, 640, 480, 320),
    **detect_kwargs: Any,
) -> Tuple[List[Tuple[int, int, int, int]], float]:
    """Deteksi wajah dengan beberapa resolusi kerja (khusus jalur aplikasi).

    Viola-Jones gagal pada citra yang sangat besar/blur (mis. foto ponsel yang
    di-upscale): wajah lolos pada resolusi lebih kecil. Fungsi ini mencoba
    resolusi asli lebih dulu, lalu menurunkannya bertahap.

    Args:
        gray: citra grayscale.
        working_sides: sisi terpanjang yang dicoba; 0 berarti resolusi asli.
        detect_kwargs: diteruskan ke detect_faces().

    Returns:
        (boxes, scale) dengan boxes pada koordinat citra asli dan scale adalah
        faktor pengecilan yang dipakai (1.0 bila berhasil pada resolusi asli).
    """
    for side in working_sides:
        if side and max(gray.shape[:2]) <= side:
            continue

        if side:
            scale = side / float(max(gray.shape[:2]))
            work = cv2.resize(
                gray,
                (max(1, int(round(gray.shape[1] * scale))),
                 max(1, int(round(gray.shape[0] * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            scale = 1.0
            work = gray

        boxes = detect_faces(work, **detect_kwargs)
        if boxes:
            if scale == 1.0:
                return boxes, 1.0
            inv = 1.0 / scale
            return (
                [
                    (
                        int(round(x * inv)),
                        int(round(y * inv)),
                        int(round(w * inv)),
                        int(round(h * inv)),
                    )
                    for (x, y, w, h) in boxes
                ],
                scale,
            )

    return [], 1.0


def crop_face(
    gray: np.ndarray,
    margin: float = DEFAULT_MARGIN,
    square: bool = True,
    fallback: bool = True,
    detect_kwargs: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, bool]:
    """Potong area wajah terbesar beserta margin sekelilingnya.

    Args:
        gray: citra grayscale.
        margin: proporsi margin tambahan terhadap sisi wajah (0.15 = 15%).
        square: bila True, hasil crop dibuat persegi (aman untuk resize seragam).
        fallback: bila True dan wajah tidak terdeteksi, kembalikan citra utuh.
        detect_kwargs: parameter tambahan untuk detect_faces().

    Returns:
        (citra_terpotong, terdeteksi)
    """
    kwargs = detect_kwargs or {}
    faces = detect_faces(gray, **kwargs)
    if not faces:
        return (gray.copy(), False) if fallback else (gray, False)

    crop = _crop_box(gray, faces[0], margin=margin, square=square)
    if crop.size == 0:
        return (gray.copy(), False) if fallback else (gray, False)
    return crop, True


def _crop_box(
    gray: np.ndarray,
    box: Tuple[int, int, int, int],
    margin: float = DEFAULT_MARGIN,
    square: bool = True,
) -> np.ndarray:
    """Potong satu bounding box wajah `(x, y, w, h)` beserta marginnya."""
    x, y, w, h = box
    pad = int(max(w, h) * margin)

    if square:
        side = max(w, h) + 2 * pad
        cx, cy = x + w // 2, y + h // 2
        x0 = max(0, cx - side // 2)
        y0 = max(0, cy - side // 2)
        x1 = min(gray.shape[1], x0 + side)
        y1 = min(gray.shape[0], y0 + side)
    else:
        x0 = max(0, x - pad)
        y0 = max(0, y - pad)
        x1 = min(gray.shape[1], x + w + pad)
        y1 = min(gray.shape[0], y + h + pad)

    return gray[y0:y1, x0:x1]


def to_grayscale(img: np.ndarray) -> np.ndarray:
    """Langkah 1 pipeline: pastikan citra satu kanal (grayscale)."""
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def resize_uniform(img: np.ndarray, size: int = OUTPUT_SIZE) -> np.ndarray:
    """Resize ke `size x size` dengan interpolasi adaptif.

    - Downscaling (citra lebih besar dari target) -> INTER_AREA
      (rata-rata area piksel tetangga, hasil halus tanpa aliasing).
    - Upscaling (citra lebih kecil, mis. CK+ 48 -> 128) -> INTER_CUBIC
      (interpolasi bikubik, detail lebih wajar daripada nearest/bilinear).
    """
    h, w = img.shape[:2]
    interp = cv2.INTER_AREA if (h > size or w > size) else cv2.INTER_CUBIC
    return cv2.resize(img, (size, size), interpolation=interp)


def equalize_histogram(img: np.ndarray) -> np.ndarray:
    """Langkah 4 pipeline: histogram equalization (normalisasi kontras)."""
    return cv2.equalizeHist(img)


def _work_image(gray: np.ndarray, size: int) -> np.ndarray:
    """Naikkan citra ke resolusi kerja minimal `size` sebelum deteksi wajah."""
    if min(gray.shape[:2]) >= size:
        return gray
    return cv2.resize(gray, (size, size), interpolation=cv2.INTER_CUBIC)


def detect_and_crop_face(
    img: np.ndarray,
    size: int = WORK_SIZE,
    margin: float = DEFAULT_MARGIN,
    detect_kwargs: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, bool]:
    """Langkah 2 pipeline: deteksi wajah Viola-Jones lalu crop persegi.

    Deteksi dilakukan pada resolusi kerja minimal `size` (default 128) karena
    CK+ asli hanya 48x48. Bila wajah tidak terdeteksi, citra resolusi kerja
    dikembalikan apa adanya (fallback) agar citra yang sudah ter-crop rapat
    tidak rusak.

    Returns:
        (citra_terpotong, terdeteksi)
    """
    gray = to_grayscale(img)
    work = _work_image(gray, size)
    return crop_face(work, margin=margin, fallback=True, detect_kwargs=detect_kwargs)


def preprocess_image(
    img: np.ndarray,
    size: int = OUTPUT_SIZE,
    margin: float = DEFAULT_MARGIN,
    fallback: bool = True,
    return_info: bool = False,
) -> Any:
    """Pipeline praproses lengkap, dipakai bersama oleh A1 dan aplikasi web.

    Urutan (mengikuti jurnal 4.1, dengan deviasi pada normalisasi kontras):

        grayscale -> Viola-Jones (deteksi + crop)
                  -> resize size x size -> histogram equalization

    Args:
        img: citra BGR (3 kanal) atau grayscale (2D).
        size: sisi keluaran (default 128, sesuai jurnal).
        margin: margin crop relatif terhadap sisi wajah.
        fallback: citra tanpa wajah tetap diproses tanpa crop.
        return_info: bila True, kembalikan (citra, info_dict).

    Returns:
        Citra uint8 size x size, atau (citra, info) bila return_info=True.
        `info` berisi `face_detected`, `n_faces`, dan `work_shape`.
    """
    gray = to_grayscale(img)
    work = _work_image(gray, size)

    # Deteksi multi-resolusi: aman untuk citra kecil (A1: 128x128) karena
    # percobaan pengecilan otomatis dilewati, tetapi menyelamatkan foto
    # berukuran besar/blur yang sering gagal dideteksi pada resolusi asli.
    faces, _scale = detect_faces_multiscale(work)
    if faces:
        crop = _crop_box(work, faces[0], margin=margin, square=True)
        detected = crop.size > 0
        if not detected:
            crop = work.copy() if fallback else work
    else:
        crop = work.copy() if fallback else work
        detected = False

    out = equalize_histogram(resize_uniform(crop, size))

    if not return_info:
        return out
    return out, {
        "face_detected": detected,
        "n_faces": len(faces),
        "work_shape": tuple(int(v) for v in work.shape[:2]),
        "output_shape": tuple(int(v) for v in out.shape[:2]),
    }


def preprocess_face(
    img: np.ndarray,
    size: int = OUTPUT_SIZE,
    margin: float = DEFAULT_MARGIN,
    fallback: bool = True,
    return_info: bool = False,
) -> Any:
    """Alias lama dari `preprocess_image()`.

    Dipertahankan agar pemanggil versi sebelumnya tidak rusak. Keduanya kini
    identik: deteksi dilakukan pada resolusi kerja minimal 128x128.
    """
    return preprocess_image(
        img,
        size=size,
        margin=margin,
        fallback=fallback,
        return_info=return_info,
    )


def detection_report(
    images: np.ndarray,
    labels: Optional[Sequence[Any]] = None,
) -> Dict[str, Any]:
    """Hitung laju deteksi wajah pada sekumpulan citra (untuk audit dataset).

    Deteksi dilakukan pada resolusi kerja minimal 128x128 — sama dengan
    `preprocess_image()` — agar laju deteksi yang dilaporkan mencerminkan
    pipeline sebenarnya (CK+ 48x48 tidak terdeteksi bila diuji pada 48x48).
    """
    total = len(images)
    detected = 0
    crop_ratios: List[float] = []

    for i in range(total):
        img = images[i]
        gray = to_grayscale(img)
        work = _work_image(gray, WORK_SIZE)
        faces = detect_faces(work)
        if faces:
            detected += 1
            _, _, w, h = faces[0]
            crop_ratios.append(max(w, h) / float(max(work.shape)))

    ratio = detected / total if total else 0.0
    return {
        "total": total,
        "detected": detected,
        "detection_rate": ratio,
        "median_face_ratio": float(np.median(crop_ratios)) if crop_ratios else 0.0,
    }


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(
        description="Audit laju deteksi wajah Viola-Jones pada artefak A1."
    )
    parser.add_argument(
        "--data-dir",
        default=str(Path(__file__).resolve().parents[2] / "data" / "a1-preprocessing"),
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    summary = {}
    for npz in sorted(data_dir.glob("*_preprocessed.npz")):
        d = np.load(npz, allow_pickle=True)
        rep = detection_report(d["X"])
        summary[npz.stem.replace("_preprocessed", "")] = rep
        print(
            f"{npz.stem:24} {rep['detected']:4d}/{rep['total']:<4d} "
            f"({rep['detection_rate'] * 100:5.1f}%)  "
            f"median wajah = {rep['median_face_ratio']:.2f} x sisi citra"
        )
    print(json.dumps(summary, indent=2))
