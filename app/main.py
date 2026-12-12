"""
Server Web Selaras (FER: Facial Expression Recognition & Mood Recommendation).
Menggunakan Python stdlib (http.server) tanpa dependensi eksternal tambahan.
Model inferensi yang digunakan: CK+ (7 kelas ekspresi).
"""

from http.server import HTTPServer, BaseHTTPRequestHandler
import json
import mimetypes
from pathlib import Path
import sys
import urllib.parse

# Tambahkan direktori root ke sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

# Import modul ekstraksi fitur A2
import importlib.util
feat_path = BASE_DIR / "research" / "a2-feature-engineering" / "features.py"
spec = importlib.util.spec_from_file_location("features_module", str(feat_path))
features_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(features_module)

# Import modul deteksi wajah Viola-Jones (A1) - dipakai bersama oleh pipeline & web
fd_path = BASE_DIR / "research" / "a1-data-preprocessing" / "face_detect.py"
fd_spec = importlib.util.spec_from_file_location("face_detect", str(fd_path))
face_detect = importlib.util.module_from_spec(fd_spec)
fd_spec.loader.exec_module(face_detect)

# Import engine inferensi A3 & Rule-Based Recommendation A4
from app.inference import FERInferenceEngine
from app.recommendations import (
    MOOD_METADATA,
    evaluate_recommendation_rule,
    get_mood_meta,
    get_recommendations_for_mood,
)

import numpy as np
import cv2
import base64

# Inisialisasi model CK+ dan cascade Viola-Jones lebih awal agar frame pertama cepat
MODEL_PATH = BASE_DIR / "app" / "model.npz"
if not MODEL_PATH.exists():
    MODEL_PATH = BASE_DIR / "reports" / "a3-models" / "model_ck.npz"

print(f"[Selaras] Memuat model CK+ dari: {MODEL_PATH}")
inference_engine = FERInferenceEngine(MODEL_PATH)
face_detect.load_cascade()
print(f"[Selaras] Model CK+ & Viola-Jones siap! Kelas: {inference_engine.class_names}")


def crop_and_preprocess_face(image_bgr: np.ndarray):
    """
    Praproses citra webcam mengikuti jurnal Kar et al. (2021) bagian 4.1:
    1. Konversi ke Grayscale.
    2. Deteksi wajah Viola-Jones pada resolusi kerja minimal 128x128, lalu
       crop persegi tanpa margin.
    3. Resize ke 128x128.
    4. Histogram Equalization.

    Implementasinya **tidak ditulis ulang di sini**: fungsi ini hanya
    meneruskan ke `face_detect.preprocess_image()`, fungsi yang sama yang
    membangun artefak A1 di notebook `01-a1-preprocessing`. Dengan begitu
    citra yang dilihat model saat latih dan saat inferensi identik.

    Returns:
        (citra_128x128, info) dengan info berisi 'face_detected' dan jumlah
        wajah yang terdeteksi. Bila tidak ada wajah, citra jatuh ke fallback
        (frame utuh) dan 'face_detected' bernilai False.
    """
    preprocessed, info = face_detect.preprocess_image(
        image_bgr, size=128, return_info=True
    )
    return preprocessed, {
        "face_detected": info["face_detected"],
        "n_faces": info["n_faces"],
    }


def _preprocess_live_with_box(image_bgr: np.ndarray):
    """
    Jalur cepat untuk deteksi real-time: menjalankan praproses identik dengan
    `face_detect.preprocess_image()` sekaligus mengembalikan koordinat kotak
    wajah ternormalisasi [x, y, w, h] untuk digambar di overlay kamera.
    """
    gray = face_detect.to_grayscale(image_bgr)
    work = face_detect._work_image(gray, 128)
    wh, ww = work.shape[:2]

    faces, _scale = face_detect.detect_faces_multiscale(work)
    if not faces:
        return None, {"face_detected": False, "n_faces": 0, "face_box": None}

    x, y, bw, bh = faces[0]
    crop = face_detect._crop_box(work, faces[0], margin=0.0, square=True)
    if crop.size == 0:
        return None, {"face_detected": False, "n_faces": 0, "face_box": None}

    out = face_detect.equalize_histogram(face_detect.resize_uniform(crop, 128))
    face_box = [
        round(x / ww, 4),
        round(y / wh, 4),
        round(bw / ww, 4),
        round(bh / wh, 4),
    ]
    return out, {
        "face_detected": True,
        "n_faces": len(faces),
        "face_box": face_box,
    }


class SelarasHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        # Jangan penuhi terminal saat polling real-time (/api/predict)
        if args and "/api/predict" in str(args[0]):
            return
        super().log_message(format, *args)

    def end_headers(self):
        # Header CORS & cache control
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(200)
        self.end_headers()

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path in ("/", "/index.html"):
            self.serve_file(BASE_DIR / "app" / "templates" / "index.html", "text/html")
        elif path == "/api/mood-meta":
            self.send_json(MOOD_METADATA)
        elif path.startswith("/api/recommendations"):
            query = urllib.parse.parse_qs(parsed.query)
            mood = query.get("mood", ["anger"])[0]
            recs = get_recommendations_for_mood(mood)
            meta = get_mood_meta(mood)
            rule_info = evaluate_recommendation_rule(mood)
            self.send_json({
                "mood": mood,
                "meta": meta,
                "rule_info": rule_info,
                "recommendations": recs,
            })
        elif path == "/api/example-result":
            # Contoh hasil default (kelas model CK+ 7 kelas + rule-based jurnal)
            recs = get_recommendations_for_mood("anger")
            meta = get_mood_meta("anger")
            rule_info = evaluate_recommendation_rule("anger")
            probabilities = {
                "anger": 0.68,
                "contempt": 0.12,
                "disgust": 0.08,
                "sadness": 0.05,
                "fear": 0.04,
                "surprise": 0.02,
                "happy": 0.01,
            }
            self.send_json({
                "prediction_index": 0,
                "prediction_label": "anger",
                "confidence": 0.91,
                "probabilities": probabilities,
                "meta": meta,
                "rule_info": rule_info,
                "recommendations": recs,
            })
        elif path.startswith("/static/"):
            # Serve file statis
            rel_path = path[len("/static/"):]
            file_path = BASE_DIR / "app" / "static" / rel_path
            self.serve_file(file_path)
        else:
            self.send_error(404, "Not Found")

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path == "/api/predict":
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length)
            try:
                data = json.loads(body.decode("utf-8"))
                image_data = data.get("image", "")
                is_live = bool(data.get("live", False))

                # Decode base64
                if "," in image_data:
                    image_data = image_data.split(",", 1)[1]
                img_bytes = base64.b64decode(image_data)
                np_arr = np.frombuffer(img_bytes, np.uint8)
                img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

                if img is None:
                    self.send_error(400, "Gagal membaca format citra")
                    return

                if is_live:
                    preprocessed, pre_info = _preprocess_live_with_box(img)
                    if not pre_info["face_detected"]:
                        self.send_json({
                            "face_detected": False,
                            "n_faces": 0,
                            "face_box": None,
                        })
                        return
                else:
                    # Jalur Cekrek / Unggah Foto memakai crop_and_preprocess_face resmi
                    preprocessed, pre_info = crop_and_preprocess_face(img)
                    if not pre_info["face_detected"]:
                        self.send_json(
                            {
                                "error": "Wajah tidak terdeteksi. Posisikan wajah di dalam "
                                         "oval panduan dengan pencahayaan yang cukup, lalu "
                                         "coba lagi.",
                                "face_detected": False,
                            },
                            status=400,
                        )
                        return

                # Ekstraksi fitur 680-D (SWT Haar Level-1 + PHOG)
                feat = features_module.extract_features(preprocessed)

                # Prediksi menggunakan LS-SVM (Model CK+)
                pred_result = inference_engine.predict_single(feat)
                pred_label = pred_result["prediction_label"]
                meta = get_mood_meta(pred_label)

                if is_live:
                    response_data = {
                        "prediction_index": pred_result["prediction_index"],
                        "prediction_label": pred_label,
                        "confidence": round(pred_result["confidence"], 2),
                        "probabilities": {
                            k: round(v, 4) for k, v in pred_result["probabilities"].items()
                        },
                        "face_detected": True,
                        "n_faces": pre_info["n_faces"],
                        "face_box": pre_info.get("face_box"),
                        "meta": {
                            "label_id": meta.get("label_id", pred_label),
                            "badge_bg": meta.get("badge_bg"),
                            "badge_color": meta.get("badge_color"),
                        },
                    }
                else:
                    recs = get_recommendations_for_mood(pred_label)
                    rule_info = evaluate_recommendation_rule(pred_label)
                    response_data = {
                        "prediction_index": pred_result["prediction_index"],
                        "prediction_label": pred_label,
                        "confidence": round(pred_result["confidence"], 2),
                        "probabilities": {
                            k: round(v, 4) for k, v in pred_result["probabilities"].items()
                        },
                        "face_detected": True,
                        "meta": meta,
                        "rule_info": rule_info,
                        "recommendations": recs,
                    }

                self.send_json(response_data)
            except Exception as e:
                import traceback
                traceback.print_exc()
                self.send_json({"error": str(e)}, status=500)
        else:
            self.send_error(404, "Not Found")

    def send_json(self, data: dict, status: int = 200):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def serve_file(self, file_path: Path, content_type: str = None):
        if not file_path.exists() or not file_path.is_file():
            self.send_error(404, f"File {file_path.name} not found")
            return

        if content_type is None:
            content_type, _ = mimetypes.guess_type(str(file_path))
            if content_type is None:
                content_type = "application/octet-stream"

        try:
            with open(file_path, "rb") as f:
                content = f.read()
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
            self.send_header("Pragma", "no-cache")
            self.send_header("Expires", "0")
            self.end_headers()
            self.wfile.write(content)
        except Exception as e:
            self.send_error(500, str(e))


def run(port: int = 8000):
    server_address = ("", port)
    httpd = HTTPServer(server_address, SelarasHandler)
    print(f"\n=======================================================")
    print(f" Web Selaras (Model CK+) berjalan di http://localhost:{port}")
    print(f" Buka browser dan arahkan ke http://localhost:{port}")
    print(f" Tekan Ctrl+C untuk menghentikan server.")
    print(f"=======================================================\n")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nServer dihentikan.")
        httpd.server_close()


if __name__ == "__main__":
    port = 8000
    if len(sys.argv) > 1:
        try:
            port = int(sys.argv[1])
        except ValueError:
            pass
    run(port)
