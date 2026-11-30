"""
Server Web Selaras (FER: Facial Expression Recognition & Mood Recommendation).
Menggunakan Python stdlib (http.server) tanpa dependensi eksternal tambahan.
"""

from http.server import HTTPServer, BaseHTTPRequestHandler
import json
import mimetypes
import os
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

# Import engine inferensi A3
from app.inference import FERInferenceEngine
from app.recommendations import get_recommendations_for_mood, get_mood_meta, MOOD_METADATA

import numpy as np
import cv2
import base64

# Inisialisasi engine
MODEL_PATH = BASE_DIR / "app" / "model.npz"
if not MODEL_PATH.exists():
    MODEL_PATH = BASE_DIR / "reports" / "a3-models" / "model.npz"

print(f"[Selaras] Memuat model dari: {MODEL_PATH}")
inference_engine = FERInferenceEngine(MODEL_PATH)
print(f"[Selaras] Model siap! Kelas: {inference_engine.class_names}")


def crop_and_preprocess_face(image_bgr: np.ndarray) -> np.ndarray:
    """
    Praproses citra webcam agar mendekati format dataset CK+/JAFFE:
    1. Konversi ke Grayscale.
    2. Crop terpusat fokus ke area wajah (sesuai posisi oval guide).
    3. Resize ke 128x128.
    4. Histogram Equalization (sesuai paper Kar et al. 2021).
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    # Pada tampilan webcam web, wajah berada di area tengah dengan bounding box ~45-50% frame
    # Melakukan crop fokus ke area wajah (tengah agak ke atas)
    face_size = int(min(h, w) * 0.60)
    center_x = w // 2
    center_y = int(h * 0.48)  # Sedikit di atas titik tengah vertikal

    start_x = max(0, center_x - face_size // 2)
    start_y = max(0, center_y - face_size // 2)
    end_x = min(w, start_x + face_size)
    end_y = min(h, start_y + face_size)

    face_crop = gray[start_y:end_y, start_x:end_x]

    # Resize ke ukuran standar model (128x128)
    resized = cv2.resize(face_crop, (128, 128), interpolation=cv2.INTER_AREA)

    # Histogram Equalization untuk normalisasi kontras & pencahayaan sesuai jurnal
    equalized = cv2.equalizeHist(resized)

    return equalized


class SelarasHandler(BaseHTTPRequestHandler):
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
            self.send_json({"mood": mood, "meta": meta, "recommendations": recs})
        elif path == "/api/example-result":
            # Data mock / contoh hasil default yang persis seperti desain gambar
            recs = get_recommendations_for_mood("anger")
            meta = get_mood_meta("anger")
            probabilities = {
                "anger": 0.68,
                "contempt": 0.12,
                "disgust": 0.08,
                "sadness": 0.05,
                "neutral": 0.04,
                "fear": 0.02,
                "surprise": 0.01,
                "happy": 0.00
            }
            self.send_json({
                "prediction_index": 0,
                "prediction_label": "anger",
                "confidence": 0.91,
                "probabilities": probabilities,
                "meta": meta,
                "recommendations": recs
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

                # Decode base64
                if "," in image_data:
                    image_data = image_data.split(",", 1)[1]
                img_bytes = base64.b64decode(image_data)
                np_arr = np.frombuffer(img_bytes, np.uint8)
                img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

                if img is None:
                    self.send_error(400, "Gagal membaca format citra")
                    return

                # Praproses wajah ke 128x128
                preprocessed = crop_and_preprocess_face(img)

                # Ekstraksi fitur 680-D (SWT Haar Level-1 + PHOG)
                feat = features_module.extract_features(preprocessed)

                # Prediksi menggunakan LS-SVM
                pred_result = inference_engine.predict_single(feat)
                pred_label = pred_result["prediction_label"]

                # Ambil metadata dan rekomendasi kegiatan
                meta = get_mood_meta(pred_label)
                recs = get_recommendations_for_mood(pred_label)

                response_data = {
                    "prediction_index": pred_result["prediction_index"],
                    "prediction_label": pred_label,
                    "confidence": round(pred_result["confidence"], 2),
                    "probabilities": {k: round(v, 2) for k, v in pred_result["probabilities"].items()},
                    "meta": meta,
                    "recommendations": recs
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
            self.end_headers()
            self.wfile.write(content)
        except Exception as e:
            self.send_error(500, str(e))


def run(port: int = 8000):
    server_address = ("", port)
    httpd = HTTPServer(server_address, SelarasHandler)
    print(f"\n=======================================================")
    print(f" Web Selaras berjalan di http://localhost:{port}")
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
