/**
 * Aplikasi Web Selaras — JavaScript Interaktif
 * Menangani navigasi antar view, webcam live feed, deteksi emosi real-time,
 * tombol Cekrek untuk capture wajah, visualisasi bar emosi CK+,
 * rule-based recommendation kegiatan (Silva et al., 2025), serta timer langkah kegiatan.
 */

// Mode cermin (kiri-kanan) preview kamera.
function getInitialMirror() {
  const fromUrl = new URLSearchParams(window.location.search).get('mirror');
  if (fromUrl === '1') return true;
  if (fromUrl === '0') return false;
  return localStorage.getItem('selaras.mirror') === '1';
}

// State aplikasi
const state = {
  currentView: 'scan',
  stream: null,
  previewRaf: null,
  mirror: getInitialMirror(),
  // Penjaga siklus hidup kamera
  cameraReqId: 0,
  cameraStarting: false,
  cameraUnavailable: false,
  // Real-time detection loop
  liveTimerId: null,
  liveInFlight: false,
  liveRunToken: 0,
  lastLiveSnapshot: null,
  capturing: false,
  // Foto unggahan pengguna
  uploadedImage: null,
  uploadedName: null,
  // Hasil analisis terakhir
  analysisResult: null,
  currentActivity: null,
  timerInterval: null,
  timerRemaining: 600,
  timerRunning: false,
};

const BUILD = '20261212b';
const CAM_DEBUG = new URLSearchParams(window.location.search).has('debug');
const LIVE_INTERVAL_MS = 220;
const LIVE_SNAPSHOT_FRESH_MS = 500;

console.info(
  `[Selaras] app.js ${BUILD} — deteksi real-time tersinkronisasi + model CK+` +
    (CAM_DEBUG ? ' (mode debug)' : '')
);

function camLog(...args) {
  if (CAM_DEBUG) console.info('[kamera]', ...args);
}

window.camStatus = () => ({
  build: BUILD,
  view: state.currentView,
  hidden: document.hidden,
  cameraReqId: state.cameraReqId,
  cameraStarting: state.cameraStarting,
  cameraUnavailable: state.cameraUnavailable,
  liveInFlight: state.liveInFlight,
  hasLiveSnapshot: !!state.lastLiveSnapshot,
  previewRaf: state.previewRaf,
  tracks: state.stream
    ? state.stream.getTracks().map((t) => ({
        kind: t.kind,
        label: t.label,
        readyState: t.readyState,
        enabled: t.enabled,
      }))
    : null,
});

// Peta label bahasa Inggris ke Indonesia untuk UI
const EMOTION_MAP_ID = {
  anger: 'Marah',
  contempt: 'Meremehkan',
  disgust: 'Jijik',
  fear: 'Takut',
  happy: 'Senang',
  sadness: 'Sedih',
  surprise: 'Terkejut',
  neutral: 'Netral',
};

// Urutan tampilan bar emosi untuk 7 kelas CK+
const PREFERRED_ORDER = [
  'anger',
  'contempt',
  'disgust',
  'sadness',
  'fear',
  'surprise',
  'happy',
];

function orderLabels(probabilities) {
  const keys = Object.keys(probabilities || {});
  const known = PREFERRED_ORDER.filter((k) => keys.includes(k));
  const unknown = keys.filter((k) => !PREFERRED_ORDER.includes(k)).sort();
  return known.concat(unknown);
}

// Inisialisasi saat DOM siap
document.addEventListener('DOMContentLoaded', () => {
  applyMirror();
  initWebcam();
});

window.addEventListener('beforeunload', () => {
  stopWebcam();
});

window.addEventListener('pagehide', () => {
  stopWebcam();
});

window.addEventListener('pageshow', (event) => {
  if (event.persisted && state.currentView === 'scan') initWebcam();
});

document.addEventListener('visibilitychange', () => {
  if (document.hidden) {
    stopWebcam();
  } else if (state.currentView === 'scan') {
    initWebcam();
  }
});

/**
 * Menampilkan frame webcam ke canvas preview.
 */
function startPreviewLoop() {
  const video = document.getElementById('webcam');
  const canvas = document.getElementById('webcam-preview');
  if (!video || !canvas) return;

  if (state.previewRaf) {
    cancelAnimationFrame(state.previewRaf);
    state.previewRaf = null;
  }

  const ctx = canvas.getContext('2d');

  const draw = () => {
    if (!state.stream) return;
    if (video.videoWidth > 0 && video.videoHeight > 0) {
      if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
      }
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    }
    state.previewRaf = requestAnimationFrame(draw);
  };

  state.previewRaf = requestAnimationFrame(draw);
}

/**
 * Mengambil snapshot JPEG dari elemen <video> pada resolusi asli kamera,
 * mengikuti status cermin (`state.mirror`).
 */
function captureVideoDataUrl(videoEl, canvasEl) {
  if (!videoEl || !canvasEl || videoEl.videoWidth <= 0 || videoEl.videoHeight <= 0) {
    return null;
  }
  canvasEl.width = videoEl.videoWidth;
  canvasEl.height = videoEl.videoHeight;
  const ctx = canvasEl.getContext('2d');
  ctx.save();
  if (state.mirror) {
    ctx.translate(canvasEl.width, 0);
    ctx.scale(-1, 1);
  }
  ctx.drawImage(videoEl, 0, 0, canvasEl.width, canvasEl.height);
  ctx.restore();
  return canvasEl.toDataURL('image/jpeg', 0.92);
}

/**
 * Menghapus gambar kotak wajah pada overlay canvas.
 */
function clearFaceOverlay() {
  const overlay = document.getElementById('face-overlay-canvas');
  if (!overlay) return;
  const ctx = overlay.getContext('2d');
  ctx.clearRect(0, 0, overlay.width, overlay.height);
}

/**
 * Menggambar kotak deteksi wajah + label emosi real-time di atas preview kamera
 * dengan memperhitungkan object-fit: cover.
 */
function drawFaceOverlay(faceBox, labelText, videoW, videoH) {
  const wrapper = document.getElementById('camera-wrapper');
  const overlay = document.getElementById('face-overlay-canvas');
  if (!wrapper || !overlay) return;

  const cw = wrapper.clientWidth;
  const ch = wrapper.clientHeight;
  if (overlay.width !== cw || overlay.height !== ch) {
    overlay.width = cw;
    overlay.height = ch;
  }

  const ctx = overlay.getContext('2d');
  ctx.clearRect(0, 0, cw, ch);

  if (!faceBox || !videoW || !videoH) return;

  const [nx, ny, nw, nh] = faceBox;
  const scale = Math.max(cw / videoW, ch / videoH);
  const drawW = videoW * scale;
  const drawH = videoH * scale;
  const offsetX = (cw - drawW) / 2;
  const offsetY = (ch - drawH) / 2;

  const bx = offsetX + nx * drawW;
  const by = offsetY + ny * drawH;
  const bw = nw * drawW;
  const bh = nh * drawH;

  ctx.save();
  ctx.strokeStyle = '#4ade80';
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  if (ctx.roundRect) {
    ctx.roundRect(bx, by, bw, bh, 12);
  } else {
    ctx.rect(bx, by, bw, bh);
  }
  ctx.stroke();

  if (labelText) {
    ctx.font = '600 12px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
    const padX = 10;
    const textW = ctx.measureText(labelText).width;
    const pillW = textW + padX * 2;
    const pillH = 24;
    const pillX = Math.max(6, Math.min(cw - pillW - 6, bx));
    const pillY = by > pillH + 8 ? by - pillH - 6 : by + 6;

    ctx.fillStyle = 'rgba(10, 79, 62, 0.9)';
    ctx.beginPath();
    if (ctx.roundRect) {
      ctx.roundRect(pillX, pillY, pillW, pillH, 999);
    } else {
      ctx.rect(pillX, pillY, pillW, pillH);
    }
    ctx.fill();

    ctx.fillStyle = '#ffffff';
    ctx.fillText(labelText, pillX + padX, pillY + 16);
  }
  ctx.restore();
}

/**
 * Mengatur tampilan status pembacaan emosi real-time pada halaman Scan Wajah.
 * SELALU memakai `data.prediction_label` langsung dari model (sama persis
 * dengan halaman Hasil & Rekomendasi agar tidak pernah terjadi ketidakcocokan).
 */
function updateLiveUI(data) {
  const pill = document.getElementById('live-emotion-pill');
  const pillText = document.getElementById('live-pill-text');
  const oval = document.getElementById('face-oval-guide');
  const nameEl = document.getElementById('live-emotion-name');
  const confEl = document.getElementById('live-emotion-conf');
  const barsEl = document.getElementById('live-top-bars');

  if (!data || !data.face_detected) {
    if (pill) pill.classList.remove('detected');
    if (pillText) pillText.textContent = data && data.waiting ? data.waiting : 'Mencari wajah...';
    if (oval) oval.classList.remove('face-locked');
    if (nameEl) nameEl.textContent = 'Wajah belum terdeteksi';
    if (confEl) confEl.textContent = '';
    if (barsEl) {
      barsEl.innerHTML =
        '<span class="live-waiting-hint">Arahkan wajah ke dalam oval panduan agar emosi terbaca secara langsung.</span>';
    }
    clearFaceOverlay();
    return;
  }

  const probs = data.probabilities || {};
  const topKey = data.prediction_label;
  const topProb =
    typeof data.confidence === 'number' ? data.confidence : probs[topKey] || 0;
  const topLabelId = EMOTION_MAP_ID[topKey] || topKey;
  const topPct = Math.round(topProb * 100);

  if (pill) pill.classList.add('detected');
  if (pillText) pillText.textContent = `Live: ${topLabelId} • ${topPct}%`;
  if (oval) oval.classList.add('face-locked');
  if (nameEl) nameEl.textContent = topLabelId;
  if (confEl) confEl.textContent = `${topPct}%`;

  // Tampilkan kelas pemenang pertama, diikuti 2 kelas skor tertinggi lainnya
  const others = Object.entries(probs)
    .filter(([k]) => k !== topKey)
    .sort((a, b) => b[1] - a[1]);
  const top3 = [[topKey, probs[topKey] ?? topProb], ...others.slice(0, 2)];

  if (barsEl) {
    barsEl.innerHTML = '';
    top3.forEach(([k, val], idx) => {
      const pct = Math.round((val || 0) * 100);
      const lbl = EMOTION_MAP_ID[k] || k;
      const item = document.createElement('div');
      item.className = 'live-mini-bar';
      item.innerHTML = `
        <div class="live-mini-bar-top">
          <span style="font-weight:${idx === 0 ? '700' : '500'}">${lbl}</span>
          <span style="font-weight:600">${pct}%</span>
        </div>
        <div class="live-mini-bar-track">
          <div class="live-mini-bar-fill ${idx === 0 ? 'top' : ''}" style="width:${Math.max(pct, 3)}%"></div>
        </div>
      `;
      barsEl.appendChild(item);
    });
  }

  const video = document.getElementById('webcam');
  if (data.face_box && video && video.videoWidth > 0) {
    drawFaceOverlay(data.face_box, `${topLabelId} (${topPct}%)`, video.videoWidth, video.videoHeight);
  } else {
    clearFaceOverlay();
  }
}

/**
 * Memulai loop deteksi emosi wajah secara real-time dengan resolusi identik
 * dengan tombol Cekrek agar hasil live dan hasil capture selalu konsisten.
 */
function startLiveDetection() {
  stopLiveDetection();
  const runToken = ++state.liveRunToken;

  const offscreen = document.createElement('canvas');
  const video = document.getElementById('webcam');

  const tick = async () => {
    if (
      runToken !== state.liveRunToken ||
      state.currentView !== 'scan' ||
      !state.stream ||
      state.uploadedImage ||
      document.hidden
    ) {
      return;
    }

    if (state.capturing || state.liveInFlight || !video || video.videoWidth === 0) {
      state.liveTimerId = setTimeout(tick, LIVE_INTERVAL_MS);
      return;
    }

    const dataUrl = captureVideoDataUrl(video, offscreen);
    if (!dataUrl) {
      state.liveTimerId = setTimeout(tick, LIVE_INTERVAL_MS);
      return;
    }

    state.liveInFlight = true;

    try {
      const resp = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image: dataUrl, live: true }),
      });

      if (
        runToken !== state.liveRunToken ||
        state.currentView !== 'scan' ||
        state.uploadedImage ||
        state.capturing
      ) {
        return;
      }

      if (resp.ok) {
        const result = await resp.json();
        if (result.face_detected) {
          state.lastLiveSnapshot = {
            image: dataUrl,
            result,
            ts: Date.now(),
          };
        } else {
          state.lastLiveSnapshot = null;
        }
        updateLiveUI(result);
      }
    } catch (err) {
      camLog('live tick error', err);
    } finally {
      state.liveInFlight = false;
      if (
        runToken === state.liveRunToken &&
        state.currentView === 'scan' &&
        state.stream &&
        !state.uploadedImage &&
        !document.hidden
      ) {
        state.liveTimerId = setTimeout(tick, LIVE_INTERVAL_MS);
      }
    }
  };

  state.liveTimerId = setTimeout(tick, 180);
}

function stopLiveDetection() {
  state.liveRunToken += 1;
  if (state.liveTimerId) {
    clearTimeout(state.liveTimerId);
    state.liveTimerId = null;
  }
  state.liveInFlight = false;
  state.lastLiveSnapshot = null;
  clearFaceOverlay();
}

function showSampleFallback() {
  const video = document.getElementById('webcam');
  const canvas = document.getElementById('webcam-preview');
  const sampleImg = document.getElementById('sample-preview');

  if (state.uploadedImage) {
    showUploadedPreview();
    return;
  }

  if (video) video.style.display = 'none';
  if (canvas) canvas.style.display = 'none';
  if (sampleImg) {
    sampleImg.src = '/static/img/samples/anger.png';
    sampleImg.style.display = 'block';
  }
  updateLiveUI({ face_detected: false, waiting: 'Kamera tidak tersedia (Mode Sampel)' });
}

const MAX_UPLOAD_MB = 10;
const MAX_UPLOAD_DIM = 1280;

function pickImage() {
  const input = document.getElementById('file-input');
  if (input) input.click();
}

function showUploadedPreview() {
  const wrapper = document.getElementById('camera-wrapper');
  const img = document.getElementById('upload-preview');
  const btnReset = document.getElementById('btn-reset-photo');
  const sampleImg = document.getElementById('sample-preview');
  const btnScanText = document.getElementById('btn-scan-text');

  if (img) {
    img.src = state.uploadedImage;
    img.style.display = 'block';
  }
  if (sampleImg) sampleImg.style.display = 'none';
  if (wrapper) wrapper.classList.add('has-upload');
  if (btnReset) btnReset.style.display = 'inline-flex';
  if (btnScanText) btnScanText.textContent = 'Analisis Foto & Lihat Rekomendasi';
}

function downscaleImage(imgEl, maxDim = MAX_UPLOAD_DIM) {
  const { naturalWidth: w, naturalHeight: h } = imgEl;
  if (!w || !h) return null;

  const scale = Math.min(1, maxDim / Math.max(w, h));
  if (scale === 1) {
    const c = document.createElement('canvas');
    c.width = w;
    c.height = h;
    c.getContext('2d').drawImage(imgEl, 0, 0, w, h);
    return c.toDataURL('image/jpeg', 0.92);
  }

  const c = document.createElement('canvas');
  c.width = Math.round(w * scale);
  c.height = Math.round(h * scale);
  c.getContext('2d').drawImage(imgEl, 0, 0, c.width, c.height);
  return c.toDataURL('image/jpeg', 0.92);
}

async function previewUploadedEmotion(dataUrl) {
  updateLiveUI({ face_detected: false, waiting: 'Mendeteksi foto unggahan...' });
  try {
    const resp = await fetch('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ image: dataUrl, live: true }),
    });
    if (resp.ok) {
      const result = await resp.json();
      updateLiveUI(result);
    }
  } catch (e) {
    camLog('preview upload error', e);
  }
}

function handleImageSelected(event) {
  const input = event && event.target;
  const file = input && input.files && input.files[0];
  if (!file) return;

  if (!file.type || !file.type.startsWith('image/')) {
    showLoadingMessage('Format berkas harus berupa gambar (JPG atau PNG).');
    if (input) input.value = '';
    return;
  }

  if (file.size > MAX_UPLOAD_MB * 1024 * 1024) {
    showLoadingMessage(`Ukuran foto terlalu besar (maksimal ${MAX_UPLOAD_MB} MB).`);
    if (input) input.value = '';
    return;
  }

  const reader = new FileReader();
  reader.onload = () => {
    const probe = new Image();
    probe.onload = () => {
      const dataUrl = downscaleImage(probe) || reader.result;
      state.uploadedImage = dataUrl;
      state.uploadedName = file.name || 'foto';

      stopWebcam();
      showUploadedPreview();
      previewUploadedEmotion(dataUrl);
      camLog('foto dipilih', { name: state.uploadedName, size: file.size });
    };
    probe.onerror = () => {
      showLoadingMessage('Foto tidak dapat dibaca. Coba berkas lain.');
      if (input) input.value = '';
    };
    probe.src = reader.result;
  };
  reader.onerror = () => {
    showLoadingMessage('Gagal membaca berkas. Coba lagi.');
    if (input) input.value = '';
  };
  reader.readAsDataURL(file);
}

function clearUploadedImage() {
  state.uploadedImage = null;
  state.uploadedName = null;

  const img = document.getElementById('upload-preview');
  const btnReset = document.getElementById('btn-reset-photo');
  const wrapper = document.getElementById('camera-wrapper');
  const input = document.getElementById('file-input');
  const btnScanText = document.getElementById('btn-scan-text');

  if (img) {
    img.style.display = 'none';
    img.removeAttribute('src');
  }
  if (btnReset) btnReset.style.display = 'none';
  if (wrapper) wrapper.classList.remove('has-upload');
  if (input) input.value = '';
  if (btnScanText) btnScanText.textContent = 'Cekrek & Lihat Rekomendasi';

  camLog('foto dihapus -> kembali ke kamera');
  if (state.currentView === 'scan') initWebcam();
}

async function initWebcam() {
  const video = document.getElementById('webcam');
  const canvas = document.getElementById('webcam-preview');
  const sampleImg = document.getElementById('sample-preview');

  if (state.stream || state.cameraStarting) return;

  if (state.uploadedImage) {
    showUploadedPreview();
    return;
  }

  if (state.cameraUnavailable) {
    showSampleFallback();
    return;
  }
  if (document.hidden) return;

  const reqId = ++state.cameraReqId;
  state.cameraStarting = true;
  updateLiveUI({ face_detected: false, waiting: 'Menyalakan kamera...' });

  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 } },
      audio: false,
    });

    if (
      reqId !== state.cameraReqId ||
      state.currentView !== 'scan' ||
      state.uploadedImage ||
      document.hidden
    ) {
      stream.getTracks().forEach((track) => track.stop());
      camLog('stream datang terlambat -> langsung di-stop');
      return;
    }

    state.stream = stream;
    video.srcObject = stream;
    camLog('stream aktif');

    video.style.display = 'none';
    if (canvas) {
      canvas.style.display = 'block';
      applyMirror();
      startPreviewLoop();
    }
    if (sampleImg) sampleImg.style.display = 'none';

    startLiveDetection();
  } catch (err) {
    console.warn('Webcam tidak dapat diakses atau diblokir:', err);
    if (
      err &&
      (err.name === 'NotAllowedError' ||
        err.name === 'NotFoundError' ||
        err.name === 'SecurityError')
    ) {
      state.cameraUnavailable = true;
    }
    if (reqId === state.cameraReqId) showSampleFallback();
  } finally {
    state.cameraStarting = false;
  }
}

function applyMirror() {
  const canvas = document.getElementById('webcam-preview');
  const btn = document.getElementById('btn-mirror');
  const label = document.getElementById('btn-mirror-text');

  if (canvas) canvas.classList.toggle('mirrored', state.mirror);
  if (btn) btn.classList.toggle('active', state.mirror);
  if (label) label.textContent = state.mirror ? 'Cermin: Aktif' : 'Cermin: Mati';
}

function toggleMirror() {
  state.mirror = !state.mirror;
  state.lastLiveSnapshot = null;
  try {
    localStorage.setItem('selaras.mirror', state.mirror ? '1' : '0');
  } catch (e) {
    // Abaikan jika localStorage diblokir
  }
  applyMirror();
}

function stopWebcam() {
  state.cameraReqId += 1;
  stopLiveDetection();
  camLog('stopWebcam()', { view: state.currentView, adaStream: !!state.stream });

  if (state.previewRaf) {
    cancelAnimationFrame(state.previewRaf);
    state.previewRaf = null;
  }

  if (state.stream) {
    state.stream.getTracks().forEach((track) => track.stop());
    state.stream = null;
  }

  const video = document.getElementById('webcam');
  if (video) {
    video.pause();
    video.srcObject = null;
    video.removeAttribute('src');
    try {
      video.load();
    } catch (e) {
      // Abaikan
    }
    video.style.display = 'none';
  }

  const canvas = document.getElementById('webcam-preview');
  if (canvas) {
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    canvas.style.display = 'none';
  }
}

function switchView(viewName) {
  state.currentView = viewName;
  camLog('switchView', viewName);

  if (viewName !== 'scan') {
    stopWebcam();
  } else if (state.uploadedImage) {
    showUploadedPreview();
  } else if (state.cameraUnavailable) {
    showSampleFallback();
  } else if (!state.stream && !state.cameraStarting) {
    initWebcam();
  }

  document.querySelectorAll('.view-section').forEach((sec) => {
    sec.classList.remove('active');
  });

  const tabScan = document.getElementById('tab-scan');
  const tabResults = document.getElementById('tab-results');
  if (tabScan) tabScan.classList.remove('active');
  if (tabResults) tabResults.classList.remove('active');

  if (viewName === 'scan') {
    document.getElementById('view-scan').classList.add('active');
    if (tabScan) tabScan.classList.add('active');
  } else if (viewName === 'results') {
    document.getElementById('view-results').classList.add('active');
    if (tabResults) tabResults.classList.add('active');
  } else if (viewName === 'detail') {
    document.getElementById('view-detail').classList.add('active');
    if (tabResults) tabResults.classList.add('active');
  }
  window.scrollTo({ top: 0, behavior: 'smooth' });
}

function triggerShutterFlash() {
  const flash = document.getElementById('shutter-flash');
  if (!flash) return;
  flash.classList.add('active');
  requestAnimationFrame(() => {
    setTimeout(() => flash.classList.remove('active'), 80);
  });
}

/**
 * Tombol Cekrek: mengambil capture gambar saat ini, menjalankan analisis CK+,
 * dan menampilkan halaman Hasil & Rekomendasi Kegiatan yang 100% sinkron.
 */
async function captureAndAnalyze() {
  state.capturing = true;

  const video = document.getElementById('webcam');
  const canvas = document.getElementById('snapshot-canvas');

  let base64Image = state.uploadedImage || '';
  const usingUpload = Boolean(state.uploadedImage);

  if (!base64Image && state.stream && video.videoWidth > 0) {
    triggerShutterFlash();
    // Jika hasil scan live baru saja terbaca (<= 500ms), pakai frame yang sama persis
    // agar gambar cekrek, emosi, dan rekomendasi 100% sinkron dengan yang dilihat pengguna.
    const snap = state.lastLiveSnapshot;
    if (snap && snap.image && Date.now() - snap.ts <= LIVE_SNAPSHOT_FRESH_MS) {
      base64Image = snap.image;
    } else {
      base64Image = captureVideoDataUrl(video, canvas) || '';
    }
  }

  showLoading(true);

  try {
    if (base64Image) {
      const resp = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image: base64Image, live: false }),
      });
      const result = await resp.json();

      if (!resp.ok) {
        const fallback = usingUpload
          ? 'Wajah tidak terdeteksi pada foto ini. Coba foto lain yang menampilkan wajah dengan jelas.'
          : 'Wajah tidak terdeteksi saat Cekrek. Posisikan wajah di dalam oval panduan dengan pencahayaan cukup, lalu coba lagi.';
        showLoadingMessage(result.error || fallback);
        return;
      }

      renderAnalysisResult(result, base64Image);
      showLoading(false);
      switchView('results');
    } else {
      const resp = await fetch('/api/example-result');
      const result = await resp.json();
      renderAnalysisResult(result, null);
      showLoading(false);
      switchView('results');
    }
  } catch (e) {
    console.error('Analisis gagal:', e);
    loadExampleResult();
  } finally {
    state.capturing = false;
  }
}

function showLoadingMessage(message) {
  const textEl = document.getElementById('loading-text');
  const spinnerEl = document.querySelector('.loading-spinner');
  if (textEl) textEl.textContent = message;
  if (spinnerEl) spinnerEl.style.display = 'none';

  setTimeout(() => {
    showLoading(false);
    if (spinnerEl) spinnerEl.style.display = '';
    if (textEl) textEl.textContent = 'Menganalisis ekspresi wajah...';
  }, 2600);
}

async function loadExampleResult() {
  showLoading(true);
  try {
    const resp = await fetch('/api/example-result');
    const result = await resp.json();
    renderAnalysisResult(result, null);
    showLoading(false);
    switchView('results');
  } catch (err) {
    showLoading(false);
    alert('Gagal memuat contoh hasil: ' + err.message);
  }
}

function renderAnalysisResult(data, capturedImageUrl = null) {
  state.analysisResult = data;
  const meta = data.meta || {};
  const ruleInfo = data.rule_info || null;

  const thumbBox = document.getElementById('captured-thumb-box');
  const thumbImg = document.getElementById('captured-thumb-img');
  if (thumbBox && thumbImg) {
    if (capturedImageUrl) {
      thumbImg.src = capturedImageUrl;
      thumbBox.style.display = 'block';
    } else {
      thumbBox.style.display = 'none';
      thumbImg.removeAttribute('src');
    }
  }

  const titleEl = document.getElementById('res-mood-title');
  const descEl = document.getElementById('res-mood-desc');
  const badgeText = document.getElementById('res-mood-badge-text');
  const badgeEl = document.getElementById('res-mood-badge');
  const dotEl = document.getElementById('res-mood-dot');

  if (titleEl) titleEl.textContent = meta.title || 'Sedang Merasa ' + data.prediction_label;
  if (descEl) descEl.textContent = meta.description || '';

  const confPercent = Math.round((data.confidence || 0.91) * 100);
  const labelIndo = EMOTION_MAP_ID[data.prediction_label] || data.prediction_label;
  if (badgeText) badgeText.textContent = `Mood Terdeteksi: ${labelIndo} • ${confPercent}%`;

  if (badgeEl && meta.badge_bg && meta.badge_color) {
    badgeEl.style.backgroundColor = meta.badge_bg;
    badgeEl.style.color = meta.badge_color;
    if (dotEl) dotEl.style.backgroundColor = meta.badge_color;
  }

  const rulePill = document.getElementById('res-rule-pill');
  const ruleText = document.getElementById('res-rule-text');
  if (rulePill && ruleText) {
    if (ruleInfo && ruleInfo.rule_name) {
      ruleText.textContent = `Rule-Based: ${ruleInfo.rule_name}`;
      rulePill.style.display = 'inline-flex';
    } else {
      rulePill.style.display = 'none';
    }
  }

  const gridContainer = document.getElementById('emotion-grid-container');
  if (gridContainer) {
    gridContainer.innerHTML = '';
    const probs = data.probabilities || {};

    orderLabels(probs).forEach((key) => {
      const percent = Math.round((probs[key] || 0) * 100);
      const isTop = key === data.prediction_label;
      const labelStr = EMOTION_MAP_ID[key] || key;

      const row = document.createElement('div');
      row.className = 'emotion-row';
      row.innerHTML = `
        <div class="emotion-label-val">
          <span style="font-weight: ${isTop ? '700' : '500'}; color: ${isTop ? '#111827' : '#475569'};">${labelStr}</span>
          <span style="font-weight: 600; color: ${isTop ? '#0a4f3e' : '#64748b'};">${percent}%</span>
        </div>
        <div class="emotion-bar-bg">
          <div class="emotion-bar-fill ${isTop ? 'highlight' : ''}" style="width: ${Math.max(percent, 2)}%;"></div>
        </div>
      `;
      gridContainer.appendChild(row);
    });
  }

  const actContainer = document.getElementById('activities-grid-container');
  if (actContainer) {
    actContainer.innerHTML = '';
    const recs = data.recommendations || [];

    recs.forEach((act) => {
      const card = document.createElement('div');
      card.className = 'activity-card';

      const imgFile = act.image || 'calm_breathing.svg';
      const imgSrc = `/static/img/activities/${imgFile}`;
      const journalTag = act.journal_activity ? `<span class="activity-journal-tag">${act.journal_activity}</span>` : '';

      card.innerHTML = `
        <img class="activity-thumb" src="${imgSrc}" alt="${act.title}">
        <div class="activity-body">
          ${journalTag}
          <div class="activity-head">
            <h4 class="activity-title">${act.title}</h4>
            <span class="activity-duration">${act.duration}</span>
          </div>
          <p class="activity-desc">${act.short_desc}</p>
          <div class="activity-footer">
            <button class="btn-bookmark" title="Simpan Kegiatan" type="button">
              <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                <path d="M19 21l-7-5-7 5V5a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2z"></path>
              </svg>
            </button>
            <button class="btn-coba-kegiatan" type="button">
              Coba Kegiatan
            </button>
          </div>
        </div>
      `;

      const tryBtn = card.querySelector('.btn-coba-kegiatan');
      if (tryBtn) {
        tryBtn.addEventListener('click', () => openActivityDetail(act));
      }
      actContainer.appendChild(card);
    });
  }
}

function openActivityDetail(act) {
  state.currentActivity = act;

  const imgFile = act.image || 'calm_breathing.svg';
  document.getElementById('detail-img').src = `/static/img/activities/${imgFile}`;
  document.getElementById('detail-mood-tag').textContent = act.badge_mood || 'Jurnal CBT';
  document.getElementById('detail-time-tag').textContent = act.duration || '10 mnt';
  document.getElementById('detail-title').textContent = act.title;
  document.getElementById('detail-desc').textContent = act.full_desc || act.short_desc;

  if (act.conclusion_text) {
    document.getElementById('complete-title').textContent = act.conclusion_text;
  }
  if (act.conclusion_sub) {
    document.getElementById('complete-sub').textContent = act.conclusion_sub;
  }

  const stepsContainer = document.getElementById('detail-steps-container');
  stepsContainer.innerHTML = '';

  const steps = act.steps || [];
  steps.forEach((step) => {
    const item = document.createElement('div');
    item.className = 'step-card-item';
    item.innerHTML = `
      <div class="step-num-circle">${step.num}</div>
      <div class="step-info">
        <h4>${step.title}</h4>
        <p>${step.desc}</p>
      </div>
    `;
    stepsContainer.appendChild(item);
  });

  initTimer(act.timer_seconds || 600);
  switchView('detail');
}

function initTimer(totalSeconds) {
  clearInterval(state.timerInterval);
  state.timerRemaining = totalSeconds;
  state.timerRunning = false;
  updateTimerDisplay();

  const btnText = document.getElementById('timer-btn-text');
  const icon = document.getElementById('timer-icon');
  if (btnText) btnText.textContent = 'Mulai Timer';
  if (icon) icon.innerHTML = '<polygon points="5 3 19 12 5 21 5 3"></polygon>';
}

function toggleTimer() {
  if (state.timerRunning) {
    clearInterval(state.timerInterval);
    state.timerRunning = false;
    document.getElementById('timer-btn-text').textContent = 'Lanjutkan';
    document.getElementById('timer-icon').innerHTML = '<polygon points="5 3 19 12 5 21 5 3"></polygon>';
  } else {
    state.timerRunning = true;
    document.getElementById('timer-btn-text').textContent = 'Jeda Timer';
    document.getElementById('timer-icon').innerHTML = '<rect x="6" y="4" width="4" height="16"></rect><rect x="14" y="4" width="4" height="16"></rect>';

    state.timerInterval = setInterval(() => {
      if (state.timerRemaining > 0) {
        state.timerRemaining--;
        updateTimerDisplay();
      } else {
        clearInterval(state.timerInterval);
        state.timerRunning = false;
        alert('Waktu sesi kegiatan telah selesai! Tubuh dan pikiranmu kini lebih rileks.');
        initTimer(state.currentActivity ? state.currentActivity.timer_seconds || 600 : 600);
      }
    }, 1000);
  }
}

function resetTimer() {
  if (state.currentActivity) {
    initTimer(state.currentActivity.timer_seconds || 600);
  } else {
    initTimer(600);
  }
}

function updateTimerDisplay() {
  const mins = Math.floor(state.timerRemaining / 60);
  const secs = state.timerRemaining % 60;
  const formatted = `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
  document.getElementById('timer-display').textContent = formatted;
}

function markActivityComplete() {
  alert('Kegiatan telah ditandai selesai! Mari cek perubahan ekspresi wajahmu.');
  switchView('scan');
}

function showLoading(show) {
  const el = document.getElementById('loading-overlay');
  if (el) el.style.display = show ? 'flex' : 'none';
}
