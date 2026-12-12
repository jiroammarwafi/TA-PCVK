/**
 * Aplikasi Web Selaras — JavaScript Interaktif
 * Menangani navigasi antar view, webcam live feed, pemrosesan inferensi ke backend,
 * visualisasi bar emosi, rekomendasi kegiatan, serta timer dan panduan bertahap kegiatan.
 */

// Mode cermin (kiri-kanan) preview kamera.
// Nilai awal: ?mirror=1 pada URL, atau preferensi terakhir yang disimpan.
// Default mati -> preview ditampilkan apa adanya, sama dengan frame yang
// dikirim ke model. Bisa diubah kapan saja lewat tombol "Cermin" di preview.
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
  // Penjaga siklus hidup kamera:
  // - cameraReqId      : penanda generasi permintaan getUserMedia(). Dinaikkan
  //                      setiap kali kamera dimatikan, sehingga permintaan yang
  //                      baru selesai (mis. izin baru dijawab) langsung
  //                      membuang stream-nya sendiri.
  // - cameraStarting   : true selama getUserMedia() belum selesai, agar tidak
  //                      dibuka dua stream sekaligus.
  // - cameraUnavailable: true bila izin ditolak / kamera tidak ada, agar
  //                      getUserMedia tidak dipanggil berulang tiap kembali
  //                      ke halaman scan.
  cameraReqId: 0,
  cameraStarting: false,
  cameraUnavailable: false,
  // Foto unggahan pengguna. Bila terisi, analisis memakai foto ini dan bukan
  // frame kamera. Disimpan sebagai data URL agar bisa langsung dikirim ke API.
  uploadedImage: null,
  uploadedName: null,
  analysisResult: null,
  currentActivity: null,
  timerInterval: null,
  timerRemaining: 900,
  timerRunning: false,
};

// Penanda versi build: muncul di Console saat halaman dimuat. Dipakai untuk
// memastikan browser benar-benar menjalankan app.js terbaru (bukan cache lama).
const BUILD = '20261208a';
const CAM_DEBUG = new URLSearchParams(window.location.search).has('debug');
console.info(
  `[Selaras] app.js ${BUILD} — penjaga siklus kamera aktif` +
    (CAM_DEBUG ? ' (mode debug)' : '')
);

function camLog(...args) {
  if (CAM_DEBUG) console.info('[kamera]', ...args);
}

/**
 * Diagnosa kamera dari Console browser: ketik `camStatus()`.
 * Menampilkan view aktif, track yang masih hidup, dan status internal.
 */
window.camStatus = () => ({
  build: BUILD,
  view: state.currentView,
  hidden: document.hidden,
  cameraReqId: state.cameraReqId,
  cameraStarting: state.cameraStarting,
  cameraUnavailable: state.cameraUnavailable,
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

// Urutan tampilan bar emosi mengikuti desain UI, tetapi HANYA untuk kelas yang
// benar-benar dikeluarkan model. Bar tidak pernah ditampilkan untuk kelas yang
// tidak ada di respons server — lihat renderAnalysisResult().
const PREFERRED_ORDER = [
  'anger',
  'contempt',
  'disgust',
  'sadness',
  'neutral',
  'fear',
  'surprise',
  'happy',
];

/**
 * Susun daftar kelas yang akan dirender: hanya kunci yang ada pada
 * `probabilities` dari server. Kelas lain (mis. `neutral` pada model CK+
 * 7 kelas) tidak ditampilkan sama sekali, bukan diisi nilai karangan.
 */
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

// Lepas kamera saat halaman ditutup / di-reload agar lampu indikator mati
window.addEventListener('beforeunload', () => {
  stopWebcam();
});

// `pagehide` ikut terpicu saat halaman masuk bfcache (mis. navigasi back/forward)
window.addEventListener('pagehide', () => {
  stopWebcam();
});

// Halaman dipulihkan dari bfcache: DOMContentLoaded tidak terpicu lagi,
// jadi kamera dinyalakan manual bila masih di halaman scan.
window.addEventListener('pageshow', (event) => {
  if (event.persisted && state.currentView === 'scan') initWebcam();
});

// Tab disembunyikan (pindah tab / minimize) -> kamera dimatikan.
// Saat tab terlihat lagi dan masih di halaman scan, kamera dinyalakan kembali.
document.addEventListener('visibilitychange', () => {
  if (document.hidden) {
    stopWebcam();
  } else if (state.currentView === 'scan') {
    initWebcam();
  }
});

/**
 * Menampilkan frame webcam ke canvas preview.
 *
 * Preview sengaja digambar lewat canvas, bukan memakai elemen <video> langsung:
 * Chrome me-mirror tampilan <video> untuk kamera depan, sedangkan piksel hasil
 * drawImage() tidak ter-mirror. Dengan cara ini tampilan selalu sama dengan
 * frame yang dikirim ke model (tidak terbalik kiri-kanan).
 */
function startPreviewLoop() {
  const video = document.getElementById('webcam');
  const canvas = document.getElementById('webcam-preview');
  if (!video || !canvas) return;

  // Hindari dua loop berjalan bersamaan (mis. kamera dinyalakan ulang)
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
 * Menampilkan citra sampel sebagai pengganti preview kamera.
 * Dipakai saat izin kamera ditolak atau perangkat tidak punya kamera.
 */
function showSampleFallback() {
  const video = document.getElementById('webcam');
  const canvas = document.getElementById('webcam-preview');
  const sampleImg = document.getElementById('sample-preview');

  // Jangan timpa foto unggahan pengguna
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
}

/**
 * Batas berkas unggahan. Foto dari ponsel bisa 5-10 MB; kita perkecil dulu
 * sebelum dikirim agar analisis tetap cepat.
 */
const MAX_UPLOAD_MB = 10;
const MAX_UPLOAD_DIM = 1280;

/**
 * Membuka dialog pemilihan berkas.
 */
function pickImage() {
  const input = document.getElementById('file-input');
  if (input) input.click();
}

/**
 * Menampilkan foto unggahan pada area preview dan menyembunyikan kamera.
 */
function showUploadedPreview() {
  const wrapper = document.getElementById('camera-wrapper');
  const img = document.getElementById('upload-preview');
  const btnReset = document.getElementById('btn-reset-photo');
  const sampleImg = document.getElementById('sample-preview');

  if (img) {
    img.src = state.uploadedImage;
    img.style.display = 'block';
  }
  if (sampleImg) sampleImg.style.display = 'none';
  if (wrapper) wrapper.classList.add('has-upload');
  if (btnReset) btnReset.style.display = 'inline-flex';
}

/**
 * Memperkecil citra agar sisi terpanjang tidak melebihi MAX_UPLOAD_DIM.
 * Mengembalikan data URL JPEG.
 */
function downscaleImage(imgEl, maxDim = MAX_UPLOAD_DIM) {
  const { naturalWidth: w, naturalHeight: h } = imgEl;
  if (!w || !h) return null;

  const scale = Math.min(1, maxDim / Math.max(w, h));
  if (scale === 1) {
    // Sudah cukup kecil: pakai kanvas apa adanya agar formatnya seragam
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

/**
 * Menangani berkas yang dipilih pengguna: validasi, perkecil, lalu tampilkan.
 */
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

      // Kamera tidak diperlukan selama mode foto aktif
      stopWebcam();
      showUploadedPreview();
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

/**
 * Menghapus foto unggahan dan kembali ke mode kamera.
 */
function clearUploadedImage() {
  state.uploadedImage = null;
  state.uploadedName = null;

  const img = document.getElementById('upload-preview');
  const btnReset = document.getElementById('btn-reset-photo');
  const wrapper = document.getElementById('camera-wrapper');
  const input = document.getElementById('file-input');

  if (img) {
    img.style.display = 'none';
    img.removeAttribute('src');
  }
  if (btnReset) btnReset.style.display = 'none';
  if (wrapper) wrapper.classList.remove('has-upload');
  if (input) input.value = '';

  camLog('foto dihapus -> kembali ke kamera');
  if (state.currentView === 'scan') initWebcam();
}

/**
 * Mengaktifkan webcam pengguna menggunakan getUserMedia
 */
async function initWebcam() {
  const video = document.getElementById('webcam');
  const canvas = document.getElementById('webcam-preview');
  const sampleImg = document.getElementById('sample-preview');

  // Jangan buka stream kedua bila sudah ada atau izin masih diproses
  if (state.stream || state.cameraStarting) return;

  // Mode foto aktif: kamera tidak perlu dinyalakan
  if (state.uploadedImage) {
    showUploadedPreview();
    return;
  }

  if (state.cameraUnavailable) {
    showSampleFallback();
    return;
  }
  // Halaman dibuka di tab latar: tunggu sampai tab terlihat (lihat
  // handler visibilitychange) agar kamera tidak menyala tanpa terlihat.
  if (document.hidden) return;

  const reqId = ++state.cameraReqId;
  state.cameraStarting = true;

  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 } },
      audio: false,
    });

    // Kamera sudah dimatikan selagi izin diminta (pindah halaman, pindah tab,
    // atau user menutup preview) -> stream yang baru datang langsung dilepas.
    // Tanpa ini, kamera menyala di halaman lain dan lampunya tidak bisa mati.
    if (
      reqId !== state.cameraReqId ||
      state.currentView !== 'scan' ||
      state.uploadedImage ||
      document.hidden
    ) {
      stream.getTracks().forEach((track) => track.stop());
      camLog('stream datang terlambat -> langsung di-stop', {
        reqId,
        cameraReqId: state.cameraReqId,
        view: state.currentView,
      });
      return;
    }

    state.stream = stream;
    video.srcObject = stream;
    camLog('stream aktif', {
      reqId,
      label: stream.getVideoTracks ? stream.getVideoTracks()[0]?.label : '',
    });

    // <video> tetap diputar sebagai sumber frame, tetapi yang tampil adalah canvas
    video.style.display = 'none';
    if (canvas) {
      canvas.style.display = 'block';
      applyMirror();
      startPreviewLoop();
    }
    if (sampleImg) sampleImg.style.display = 'none';
  } catch (err) {
    console.warn('Webcam tidak dapat diakses atau diblokir:', err);
    // Izin ditolak / tidak ada kamera: jangan ulangi getUserMedia terus-menerus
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

/**
 * Menerapkan status cermin ke preview + label tombol.
 */
function applyMirror() {
  const canvas = document.getElementById('webcam-preview');
  const btn = document.getElementById('btn-mirror');
  const label = document.getElementById('btn-mirror-text');

  if (canvas) canvas.classList.toggle('mirrored', state.mirror);
  if (btn) btn.classList.toggle('active', state.mirror);
  if (label) label.textContent = state.mirror ? 'Cermin: Aktif' : 'Cermin: Mati';
}

/**
 * Membalik tampilan kamera kiri-kanan. Pilihan disimpan di localStorage
 * sehingga tetap berlaku setelah halaman dimuat ulang.
 */
function toggleMirror() {
  state.mirror = !state.mirror;
  try {
    localStorage.setItem('selaras.mirror', state.mirror ? '1' : '0');
  } catch (e) {
    // localStorage bisa diblokir (mode privat); abaikan, cukup sesi ini saja.
  }
  applyMirror();
}

/**
 * Mematikan kamera: hentikan seluruh track, lepaskan srcObject,
 * dan kosongkan preview. Dipanggil saat meninggalkan halaman scan.
 */
function stopWebcam() {
  // Naikkan generasi permintaan: getUserMedia() yang belum selesai akan
  // membuang stream-nya sendiri begitu resolve (lihat initWebcam).
  state.cameraReqId += 1;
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
    // Chrome kadang masih memegang perangkat (LED indikator tetap menyala)
    // selama elemen <video> belum benar-benar dilepas. `load()` memaksa
    // pipeline media dibongkar sehingga kamera dilepas seketika.
    video.removeAttribute('src');
    try {
      video.load();
    } catch (e) {
      // sebagian browser melempar error untuk src kosong; abaikan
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

/**
 * Berpindah tampilan antara: 'scan', 'results', 'detail'
 */
function switchView(viewName) {
  state.currentView = viewName;
  camLog('switchView', viewName);

  // Kamera hanya hidup di halaman scan; keluar dari scan -> matikan kamera
  if (viewName !== 'scan') {
    stopWebcam();
  } else if (state.uploadedImage) {
    // Mode foto: tampilkan kembali foto, jangan nyalakan kamera
    showUploadedPreview();
  } else if (state.cameraUnavailable) {
    showSampleFallback();
  } else if (!state.stream && !state.cameraStarting) {
    // Nyalakan kembali kamera saat pengguna kembali ke halaman scan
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

/**
 * Mengambil snapshot dari webcam atau citra sampel dan mengirimkan ke API backend
 */
async function captureAndAnalyze() {
  showLoading(true);

  const video = document.getElementById('webcam');
  const canvas = document.getElementById('snapshot-canvas');

  // Prioritas 1: foto yang diunggah pengguna
  let base64Image = state.uploadedImage || '';
  const usingUpload = Boolean(state.uploadedImage);

  // Prioritas 2: frame kamera
  if (!base64Image && state.stream && video.videoWidth > 0) {
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext('2d');
    // Snapshot mengikuti tampilan preview: bila mode cermin aktif, frame ikut
    // dibalik agar yang dianalisis sama persis dengan yang dilihat pengguna.
    if (state.mirror) {
      ctx.translate(canvas.width, 0);
      ctx.scale(-1, 1);
    }
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    base64Image = canvas.toDataURL('image/jpeg', 0.9);
  }

  try {
    if (base64Image) {
      const resp = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image: base64Image }),
      });
      const result = await resp.json();

      if (!resp.ok) {
        // Wajah tidak terdeteksi: tampilkan pesan, kamera/foto tetap hidup
        const fallback = usingUpload
          ? 'Wajah tidak terdeteksi pada foto ini. Coba foto lain yang menampilkan wajah dengan jelas.'
          : 'Wajah tidak terdeteksi. Posisikan wajah di dalam oval panduan dengan pencahayaan yang cukup, lalu coba lagi.';
        showLoadingMessage(result.error || fallback);
        return;
      }

      renderAnalysisResult(result);
      showLoading(false);
      // Pindah ke halaman hasil -> switchView() mematikan kamera
      switchView('results');
    } else {
      // Kamera tidak tersedia: pakai contoh hasil, bukan hasil prediksi
      const resp = await fetch('/api/example-result');
      const result = await resp.json();
      renderAnalysisResult(result);
      showLoading(false);
      switchView('results');
    }
  } catch (e) {
    console.error('Analisis gagal:', e);
    // Fallback ke contoh hasil jika terjadi error koneksi
    loadExampleResult();
  }
}

/**
 * Menampilkan pesan singkat pada overlay loading lalu menutupnya otomatis
 */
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

/**
 * Memuat contoh hasil (seperti persis pada mockup gambar)
 */
async function loadExampleResult() {
  showLoading(true);
  try {
    const resp = await fetch('/api/example-result');
    const result = await resp.json();
    renderAnalysisResult(result);
    showLoading(false);
    switchView('results');
  } catch (err) {
    showLoading(false);
    alert('Gagal memuat contoh hasil: ' + err.message);
  }
}

/**
 * Merender data hasil mood, bar emosi probabilitas, dan kartu rekomendasi
 */
function renderAnalysisResult(data) {
  state.analysisResult = data;
  const meta = data.meta || {};

  // Update Mood Header
  const titleEl = document.getElementById('res-mood-title');
  const descEl = document.getElementById('res-mood-desc');
  const badgeText = document.getElementById('res-mood-badge-text');
  const badgeEl = document.getElementById('res-mood-badge');

  if (titleEl) titleEl.textContent = meta.title || 'Sedang Merasa ' + data.prediction_label;
  if (descEl) descEl.textContent = meta.description || '';

  const confPercent = Math.round((data.confidence || 0.91) * 100);
  const labelIndo = EMOTION_MAP_ID[data.prediction_label] || data.prediction_label;
  if (badgeText) badgeText.textContent = `Mood Terdeteksi: ${labelIndo} • ${confPercent}%`;

  if (badgeEl && meta.badge_bg && meta.badge_color) {
    badgeEl.style.backgroundColor = meta.badge_bg;
    badgeEl.style.color = meta.badge_color;
  }

  // Render Bar Emosi Suasana Hati.
  // Hanya kelas yang benar-benar dikembalikan model yang ditampilkan; tidak ada
  // nilai default karangan untuk kelas yang tidak didukung model.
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

  // Render 4 Kartu Rekomendasi Kegiatan
  const actContainer = document.getElementById('activities-grid-container');
  if (actContainer) {
    actContainer.innerHTML = '';
    const recs = data.recommendations || [];

    recs.forEach((act) => {
      const card = document.createElement('div');
      card.className = 'activity-card';

      const imgSrc = `/static/img/activities/${act.image || 'park'}.jpg`;

      card.innerHTML = `
        <img class="activity-thumb" src="${imgSrc}" alt="${act.title}">
        <div class="activity-body">
          <div class="activity-head">
            <h4 class="activity-title">${act.title}</h4>
            <span class="activity-duration">${act.duration}</span>
          </div>
          <p class="activity-desc">${act.short_desc}</p>
          <div class="activity-footer">
            <button class="btn-bookmark" title="Simpan Kegiatan">
              <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                <path d="M19 21l-7-5-7 5V5a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2z"></path>
              </svg>
            </button>
            <button class="btn-coba-kegiatan" onclick='openActivityDetail(${JSON.stringify(act)})'>
              Coba Kegiatan
            </button>
          </div>
        </div>
      `;
      actContainer.appendChild(card);
    });
  }
}

/**
 * Membuka Halaman Detail Kegiatan (View 3) beserta tahapan langkahnya
 */
function openActivityDetail(act) {
  state.currentActivity = act;

  // Set gambar, tag, judul, dan deskripsi lengkap
  document.getElementById('detail-img').src = `/static/img/activities/${act.image || 'park'}.jpg`;
  document.getElementById('detail-mood-tag').textContent = act.badge_mood || 'Cocok untuk Mood';
  document.getElementById('detail-time-tag').textContent = act.duration || '15 mnt';
  document.getElementById('detail-title').textContent = act.title;
  document.getElementById('detail-desc').textContent = act.full_desc || act.short_desc;

  // Set teks konfirmasi selesai
  if (act.conclusion_text) {
    document.getElementById('complete-title').textContent = act.conclusion_text;
  }
  if (act.conclusion_sub) {
    document.getElementById('complete-sub').textContent = act.conclusion_sub;
  }

  // Render Langkah Bertahap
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

  // Setup Timer
  initTimer(act.timer_seconds || 900);

  // Buka View Detail
  switchView('detail');
}

/**
 * Inisialisasi hitungan timer kegiatan
 */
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

/**
 * Toggle Mulai / Jeda Timer
 */
function toggleTimer() {
  if (state.timerRunning) {
    // Jeda timer
    clearInterval(state.timerInterval);
    state.timerRunning = false;
    document.getElementById('timer-btn-text').textContent = 'Lanjutkan';
    document.getElementById('timer-icon').innerHTML = '<polygon points="5 3 19 12 5 21 5 3"></polygon>';
  } else {
    // Mulai timer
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
        initTimer(state.currentActivity ? state.currentActivity.timer_seconds || 900 : 900);
      }
    }, 1000);
  }
}

/**
 * Reset Timer ke durasi awal kegiatan
 */
function resetTimer() {
  if (state.currentActivity) {
    initTimer(state.currentActivity.timer_seconds || 900);
  } else {
    initTimer(900);
  }
}

/**
 * Memperbarui tampilan MM:SS pada timer
 */
function updateTimerDisplay() {
  const mins = Math.floor(state.timerRemaining / 60);
  const secs = state.timerRemaining % 60;
  const formatted = `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
  document.getElementById('timer-display').textContent = formatted;
}

/**
 * Menandai kegiatan selesai
 */
function markActivityComplete() {
  alert('Kegiatan telah ditandai selesai! Mari cek perubahan ekspresi wajahmu.');
  switchView('scan');
}

/**
 * Menampilkan / menyembunyikan overlay loading
 */
function showLoading(show) {
  const el = document.getElementById('loading-overlay');
  if (el) el.style.display = show ? 'flex' : 'none';
}
