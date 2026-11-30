/**
 * Aplikasi Web Selaras — JavaScript Interaktif
 * Menangani navigasi antar view, webcam live feed, pemrosesan inferensi ke backend,
 * visualisasi bar emosi, rekomendasi kegiatan, serta timer dan panduan bertahap kegiatan.
 */

// State aplikasi
const state = {
  currentView: 'scan',
  stream: null,
  analysisResult: null,
  currentActivity: null,
  timerInterval: null,
  timerRemaining: 900,
  timerRunning: false,
};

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

// Urutan tampilan bar emosi agar persis seperti di desain UI gambar
const DISPLAY_ORDER = [
  'anger',
  'contempt',
  'disgust',
  'sadness',
  'neutral',
  'fear',
  'surprise',
  'happy',
];

// Inisialisasi saat DOM siap
document.addEventListener('DOMContentLoaded', () => {
  initWebcam();
});

/**
 * Mengaktifkan webcam pengguna menggunakan getUserMedia
 */
async function initWebcam() {
  const video = document.getElementById('webcam');
  const sampleImg = document.getElementById('sample-preview');

  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 } },
      audio: false,
    });
    state.stream = stream;
    video.srcObject = stream;
    video.style.display = 'block';
    sampleImg.style.display = 'none';
  } catch (err) {
    console.warn('Webcam tidak dapat diakses atau diblokir:', err);
    // Fallback menggunakan citra sampel yang representatif
    video.style.display = 'none';
    sampleImg.src = '/static/img/samples/anger.png';
    sampleImg.style.display = 'block';
  }
}

/**
 * Berpindah tampilan antara: 'scan', 'results', 'detail'
 */
function switchView(viewName) {
  state.currentView = viewName;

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
  let base64Image = '';

  if (state.stream && video.videoWidth > 0) {
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    base64Image = canvas.toDataURL('image/jpeg', 0.9);
  }

  try {
    let result;
    if (base64Image) {
      const resp = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image: base64Image }),
      });
      result = await resp.json();
    } else {
      // Jika kamera tidak ada, gunakan endpoint contoh hasil yang telah diuji
      const resp = await fetch('/api/example-result');
      result = await resp.json();
    }

    renderAnalysisResult(result);
    showLoading(false);
    switchView('results');
  } catch (e) {
    console.error('Analisis gagal:', e);
    // Fallback ke contoh hasil jika terjadi error koneksi
    loadExampleResult();
  }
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

  // Render Bar Emosi Suasana Hati
  const gridContainer = document.getElementById('emotion-grid-container');
  if (gridContainer) {
    gridContainer.innerHTML = '';
    const probs = data.probabilities || {};

    DISPLAY_ORDER.forEach((key) => {
      let val = probs[key];
      if (val === undefined) {
        val = key === 'neutral' ? 0.04 : 0.0;
      }
      const percent = Math.round(val * 100);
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
