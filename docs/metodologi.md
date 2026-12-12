# Metodologi

## 1. Praproses (A1)

| Langkah | Parameter | Catatan |
|---|---|---|
| Grayscale | konversi OpenCV BGR→GRAY | ekspresi terletak pada geometri/intensitas, bukan warna |
| Deteksi & crop wajah | Viola–Jones (`haarcascade_frontalface_default`), crop persegi tanpa margin | mengikuti jurnal §4.1; deteksi pada resolusi kerja 128×128, *fallback* citra utuh bila wajah tidak terdeteksi |
| Resize | 128×128, `INTER_AREA` (downscale), `INTER_CUBIC` (upscale CK+ 48→128) | syarat vektor PHOG berukuran tetap |
| Histogram equalization | `cv2.equalizeHist` | normalisasi iluminasi/kontras |

**Catatan versi:** OpenCV 5 menghapus `cv2.CascadeClassifier` beserta berkas XML
Haar-nya, sehingga proyek ini memakai `opencv-python==4.14.0.94`.

**Satu sumber implementasi:** seluruh langkah di atas hidup di
`research/a1-data-preprocessing/face_detect.py` (`preprocess_image()`).
Notebook A1 dan aplikasi web (`app/main.py`) memanggil fungsi yang sama, bukan
menyalin logikanya. Deteksi wajah dijalankan pada resolusi kerja minimal
128×128 (CK+ asli 48×48), sehingga citra yang dilihat model saat latih dan saat
inferensi identik — diverifikasi oleh `tests/test_preprocessing.py`.

**Deviasi terhadap jurnal:** jurnal memakai *contrast stretching* 1% piksel
atas/bawah, sedangkan implementasi ini memakai histogram equalization. Tahap
deteksi wajah Viola–Jones **diterapkan** pada kedua sisi (A1 dan aplikasi web).
Konsekuensinya angka tidak dapat dibandingkan langsung dengan jurnal.

## 2. Ekstraksi fitur (A2)

### 2.1 SWT Haar level-1

Stationary Wavelet Transform bersifat *shift-invariant* karena tidak ada
downsampling. Untuk filter Haar:

```
A1[i,j] = (x[i,j] + x[i,j+1] + x[i+1,j] + x[i+1,j+1]) / 2   (padding periodik)
```

Empat subband berukuran sama dengan citra: A1 (aproksimasi), H1, V1, D1.
Hanya **A1** yang dipakai, karena memuat struktur bentuk frekuensi rendah.

Implementasi memakai PyWavelets bila tersedia, dan otomatis beralih ke
**implementasi numpy murni** bila DLL PyWavelets diblokir kebijakan
Application Control. Keduanya identik sampai 1e-12, diverifikasi pada citra
acak 16/64/128 piksel.

### 2.2 PHOG

1. Gradien via Sobel 3×3 → magnitudo `M = √(Gx² + Gy²)`, arah `θ = atan2(Gy,Gx) mod 360°`
2. Piramida spasial level 0–3: `1 + 4 + 16 + 64 = 85` sel
3. Histogram 8 bin per sel, dibobot magnitudo, lebar bin 45°
4. Normalisasi L2 **per level**, lalu konkatenasi

Dimensi (persamaan 2 jurnal):

```
F = K · Σ(l=0..L) 4^l = 8 · 85 = 680
```

## 3. Reduksi dimensi (A3)

LDA memproyeksikan 680-D ke `C−1` komponen yang memaksimalkan rasio
scatter antar-kelas terhadap scatter dalam-kelas.

**Input LDA** adalah vektor fitur hybrid hasil A2, `data/a2-features/*_features.npz`
kunci `F` — **bukan citra**:

| Dataset | Shape input `F` | Shape output LDA | Komponen |
|---|---|---|---|
| CK+ | (981, 680) `float32` | (981, 6) | 6 = `C−1` |
| JAFFE | (213, 680) `float32` | (213, 6) | 6 = `C−1` |

LDA tidak menyimpan data hasil sebagai berkas; yang tersimpan adalah
**matriks proyeksi** `scalings_` (680×6) dan rata-rata `xbar_` (680,).
Proyeksi dihitung dengan `Z = (F − xbar) @ scalings`.

**Catatan penting:** LDA di-fit **di dalam fold latih** (bukan pada seluruh
data). Ini mencegah kebocoran informasi dari data uji. Akibatnya angka kita
lebih rendah dari jurnal, yang tampaknya memakai LDA global. Model final yang
diekspor ke web (`app/model.npz`) dilatih pada 100% data — dua konteks ini
sengaja dibedakan.

> **Nilai angka sebelum & sesudah LDA dapat diperiksa langsung:**
> `research/pipeline/03a-a3-lda-projection-display.py`
> (atau `.\run.ps1 lda`). Skrip mencetak vektor 680-D, matriks proyeksi,
> hasil 6-D dengan verifikasi aritmetika manual, rata-rata per kelas, serta
> Fisher ratio & silhouette 680-D vs 6-D. Panduan membaca:
> `docs/panduan-membaca-output-lda.md`.

### 3.1 Ukuran keterpisahan

Karena `n_components = C−1 = 6` menghabiskan semua komponen yang mungkin,
`explained_variance_ratio_` selalu berjumlah 100% sehingga tidak informatif.
Dua ukuran berikut dipakai sebagai gantinya:

| Dataset | Fisher 680-D | Fisher 6-D | Silhouette 680-D | Silhouette 6-D |
|---|---|---|---|---|
| CK+ | 0,2069 | **150,0091** | +0,0569 | **+0,9136** |
| JAFFE | 0,1730 | **8,2620** | +0,0070 | **+0,6269** |

LDA menaikkan keterpisahan kelas secara drastis, sehingga reduksi 680→6
komponen tidak membuang informasi pemisah utama.


## 4. Klasifikasi (A3)

### 4.1 LS-SVM biner

LS-SVM mengganti pertidaksamaan margin SVM dengan persamaan, sehingga solusi
berupa sistem linear:

```
[ 0     yᵀ                ] [ b ]   [ 0 ]
[ y     Ω + (1/γ + ε)·I   ] [ α ] = [ 1 ]
```

dengan `Ω_ij = y_i y_j K(x_i, x_j)` dan decision function
`f(x) = Σ α_i y_i K(x_i, x) + b`.

Kernel RBF: `K(x,z) = exp(−‖x−z‖² / (2σ²))`.

Diselesaikan dengan `scipy.linalg.solve(assume_a='sym')` dan diverifikasi
lewat residual `‖A·sol − B‖ < 1e-5` pada unit test.

### 4.2 Multiclass One-vs-One

Untuk 7 kelas dibangun `7·6/2 = 21` classifier biner. Prediksi ditentukan
**majority voting**, dengan *margin* sebagai penentu bila terjadi seri.

### 4.3 Tuning hyperparameter

Grid search internal 3-fold pada fold latih:

| Parameter | Nilai |
|---|---|
| γ (regularisasi) | 1, 10, 50, 100, 500 |
| σ (bandwidth RBF) | 1; 1,5; 2; 3; 5 |

Fitness = akurasi rata-rata CV internal. `StandardScaler` di-fit ulang pada
tiap split internal agar tidak bocor.

## 5. Protokol evaluasi

### 5.1 Split acak (protokol A3)

`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.

### 5.2 Split subject-independent (A1)

`StratifiedGroupKFold(groups=subjects)` — seluruh citra satu subjek hanya
berada di train **atau** test. Wajib untuk CK+ karena berisi 3 frame berurutan
per sekuens (327 sekuens × 3 = 981 citra).

Skrip melakukan **assert** bahwa tidak ada irisan subjek antara train dan test.

### 5.3 Uji noise (A1)

Noise Gaussian ditambahkan pada ruang intensitas `[0,1]`:

```
x_noisy = clip(x + N(0, variance), 0, 1) → uint8
```

Variansi mengikuti jurnal: 0,01 / 0,02 / 0,05 / 0,10 (σ = 0,10–0,316).
`variance=0` menghasilkan salinan identik (kontrol).

### 5.4 Diagnosa kebocoran identitas (A1)

Mengukur seberapa besar fitur 680-D memuat **identitas subjek**, bukan
ekspresi. Tiga pengukuran pada `diagnose_identity.py`:

| Pengukuran | Protokol split | Yang diukur |
|---|---|---|
| `subject_identification` | **acak** (`StratifiedKFold`) | kemampuan menebak *siapa* orangnya dari fitur |
| `raw_features` | per subjek (`StratifiedGroupKFold`) | akurasi emosi pada fitur mentah, tanpa LDA |
| `lda_nested` | per subjek, LDA di-fit per fold | akurasi emosi setelah reduksi LDA |

**Mengapa tugas "tebak subjek" memakai split acak?** Kebocoran pada protokol
split acak justru terjadi karena frame orang yang sama muncul di train *dan*
test. Jadi split acak adalah protokol yang tepat untuk mengukur sinyal
identitas yang dapat dieksploitasi klasifier emosi. Memakai split per subjek
untuk tugas ini selalu menghasilkan ~0% (subjek uji tidak dikenal model) dan
mengukur hal yang berbeda.

Normalisasi `excess_over_chance = (acc − chance) / (1 − chance)` dipakai agar
tugas dengan jumlah kelas berbeda (7 emosi vs 118 subjek) dapat dibandingkan.

Subjek dengan kurang dari `diagnostics.min_images_per_subject` citra (default 5)
dilewati pada tugas identitas, karena tidak dapat di-CV secara adil.

## 6. Metrik

Untuk setiap kelas `c` (one-vs-rest):

```
Sensitivity = TP / (TP + FN)
Specificity = TN / (TN + FP)
Accuracy    = (TP + TN) / N
```

Dilaporkan sebagai rata-rata makro lintas kelas, plus confusion matrix agregat
dari seluruh fold.

## 7. Reproduksibilitas

| Aspek | Jaminan |
|---|---|
| Seed | `random_seed: 42` di `config.yaml` |
| Fold | `random_state=42`, stratified |
| Noise | `seed=42`, deterministik |
| Parameter | seluruhnya di `config.yaml`, tidak ada hardcode |
| Artefak | `.npz` tanpa pickle |
| Verifikasi | 50 item test — 49 lulus, 1 modul di-skip (`.\run.ps1 test`) |
| Diagnosa identitas | `diagnostics` di `config.yaml`; subjek < 5 citra dilewati |

### 7.1 Modul yang dapat diblokir Application Control

Kebijakan WDAC/Device Guard pada Windows dapat memblokir DLL biner Python.
Yang pernah teramati pada mesin pengembangan:

| Modul | Dampak | Penanganan |
|---|---|---|
| `pywt` | `tests/test_features.py` di-skip | `features.py` punya fallback SWT numpy murni |
| `cv2` | pembacaan citra di notebook A1 | jalankan di mesin lain / artefak `.npz` sudah tersedia |
| `pandas._libs._ujson` | `import pandas` **gagal total** | penulisan CSV memakai modul `csv` bawaan Python |
| `sklearn._gradient_boosting` | `RandomForestClassifier` tidak dapat diimpor | dilewati otomatis dan dicatat di `skipped_classifiers` |


## 8. Rujukan

Kar, N.B., Nayak, D.R., Babu, K.S., & Zhang, Y.-D. (2021). *A hybrid feature
descriptor with Jaya optimised least squares SVM for facial expression
recognition.* IET Image Processing, 15(7), 1471–1483.

Suykens, J.A.K., & Vandewalle, J. (1999). *Least squares support vector machine
classifiers.* Neural Processing Letters, 9(3), 293–300.

Bosch, A., Zisserman, A., & Muñoz, X. (2007). *Representing shape with a spatial
pyramid kernel.* Proc. ACM CIVR, 401–408.
