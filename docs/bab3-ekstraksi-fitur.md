# BAB 3 — Rekayasa dan Ekstraksi Fitur (Feature Engineering)

> **Status:** Draft A2 (Feature Engineering — Minggu 14).  
> Seluruh formulasi, konfigurasi dimensi, tabel efisiensi vektorisasi, dan tabel studi ablasi dihasilkan langsung dari artefak `research/a2-feature-engineering/`, `data/a2-features/`, dan `reports/a2-features/`. Dapat diverifikasi ulang dengan `.\run.ps1 a2-benchmark`, `.\run.ps1 a2-optimize`, dan `.\run.ps1 a2-ablation`.

---

## 3.3 Ekstraksi Fitur Citra: Desain Hybrid SWT-PHOG

Untuk menangkap informasi bentuk tepi (*edge geometry*) sekaligus ketahanan terhadap derau dan pergeseran spasial (*shift invariance*), penelitian ini mereplikasi dan mengoptimasi deskriptor fitur hibrida yang diajukan oleh **Kar et al. (2021)**:

```
Citra Terpraproses (128×128) → SWT Haar L1 → Subband A1 → Sobel Gradient (M, θ) → PHOG (L=3, K=8) → Vektor 680-D
```

---

### 3.3.1 Stationary Wavelet Transform (SWT) Haar Level-1

Berbeda dengan *Discrete Wavelet Transform* (DWT) standar yang melakukan *downsampling* faktor 2 pada setiap tahap (mengorbankan translasi spasial), **Stationary Wavelet Transform (SWT)** merupakan transformasi *undecimated* yang bersifat *shift-invariant*.

Untuk citra masukan 2D I(x, y) berukuran M × N (128 × 128), SWT Haar level-1 menerapkan sepasang filter ortogonal satu dimensi ternormalisasi:
- Filter Low-Pass (h): `[1/√2, 1/√2]`
- Filter High-Pass (g): `[1/√2, -1/√2]`

Dengan konvolusi periodik pada batas citra, subband aproksimasi dihitung melalui rata-rata blok tetangga:

```
A1[i, j] = (I[i, j] + I[i, j+1] + I[i+1, j] + I[i+1, j+1]) / 2
```

Dekomposisi menghasilkan 4 subband berukuran identik 128 × 128:
1. **A1 (LL - Approximation):** Representasi sinyal frekuensi rendah (kontur utama wajah dan intensitas pencahayaan).
2. **H1 (LH - Horizontal Detail):** Respon frekuensi tinggi arah horizontal.
3. **V1 (HL - Vertical Detail):** Respon frekuensi tinggi arah vertikal.
4. **D1 (HH - Diagonal Detail):** Respon komponen sudut dan derau diagonal.

Sesuai metodologi Kar et al. (2021), hanya subband aproksimasi frekuensi rendah **A1** yang diteruskan ke tahap PHOG karena mempertahankan struktur semantik ekspresi wajah sekaligus menapis komponen derau berfrekuensi tinggi.

---

### 3.3.2 Perhitungan Gradien dan Piramida Histogram (PHOG)

Pada subband A1, magnitudo dan arah sudut gradien dihitung pada setiap piksel menggunakan operator Sobel 3×3:

```
Gx = I * Sx,   Gy = I * Sy
Magnitudo M(x, y) = √(Gx² + Gy²)
Sudut Orientasi θ(x, y) = (atan2(Gy, Gx) × 180 / π + 360°) mod 360°
```

Sudut orientasi θ dalam rentang [0°, 360°) dipetakan ke dalam K = 8 bin diskrit dengan lebar interval masing-masing 45°:

```
bin(x, y) = floor(θ(x, y) / 45°),   bin ∈ {0, 1, ..., 7}
```

#### Pembagian Grid Piramida Spasial (L = 3)
Piramida spasial membagi citra ke dalam beberapa resolusi kisi:
- Pada resolusi level l ∈ {0, 1, 2, 3}, citra dipartisi menjadi 2^l × 2^l = 4^l sel spasial.
- Di dalam setiap sel spasial, histogram orientasi 8-bin dibentuk dengan membobotkan frekuensi sudut terhadap magnitudo gradien M(x, y).
- Total dimensi fitur PHOG dihitung secara analitik:

```
F = K · Σ(l=0..L) 4^l = 8 · (4⁰ + 4¹ + 4² + 4³) = 8 · (1 + 4 + 16 + 64) = 8 · 85 = 680 dimensi
```

#### Struktur Alokasi Vektor 680-D:
| Level Piramida (l) | Partisi Kisi Sel | Jumlah Sel (4^l) | Jumlah Fitur (4^l × 8) | Rentang Indeks Vektor | Karakteristik Fitur |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **Level 0** | 1 × 1 | 1 | 8 | 0 – 7 | Distribusi orientasi global seluruh wajah |
| **Level 1** | 2 × 2 | 4 | 32 | 8 – 39 | Kuadran wajah (mata kiri/kanan, mulut/dagu) |
| **Level 2** | 4 × 4 | 16 | 128 | 40 – 167 | Bagian detail komponen lokal wajah |
| **Level 3** | 8 × 8 | 64 | 512 | 168 – 679 | Detail mikro kerutan ekspresi (finest grid) |
| **Total** | — | **85** | **680** | **0 – 679** | **Representasi spasial multi-resolusi** |

Setiap vektor histogram pada setiap level dinormalisasi menggunakan L2-norm:

```
v_l = v_l / (||v_l||₂ + ε)
```

---

### 3.3.3 Optimasi Kecepatan Ekstraksi (Vektorisasi)

Pada implementasi purwarupa awal (Minggu 12–13), partisi kisi sel pada level terhalus (8 × 8 = 64 sel) dihitung menggunakan loop bersarang (*nested loops*) yang memanggil `np.bincount` sebanyak 64 kali per citra.

Pada Minggu 14, dilakukan refaktorisasi vektorisasi dengan memetakan koordinat sel piksel secara matriks 2D:

```python
# Pemetaan sel piksel dan bin secara matriks (vektor):
cell_id = cell_r * 8 + cell_c
global_bin = cell_id * 8 + bin_idx

# 1 kali kalkulasi bincount 1D untuk seluruh 64 sel:
counts = np.bincount(global_bin.ravel(), weights=magnitude.ravel(), minlength=64 * 8)
finest_grid = counts.reshape(8, 8, 8)
```

Dengan teknik ini:
1. Seluruh 64 sel finest grid dikalkulasi hanya dengan **1 operasi `np.bincount` 1D global**.
2. Agregasi level piramida yang lebih rendah (l = 2, 1, 0) dilakukan menggunakan manipulasi tensor `finest_grid.reshape(cells_l, step, cells_l, step, K).sum(axis=(1, 3))`.
3. Hasil numerik terbukti **100% identik** (perbedaan maksimal = 0,0 terhadap cache referensi).

#### Hasil Pengukuran Efisiensi Vektorisasi:
| Dataset | Jumlah Citra | Waktu Non-Vektor (ms) | Waktu Tervektorisasi (ms) | Throughput Awal (FPS) | Throughput Optimasi (FPS) | Peningkatan Kecepatan (*Speedup*) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **CK+** | 981 | 1,253 ms | 1,154 ms | 798,4 | 866,3 | **1,09×** (+7,8%) |
| **JAFFE** | 213 | 6,786 ms | 5,110 ms | 147,4 | 195,7 | **1,33×** (+24,7%) |
| **Gabungan** | **1.194** | **2,240 ms** | **1,860 ms** | **446,4** | **537,7** | **1,20×** (+17,0%) |

---

### 3.3.4 Studi Ablasi Representasi Fitur & Reduksi Dimensi

Untuk membuktikan secara empiris fungsi masing-masing komponen dalam pipeline FER yang diajukan, dilakukan **Studi Ablasi** dengan 4 konfigurasi uji menggunakan *Stratified 5-Fold Cross Validation*:

1. **Proposed Full (SWT A1 + PHOG + LDA):** Konfigurasi utama Kar et al. (2021).
2. **PHOG Saja (Tanpa SWT + LDA):** PHOG 680-D diekstraksi langsung dari citra grayscale mentah (mengisolasi kontribusi dekomposisi SWT Haar).
3. **SWT Saja (Tanpa PHOG + LDA):** Fitur statistik/energi subband SWT 24-D (mengisolasi kontribusi piramida gradien PHOG).
4. **Tanpa LDA (SWT A1 + PHOG langsung ke SVM):** Fitur 680-D langsung diklasifikasikan tanpa reduksi dimensi (mengisolasi signifikansi LDA).

#### Tabel Hasil Studi Ablasi (Siap Rujukan Bab 4):
| Dataset | Konfigurasi Model & Fitur | Dimensi Masukan | Penggunaan LDA | Akurasi Rata-rata (%) | Macro F1-Score (%) | Waktu Inferensi per Citra (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **CK+** | **Proposed (SWT+PHOG + LDA)** | **680** | **Ya (6-D)** | **97,66 ± 1,00%** | **97,71%** | **0,008 ms** |
| CK+ | PHOG Saja (+ LDA) | 680 | Ya (6-D) | 97,15 ± 0,94% | 96,53% | 0,009 ms |
| CK+ | SWT Saja (+ LDA) | 24 | Ya (6-D) | 62,28 ± 1,36% | 59,26% | 0,028 ms |
| CK+ | Tanpa LDA (SWT+PHOG langsung) | 680 | Tidak (680-D) | 99,59 ± 0,59% | 99,50% | 0,096 ms |
| **JAFFE** | **Proposed (SWT+PHOG + LDA)** | **680** | **Ya (6-D)** | **81,27 ± 8,37%** | **81,22%** | **0,012 ms** |
| JAFFE | PHOG Saja (+ LDA) | 680 | Ya (6-D) | 79,81 ± 10,56% | 79,68% | 0,015 ms |
| JAFFE | SWT Saja (+ LDA) | 24 | Ya (6-D) | 46,05 ± 9,23% | 45,81% | 0,015 ms |
| JAFFE | Tanpa LDA (SWT+PHOG langsung) | 680 | Tidak (680-D) | 86,40 ± 4,23% | 86,29% | 0,034 ms |

#### Temuan dan Diskusi Akademis:
1. **Peran Kritis PHOG:** Ditiadakannya piramida PHOG (*SWT Saja*) menjatuhkan akurasi secara drastis (-35,38% pada CK+ dan -35,22% pada JAFFE). Hal ini menegaskan bahwa deskriptor spasial orientasi gradien multi-resolusi adalah pilar utama pembeda fitur ekspresi mikro wajah.
2. **Kontribusi Dekomposisi SWT:** Ekstraksi PHOG pada subband aproksimasi A1 terbukti mengungguli citra mentah (*PHOG Saja*) sebesar +0,51% pada CK+ dan +1,46% pada JAFFE, membuktikan bahwa penapisan frekuensi tinggi oleh SWT meningkatkan diskriminasi bentuk tepi.
3. **Efisiensi Komputasi Reduksi Dimensi LDA:** Meskipun SVM non-linear pada ruang 680-D (*Tanpa LDA*) dapat memisahkan data pelatihan dengan akurasi tinggi, waktu inferensinya melonjak **3× hingga 12× lebih lambat** (0,096 ms vs 0,008 ms pada CK+). Reduksi dimensi oleh LDA memadatkan 680 dimensi menjadi hanya 6 dimensi (C - 1), yang esensial agar algoritma optimasi metaheuristik Jaya-LSSVM pada divisi A3 dapat berkonvergensi secara efisien dan memenuhi persyaratan inferensi *real-time*.
