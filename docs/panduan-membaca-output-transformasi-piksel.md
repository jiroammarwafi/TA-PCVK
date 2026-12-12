# Panduan Membaca Output Transformasi Piksel A2

Dokumen ini menjelaskan cara membaca dan menginterpretasi output dari script `research/pipeline/02a-a2-pixel-transformation-display.py` yang menampilkan transformasi angka piksel dari tahap praproses hingga fitur PHOG 680-D.

---

## Cara Menjalankan

```bash
# Dari root project
uv run python research/pipeline/02a-a2-pixel-transformation-display.py

# Atau save output ke file
uv run python research/pipeline/02a-a2-pixel-transformation-display.py > output_transformasi.txt
```

---

## Struktur Output

Output terbagi dalam **6 bagian utama** + **1 ringkasan final**.

---

## BAGIAN 1: Transformasi SWT Haar Level-1 (2 Sampel)

### Contoh Output:
```
--- CK+ Citra ke-0 (Kelas: anger) ---
Piksel asli (uint8)       : shape=(128, 128), dtype=uint8
  Min=0, Max=255, Mean=122.74, Std=76.33
  Piksel corner (0,0)-(0,5)      : [59 57 48 34 25 28]
  Piksel corner (127,122)-(127,127): [215 216 219 220 221 221]

  Subband A1 (float64)        : shape=(128, 128), dtype=float64
    Min=0.0000, Max=510.0000, Mean=245.4712, Std=151.0351
    Sample nilai (0,0)-(0,5)        : [115.  104.5  82.   59.   53.   63.5]
    Sample nilai (127,122)-(127,127): [386.5 440.  467.  473.5 475.5 394.5]
```

### Cara Membaca:

| Item | Interpretasi |
|------|-------------|
| **Piksel asli (uint8)** | Citra input 128×128 dari A1, nilai 0-255 |
| **Min/Max/Mean/Std** | Statistik distribusi intensitas piksel |
| **Corner samples** | Nilai piksel sudut kiri-atas (0,0) dan kanan-bawah (127,127) sebagai verifikasi |
| **Subband A1 (LL)** | Aproksimasi frekuensi rendah, **dipakai untuk PHOG** |
| **Subband H1 (LH)** | Detail horizontal (tepi horizontal) |
| **Subband V1 (HL)** | Detail vertikal (tepi vertikal) |
| **Subband D1 (HH)** | Detail diagonal (noise & tekstur) |

**Poin Penting:**
- **A1 range [0, 510]**: SWT undecimated tanpa downsampling, nilai bisa > 255
- **H1/V1/D1 mean ≈ 0**: Subband detail punya mean nol (komponen AC)
- **H1/V1/D1 bisa negatif**: Karena filter high-pass menghasilkan nilai ± 

---

## BAGIAN 2: Gradien Sobel dari Subband A1

### Contoh Output:
```
Gradien Magnitude (float64):
  Shape: (128, 128), dtype: float64
  Min=0.0000, Max=1123.2509, Mean=172.9789, Std=162.7598
  Sample nilai (0,0)-(0,5)        : [  0. 133. 178. 106.  30. 102.]

Gradien Angle [0,360°) (float64):
  Shape: (128, 128), dtype: float64
  Min=0.00°, Max=360.00°, Mean=176.14°, Std=103.40°
  Sample nilai (0,0)-(0,5)        : [  0. 180. 180. 180.   0.   0.]
```

### Cara Membaca:

| Item | Interpretasi |
|------|-------------|
| **Magnitude** | Kekuatan tepi di setiap piksel: `sqrt(dx² + dy²)` |
| **Angle [0,360°)** | Arah orientasi tepi (0°=→, 90°=↓, 180°=←, 270°=↑) |
| **High magnitude** | Tepi tajam (kontur wajah, bibir, mata) |
| **Low magnitude** | Area flat (pipi, dahi) |

**Poin Penting:**
- Magnitude **selalu ≥ 0**
- Angle **[0, 360°)** (wraparound, 360° = 0°)
- Sample (0,0) magnitude=0 → area flat, tidak ada tepi
- Sample (64,64) magnitude=130 → ada tepi dengan orientasi 163°

---

## BAGIAN 3: Output PHOG 680-D untuk 2 Sampel

### Contoh Output:
```
--- CK+ Citra ke-0 (Kelas: anger) ---
Output PHOG (float32)       : shape=(680,), dtype=float32
  Min=0.000000, Max=0.433525, Mean=0.042808, Std=0.063638
  Sparsity (nilai 0): 40 / 680 (5.88%)

  Level 0 [0:8]       (1 sel)  : min=0.246772, max=0.433525, mean=0.348123, norm=1.000000
    Nilai: [0.33223224 0.42757478 0.3324196  0.4335248  0.24677236 0.35013115
 0.38373646 0.27859116]

  Level 1 [8:40]      (4 sel)  : min=0.049952, max=0.376089, mean=0.160259, norm=1.000000
    Nilai (8 pertama): [0.29364207 0.29956532 0.04995238 0.15052783 ...]
```

### Cara Membaca:

| Level | Indeks | Jumlah Sel | Jumlah Bin | Interpretasi |
|-------|--------|-----------|-----------|-------------|
| **L0** | 0-7 | 1 × 1 = 1 | 8 | Distribusi orientasi **global** seluruh wajah |
| **L1** | 8-39 | 2 × 2 = 4 | 32 | 4 kuadran (mata kiri/kanan, mulut/dagu) |
| **L2** | 40-167 | 4 × 4 = 16 | 128 | Region lokal (mata, hidung, mulut) |
| **L3** | 168-679 | 8 × 8 = 64 | 512 | Detail mikro (kerutan, tepi bibir) |

**Struktur Nilai:**
- **8 bin per sel**: bin 0=[0°,45°), bin 1=[45°,90°), ..., bin 7=[315°,360°)
- **Bobot**: Magnitude gradien di bin tersebut
- **Normalisasi per level**: `norm = 1.0` → setiap level punya kontribusi seimbang

**Poin Penting:**
- **Sparsity 5-7%**: Wajar, karena tidak semua orientasi ada di setiap sel
- **Level 0 nilai tinggi** (0.24-0.43): Distribusi global dominan
- **Level 3 nilai rendah** (0.00-0.26): Detail lokal lebih sparse
- **norm=1.000000**: Verifikasi normalisasi L2 per level benar

---

## BAGIAN 4: Ekstraksi Seluruh Dataset & Statistik Transformasi

### Contoh Output:
```
--- CK+ Dataset (981 citra) ---
Output fitur keseluruhan    : shape=(981, 680), dtype=float32
  Min=0.000000, Max=0.526848
  Mean=0.041813, Std=0.064296
  Jumlah elemen NaN: 0
  Jumlah elemen Inf: 0
  Sparsity (0 values): 37602 / 667080 (5.64%)

  Statistik per Kelas:
    anger      (n=135): min=0.000000, max=0.526848, mean=0.041547, std=0.064469
    contempt   (n= 54): min=0.000000, max=0.518777, mean=0.041977, std=0.064189
    ...
```

### Cara Membaca:

| Item | Interpretasi |
|------|-------------|
| **shape=(981, 680)** | 981 citra CK+, masing-masing 680 fitur |
| **dtype=float32** | Tipe data sesuai spesifikasi (hemat memori vs float64) |
| **NaN=0, Inf=0** | ✓ Tidak ada nilai invalid (ekstraksi sukses) |
| **Sparsity 5.64%** | Wajar untuk PHOG (tidak semua bin terisi) |
| **Per kelas konsisten** | Mean ≈ 0.041-0.042, Std ≈ 0.064 → distribusi fitur seragam antar kelas |

**Poin Penting:**
- **Min selalu 0**: Histogram tidak bisa negatif
- **Max < 1.0**: Karena normalisasi L2 per level
- **Mean/Std konsisten**: Fitur tidak bias ke kelas tertentu
- **Sparsity JAFFE (1.22%) < CK+ (5.64%)**: JAFFE lebih detail/kompleks

---

## BAGIAN 5: Perbandingan Piksel Awal vs Akhir

### Contoh Output:
```
--- CK+ Citra ke-789 (Kelas: surprise) ---

Nilai Piksel AWAL (uint8 -> float64):
  Min=0.00, Max=255.00, Mean=128.67, Std=74.68
  Total piksel: 16384, unique values: 202

Nilai Piksel AKHIR (680-D PHOG float32):
  Min=0.000000, Max=0.376062, Mean=0.041946, Std=0.064210
  Total fitur: 680, non-zero: 658

  Reduksi dimensi: 16384 piksel → 680 fitur
  Rasio kompresi: 24.09×
```

### Cara Membaca:

| Tahap | Dimensi | Rentang Nilai | Interpretasi |
|-------|---------|---------------|-------------|
| **Awal (piksel)** | 16384 (128×128) | [0, 255] uint8 | Raw intensity values |
| **Akhir (fitur)** | 680 | [0, ~0.5] float32 | Normalized histogram bins |
| **Kompresi** | 24.09× | - | Reduksi dimensi efisien |

**Poin Penting:**
- **Unique values awal**: 170-214 → variasi intensitas tinggi
- **Non-zero akhir**: 646-658 / 680 → 95% bin terisi (low sparsity sample)
- **Rasio kompresi tetap**: 16384 / 680 = 24.09× untuk semua citra

---

## BAGIAN 6: Verifikasi SWT Semua Data Citra Terolah

### Contoh Output:
```
✓ CK+ SWT selesai: 981 citra terolah

Statistik SWT CK+ (seluruh 981 citra):

  Subband A1:
    Min  → range [0.0000, 1.0000], mean=0.0097
    Max  → range [509.0000, 510.0000], mean=509.9949
    Mean → range [223.8387, 290.0389], mean=255.1276
    Std  → range [145.2658, 181.1651], mean=151.2961

  Subband H1:
    Min  → range [-253.5000, -42.5000], mean=-120.3578
    Max  → range [49.5000, 253.5000], mean=149.0158
    ...
```

### Cara Membaca:

| Subband | Range Min | Range Max | Mean | Interpretasi |
|---------|-----------|-----------|------|-------------|
| **A1 Min** | [0, 1] | 0.0097 | Hampir semua citra punya piksel gelap (0) |
| **A1 Max** | [509, 510] | 509.99 | Max mendekati batas teoritis 510 (2×255) |
| **A1 Mean** | [223.8, 290.0] | 255.13 | Rata-rata intensitas sekitar mid-gray |
| **H1 Mean** | [-0, 0] | 0.0 | ✓ Subband detail punya mean nol (terpusat) |

**Poin Penting:**
- **A1 range [0, 510]**: SWT Haar level-1 undecimated, nilai max = 2 × 255
- **H1/V1/D1 mean = 0**: Verifikasi filter high-pass benar (zero DC component)
- **Std berbeda antar citra**: H1 std [8.2, 21.7] → variasi tepi antar citra
- **981 + 213 = 1194 citra terolah**: ✓ Memenuhi revisi dosen

---

## Ringkasan Final

### Contoh Output:
```
✓ CK+   : 981 citra → (981, 680) fitur (680-D per citra)
✓ JAFFE : 213 citra → (213, 680) fitur (680-D per citra)
✓ SWT   : 1194 citra terolah (CK+ + JAFFE)

✓ SEMUA VERIFIKASI LOLOS!
  - Dimensi fitur: 680 (sesuai spek: 8 × 85 = 680)
  - Tipe data: float32
  - Tidak ada NaN/Inf: CK+=True, JAFFE=True
```

### Checklist Verifikasi:

| Item | Expected | Status |
|------|----------|--------|
| Dimensi fitur | 680 (8 bin × 85 sel) | ✓ |
| Tipe data | float32 | ✓ |
| NaN/Inf | 0 | ✓ |
| SWT terolah | 1194 citra (CK+ 981 + JAFFE 213) | ✓ |
| Normalisasi per level | norm = 1.0 | ✓ |

---

## Interpretasi untuk Laporan

### 1. Transformasi SWT Haar Level-1

**Temuan:**
- Subband A1 (aproksimasi) mempertahankan struktur wajah dengan range [0, 510]
- Subband detail (H1, V1, D1) memiliki mean = 0 (zero DC component)
- Std A1 (151.3) > Std H1 (14.0) > Std V1 (11.6) > Std D1 (2.5) → energi terpusat di aproksimasi

**Kesimpulan:**
Pemilihan subband A1 untuk PHOG **tepat** karena memuat informasi struktural dominan (Std tinggi) dan terbebas dari noise frekuensi tinggi (D1 Std rendah).

### 2. Gradien Sobel

**Temuan:**
- Magnitude range [0, 1123] dengan mean 173 → tepi wajah cukup jelas
- Angle terdistribusi [0°, 360°) → orientasi beragam (tidak bias horizontal/vertikal)

**Kesimpulan:**
Operator Sobel 3×3 berhasil menangkap informasi tepi multi-orientasi untuk histogram PHOG.

### 3. PHOG 680-D

**Temuan:**
- Sparsity rendah (5.6-6.8%) → sebagian besar bin terisi
- Normalisasi per level benar (norm = 1.0) → setiap level berkontribusi seimbang
- Statistik konsisten antar kelas → fitur tidak bias

**Kesimpulan:**
Ekstraksi PHOG **robust** dan menghasilkan representasi fitur yang seimbang untuk klasifikasi.

### 4. Reduksi Dimensi

**Temuan:**
- Kompresi 24.09× (16384 → 680) tanpa kehilangan informasi struktural
- Semua 1194 citra terolah sukses (NaN=0, Inf=0)

**Kesimpulan:**
Pipeline ekstraksi fitur **stabil** dan **efisien** untuk seluruh dataset.

---

## Troubleshooting

### Jika NaN/Inf muncul:

**Penyebab:**
- Normalisasi dibagi nol (semua gradien = 0)
- Overflow pada magnitude computation

**Solusi:**
- Tambahkan epsilon pada normalisasi (`eps=1e-7`)
- Gunakan `np.hypot(dx, dy)` untuk magnitude (lebih stabil)

### Jika Sparsity > 20%:

**Penyebab:**
- Citra terlalu flat (low contrast)
- Histogram equalization gagal

**Solusi:**
- Verifikasi praproses A1
- Periksa sample corner values subband A1

### Jika SWT Mean ≠ 0 untuk H1/V1/D1:

**Penyebab:**
- Implementasi filter salah
- Padding mode tidak periodik

**Solusi:**
- Verifikasi `mode='wrap'` pada `np.pad`
- Cek koefisien filter Haar: `[1/√2, 1/√2]` dan `[1/√2, -1/√2]`

---

## Referensi

- **Jurnal**: Kar et al. (2021), §4.2 & §5.1 (hal. 1475, 1478)
- **SWT**: Nason & Silverman (1995), shift-invariant wavelet transform
- **PHOG**: Bosch et al. (2007), pyramid of histograms of oriented gradients
- **Implementasi**: `research/a2-feature-engineering/features.py`
