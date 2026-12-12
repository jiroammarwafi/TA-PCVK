# Panduan Membaca Output Proyeksi LDA (A3)

Dokumen ini menjelaskan cara membaca dan menginterpretasi output dari skrip
`research/pipeline/03a-a3-lda-projection-display.py`, yang menampilkan
transformasi nilai dari **680 dimensi fitur hybrid** menjadi **6 komponen
diskriminan** oleh Linear Discriminant Analysis (LDA).

Dokumen ini menjawab pertanyaan revisi dosen:

> "LDA kurang jelas, data yang di LDA mana?"

Jawaban singkatnya:

| Pertanyaan | Jawaban | Di mana melihatnya |
|---|---|---|
| Data apa yang masuk LDA? | Vektor fitur 680-D hasil A2 | BAGIAN 0 |
| Angka sebelum LDA? | 680 nilai per sampel | BAGIAN 1 |
| LDA-nya belajar apa? | Matriks proyeksi 680×6 + rata-rata | BAGIAN 2 |
| Angka sesudah LDA? | 6 nilai per sampel (LD1..LD6) | BAGIAN 3 & 4 |
| LDA-nya bagus atau tidak? | Fisher ratio + silhouette | BAGIAN 5 |
| LDA dilatih pakai data apa? | Per-fold: hanya fold latih | BAGIAN 6 |
| Angka ini benar yang dipakai web? | Dibuktikan dengan paritas 1e-6 | BAGIAN 7 |

---

## Cara Menjalankan

```powershell
# Semua dataset (CK+ dan JAFFE), plus 3 berkas PNG
.\run.ps1 lda

# Setara dengan
.venv\Scripts\python.exe research\pipeline\03a-a3-lda-projection-display.py

# Tanpa membuat PNG
.venv\Scripts\python.exe research\pipeline\03a-a3-lda-projection-display.py --no-figures

# Hanya satu dataset
.venv\Scripts\python.exe research\pipeline\03a-a3-lda-projection-display.py --datasets ck

# Pilih sampel manual (default: 'auto' = satu sampel pertama tiap kelas)
.venv\Scripts\python.exe research\pipeline\03a-a3-lda-projection-display.py --samples 0 500
.venv\Scripts\python.exe research\pipeline\03a-a3-lda-projection-display.py --samples all

# Simpan output teks ke berkas (untuk lampiran laporan)
.venv\Scripts\python.exe research\pipeline\03a-a3-lda-projection-display.py > output_lda.txt
```

### Mode `--samples`

| Nilai | Perilaku | Jumlah sampel |
|---|---|---|
| `auto` **(default)** | Satu index pertama tiap kelas | 7 per dataset |
| `all` | Seluruh sampel | 981 (CK+) / 213 (JAFFE) |
| `0 500` | Daftar index manual | sesuai jumlah angka |

**Kenapa default-nya `auto`, bukan `0 1`?** Data CK+ diurutkan per kelas,
sehingga index 0 dan 1 sama-sama `anger`. Menampilkan dua sampel yang satu
kelas tidak membuktikan apa pun tentang LDA. Dengan `auto`, BAGIAN 1 dan
BAGIAN 3 memperlihatkan **ketujuh ekspresi sekaligus**.

Index yang dipilih mode `auto`:

| Kelas | CK+ index | subjek | JAFFE index | subjek |
|---|---|---|---|---|
| anger | 0 | S010 | 0 | KA |
| contempt | 135 | S138 | — | — |
| disgust | 189 | S005 | 3 | KA |
| fear | 366 | S011 | 6 | KA |
| happy | 441 | S010 | 10 | KA |
| neutral | — | — | 14 | KA |
| sadness | 648 | S011 | 17 | KA |
| surprise | 732 | S010 | 20 | KA |

Durasi: **3–5 detik**. Skrip ini **tidak mengubah** artefak atau angka laporan
apa pun — hanya membaca dan mencetak.

> Catatan: bila PowerShell menolak menjalankan `run.ps1` dengan pesan
> *"running scripts is disabled on this system"*, jalankan sekali:
> `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`

---

## Struktur Output

Output terbagi dalam **8 bagian** (BAGIAN 0 sampai BAGIAN 7) + **RINGKASAN FINAL**.

---

## BAGIAN 0 — Data yang Masuk LDA

### Contoh Output
```
BAGIAN 0 — DATA YANG MASUK LDA (CK)
================================================================================

  Berkas    : data\a2-features\ck_features.npz
  Kunci     : 'F' (fitur) dan 'y' (label)
  F         : shape=(981, 680), dtype=float32  <- inilah yang di-LDA
  y         : shape=(981,), dtype=int8
  Kelas (7) : ['anger', 'contempt', 'disgust', 'fear', 'happy', 'sadness', 'surprise']

  Distribusi label per kelas:
    0 anger      :  135 sampel (13.76%)
    1 contempt   :   54 sampel ( 5.50%)
    ...
```

### Cara Membaca

| Item | Interpretasi |
|---|---|
| **Berkas** | Lokasi artefak fitur A2 yang menjadi input LDA |
| **F** | Matriks fitur: 981 sampel × 680 fitur, `float32` |
| **y** | Label kelas tiap baris `F` (0–6) |
| **Distribusi label** | Jumlah sampel per kelas; berguna untuk membaca confusion matrix |

**Poin penting:** yang masuk LDA adalah **vektor fitur 680-D**, bukan citra.
Citra 128×128 sudah diubah menjadi fitur oleh A2 (SWT Haar level-1 → PHOG
pada subband A1). LDA sama sekali tidak melihat piksel.

---

## BAGIAN 1 — Nilai AWAL: Vektor 680-D Sebelum LDA

### Contoh Output
```
BAGIAN 1 — NILAI AWAL: VEKTOR FITUR 680-D SEBELUM LDA (CK)
================================================================================

  Susunan 680-D = PHOG pada subband A1, piramida L=3, 8 bin orientasi:
    Level 0  [  0:  8]   1 sel  x 8 bin =   8 fitur
    Level 1  [  8: 40]   4 sel  x 8 bin =  32 fitur
    Level 2  [ 40:168]  16 sel  x 8 bin = 128 fitur
    Level 3  [168:680]  64 sel  x 8 bin = 512 fitur
    Total = 8 x (1+4+16+64) = 680 fitur

  Sampel yang ditampilkan: 1 sampel tiap kelas, otomatis (7 sampel)
    index  kelas       subjek
        0  anger       S010
      135  contempt    S138
      189  disgust     S005
      366  fear        S011
      441  happy       S010
      648  sadness     S011
      732  surprise    S010

  Sampel index=0  kelas=anger
  vektor 680-D (float64)
    shape=(680,), dtype=float64
    min=0.000000, max=0.443207, mean=0.042269, std=0.063998
    non-zero: 631 / 680
    10 nilai pertama : [0.334087, 0.411231, 0.337905, ...]
```

### Cara Membaca

| Item | Interpretasi |
|---|---|
| **Tabel sampel** | Daftar index yang ditampilkan beserta kelas dan subjeknya |
| **Level 0–3** | Pembagian 680 fitur menurut tingkat piramida PHOG |
| **min/max** | Semua nilai PHOG berada di rentang 0–1 karena normalisasi L2 per level |
| **non-zero** | Jumlah fitur yang tidak nol; sisanya sel kosong tanpa gradien |
| **Rincian per level** | `L2=1.000000` di tiap level membuktikan normalisasi per level benar-benar diterapkan |

**Poin penting:** setiap level piramida punya norma L2 = 1. Ini konsekuensi
dari `norm="per_level"` — bukan kebetulan, dan bukan tanda data rusak.

---

## BAGIAN 2 — Parameter yang Dipelajari LDA

### Contoh Output
```
BAGIAN 2 — PARAMETER YANG DIPELAJARI LDA (CK)
================================================================================

  LDA tidak menyimpan 'data hasil' sebagai berkas: ia menyimpan
  MATRIKS PROYEKSI. Data 6-D dihitung saat dibutuhkan dengan rumus:
      Z = (F - xbar) @ scalings

  Dimensi input  (n_features_in_)      : 680
  Dimensi output (scalings_.shape[1])  : 6
  Alasan 6 komponen: C - 1 = 7 - 1 = 6

  xbar_ (rata-rata fitur pada data latih)
    shape=(680,), dtype=float64
    min=0.000797, max=0.422021, mean=0.041232, std=0.057327
    10 nilai pertama: [0.319952, 0.386813, 0.351473, ...]

  scalings_ : shape=(680, 6)
    5 baris pertama x 6 kolom (baris = fitur ke-0..4, kolom = LD1..LD6):
      fitur[  0] : [-140.464392, +77.686750, -547.758154, -21.377714, +176.814201, -141.515687]
      fitur[  1] : [+39.074384, -502.716063, -504.783670, -395.145251, +12.023306, -298.203148]
      ...
    Norma tiap kolom (panjang vektor diskriminan):
      LD1: ||v||=23625.566345
      LD2: ||v||=25127.748227
      ...

  explained_variance_ratio_ (proporsi variance tiap komponen):
    LD1: 0.401745  ( 40.17%)
    LD2: 0.259346  ( 25.93%)
    LD3: 0.141710  ( 14.17%)
    LD4: 0.078939  (  7.89%)
    LD5: 0.062247  (  6.22%)
    LD6: 0.056013  (  5.60%)
    Jumlah : 1.000000
```

### Cara Membaca

| Item | Interpretasi |
|---|---|
| **Rumus `Z = (F − xbar) @ scalings`** | Inilah seluruh isi LDA; tidak ada yang disembunyikan |
| **`xbar_`** | Rata-rata 680 fitur pada data latih (pusat data) |
| **`scalings_`** | Matriks 680×6; tiap **kolom** adalah satu vektor diskriminan LD1..LD6 |
| **Norma kolom** | Panjang tiap vektor diskriminan — menunjukkan bobot relatif komponen |
| **EVR** | Proporsi variance yang dijelaskan tiap komponen |
| **`priors_`** | Proporsi kelas pada data latih |

### ⚠ Peringatan Interpretasi EVR

Karena `n_components = C − 1 = 6` sudah **menghabiskan seluruh komponen yang
mungkin dihasilkan LDA**, jumlah `explained_variance_ratio_` **selalu 100%**.

Ini **bukan** bukti LDA sempurna. Kalau ditanya *"kok 100%?"*, jawabannya:
100% di sini berarti "6 komponen sudah mencakup semua komponen yang ada",
bukan "6 komponen menjelaskan semua informasi". Ukuran yang jujur ada di
BAGIAN 5.

---

## BAGIAN 3 — Nilai AKHIR: 680-D Menjadi 6-D

### Contoh Output
```
BAGIAN 3 — NILAI AKHIR: HASIL LDA, 680-D MENJADI 6-D (CK)
================================================================================

  Z (hasil lda.transform) : shape=(981, 6), dtype=float64

  Rentang tiap komponen:
    LD1: min= -22.3873  max=  36.6641  mean=  -0.0000  std=  19.0419
    LD2: min= -19.2029  max=  29.6350  mean=  -0.0000  std=  15.3110
    ...

  Sampel index=0  kelas=anger
    AWAL  : 680 nilai, min=0.000000, max=0.443207
    AKHIR : 6 nilai      [-14.049874, -3.906503, 18.063271, -1.581225, -11.330874, 8.381688]
    (ukuran turun dari 680 menjadi 6, yaitu 113.3x lebih ringkas)

    VERIFIKASI ARITMETIKA MANUAL (bukan memanggil sklearn):
      LD1: hitung manual =   -14.049874   lda.transform =   -14.049874   selisih = 1.60e-13
      LD2: hitung manual =    -3.906503   lda.transform =    -3.906503   selisih = 2.91e-13
      ...
      Cocok (toleransi 1e-6): True

--------------------------------------------------------------------------------
  RINGKASAN: satu sampel per kelas di ruang LDA
--------------------------------------------------------------------------------
  index  kelas       subjek        LD1                LD2                LD3  ...
      0  anger     S010        -14.049874     -3.906503    +18.063271  ...
    135  contempt  S138         +4.858000    -18.465598    +17.447003  ...
    189  disgust   S005        -18.763414    +26.101851     -5.664709  ...
    366  fear      S011         +7.013512     -4.356915     +2.827980  ...
    441  happy     S010        +35.695373     +6.339190     -0.018291  ...
    648  sadness   S011        -12.682156     -8.865687    +13.515587  ...
    732  surprise  S010         -5.265477    -17.611079    -13.764894  ...

  Catatan: sampel dengan subjek SAMA tetapi kelas BERBEDA
  membuktikan LDA memisahkan ekspresi, bukan identitas orang:
    subjek S010: anger, happy, surprise
    subjek S011: fear, sadness
```

### Cara Membaca

| Item | Interpretasi |
|---|---|
| **Rentang LD1..LD6** | Skala output LDA, bisa mencapai puluhan — **bukan** 0–1 |
| **AWAL vs AKHIR** | Sampel yang **sama** sebelum dan sesudah LDA |
| **Verifikasi manual** | `(F − xbar) @ scalings` dihitung ulang tanpa sklearn, lalu dicocokkan |
| **Tabel RINGKASAN** | Ketujuh kelas berdampingan — bukti langsung bahwa kelas terpisah di ruang LDA |
| **Catatan subjek** | Kelas berbeda dari subjek yang **sama** → LDA memisahkan ekspresi, bukan identitas |

### Argumen Kunci untuk Konsultasi

Perhatikan CK+: `anger`, `happy`, dan `surprise` semuanya berasal dari
**subjek S010** — orang yang sama. Namun LD1-nya berbeda jauh:

| Kelas | Subjek | LD1 |
|---|---|---|
| anger | S010 | −14,05 |
| happy | S010 | **+35,70** |
| surprise | S010 | −5,27 |

Artinya LDA memisahkan **ekspresi**, bukan menghafal identitas orang. Ini
sekaligus menjawab pertanyaan susulan soal kebocoran identitas subjek.

Pada JAFFE bahkan lebih kuat: ketujuh kelas berasal dari **subjek KA yang
sama**, dan tetap menghasilkan koordinat LD yang berbeda-beda.

### Poin Penting: Kenapa StandardScaler Wajib Setelah LDA

Perhatikan `LD1` CK+ punya rentang **−22 sampai +36**, sedangkan JAFFE hanya
**−7 sampai +9**. Skala puluhan ini membuat kernel RBF tidak efektif bila
dipakai langsung: `K(x,z) = exp(−‖x−z‖² / (2σ²))` dengan jarak sebesar itu
akan menghasilkan nilai mendekati nol untuk hampir semua pasangan.

Karena itu pipeline memasang `StandardScaler` **setelah** LDA dan **sebelum**
LS-SVM. Ini bukan tambahan tanpa alasan — angkanya ada di sini.

Verifikasi manual berfungsi sebagai bukti bahwa angka 6-D yang dicetak
benar-benar hasil rumus LDA, bukan hasil pemanggilan fungsi yang tidak jelas.

---

## BAGIAN 4 — Seluruh Dataset di Ruang LDA

### Contoh Output
```
BAGIAN 4 — SELURUH DATASET DI RUANG LDA (CK)
================================================================================

  Inilah 'data hasil LDA': 981 baris x 6 kolom.
  Shape akhir: (981, 6)  (asal: (981, 680))

  10 baris pertama:
  idx   kelas             LD1                LD2                LD3  ...
     0  anger         -14.049874     -3.906503    +18.063271  ...
     1  anger         -13.848947     -2.924408    +17.586803  ...

  Rata-rata tiap komponen PER KELAS (bukti kelas terpisah di ruang LDA):
  kelas       n     mean LD1       mean LD2       mean LD3  ...
  anger      135    -13.751219     -3.232603    +17.632952  ...
  contempt    54     +4.737604    -17.510401    +17.315085  ...
  disgust    177    -19.468058    +26.151771     -5.765576  ...
```

### Cara Membaca

| Item | Interpretasi |
|---|---|
| **"Inilah data hasil LDA"** | 981 baris × 6 kolom — bentuk konkret output LDA |
| **10 baris pertama/terakhir** | Cuplikan untuk verifikasi cepat |
| **Rata-rata per kelas** | Jika rata-rata tiap kelas berbeda jelas, kelas terpisah di ruang LDA |

**Ini jawaban paling literal** untuk pertanyaan *"data yang di LDA mana?"*.
Data hasil LDA adalah tabel 981×6 ini. Karena skrip tidak menulis CSV, tabel
ini muncul di terminal — salin ke laporan bila perlu lampiran.

Pada CK+, `disgust` punya mean LD2 ≈ +25 sementara `contempt` ≈ −17. Jarak
antar-kelas yang besar inilah yang membuat klasifikasi menjadi mudah — dan
sekaligus alasan kenapa akurasi dataset tinggi.

---

## BAGIAN 5 — Bukti Keterpisahan Kelas: 680-D vs 6-D

### Contoh Output
```
BAGIAN 5 — BUKTI KETERPISAHAN KELAS: 680-D vs 6-D (CK)
================================================================================

  Rasio Fisher trace(Sb)/trace(Sw)  -- semakin besar semakin terpisah:
    sebelum LDA (680-D) : 0.206864
    sesudah LDA (  6-D) : 150.009064
    perubahan           : +725.16x

  Silhouette score -- rentang -1..1, semakin besar semakin rapat:
    sebelum LDA (680-D) : +0.056884
    sesudah LDA (  6-D) : +0.913620
    selisih             : +0.856736

  Kesimpulan untuk data ini:
    Fisher   : NAIK (0.2069 -> 150.0091)
    Silhouette: NAIK (+0.0569 -> +0.9136)
    -> Keduanya naik: LDA berhasil memampatkan 680-D menjadi 6-D
       sambil membuat kelas justru lebih terpisah, bukan lebih tumpang tindih.
```

### Cara Membaca

| Ukuran | Arti | Arah bagus |
|---|---|---|
| **Rasio Fisher** | `trace(Sb)/trace(Sw)` — perbandingan sebaran antar-kelas vs dalam-kelas | Makin **besar** |
| **Silhouette** | Seberapa rapat sampel dengan kelasnya sendiri vs kelas lain, rentang −1..1 | Makin **besar** |

Ini dua ukuran yang **tidak** punya masalah "selalu 100%" seperti EVR.

### Hasil pada Kedua Dataset

| Dataset | Fisher 680-D | Fisher 6-D | Silhouette 680-D | Silhouette 6-D |
|---|---|---|---|---|
| CK+ | 0,2069 | **150,0091** (+725×) | +0,0569 | **+0,9136** |
| JAFFE | 0,1730 | **8,2620** (+47,8×) | +0,0070 | **+0,6269** |

**Poin penting:** LDA menaikkan keterpisahan kelas secara drastis. Ini
memvalidasi pilihan reduksi dimensi — tapi hati-hati: angka ini dihitung
pada data yang **sama** dengan yang dipakai melatih LDA, sehingga wajar
terlihat sangat bagus. Untuk estimasi yang jujur, lihat BAGIAN 6 dan
`docs/hasil.md` bagian subject-independent.

---

## BAGIAN 6 — LDA di Dalam 5-Fold Cross-Validation

### Contoh Output
```
BAGIAN 6 — LDA DI DALAM 5-FOLD CROSS-VALIDATION (CK)
================================================================================

  Untuk evaluasi, LDA TIDAK di-fit pada seluruh dataset, melainkan
  HANYA pada fold latih. Tujuannya mencegah kebocoran data.

  Fold 1/5
    fold latih :  784 sampel -> lda.fit_transform() -> (784, 6)
    fold uji   :  197 sampel -> lda.transform()     -> (197, 6)
    EVR        : [0.4347, 0.2558, 0.1372, 0.0683, 0.0607, 0.0434]
    rentang Z uji: -69.6027 .. +105.2300
  ...
  Rujukan silang: reports\a3-models\lssvm_multiclass_ck_results.json
    akurasi 5-fold (LDA + Scaler + OvO LS-SVM): 94.80% +- 0.67%
    akurasi per fold: [94.42%, 94.90%, 95.92%, 93.88%, 94.90%]
```

### Cara Membaca

| Item | Interpretasi |
|---|---|
| **fold latih → fit_transform** | LDA **dipelajari** hanya dari 784 sampel latih |
| **fold uji → transform** | 197 sampel uji hanya **diproyeksikan**, tidak ikut melatih |
| **EVR per fold** | Berbeda tiap fold — bukti LDA benar-benar dilatih ulang |
| **Rentang Z uji** | Bisa jauh melebihi rentang data latih (mis. fold 5: +391) karena sampel uji di luar distribusi latih |
| **Rujukan silang** | Akurasi resmi pipeline yang memakai LDA per-fold ini |

### Dua Konteks LDA — Jangan Sampai Tertukar

Ini sumber kebingungan yang paling sering muncul:

| Konteks | Di-fit pada | Dipakai untuk | Terlihat di |
|---|---|---|---|
| **Evaluasi 5-fold** | Hanya fold latih (784 sampel) | Mengukur akurasi yang dilaporkan | BAGIAN 6 |
| **Model final** | 100% data (981 sampel) | Diekspor ke `app/model.npz` untuk web | BAGIAN 2–4 |

Keduanya benar. Yang pertama mencegah kebocoran data saat **mengukur**;
yang kedua memaksimalkan data saat **memakai**. Kalau ditanya *"LDA-nya
dilatih pakai data apa?"*, jawabannya tergantung konteks — dan skrip ini
menampilkan keduanya secara berdampingan.

---

## BAGIAN 7 — Paritas dengan Model yang Dipakai Web

### Contoh Output
```
BAGIAN 7 — PARITAS DENGAN MODEL YANG DIPAKAI WEB (CK)
================================================================================

  Berkas model: app\model.npz

  lda_scalings : (680, 6)
  lda_xbar     : (680,)
  gamma        : 10.0
  sigma        : 2.0

  Proyeksi ulang memakai parameter model : (981, 6)
  Selisih maksimum terhadap BAGIAN 3-4    : 0.000e+00
  Paritas (toleransi 1e-6)                : True

  Artinya: Z yang dicetak di skrip ini IDENTIK dengan Z yang dihitung
  app/inference.py saat web memprediksi ekspresi.
```

### Cara Membaca

| Item | Interpretasi |
|---|---|
| **`app/model.npz`** | Model yang benar-benar dipakai web (CK+) |
| **Selisih maksimum** | Perbedaan antara CSV/print skrip dan parameter model |
| **Paritas True** | Angka di skrip ini = angka di web, terbukti secara numerik |

LDA punya **ambiguitas tanda ±**: vektor diskriminan `v` dan `−v` sama-sama
valid secara matematis. Bila model diekspor oleh proses lain, tandanya bisa
terbalik. Skrip ini menyejajarkan tanda lebih dulu, lalu mencocokkan nilai.
Bila ada kolom yang dibalik, nomornya dicetak.

Untuk JAFFE, berkas yang dipakai adalah `reports/a3-models/model_jaffe.npz`
karena `app/model.npz` adalah model default CK+.

---

## RINGKASAN FINAL

### Contoh Output
```
RINGKASAN FINAL
================================================================================

  CK   : (981, 680) -> (981, 6)   (680 fitur -> 6 komponen)
         jumlah sampel : 981
         jumlah kelas  : 7 (C-1 = 6)
         rentang LD1   : -22.3873 .. +36.6641

  JAFFE: (213, 680) -> (213, 6)   (680 fitur -> 6 komponen)
         jumlah sampel : 213
         jumlah kelas  : 7 (C-1 = 6)
         rentang LD1   : -7.1344 .. +8.7609

  PNG ditulis: 3 berkas
```

---

## Berkas PNG yang Dihasilkan

| Berkas | Isi |
|---|---|
| `reports/a3-models/figures/lda_scatter_ck.png` | Scatter LD1–LD2 dan LD1–LD3 CK+, diwarnai per kelas |
| `reports/a3-models/figures/lda_scatter_jaffe.png` | Idem untuk JAFFE |
| `reports/a3-models/figures/lda_ld1_histogram.png` | Distribusi LD1 per kelas, CK+ dan JAFFE berdampingan |

### Cara Membaca Scatter

- Tiap **titik** = satu citra wajah, diproyeksikan ke 2 komponen.
- Tiap **warna** = satu kelas ekspresi.
- **Cluster yang terpisah** = kelas mudah dibedakan.
- **Cluster yang tumpang tindih** = kelas sulit dibedakan (biasanya `anger`
  vs `sadness`, atau `fear` vs `surprise`).

Pada CK+, 7 cluster terlihat hampir terpisah sempurna. Pada JAFFE, cluster
lebih menyebar dan beberapa bertumpuk — konsisten dengan akurasi JAFFE
(84,98%) yang lebih rendah dari CK+ (94,80%).

### Cara Membaca Histogram LD1

- Tiap warna = satu kelas.
- **Puncak yang terpisah** di sumbu LD1 = kelas terpisah oleh komponen pertama.
- **Puncak yang menumpuk** = kelas tidak terbedakan oleh LD1 saja (perlu
  LD2–LD6).

Jumlah bin menyesuaikan ukuran dataset (24 bin untuk CK+, 14 bin untuk JAFFE)
agar histogram tidak terlalu rapat pada 213 sampel.

Pada CK+ histogram LD1 menunjukkan puncak yang hampir terpisah untuk `disgust`,
`happy`, `anger`, dan `surprise`. Pada JAFFE, semua kelas tumpang tindih di
LD1 — artinya komponen pertama saja tidak cukup, dan LDA tetap butuh LD2–LD6.
Ini konsisten dengan akurasi JAFFE (84,98%) yang lebih rendah dari CK+ (94,80%).

---

## Ringkasan Angka Kunci

| Angka | Nilai | Keterangan |
|---|---|---|
| Dimensi input | 680 | SWT Haar A1 → PHOG L=3, K=8 |
| Dimensi output | 6 | `C − 1 = 7 − 1` |
| Rasio kompresi | 113,3× | 680 / 6 |
| EVR kumulatif | 100% | Selalu 100% karena semua komponen terpakai |
| Fisher CK+ | 0,2069 → 150,0091 | Naik 725× |
| Fisher JAFFE | 0,1730 → 8,2620 | Naik 47,8× |
| Silhouette CK+ | +0,0569 → +0,9136 | Naik |
| Silhouette JAFFE | +0,0070 → +0,6269 | Naik |
| Akurasi 5-fold CK+ | 94,80% ± 0,67% | Dengan LDA per-fold |
| Akurasi 5-fold JAFFE | 84,98% ± 5,41% | Dengan LDA per-fold |

---

## Kalimat Siap Pakai untuk Konsultasi

> "Data yang masuk LDA adalah vektor fitur 680-D hasil SWT+PHOG dari
> `data/a2-features/`, bukan citra. LDA tidak menyimpan data hasil sebagai
> berkas — ia menyimpan matriks proyeksi 680×6. Hasil proyeksinya saya
> tampilkan langsung di skrip: 981 baris × 6 kolom untuk CK+, dengan
> verifikasi aritmetika manual `(F − xbar) @ scalings` yang selisihnya nol.
> Ada dua konteks: untuk evaluasi 5-fold LDA dilatih hanya pada fold latih
> (784 sampel) agar tidak bocor, sedangkan model final untuk web dilatih pada
> 100% data. Keduanya saya cetak berdampingan di BAGIAN 6 dan BAGIAN 2–4.
> Skripnya `research/pipeline/03a-a3-lda-projection-display.py`."

Dan bila ditanya *"kenapa hanya satu orang?"*:

> "Justru itu buktinya. Di CK+, `anger`, `happy`, dan `surprise` yang saya
> tampilkan semuanya subjek S010 — orang yang sama. Tapi LD1-nya −14,05,
> +35,70, dan −5,27. Di JAFFE seluruh tujuh kelas berasal dari subjek KA.
> Jadi LDA memisahkan ekspresinya, bukan menghafal identitas orangnya."
