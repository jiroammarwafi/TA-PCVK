# app/ — Aplikasi Web (Divisi A4)

Folder ini **sengaja masih kosong**. Disediakan sebagai tempat kerja divisi
**A4 (Web & Integrasi)** agar terpisah dari kode penelitian di `research/`.

## Rencana isi

```
app/
├── main.py             # entry point (FastAPI atau server stdlib)
├── templates/          # HTML
├── static/
│   ├── css/            # CSS kustom (tanpa CDN)
│   └── js/             # JS vanilla
└── inference.py        # memuat model dari reports/ + prediksi
```

## Bahan yang dibutuhkan dari A1–A3

| Kebutuhan | Lokasi | Status |
|---|---|---|
| Matriks fitur | `data/a2-features/*.npz` | ✅ tersedia |
| Parameter model (LDA + LS-SVM) | `app/model.npz` (`reports/a3-models/model.npz`) | ✅ tersedia (A3) |
| Engine inferensi NumPy murni | `app/inference.py` (`research/a3-model-optimization/`) | ✅ tersedia (A3) |
| Daftar kelas & metrik | `reports/a3-models/*.json` | ✅ tersedia |
| Hasil uji noise & split | `reports/a1-subject-independent/*` | ✅ tersedia |

## Catatan teknis

- Rencana UI: **HTML + CSS + JavaScript vanilla**, tanpa framework dan tanpa CDN
  agar demo tetap berjalan offline.
- Belum ada Docker pada tahap ini.
- Agar web dan penelitian tidak tercampur, A4 **tidak** menaruh kode di
  `research/`; cukup mengimpor modul dari sana bila perlu.

## Kelas yang didukung aplikasi

`app/model.npz` adalah model **CK+ 7 kelas** (981 citra): `anger`, `contempt`,
`disgust`, `fear`, `happy`, `sadness`, `surprise`. **Tidak ada kelas `neutral`**,
karena salinan dataset CK+ di repo ini tidak memuat folder `neutral` (jurnal
Kar et al. 2021 memakai 123 citra netral CK+ pada Tabel 2, sehingga di jurnal
CK+ berjumlah 8 kelas).

Model dilatih menggunakan **Regularized LDA (`solver="eigen", shrinkage="auto"`,
6 komponen)** untuk mencegah *overfitting* bobot proyeksi pada wajah baru, diikuti
`StandardScaler` dan **One-vs-One LS-SVM (21 sub-model biner)** dengan parameter
$(C^*, \sigma^*)$ hasil optimasi **Algoritma Jaya** pada validasi *subject-independent*.

Konsekuensinya, UI **hanya menampilkan bar emosi untuk kelas yang benar-benar
dikeluarkan model** (`orderLabels()` di `app/static/js/app.js` membaca kunci
`probabilities` dari respons server). Tidak ada nilai default karangan. Bila
kelak model 8 kelas tersedia, bar "Netral" muncul otomatis tanpa mengubah JS.

Wajah netral saat ini akan dipetakan ke salah satu dari 7 kelas tersebut; hal ini
dicatat sebagai deviasi terhadap jurnal, bukan sebagai bug.
