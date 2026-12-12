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

`app/model.npz` adalah model **gabungan CK+ + JAFFE (8 kelas, 1.194 citra)**:
`anger`, `contempt`, `disgust`, `fear`, `happy`, `neutral`, `sadness`, `surprise`.
Model dilatih menggunakan **Regularized LDA (`solver="eigen", shrinkage="auto"`, 7 komponen)**
untuk mencegah *overfitting* pada wajah baru, diikuti `StandardScaler` dan
**One-vs-One LS-SVM (28 sub-model biner)** dengan hyperparameter $(C^*, \sigma^*)$
yang dioptimasi oleh **Algoritma Jaya** pada validasi *subject-independent*.

Konsekuensinya, UI menampilkan bar emosi untuk seluruh 8 kelas secara otomatis
(`orderLabels()` di `app/static/js/app.js` membaca kunci `probabilities` dari respons server),
termasuk kelas **`neutral`** (dari JAFFE) dan **`contempt`** (dari CK+).
