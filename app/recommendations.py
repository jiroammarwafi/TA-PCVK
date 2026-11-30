"""
Data Rekomendasi Kegiatan berdasarkan Mood / Emosi (Selaras).
Setiap mood memiliki daftar rekomendasi kegiatan relaksasi/pemulihan,
lengkap dengan durasi, gambar, deskripsi, dan langkah-langkah kegiatan secara bertahap.
"""

MOOD_METADATA = {
    "anger": {
        "title": "Sedang Merasa Marah",
        "description": "Wajahmu menunjukkan ketegangan di bagian alis dan rahang. Ambil jeda sebentar untuk menenangkan pikiran sebelum lanjut beraktivitas atau berdiskusi.",
        "badge_color": "#b91c1c",
        "badge_bg": "#fee2e2",
        "badge_text": "Mood Terdeteksi: Marah",
        "label_id": "Marah"
    },
    "contempt": {
        "title": "Sedang Merasa Skeptis / Meremehkan",
        "description": "Terlihat sedikit asimetri di sekitar bibir yang menandakan rasa jenuh atau sinis. Luangkan sejenak waktu untuk me-reset fokus dan melihat sudut pandang baru.",
        "badge_color": "#c2410c",
        "badge_bg": "#ffedd5",
        "badge_text": "Mood Terdeteksi: Meremehkan / Sinis",
        "label_id": "Meremehkan"
    },
    "disgust": {
        "title": "Sedang Merasa Kurang Nyaman / Jijik",
        "description": "Kerutan halus pada hidung dan bibir atas menandakan ada stimulus atau situasi yang mengganggu kenyamananmu saat ini.",
        "badge_color": "#b45309",
        "badge_bg": "#fef3c7",
        "badge_text": "Mood Terdeteksi: Tidak Nyaman / Jijik",
        "label_id": "Jijik"
    },
    "fear": {
        "title": "Sedang Merasa Cemas / Takut",
        "description": "Mata terbuka lebih lebar dengan sedikit ketegangan pada dahi menunjukkan rasa khawatir, tegang, atau kecemasan yang meningkat.",
        "badge_color": "#7c2d12",
        "badge_bg": "#ffedd5",
        "badge_text": "Mood Terdeteksi: Cemas / Takut",
        "label_id": "Takut"
    },
    "happy": {
        "title": "Sedang Merasa Bahagia & Berenergi",
        "description": "Sudut bibir terangkat dan mata berbinar rileks. Kondisi mentalmu sedang prima dan positif untuk belajar, berkarya, atau berbagi energi baik.",
        "badge_color": "#15803d",
        "badge_bg": "#dcfce7",
        "badge_text": "Mood Terdeteksi: Senang / Positif",
        "label_id": "Senang"
    },
    "sadness": {
        "title": "Sedang Merasa Lelah / Sedih",
        "description": "Kelopak mata dan sudut bibir sedikit turun, menandakan penurunan energi mental atau perasaan lesu yang butuh kehangatan dan istirahat.",
        "badge_color": "#1d4ed8",
        "badge_bg": "#dbeafe",
        "badge_text": "Mood Terdeteksi: Sedih / Lelah",
        "label_id": "Sedih"
    },
    "surprise": {
        "title": "Sedang Merasa Kaget / Terkejut",
        "description": "Alis terangkat tinggi dan mata terbuka lebar, menandakan adanya hal spontan atau tak terduga yang baru saja menyita perhatian penuhmu.",
        "badge_color": "#6d28d9",
        "badge_bg": "#ede9fe",
        "badge_text": "Mood Terdeteksi: Terkejut / Waspada",
        "label_id": "Terkejut"
    },
    "neutral": {
        "title": "Sedang Merasa Tenang & Netral",
        "description": "Otot wajah seimbang dan rileks. Pikiranmu dalam keadaan stabil, cocok untuk melanjutkan pekerjaan fokus atau refleksi santai.",
        "badge_color": "#0f766e",
        "badge_bg": "#ccfbf1",
        "badge_text": "Mood Terdeteksi: Tenang / Netral",
        "label_id": "Netral"
    }
}

RECOMMENDATIONS = {
    "anger": [
        {
            "id": "jalan-santai",
            "title": "Jalan Santai Tanpa Ponsel",
            "duration": "15 mnt",
            "timer_seconds": 900,
            "badge_mood": "Cocok untuk Mood: Marah",
            "short_desc": "Keluar sejenak dari ruang belajar atau meja kerja untuk menghirup udara segar dan mengistirahatkan mata dari layar.",
            "full_desc": "Saat merasa marah atau tegang, menjauh sejenak dari layar dan berjalan di ruang terbuka membantu menurunkan ketegangan fisik serta memberi ruang bagi pikiran untuk lebih tenang.",
            "image": "park",
            "steps": [
                {
                    "num": 1,
                    "title": "Simpan ponsel",
                    "desc": "Aktifkan mode senyap sementara agar notifikasi tidak memicu ulang rasa kesal atau memecah fokus."
                },
                {
                    "num": 2,
                    "title": "Berjalan dengan ritme santai",
                    "desc": "Keluar ke taman kampus, teras kantor, atau koridor yang memiliki sirkulasi udara baik dan pencahayaan alami."
                },
                {
                    "num": 3,
                    "title": "Perhatikan napas & sekitar",
                    "desc": "Tarik napas pelan lewat hidung, hembuskan perlahan sambil melemaskan bahu dan rahang yang tegang."
                }
            ],
            "conclusion_text": "Sudah selesai berjalan?",
            "conclusion_sub": "Tandai kegiatan selesai lalu cek ulang ekspresi wajahmu untuk melihat perubahan mood."
        },
        {
            "id": "minum-hangat",
            "title": "Jeda Minum Hangat & Napas 4-7-8",
            "duration": "8 mnt",
            "timer_seconds": 480,
            "badge_mood": "Cocok untuk Mood: Marah",
            "short_desc": "Seduh air atau teh hangat sambil melakukan tiga siklus pernapasan pelan untuk menurunkan ketegangan ringan.",
            "full_desc": "Suhu hangat dari minuman dan ritme napas 4-7-8 mengirimkan sinyal parasimpatis ke otak, memperlambat detak jantung yang terpacu akibat emosi tinggi.",
            "image": "tea",
            "steps": [
                {
                    "num": 1,
                    "title": "Seduh minuman hangat",
                    "desc": "Siapkan segelas air hangat, teh chamomile, atau infused water tanpa terburu-buru."
                },
                {
                    "num": 2,
                    "title": "Lakukan teknik napas 4-7-8",
                    "desc": "Tarik napas dalam 4 hitungan, tahan selama 7 hitungan, lalu hembuskan perlahan lewat mulut selama 8 hitungan."
                },
                {
                    "num": 3,
                    "title": "Minum secara perlahan",
                    "desc": "Rasakan sensasi hangat di tenggorokan dan dada setiap kali meneguk, biarkan tubuh rileks sepenuhnya."
                }
            ],
            "conclusion_text": "Sudah merasa lebih tenang?",
            "conclusion_sub": "Tandai kegiatan selesai lalu lakukan pemindaian ulang wajah."
        },
        {
            "id": "peregangan-leher",
            "title": "Peregangan Leher & Bahu di Kursi",
            "duration": "5 mnt",
            "timer_seconds": 300,
            "badge_mood": "Cocok untuk Mood: Marah",
            "short_desc": "Gerakan memutar bahu dan meregangkan leher perlahan untuk melepaskan kaku akibat duduk terlalu lama di depan laptop.",
            "full_desc": "Ketegangan emosional sering kali menumpuk di otot trapezius dan leher belakang. Meregangkan bagian ini secara terarah akan mengurangi sakit kepala tegang.",
            "image": "stretch",
            "steps": [
                {
                    "num": 1,
                    "title": "Duduk tegak tapi rileks",
                    "desc": "Letakkan kedua telapak kaki rata di lantai, luruskan tulang punggung tanpa membusungkan dada berlebihan."
                },
                {
                    "num": 2,
                    "title": "Miringkan kepala ke samping",
                    "desc": "Dekatkan telinga kanan ke bahu kanan secara lembut selama 15 detik, ulangi bergantian untuk sisi kiri."
                },
                {
                    "num": 3,
                    "title": "Putar bahu ke belakang",
                    "desc": "Lakukan putaran bahu ke belakang sebanyak 5 kali putaran lebar dan lembut, hembuskan napas dalam."
                }
            ],
            "conclusion_text": "Selesai meregangkan tubuh?",
            "conclusion_sub": "Tandai selesai untuk menyegarkan kembali catatan mood harianmu."
        },
        {
            "id": "audio-alam",
            "title": "Audio Suara Alam & Reset Meja",
            "duration": "12 mnt",
            "timer_seconds": 720,
            "badge_mood": "Cocok untuk Mood: Marah",
            "short_desc": "Putar suara hujan pelan sambil merapikan barang di meja dan menuliskan satu target kecil untuk sesi berikutnya.",
            "full_desc": "Merapikan lingkungan fisik yang berantakan secara psikologis membantu menata kembali pikiran yang kusut dan memulihkan kendali diri.",
            "image": "desk",
            "steps": [
                {
                    "num": 1,
                    "title": "Pasang headphone",
                    "desc": "Dengarkan audio ambient alam seperti rintik hujan, gemericik air sungai, atau angin pantai."
                },
                {
                    "num": 2,
                    "title": "Rapikan 3 benda di meja",
                    "desc": "Singkirkan cangkir kotor, rapikan tumpukan kertas, dan letakkan alat tulis pada tempatnya."
                },
                {
                    "num": 3,
                    "title": "Tuliskan 1 prioritas saja",
                    "desc": "Tuliskan satu hal sederhana di sticky note yang ingin diselesaikan setelah pikiran kembali jernih."
                }
            ],
            "conclusion_text": "Meja rapi & pikiran tenang?",
            "conclusion_sub": "Tekan tombol selesai untuk mengevaluasi kembali suasana hatimu."
        }
    ],
    "default": [
        {
            "id": "jeda-mata",
            "title": "Aturan 20-20-20 & Minum Air",
            "duration": "5 mnt",
            "timer_seconds": 300,
            "badge_mood": "Cocok untuk Relaksasi",
            "short_desc": "Alihkan pandangan sejauh 6 meter selama 20 detik dan minum segelas air segar untuk hidrasi otak.",
            "full_desc": "Mengistirahatkan akomodasi lensa mata membantu mengurangi ketegangan saraf kranial dan mengembalikan kesegaran berpikir.",
            "image": "desk",
            "steps": [
                {
                    "num": 1,
                    "title": "Pandang objek jauh",
                    "desc": "Lihat ke luar jendela atau sudut terjauh ruangan sejauh minimal 6 meter selama 20 detik."
                },
                {
                    "num": 2,
                    "title": "Kedipkan mata perlahan",
                    "desc": "Kedipkan mata beberapa kali untuk membasahi kornea yang kering karena menatap monitor."
                },
                {
                    "num": 3,
                    "title": "Minum segelas air putih",
                    "desc": "Habiskan satu gelas air bersuhu sejuk untuk melancarkan sirkulasi cairan tubuh."
                }
            ],
            "conclusion_text": "Mata terasa lebih segar?",
            "conclusion_sub": "Tandai selesai untuk kembali melanjutkan harimu."
        },
        {
            "id": "jalan-santai",
            "title": "Jalan Santai Tanpa Ponsel",
            "duration": "15 mnt",
            "timer_seconds": 900,
            "badge_mood": "Cocok untuk Semua Mood",
            "short_desc": "Keluar sejenak dari ruang belajar atau meja kerja untuk menghirup udara segar.",
            "full_desc": "Berjalan santai melancarkan sirkulasi darah ke otak, meredakan stres, dan memulihkan energi positif.",
            "image": "park",
            "steps": [
                {
                    "num": 1,
                    "title": "Simpan ponsel",
                    "desc": "Aktifkan mode senyap sementara agar notifikasi tidak memecah fokus."
                },
                {
                    "num": 2,
                    "title": "Berjalan santai",
                    "desc": "Keluar ke area terbuka atau koridor dengan sirkulasi udara baik."
                },
                {
                    "num": 3,
                    "title": "Bernapas teratur",
                    "desc": "Tarik napas dalam lewat hidung dan hembuskan perlahan sambil melangkah."
                }
            ],
            "conclusion_text": "Sudah selesai jalan santai?",
            "conclusion_sub": "Tandai kegiatan selesai dan cek perubahan mood kamu."
        },
        {
            "id": "peregangan-leher",
            "title": "Peregangan Ringan & Postur",
            "duration": "5 mnt",
            "timer_seconds": 300,
            "badge_mood": "Cocok untuk Pegal & Kaku",
            "short_desc": "Gerakan meluruskan tulang belakang dan merilekskan bahu di sela aktivitas.",
            "full_desc": "Peregangan singkat melepaskan ketegangan pada otot leher, punggung atas, dan bahu.",
            "image": "stretch",
            "steps": [
                {
                    "num": 1,
                    "title": "Luruskan postur tubuh",
                    "desc": "Duduk tegak, tarik bahu ke belakang dan ke bawah."
                },
                {
                    "num": 2,
                    "title": "Rentangkan kedua tangan",
                    "desc": "Kaitkan jari tangan dan dorong ke atas kepala secara perlahan."
                },
                {
                    "num": 3,
                    "title": "Hembuskan napas panjang",
                    "desc": "Turunkan tangan perlahan sambil menghembuskan napas lega."
                }
            ],
            "conclusion_text": "Sudah merasa lebih rileks?",
            "conclusion_sub": "Lanjutkan hari dengan postur yang lebih ergonomis."
        },
        {
            "id": "minum-hangat",
            "title": "Jeda Minum Hangat & Napas 4-7-8",
            "duration": "8 mnt",
            "timer_seconds": 480,
            "badge_mood": "Cocok untuk Ketenangan",
            "short_desc": "Nikmati kehangatan cangkir teh atau air hangat sambil bernapas dalam.",
            "full_desc": "Ritme napas perlahan membantu menyeimbangkan denyut jantung dan mengurangi ketegangan.",
            "image": "tea",
            "steps": [
                {
                    "num": 1,
                    "title": "Siapkan minuman hangat",
                    "desc": "Seduh teh herbal atau air hangat yang nyaman di lambung."
                },
                {
                    "num": 2,
                    "title": "Pernapasan sadar",
                    "desc": "Tarik napas 4 detik, tahan 7 detik, buang napas 8 detik."
                },
                {
                    "num": 3,
                    "title": "Nikmati setiap tegukan",
                    "desc": "Minum perlahan dan rasakan sensasi hangat menenangkan."
                }
            ],
            "conclusion_text": "Selesai jeda hangat?",
            "conclusion_sub": "Tandai selesai untuk kembali beraktivitas dengan tenang."
        }
    ]
}


def get_recommendations_for_mood(mood_label: str):
    """Mengembalikan daftar rekomendasi untuk mood tertentu."""
    mood = mood_label.lower().strip()
    if mood in RECOMMENDATIONS:
        return RECOMMENDATIONS[mood]
    return RECOMMENDATIONS["default"]


def get_mood_meta(mood_label: str):
    """Mengembalikan metadata deskripsi untuk mood tertentu."""
    mood = mood_label.lower().strip()
    if mood in MOOD_METADATA:
        return MOOD_METADATA[mood]
    return {
        "title": f"Sedang Merasa {mood_label.capitalize()}",
        "description": "Ekspresi wajah terbaca secara mikro. Ambil waktu jeda sejenak untuk menyeimbangkan energi tubuh dan pikiran.",
        "badge_color": "#0f766e",
        "badge_bg": "#ccfbf1",
        "badge_text": f"Mood Terdeteksi: {mood_label.capitalize()}",
        "label_id": mood_label.capitalize()
    }
