"""
Rule-Based Recommendation Engine untuk Regulasi Emosi (Selaras - Divisi A4).

Referensi Psikoterapeutik & Kegiatan:
Silva, J. V. A., Reis, A. J., Dias, A. C. G., Zink, M. V., da Silva, J. P.,
Victor, C. C. de L., Gonzalez, L., & Lopes, F. M. (2025).
"Cognitive-behavioral strategies for emotional regulation in adolescents:
a proposal for a psychotherapeutic activity workbook."
Revista Brasileira de Terapias Cognitivas (RBTC), 2025;21:e20250552.
DOI: 10.5935/1808-5687.20250552 (Tabel 2, hal. 6 & Pembahasan, hal. 7).

Aturan Pemetaan (Rule-Based):
- IF emotion == 'anger'    -> Emosi 'Anger' pada jurnal (3 kegiatan regulasi amarah)
- IF emotion == 'fear'     -> Emosi 'Fear' pada jurnal (3 kegiatan regulasi rasa takut)
- IF emotion == 'happy'    -> Emosi 'Joy' pada jurnal (2 kegiatan penguatan emosi positif)
- IF emotion == 'sadness'  -> Emosi 'Sadness' pada jurnal (3 kegiatan penanganan kesedihan)
- IF emotion IN {'contempt', 'disgust', 'surprise'} (atau default/lainnya)
                           -> Default emosi 'Calm' pada jurnal, khusus mengambil
                              2 kegiatan: latihan pernapasan sadar (conscious breathing)
                              dan memutar lagu menenangkan (calm playlist).
"""

from typing import Any, Dict, List


JOURNAL_CITATION = "Silva et al. (2025), Rev. Bras. Ter. Cogn., 21:e20250552"


MOOD_METADATA: Dict[str, Dict[str, str]] = {
    "anger": {
        "title": "Sedang Merasa Marah",
        "description": (
            "Wajahmu menunjukkan ketegangan di area alis dan rahang. Sesuai panduan "
            "regulasi emosi CBT, mari kenali pemicunya dan salurkan amarah secara sehat tanpa menyakiti."
        ),
        "badge_color": "#b91c1c",
        "badge_bg": "#fee2e2",
        "badge_text": "Mood Terdeteksi: Marah",
        "label_id": "Marah",
    },
    "fear": {
        "title": "Sedang Merasa Takut / Cemas",
        "description": (
            "Ekspresi wajah menunjukkan kewaspadaan dan ketegangan. Mari evaluasi situasi "
            "secara objektif, bingkai ulang pikiran yang menakutkan, dan susun langkah berani bertahap."
        ),
        "badge_color": "#7c2d12",
        "badge_bg": "#ffedd5",
        "badge_text": "Mood Terdeteksi: Takut / Cemas",
        "label_id": "Takut",
    },
    "happy": {
        "title": "Sedang Merasa Bahagia & Positif",
        "description": (
            "Ekspresi wajahmu tampak cerah dan rileks. Momen positif ini sangat baik untuk "
            "memperkuat kesejahteraan diri lewat catatan pencapaian dan merencanakan aspirasi."
        ),
        "badge_color": "#15803d",
        "badge_bg": "#dcfce7",
        "badge_text": "Mood Terdeteksi: Senang",
        "label_id": "Senang",
    },
    "sadness": {
        "title": "Sedang Merasa Sedih",
        "description": (
            "Terlihat penurunan energi di sekitar mata dan sudut bibir. Mari terima perasaan ini "
            "dengan lembut, petakan rasa sedih di tubuh, dan temukan langkah kecil untuk bertumbuh."
        ),
        "badge_color": "#1d4ed8",
        "badge_bg": "#dbeafe",
        "badge_text": "Mood Terdeteksi: Sedih",
        "label_id": "Sedih",
    },
    "contempt": {
        "title": "Sedang Merasa Meremehkan / Jenuh",
        "description": (
            "Terlihat ekspresi asimetris ringan di sekitar bibir yang menandakan rasa skeptis atau jenuh. "
            "Sistem mengarahkanmu ke mode pemulihan tenang (Calm) lewat latihan pernapasan dan musik menenangkan."
        ),
        "badge_color": "#0f766e",
        "badge_bg": "#ccfbf1",
        "badge_text": "Mood Terdeteksi: Meremehkan",
        "label_id": "Meremehkan",
    },
    "disgust": {
        "title": "Sedang Merasa Kurang Nyaman / Jijik",
        "description": (
            "Kerutan halus pada pangkal hidung atau bibir atas menandakan ketidaknyamanan. "
            "Sistem mengarahkanmu ke mode pemulihan tenang (Calm) lewat latihan pernapasan dan musik menenangkan."
        ),
        "badge_color": "#0f766e",
        "badge_bg": "#ccfbf1",
        "badge_text": "Mood Terdeteksi: Jijik / Tidak Nyaman",
        "label_id": "Jijik",
    },
    "surprise": {
        "title": "Sedang Merasa Terkejut / Waspada",
        "description": (
            "Alis terangkat dan mata terbuka lebar menandakan respons kaget terhadap stimulus mendadak. "
            "Sistem mengarahkanmu ke mode pemulihan tenang (Calm) lewat latihan pernapasan dan musik menenangkan."
        ),
        "badge_color": "#0f766e",
        "badge_bg": "#ccfbf1",
        "badge_text": "Mood Terdeteksi: Terkejut",
        "label_id": "Terkejut",
    },
    "neutral": {
        "title": "Sedang Merasa Tenang & Netral",
        "description": (
            "Otot wajah tampak seimbang dan stabil. Pertahankan ketenangan pikiran dengan "
            "latihan pernapasan sadar dan musik yang menenangkan."
        ),
        "badge_color": "#0f766e",
        "badge_bg": "#ccfbf1",
        "badge_text": "Mood Terdeteksi: Netral",
        "label_id": "Netral",
    },
}


# Daftar kegiatan terstruktur berdasarkan Tabel 2 Jurnal Silva et al. (2025)
JOURNAL_ACTIVITIES: Dict[str, List[Dict[str, Any]]] = {
    # 1. Anger (Tabel 2 No. 4: When I feel anger; what to do when I feel anger; facing and reducing anger)
    "anger": [
        {
            "id": "anger-when-i-feel",
            "title": "Kenali Pemicu Saat Marah",
            "journal_activity": "When I feel anger",
            "duration": "10 mnt",
            "timer_seconds": 600,
            "badge_mood": "Jurnal CBT • Anger",
            "short_desc": (
                "Eksplorasi situasi pencetus amarah, tanda fisik di tubuh, dan pikiran awal "
                "yang muncul sebelum bereaksi."
            ),
            "full_desc": (
                "Diadaptasi dari aktivitas 'When I feel anger' (Silva et al., 2025): membantu "
                "mengenali situasi pemicu kemarahan dan memahami fungsi emosinya tanpa langsung meluapkan impuls."
            ),
            "image": "anger_trigger.svg",
            "steps": [
                {
                    "num": 1,
                    "title": "Jeda dan amati situasi pemicu",
                    "desc": "Berhenti sejenak dari situasi atau percakapan yang memicu kesal, lalu sebutkan dalam hati apa yang sebenarnya terjadi.",
                },
                {
                    "num": 2,
                    "title": "Catat sinyal fisik amarah",
                    "desc": "Perhatikan bagian tubuh yang menegang—misalnya rahang mengeras, bahu terangkat, napas memburu, atau telapak tangan mengepal.",
                },
                {
                    "num": 3,
                    "title": "Identifikasi pikiran otomatis",
                    "desc": "Tanyakan pada diri sendiri: 'Mengapa hal ini terasa mengganggu? Apakah ada kebutuhan atau batasan yang merasa terlanggar?'",
                },
            ],
            "conclusion_text": "Sudah mengenali pemicu amarahmu?",
            "conclusion_sub": "Lanjutkan ke strategi kontrol diri atau cek ulang ekspresi wajahmu.",
        },
        {
            "id": "anger-what-to-do",
            "title": "Kontrol Diri & Ekspresi Sehat",
            "journal_activity": "What to do when I feel anger",
            "duration": "8 mnt",
            "timer_seconds": 480,
            "badge_mood": "Jurnal CBT • Anger",
            "short_desc": (
                "Melatih cara mengekspresikan rasa marah secara aman tanpa menyakiti diri "
                "sendiri maupun orang lain."
            ),
            "full_desc": (
                "Diadaptasi dari aktivitas 'What to do when I feel anger' (Silva et al., 2025): "
                "mengganti reaksi impulsif atau agresif dengan teknik kontrol diri dan pelepasan energi yang sehat."
            ),
            "image": "anger_control.svg",
            "steps": [
                {
                    "num": 1,
                    "title": "Tahan respons impulsif 10 detik",
                    "desc": "Jangan langsung membalas pesan atau berbicara saat emosi di puncak; hitung mundur perlahan dari 10 ke 1.",
                },
                {
                    "num": 2,
                    "title": "Lepaskan ketegangan fisik secara aman",
                    "desc": "Kendurkan genggaman tangan, turunkan bahu, atau berjalan menjauh sejenak dari layar/ruangan yang memicu ketegangan.",
                },
                {
                    "num": 3,
                    "title": "Pilih ekspresi yang tidak merugikan",
                    "desc": "Alihkan amarah ke aktivitas aman seperti menulis keluhan secara jujur di catatan pribadi sebelum menyampaikannya ke orang lain.",
                },
            ],
            "conclusion_text": "Ketegangan fisik mulai mereda?",
            "conclusion_sub": "Tandai selesai lalu lanjutkan aktivitas dengan kepala lebih dingin.",
        },
        {
            "id": "anger-facing-reducing",
            "title": "Menghadapi & Meredakan Marah Secara Asertif",
            "journal_activity": "Facing and reducing anger",
            "duration": "12 mnt",
            "timer_seconds": 720,
            "badge_mood": "Jurnal CBT • Anger",
            "short_desc": (
                "Menyusun strategi komunikasi asertif tanpa menyalahkan agar masalah dapat "
                "diselesaikan tanpa konflik berlebih."
            ),
            "full_desc": (
                "Diadaptasi dari aktivitas 'Facing and reducing anger' (Silva et al., 2025): "
                "mengembangkan keterampilan komunikasi asertif dan strategi praktis menurunkan intensitas amarah."
            ),
            "image": "anger_assertive.svg",
            "steps": [
                {
                    "num": 1,
                    "title": "Ubah kalimat tuduhan menjadi 'Saya merasa...'",
                    "desc": "Susun pesan dengan format asertif: 'Saya merasa kesal ketika [situasi] terjadi, dan saya berharap [solusi].'",
                },
                {
                    "num": 2,
                    "title": "Evaluasi konsekuensi tindakan",
                    "desc": "Tanyakan pada diri sendiri: 'Apakah tindakan yang akan saya ambil melukai diri saya, orang lain, atau justru menyelesaikan masalah?'",
                },
                {
                    "num": 3,
                    "title": "Tentukan satu langkah penyelesaian",
                    "desc": "Pilih satu tindakan konkret yang tenang dan konstruktif untuk menghadapi sumber masalah setelah timer selesai.",
                },
            ],
            "conclusion_text": "Sudah siap berkomunikasi lebih tenang?",
            "conclusion_sub": "Tandai kegiatan selesai lalu lakukan scan ulang wajahmu.",
        },
    ],
    # 2. Fear (Tabel 2 No. 3: Fear scenario; threat assessment record; reframing fear; coping ladder, and acts of courage)
    "fear": [
        {
            "id": "fear-scenario-assessment",
            "title": "Skenario Takut & Evaluasi Ancaman",
            "journal_activity": "Fear scenario & Threat assessment record",
            "duration": "10 mnt",
            "timer_seconds": 600,
            "badge_mood": "Jurnal CBT • Fear",
            "short_desc": (
                "Mengidentifikasi skenario yang ditakuti dan menilai secara objektif "
                "seberapa besar ancaman nyata dibanding perkiraan pikiran."
            ),
            "full_desc": (
                "Diadaptasi dari 'Fear scenario & Threat assessment record' (Silva et al., 2025): "
                "membantu membedakan bahaya nyata dengan kecemasan yang dibesar-besarkan."
            ),
            "image": "fear_assess.svg",
            "steps": [
                {
                    "num": 1,
                    "title": "Tuliskan skenario yang membuat takut",
                    "desc": "Jelaskan secara spesifik hal apa yang saat ini membuatmu cemas atau khawatir akan terjadi.",
                },
                {
                    "num": 2,
                    "title": "Beri skor peluang kenyataan (0–100%)",
                    "desc": "Periksa fakta pendukung dan fakta penentang: seberapa besar kemungkinan skenario terburuk itu benar-benar terjadi?",
                },
                {
                    "num": 3,
                    "title": "Identifikasi sumber daya yang dimiliki",
                    "desc": "Catat hal apa saja yang bisa kamu kendalikan atau siapa yang bisa membantu jika situasi tersebut terjadi.",
                },
            ],
            "conclusion_text": "Ancaman terasa lebih terukur?",
            "conclusion_sub": "Lanjutkan ke pembingkaian ulang pikiran atau cek ulang mood-mu.",
        },
        {
            "id": "fear-reframing",
            "title": "Membingkai Ulang Rasa Takut (Reframing)",
            "journal_activity": "Reframing fear",
            "duration": "8 mnt",
            "timer_seconds": 480,
            "badge_mood": "Jurnal CBT • Fear",
            "short_desc": (
                "Melakukan restrukturisasi kognitif dengan menyusun sudut pandang baru "
                "yang lebih realistis dan menenangkan."
            ),
            "full_desc": (
                "Diadaptasi dari aktivitas 'Reframing fear' (Silva et al., 2025): "
                "merekonstruksi pikiran menakutkan menjadi pemaknaan ulang yang adaptif dan realistis."
            ),
            "image": "fear_reframe.svg",
            "steps": [
                {
                    "num": 1,
                    "title": "Tangkap pikiran katastrofik",
                    "desc": "Kenali kalimat di kepala yang dimulai dengan 'Bagaimana kalau gagal total...' atau 'Pasti akan buruk...'.",
                },
                {
                    "num": 2,
                    "title": "Uji dengan perspektif sahabat",
                    "desc": "Bayangkan teman dekatmu mengalami ketakutan yang sama—nasihat realistis dan suportif apa yang akan kamu katakan padanya?",
                },
                {
                    "num": 3,
                    "title": "Buat kalimat alternatif yang seimbang",
                    "desc": "Ganti pikiran awal dengan kalimat baru, misal: 'Situasi ini menantang, tapi aku bisa menghadapinya selangkah demi selangkah.'",
                },
            ],
            "conclusion_text": "Pikiran terasa lebih tenang & realistis?",
            "conclusion_sub": "Tandai selesai lalu lihat perubahan ekspresi wajahmu.",
        },
        {
            "id": "fear-coping-ladder",
            "title": "Tangga Koping & Tindakan Keberanian",
            "journal_activity": "Coping ladder and acts of courage",
            "duration": "12 mnt",
            "timer_seconds": 720,
            "badge_mood": "Jurnal CBT • Fear",
            "short_desc": (
                "Merancang langkah bertahap dari tantangan paling ringan menuju paling berani "
                "untuk melatih ketangguhan menghadapi rasa takut."
            ),
            "full_desc": (
                "Diadaptasi dari 'Coping ladder and acts of courage' (Silva et al., 2025): "
                "mengatasi rasa takut melalui paparan bertahap dan rencana aksi keberanian yang terukur."
            ),
            "image": "fear_ladder.svg",
            "steps": [
                {
                    "num": 1,
                    "title": "Susun 3 anak tangga tantangan",
                    "desc": "Tuliskan tantangan terkait rasa takutmu dari level ringan (anak tangga 1), sedang (2), hingga utama (3).",
                },
                {
                    "num": 2,
                    "title": "Lakukan anak tangga pertama sekarang",
                    "desc": "Ambil satu tindakan keberanian paling kecil hari ini—misalnya membuka materi, bertanya, atau memulai selama 3 menit.",
                },
                {
                    "num": 3,
                    "title": "Apresiasi setiap keberanian kecil",
                    "desc": "Catat bahwa keberanian bukan berarti tidak takut, melainkan tetap melangkah meski ada rasa ragu.",
                },
            ],
            "conclusion_text": "Siap mencoba langkah keberanian pertama?",
            "conclusion_sub": "Tandai kegiatan selesai dan scan ulang wajahmu setelahnya.",
        },
    ],
    # 3. Joy / Happy (Tabel 2 No. 1: Positive diary; aspiration chart)
    "happy": [
        {
            "id": "joy-positive-diary",
            "title": "Buku Harian Positif (Positive Diary)",
            "journal_activity": "Positive diary",
            "duration": "10 mnt",
            "timer_seconds": 600,
            "badge_mood": "Jurnal CBT • Joy",
            "short_desc": (
                "Mencatat tingkat kepuasan dari aktivitas harian dan pencapaian kecil "
                "sepanjang minggu untuk memperkuat emosi positif."
            ),
            "full_desc": (
                "Diadaptasi dari aktivitas 'Positive diary' (Silva et al., 2025): "
                "memelihara suasana hati bahagia dengan mengidentifikasi aktivitas yang menyenangkan dan pencapaian minggu ini."
            ),
            "image": "joy_diary.svg",
            "steps": [
                {
                    "num": 1,
                    "title": "Catat 3 momen menyenangkan hari ini",
                    "desc": "Tuliskan kejadian sederhana yang membuatmu tersenyum atau merasa puas hari ini, sekecil apa pun itu.",
                },
                {
                    "num": 2,
                    "title": "Tandai pencapaian minggu ini",
                    "desc": "Tuliskan hal-hal yang berhasil kamu selesaikan sepanjang minggu beserta hal baik yang kamu syukuri darinya.",
                },
                {
                    "num": 3,
                    "title": "Pilih aktivitas yang ingin diulang",
                    "desc": "Tandai satu kebiasaan positif dari daftar tersebut untuk dijadwalkan lagi agar energi bahagiamu terjaga.",
                },
            ],
            "conclusion_text": "Catatan positif sudah tersusun?",
            "conclusion_sub": "Tandai selesai untuk menjaga momentum suasana hati baikmu.",
        },
        {
            "id": "joy-aspiration-chart",
            "title": "Peta Aspirasi & Langkah Pencapaian",
            "journal_activity": "Aspiration chart",
            "duration": "12 mnt",
            "timer_seconds": 720,
            "badge_mood": "Jurnal CBT • Joy",
            "short_desc": (
                "Memetakan aspirasi serta target jangka pendek dan menyusun langkah nyata "
                "yang dibutuhkan untuk mencapainya."
            ),
            "full_desc": (
                "Diadaptasi dari aktivitas 'Aspiration chart' (Silva et al., 2025): "
                "memanfaatkan energi positif saat merasa senang untuk merancang tujuan bermakna dan langkah mencapainya."
            ),
            "image": "joy_aspiration.svg",
            "steps": [
                {
                    "num": 1,
                    "title": "Tentukan satu aspirasi utama",
                    "desc": "Tuliskan satu hal yang ingin kamu capai dalam belajar, hobi, atau pengembangan diri dalam waktu dekat.",
                },
                {
                    "num": 2,
                    "title": "Pecah menjadi 3 langkah konkret",
                    "desc": "Uraikan langkah nyata yang realistis dilakukan minggu ini agar aspirasi terasa dekat dan dapat dicapai.",
                },
                {
                    "num": 3,
                    "title": "Tetapkan langkah pertama hari ini",
                    "desc": "Mulai aksi paling awal selagi mood dan motivasimu sedang tinggi.",
                },
            ],
            "conclusion_text": "Peta aspirasimu sudah siap?",
            "conclusion_sub": "Tandai kegiatan selesai dan terus jaga semangat positifmu!",
        },
    ],
    # 4. Sadness (Tabel 2 No. 2: Carved in stone; locating sadness; Overcoming obstacles for growth)
    "sadness": [
        {
            "id": "sadness-carved-in-stone",
            "title": "Terukir di Batu (Fokus Hal yang Bisa Diubah)",
            "journal_activity": "Carved in stone",
            "duration": "10 mnt",
            "timer_seconds": 600,
            "badge_mood": "Jurnal CBT • Sadness",
            "short_desc": (
                "Memilah situasi hidup yang masih mungkin diubah dan hal yang tidak bisa diubah "
                "agar penerimaan diri lebih ringan."
            ),
            "full_desc": (
                "Diadaptasi dari aktivitas 'Carved in stone' (Silva et al., 2025): "
                "membantu membedakan perubahan yang masih dapat diupayakan dari kenyataan yang perlu diterima."
            ),
            "image": "sadness_stone.svg",
            "steps": [
                {
                    "num": 1,
                    "title": "Pisahkan dalam dua kolom",
                    "desc": "Tulis di kolom A hal-hal yang tidak dapat diubah ('terukir di batu') dan di kolom B hal yang masih bisa diubah.",
                },
                {
                    "num": 2,
                    "title": "Terima kolom A dengan lembut",
                    "desc": "Akui rasa sedih atas hal di kolom A tanpa menyalahkan diri sendiri; beri izin dirimu merasakan emosi tersebut.",
                },
                {
                    "num": 3,
                    "title": "Arahkan energi ke kolom B",
                    "desc": "Pilih satu hal kecil dari kolom B yang masih berada dalam kendalimu untuk dirawat hari ini.",
                },
            ],
            "conclusion_text": "Sudah memilah hal yang bisa dikendalikan?",
            "conclusion_sub": "Tandai selesai dan lanjutkan ke pemetaan tubuh atau scan ulang.",
        },
        {
            "id": "sadness-locating",
            "title": "Memetakan Rasa Sedih di Tubuh",
            "journal_activity": "Locating sadness",
            "duration": "8 mnt",
            "timer_seconds": 480,
            "badge_mood": "Jurnal CBT • Sadness",
            "short_desc": (
                "Latihan pemetaan tubuh (body mapping) untuk menyadari di mana rasa sedih "
                "mengendap secara fisik dan melemaskannya perlahan."
            ),
            "full_desc": (
                "Diadaptasi dari aktivitas 'Locating sadness' (Silva et al., 2025): "
                "mengenali manifestasi fisik kesedihan pada tubuh agar emosi dapat diterima dan diproses dengan sehat."
            ),
            "image": "sadness_body.svg",
            "steps": [
                {
                    "num": 1,
                    "title": "Pindai sensasi tubuh dari kepala ke dada",
                    "desc": "Duduk nyaman, pejamkan mata sejenak, lalu rasakan area yang terasa berat—biasanya di mata, tenggorokan, bahu, atau dada.",
                },
                {
                    "num": 2,
                    "title": "Gambari atau beri nama sensasinya",
                    "desc": "Sadari apakah rasanya seperti sesak, berat, dingin, atau lelah—cukup amati dengan penuh penerimaan tanpa melawan.",
                },
                {
                    "num": 3,
                    "title": "Hembuskan napas ke area yang berat",
                    "desc": "Tarik napas hangat dan lembut, lalu hembuskan perlahan sambil merilekskan otot bahu dan wajah.",
                },
            ],
            "conclusion_text": "Tubuh terasa sedikit lebih lega?",
            "conclusion_sub": "Tandai selesai lalu periksa ulang mood-mu bila sudah siap.",
        },
        {
            "id": "sadness-overcoming-obstacles",
            "title": "Mengatasi Hambatan untuk Bertumbuh",
            "journal_activity": "Overcoming obstacles for growth",
            "duration": "12 mnt",
            "timer_seconds": 720,
            "badge_mood": "Jurnal CBT • Sadness",
            "short_desc": (
                "Mengenali pikiran disfungsional dan menyiapkan alternatif langkah kecil "
                "untuk memutus siklus murung."
            ),
            "full_desc": (
                "Diadaptasi dari 'Overcoming obstacles for growth' (Silva et al., 2025): "
                "merumuskan alternatif coping adaptif untuk memutus siklus kesedihan dan mendorong pemulihan."
            ),
            "image": "sadness_growth.svg",
            "steps": [
                {
                    "num": 1,
                    "title": "Kenali pikiran yang melemahkan",
                    "desc": "Catat pikiran seperti 'Semua percuma' atau 'Aku tidak sanggup', lalu sadari bahwa itu hanya pikiran saat lelah, bukan fakta mutlak.",
                },
                {
                    "num": 2,
                    "title": "Daftar 2 hal kecil yang menenangkan",
                    "desc": "Pilih aktivitas ringan yang biasanya memberi rasa nyaman (minum hangat, mengobrol dengan teman, atau istirahat sejenak).",
                },
                {
                    "num": 3,
                    "title": "Lakukan satu aksi kecil sekarang",
                    "desc": "Berikan satu kebaikan kecil untuk dirimu sendiri saat ini untuk memutus siklus murung.",
                },
            ],
            "conclusion_text": "Sudah memberi ruang nyaman untuk dirimu?",
            "conclusion_sub": "Tandai selesai dan cek kembali ekspresi wajahmu.",
        },
    ],
    # 5. Calm / Default (Tabel 2 No. 10: KHUSUS Conscious Breathing & Calm Playlist saja)
    "calm": [
        {
            "id": "calm-conscious-breathing",
            "title": "Latihan Pernapasan Sadar (Conscious Breathing)",
            "journal_activity": "Conscious breathing",
            "duration": "5 mnt",
            "timer_seconds": 300,
            "badge_mood": "Jurnal CBT • Calm (Default)",
            "short_desc": (
                "Memusatkan kesadaran penuh pada ritme tarik dan hembus napas untuk "
                "menenangkan pikiran dan meredakan reaksi emosional."
            ),
            "full_desc": (
                "Diadaptasi dari aktivitas 'Conscious breathing' pada bagian Calm (Silva et al., 2025): "
                "mendorong kontemplasi dan praktik mindfulness dengan memusatkan perhatian pada setiap tarikan dan hembusan napas."
            ),
            "image": "calm_breathing.svg",
            "steps": [
                {
                    "num": 1,
                    "title": "Duduk dengan postur nyaman",
                    "desc": "Sandarkan punggung dengan rileks, letakkan tangan di atas paha atau perut, dan kendurkan bahu.",
                },
                {
                    "num": 2,
                    "title": "Tarik napas pelan 4 hitungan",
                    "desc": "Hirup udara perlahan lewat hidung sambil merasakan perut mengembang, lalu tahan sejenak 2 hitungan.",
                },
                {
                    "num": 3,
                    "title": "Hembuskan perlahan 6 hitungan",
                    "desc": "Keluarkan napas pelan lewat mulut atau hidung sambil melepaskan ketegangan, ulangi siklus ini dengan kesadaran penuh.",
                },
            ],
            "conclusion_text": "Napas terasa lebih teratur & tenang?",
            "conclusion_sub": "Tandai kegiatan selesai lalu lakukan scan ulang wajahmu.",
        },
        {
            "id": "calm-playlist",
            "title": "Memutar Lagu Menenangkan (Calm Playlist)",
            "journal_activity": "Calm playlist",
            "duration": "10 mnt",
            "timer_seconds": 600,
            "badge_mood": "Jurnal CBT • Calm (Default)",
            "short_desc": (
                "Mendengarkan musik lembut atau instrumen menenangkan dengan penuh perhatian "
                "untuk menjaga keseimbangan emosi dan ketenangan batin."
            ),
            "full_desc": (
                "Diadaptasi dari aktivitas 'Calm playlist' pada bagian Calm (Silva et al., 2025): "
                "mendengarkan rangkaian lagu atau melodi yang menenangkan untuk menumbuhkan ketenangan, kontemplasi, dan mindfulness."
            ),
            "image": "calm_playlist.svg",
            "steps": [
                {
                    "num": 1,
                    "title": "Pilih lagu atau instrumen bertempo lambat",
                    "desc": "Putar playlist musik akustik lembut, lo-fi tenang, instrumen piano, atau suara alam yang nyaman di telinga.",
                },
                {
                    "num": 2,
                    "title": "Dengarkan secara mindful tanpa multitasking",
                    "desc": "Jauhkan sejenak distraksi layar atau tugas berat; fokus dengarkan alunan melodi, tempo, dan jeda antar nada.",
                },
                {
                    "num": 3,
                    "title": "Rasakan efek tenang pada pikiran",
                    "desc": "Biarkan ritme musik yang lambat memandu detak jantung dan suasana hatimu menjadi lebih stabil dan damai.",
                },
            ],
            "conclusion_text": "Pikiran terasa lebih damai setelah mendengarkan musik?",
            "conclusion_sub": "Tandai kegiatan selesai lalu scan ulang ekspresi wajahmu.",
        },
    ],
}


# Definisi aturan Rule-Based Recommendation System
# Emosi utama yang mengikuti bab spesifik jurnal: anger, fear, happy (Joy), sadness
# Emosi default (contempt, disgust, surprise, neutral) -> Calm (latihan pernapasan & lagu menenangkan saja)
RULE_BASED_MAPPING: Dict[str, Dict[str, Any]] = {
    "anger": {
        "target_key": "anger",
        "journal_emotion": "Anger",
        "rule_id": "RULE_ANGER",
        "rule_name": "Emosi Anger -> Aktivitas Regulasi Anger (When I feel anger, What to do, Facing & reducing)",
        "is_default_calm": False,
    },
    "fear": {
        "target_key": "fear",
        "journal_emotion": "Fear",
        "rule_id": "RULE_FEAR",
        "rule_name": "Emosi Fear -> Aktivitas Regulasi Fear (Fear scenario, Threat assessment, Reframing, Coping ladder)",
        "is_default_calm": False,
    },
    "happy": {
        "target_key": "happy",
        "journal_emotion": "Joy",
        "rule_id": "RULE_HAPPY_JOY",
        "rule_name": "Emosi Happy -> Aktivitas Penguatan Joy (Positive diary, Aspiration chart)",
        "is_default_calm": False,
    },
    "sadness": {
        "target_key": "sadness",
        "journal_emotion": "Sadness",
        "rule_id": "RULE_SADNESS",
        "rule_name": "Emosi Sadness -> Aktivitas Regulasi Sadness (Carved in stone, Locating sadness, Overcoming obstacles)",
        "is_default_calm": False,
    },
    "contempt": {
        "target_key": "calm",
        "journal_emotion": "Calm (Default)",
        "rule_id": "RULE_DEFAULT_CALM",
        "rule_name": "Default (Contempt -> Calm): Latihan Pernapasan Sadar & Memutar Lagu Menenangkan",
        "is_default_calm": True,
    },
    "disgust": {
        "target_key": "calm",
        "journal_emotion": "Calm (Default)",
        "rule_id": "RULE_DEFAULT_CALM",
        "rule_name": "Default (Disgust -> Calm): Latihan Pernapasan Sadar & Memutar Lagu Menenangkan",
        "is_default_calm": True,
    },
    "surprise": {
        "target_key": "calm",
        "journal_emotion": "Calm (Default)",
        "rule_id": "RULE_DEFAULT_CALM",
        "rule_name": "Default (Surprise -> Calm): Latihan Pernapasan Sadar & Memutar Lagu Menenangkan",
        "is_default_calm": True,
    },
    "neutral": {
        "target_key": "calm",
        "journal_emotion": "Calm (Default)",
        "rule_id": "RULE_DEFAULT_CALM",
        "rule_name": "Default (Neutral -> Calm): Latihan Pernapasan Sadar & Memutar Lagu Menenangkan",
        "is_default_calm": True,
    },
}


def evaluate_recommendation_rule(mood_label: str) -> Dict[str, Any]:
    """
    Mengevaluasi rule-based recommendation berdasarkan emosi yang terdeteksi.
    Mengembalikan detail aturan (rule_id, rule_name, journal_emotion, target_key, dll).
    """
    mood = mood_label.lower().strip()
    if mood in RULE_BASED_MAPPING:
        rule = dict(RULE_BASED_MAPPING[mood])
    else:
        rule = {
            "target_key": "calm",
            "journal_emotion": "Calm (Default)",
            "rule_id": "RULE_DEFAULT_CALM",
            "rule_name": f"Default ({mood_label} -> Calm): Latihan Pernapasan Sadar & Memutar Lagu Menenangkan",
            "is_default_calm": True,
        }
    rule["detected_emotion"] = mood
    rule["reference"] = JOURNAL_CITATION
    return rule


def get_recommendations_for_mood(mood_label: str) -> List[Dict[str, Any]]:
    """Mengembalikan daftar rekomendasi kegiatan sesuai rule-based mapping jurnal."""
    rule = evaluate_recommendation_rule(mood_label)
    target_key = rule["target_key"]
    return JOURNAL_ACTIVITIES.get(target_key, JOURNAL_ACTIVITIES["calm"])


def get_mood_meta(mood_label: str) -> Dict[str, str]:
    """Mengembalikan metadata deskripsi untuk mood tertentu."""
    mood = mood_label.lower().strip()
    if mood in MOOD_METADATA:
        return MOOD_METADATA[mood]
    return {
        "title": f"Sedang Merasa {mood_label.capitalize()}",
        "description": (
            "Ekspresi wajah terbaca secara mikro. Gunakan panduan pernapasan sadar "
            "dan lagu menenangkan untuk memulihkan keseimbangan diri."
        ),
        "badge_color": "#0f766e",
        "badge_bg": "#ccfbf1",
        "badge_text": f"Mood Terdeteksi: {mood_label.capitalize()}",
        "label_id": mood_label.capitalize(),
    }
