
# ============================================================
# YOLOMIN
# Aplikasi Klasifikasi Mineral Menggunakan YOLOv8n-CLS
# Kelompok 1 - Deep Learning
# ============================================================

from pathlib import Path
from io import BytesIO

import streamlit as st
import pandas as pd
from PIL import Image, ImageOps

from ultralytics import YOLO


# ============================================================
# 1. KONFIGURASI APLIKASI
# ============================================================

st.set_page_config(
    page_title="YOLOMIN | Klasifikasi Mineral",
    page_icon="💎",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "yolov8n_cls_best.pt"

CONFIDENCE_THRESHOLD = 0.55
IMAGE_SIZE = 224


# ============================================================
# 2. IDENTITAS KELOMPOK
# ============================================================

DOSEN = "Asido Saputra Sigalingging, S.T., M.T."

ANGGOTA = [
    ("Sultan Hawari Hamnoldi", "123120131"),
    ("Clara Autrisna Sinambela", "123120031"),
    ("Khailesya Mutiara Sadin", "123120038"),
    ("Muhammad Faiz Ibnu Rosyid", "123120039"),
    ("Najwa Fitrah Hanifah", "123120047"),
]


# ============================================================
# 3. INFORMASI MINERAL
# ============================================================

MINERAL_INFO = {
    "biotite": {
        "nama": "Biotit",
        "rumus": "K(Mg,Fe)₃AlSi₃O₁₀(F,OH)₂",
        "kekerasan": "2,5–3",
        "deskripsi": "Mineral kelompok mika yang umumnya berwarna gelap hingga hitam dan memiliki belahan sempurna."
    },
    "bornite": {
        "nama": "Bornit",
        "rumus": "Cu₅FeS₄",
        "kekerasan": "3",
        "deskripsi": "Mineral bijih tembaga yang sering memperlihatkan warna merah kecokelatan hingga warna-warni."
    },
    "chrysocolla": {
        "nama": "Krisokola",
        "rumus": "(Cu,Al)₂H₂Si₂O₅(OH)₄·nH₂O",
        "kekerasan": "2–4",
        "deskripsi": "Mineral tembaga sekunder yang umumnya memiliki warna biru kehijauan."
    },
    "malachite": {
        "nama": "Malasit",
        "rumus": "Cu₂CO₃(OH)₂",
        "kekerasan": "3,5–4",
        "deskripsi": "Mineral karbonat tembaga dengan warna hijau yang khas, terkadang memperlihatkan pola pita."
    },
    "muscovite": {
        "nama": "Muskovit",
        "rumus": "KAl₂(AlSi₃O₁₀)(F,OH)₂",
        "kekerasan": "2–2,5",
        "deskripsi": "Mineral kelompok mika berwarna terang yang dapat terbelah menjadi lembaran tipis."
    },
    "pyrite": {
        "nama": "Pirit",
        "rumus": "FeS₂",
        "kekerasan": "6–6,5",
        "deskripsi": "Mineral sulfida besi dengan kilap logam dan warna kuning keemasan."
    },
    "quartz": {
        "nama": "Kuarsa",
        "rumus": "SiO₂",
        "kekerasan": "7",
        "deskripsi": "Mineral silikat yang umum ditemukan dengan variasi warna dan bentuk kristal."
    },
}


# ============================================================
# 4. CUSTOM CSS
# ============================================================

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background-color: #F6F8F6;
    }

    [data-testid="stSidebar"] {
        background-color: #173C32;
    }

    [data-testid="stSidebar"] * {
        color: #FFFFFF;
    }

    .hero {
        background: linear-gradient(120deg, #173C32, #285B49);
        padding: 35px;
        border-radius: 18px;
        color: white;
        margin-bottom: 25px;
    }

    .hero h1 {
        color: white;
        font-size: 36px;
        margin-bottom: 8px;
    }

    .hero p {
        color: #E1EEE6;
        font-size: 15px;
        margin-bottom: 0;
    }

    .section-title {
        color: #173C32;
        font-size: 22px;
        font-weight: 700;
        margin-top: 12px;
        margin-bottom: 12px;
    }

    .info-card {
        background: white;
        padding: 20px;
        border-radius: 14px;
        border: 1px solid #E3EAE5;
        margin-bottom: 12px;
    }

    .result-card {
        background: #EAF3ED;
        border: 1px solid #C8DFCE;
        padding: 24px;
        border-radius: 16px;
        margin-top: 15px;
    }

    .result-name {
        color: #173C32;
        font-size: 30px;
        font-weight: 800;
    }

    .muted {
        color: #6B7D73;
        font-size: 13px;
    }

    .member {
        padding: 12px 15px;
        background: #F4F7F4;
        border-radius: 9px;
        margin: 7px 0;
        color: #263B32;
    }

    div.stButton > button {
        background-color: #245541;
        color: white;
        border: none;
        border-radius: 9px;
        padding: 10px 22px;
        font-weight: 600;
        width: 100%;
    }

    div.stButton > button:hover {
        background-color: #173C32;
        color: white;
        border: none;
    }

    footer {
        visibility: hidden;
    }

    .footer {
        text-align: center;
        color: #819087;
        font-size: 12px;
        padding: 25px 0 10px 0;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# 5. MEMUAT MODEL
# ============================================================

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"File model tidak ditemukan: {MODEL_PATH.name}"
        )

    return YOLO(str(MODEL_PATH))


# ============================================================
# 6. PRA-PROSES GAMBAR
# ============================================================

def preprocess_image(uploaded_file):
    image = Image.open(uploaded_file)
    image = ImageOps.exif_transpose(image)

    if image.mode in ("RGBA", "LA"):
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, "white")
        background.paste(rgba, mask=rgba.getchannel("A"))
        image = background
    else:
        image = image.convert("RGB")

    return image


# ============================================================
# 7. FUNGSI PREDIKSI
# ============================================================

def predict_mineral(model, image):
    results = model.predict(
        source=image,
        imgsz=IMAGE_SIZE,
        verbose=False
    )

    probabilities = results[0].probs
    top_indices = probabilities.top5
    top_confidences = probabilities.top5conf.tolist()

    class_names = model.names

    predictions = []

    for index, confidence in zip(top_indices, top_confidences):
        predictions.append({
            "kelas": class_names[index],
            "confidence": float(confidence)
        })

    return predictions


# ============================================================
# 8. SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown("## 💎 YOLOMIN")
    st.caption("Mineral Classification Application")

    st.divider()

    menu = st.radio(
        "MENU UTAMA",
        [
            "Klasifikasi Mineral",
            "Informasi Mineral",
            "Tentang Aplikasi"
        ]
    )

    st.divider()

    st.markdown("### Informasi Model")
    st.write("**Arsitektur:** YOLOv8n-CLS")
    st.write("**Jumlah kelas:** 7")
    st.write("**Ukuran input:** 224 × 224")

    st.divider()

    st.caption("Kelompok 1 | Deep Learning")


# ============================================================
# 9. HALAMAN KLASIFIKASI
# ============================================================

if menu == "Klasifikasi Mineral":

    st.markdown("""
    <div class="hero">
        <h1>💎 Klasifikasi Mineral</h1>
        <p>
            Identifikasi jenis mineral melalui citra menggunakan
            metode deep learning dengan arsitektur YOLOv8n-CLS.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">Unggah Citra Mineral</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Silakan unggah gambar mineral yang ingin diidentifikasi. "
        "Pastikan objek mineral terlihat dengan cukup jelas."
    )

    uploaded_file = st.file_uploader(
        "Pilih gambar mineral",
        type=["jpg", "jpeg", "png", "webp"],
        help="Format gambar yang didukung: JPG, JPEG, PNG, dan WEBP."
    )

    if uploaded_file is not None:

        image = preprocess_image(uploaded_file)

        col1, col2 = st.columns([1, 1], gap="large")

        with col1:
            st.markdown("#### Citra yang Diunggah")
            st.image(
                image,
                caption="Gambar mineral",
                width="stretch"
            )

        with col2:
            st.markdown("#### Proses Klasifikasi")

            st.write(
                "Gambar siap diproses menggunakan model "
                "YOLOv8n-CLS."
            )

            st.info(
                "Model akan membandingkan citra dengan "
                "tujuh kategori mineral yang telah dipelajari."
            )

            if st.button("🔍 Mulai Klasifikasi"):

                try:
                    with st.spinner("Sedang melakukan klasifikasi..."):
                        model = load_model()
                        predictions = predict_mineral(model, image)

                    best_prediction = predictions[0]
                    best_class = best_prediction["kelas"]
                    best_confidence = best_prediction["confidence"]

                    st.session_state["predictions"] = predictions
                    st.session_state["image_name"] = uploaded_file.name
                    st.session_state["best_class"] = best_class
                    st.session_state["best_confidence"] = best_confidence

                except Exception as error:
                    st.error(f"Terjadi kesalahan saat klasifikasi: {error}")

        if "predictions" in st.session_state:

            st.divider()

            predictions = st.session_state["predictions"]
            best_class = st.session_state["best_class"]
            best_confidence = st.session_state["best_confidence"]

            if best_confidence < CONFIDENCE_THRESHOLD:
                st.warning(
                    "Model belum cukup yakin terhadap hasil klasifikasi. "
                    "Coba gunakan gambar mineral dengan kualitas lebih baik."
                )
            else:
                st.success("Proses klasifikasi berhasil.")

            info = MINERAL_INFO.get(
                best_class.lower(),
                {
                    "nama": best_class.title(),
                    "rumus": "Tidak tersedia",
                    "kekerasan": "Tidak tersedia",
                    "deskripsi": "Informasi mineral belum tersedia."
                }
            )

            st.markdown(
                '<div class="section-title">Hasil Klasifikasi</div>',
                unsafe_allow_html=True
            )

            st.markdown(f"""
            <div class="result-card">
                <div class="muted">HASIL PREDIKSI UTAMA</div>
                <div class="result-name">{info['nama']}</div>
                <p style="color:#426B55; margin-bottom:5px;">
                    Tingkat keyakinan model:
                    <b>{best_confidence * 100:.2f}%</b>
                </p>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("#### Informasi Mineral")

            a, b = st.columns(2)

            with a:
                st.metric("Rumus Kimia", info["rumus"])

            with b:
                st.metric("Kekerasan Mohs", info["kekerasan"])

            st.write(info["deskripsi"])

            st.divider()

            st.markdown("#### Tiga Prediksi Teratas")

            for prediction in predictions[:3]:
                class_name = prediction["kelas"]
                confidence = prediction["confidence"]

                st.write(
                    f"**{class_name.title()}** — "
                    f"{confidence * 100:.2f}%"
                )

                st.progress(
                    max(0.0, min(1.0, confidence))
                )

            st.caption(
                "Catatan: Confidence merupakan tingkat keyakinan "
                "prediksi model, bukan jaminan identifikasi mineral "
                "secara geologis."
            )

    else:
        st.info(
            "Belum ada gambar yang diunggah. "
            "Silakan pilih gambar untuk memulai klasifikasi."
        )


# ============================================================
# 10. HALAMAN INFORMASI MINERAL
# ============================================================

elif menu == "Informasi Mineral":

    st.markdown("""
    <div class="hero">
        <h1>Informasi Mineral</h1>
        <p>
            Mengenal tujuh jenis mineral yang digunakan
            sebagai kelas dalam proses klasifikasi.
        </p>
    </div>
    """, unsafe_allow_html=True)

    for key, mineral in MINERAL_INFO.items():

        with st.expander(mineral["nama"]):
            st.write(f"**Nama kelas:** {key.title()}")
            st.write(f"**Rumus kimia:** {mineral['rumus']}")
            st.write(f"**Kekerasan Mohs:** {mineral['kekerasan']}")
            st.write(mineral["deskripsi"])


# ============================================================
# 11. HALAMAN TENTANG APLIKASI
# ============================================================

elif menu == "Tentang Aplikasi":

    st.markdown("""
    <div class="hero">
        <h1>Tentang YOLOMIN</h1>
        <p>
            Aplikasi klasifikasi mineral sebagai implementasi
            deep learning pada bidang geosains.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Identitas Proyek")

    st.write(
        "**Aplikasi:** Klasifikasi Objek dengan YOLO dan Streamlit"
    )
    st.write(
        "**Studi Kasus:** Klasifikasi Mineral dengan Deep Learning"
    )
    st.write("**Mata Kuliah:** Deep Learning")
    st.write("**Kelompok:** 1")
    st.write(f"**Dosen Pengampu:** {DOSEN}")

    st.divider()

    st.markdown("### Anggota Kelompok")

    for nomor, (nama, nim) in enumerate(ANGGOTA, start=1):
        st.markdown(
            f"""
            <div class="member">
                <b>{nomor}. {nama}</b><br>
                <span class="muted">{nim}</span>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.divider()

    st.markdown("### Metode yang Digunakan")

    st.write(
        "YOLOv8n-CLS merupakan model klasifikasi citra yang "
        "digunakan untuk memprediksi kategori mineral berdasarkan "
        "karakteristik visual pada gambar."
    )

    st.write(
        "Aplikasi ini dikembangkan menggunakan Python dan "
        "Streamlit sebagai antarmuka pengguna."
    )


# ============================================================
# 12. FOOTER
# ============================================================

st.markdown("""
<div class="footer">
    YOLOMIN · Kelompok 1 · Mata Kuliah Deep Learning<br>
    Aplikasi Klasifikasi Mineral Menggunakan YOLOv8n-CLS
</div>
""", unsafe_allow_html=True)
