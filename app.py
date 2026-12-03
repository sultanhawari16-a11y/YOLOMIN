
import streamlit as st
from ultralytics import YOLO
from PIL import Image
from pathlib import Path

# ============================================================
# KONFIGURASI
# ============================================================

st.set_page_config(
    page_title="Klasifikasi Mineral",
    page_icon="💎",
    layout="centered"
)

# Lokasi model berada satu folder dengan app.py
APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "yolov8n_cls_best.pt"

# ============================================================
# MEMUAT MODEL
# ============================================================

@st.cache_resource
def load_model():
    return YOLO(str(MODEL_PATH))

# ============================================================
# TAMPILAN APLIKASI
# ============================================================

st.title("💎 Klasifikasi Mineral")
st.subheader("Identifikasi Mineral Menggunakan YOLOv8n-CLS")

st.write(
    "Unggah gambar mineral untuk mengetahui jenis mineral "
    "berdasarkan hasil prediksi model deep learning."
)

st.divider()

uploaded_file = st.file_uploader(
    "Pilih gambar mineral",
    type=["jpg", "jpeg", "png", "webp"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Gambar mineral yang diunggah",
        use_container_width=True
    )

    if st.button("🔍 Prediksi Mineral", type="primary"):

        if not MODEL_PATH.exists():
            st.error("File model YOLOv8n-CLS tidak ditemukan.")

        else:
            with st.spinner("Sedang menganalisis gambar..."):

                model = load_model()

                hasil = model.predict(
                    source=image,
                    imgsz=224,
                    verbose=False
                )[0]

                probabilities = hasil.probs.data.cpu().numpy()
                urutan = probabilities.argsort()[::-1][:3]

                kelas_teratas = int(urutan[0])
                nama_mineral = model.names[kelas_teratas]
                confidence = float(probabilities[kelas_teratas])

            st.success("Prediksi berhasil!")

            st.subheader("Hasil Klasifikasi")
            st.markdown(f"### Mineral: {nama_mineral.upper()}")

            st.metric(
                "Confidence Score",
                f"{confidence * 100:.2f}%"
            )

            st.subheader("Top-3 Prediksi")

            for indeks in urutan:
                nama = model.names[int(indeks)]
                nilai = float(probabilities[indeks])

                st.write(
                    f"**{nama.capitalize()}** — {nilai * 100:.2f}%"
                )

                st.progress(nilai)

else:
    st.info("Silakan unggah gambar mineral terlebih dahulu.")

st.divider()

st.caption(
    "Model klasifikasi: YOLOv8n-CLS | "
    "Jumlah kelas: 7 mineral"
)
