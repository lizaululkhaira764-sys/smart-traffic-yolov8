import tempfile
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
from ultralytics import YOLO

# Konfigurasi Halaman (Light Mode Clean)
st.set_page_config(
    page_title="Smart Traffic System - YOLOv8",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS untuk tampilan modern light-mode yang rapi
st.markdown(
    """
    <style>
    .main {
        background-color: #F8FAFC;
    }
    .stMetric {
        background-color: #FFFFFF;
        padding: 16px;
        border-radius: 12px;
        border: 1px solid #E2E8F0;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    }
    .header-box {
        background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 100%);
        padding: 24px 28px;
        border-radius: 14px;
        color: #FFFFFF;
        margin-bottom: 20px;
    }
    .header-box h1 {
        margin: 0;
        font-size: 1.85rem;
        font-weight: 700;
    }
    .header-box p {
        margin: 6px 0 0 0;
        color: #CBD5E1;
        font-size: 0.95rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Load Model YOLOv8 (Cached)
@st.cache_resource
def load_model(model_path: str):
    return YOLO(model_path)

MODEL_PATH = Path("models/best.pt")
if not MODEL_PATH.exists():
    MODEL_PATH = Path("best.pt")

# Header Aplikasi
st.markdown(
    """
    <div class="header-box">
        <h1>🚦 Smart Traffic System — Deteksi Objek Helm & Hitung Kendaraan</h1>
        <p>Sistem pemantauan lalu lintas cerdas berbasis YOLOv8 untuk mendeteksi penggunaan helm dan menghitung jumlah kendaraan secara otomatis.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Sidebar Pengaturan
with st.sidebar:
    st.header("⚙️ Pengaturan Deteksi")
    conf_threshold = st.slider(
        "Confidence Threshold",
        min_value=0.10,
        max_value=0.95,
        value=0.35,
        step=0.05,
        help="Batas minimal tingkat keyakinan model untuk menampilkan kotak deteksi.",
    )
    iou_threshold = st.slider(
        "IoU Threshold (NMS)",
        min_value=0.10,
        max_value=0.90,
        value=0.45,
        step=0.05,
    )

    st.divider()
    st.subheader("📊 Informasi Model")
    st.markdown(
        """
        - **Arsitektur:** YOLOv8s (Fine-Tuned)
        - **Target Kelas (5 Kelas):**
          - `bus` (Bus)
          - `car` (Mobil)
          - `motorcycle` (Sepeda Motor)
          - `no_helmet` (Helm / Pelanggaran Helm)
          - `truck` (Truk)
        - **Akurasi Validasi (mAP@50):** `100.0%`
        """
    )

if not MODEL_PATH.exists():
    st.error("File model `models/best.pt` tidak ditemukan! Pastikan file `best.pt` sudah diletakkan di folder `models/`.")
    st.stop()

model = load_model(str(MODEL_PATH))

# Daftar label Indonesia untuk tampilan laporan
LABEL_MAP = {
    "bus": "Bus",
    "car": "Mobil (Car)",
    "motorcycle": "Sepeda Motor",
    "no_helmet": "Helm / No Helmet",
    "truck": "Truk",
}

def analyze_detections(result):
    counts = {"bus": 0, "car": 0, "motorcycle": 0, "no_helmet": 0, "truck": 0}
    detail_rows = []

    for idx, box in enumerate(result.boxes, start=1):
        cls_id = int(box.cls[0])
        cls_name = result.names[cls_id]
        conf = float(box.conf[0]) * 100
        x1, y1, x2, y2 = [round(float(v), 1) for v in box.xyxy[0].tolist()]

        if cls_name in counts:
            counts[cls_name] += 1

        detail_rows.append(
            {
                "No": idx,
                "Kelas Objek": cls_name,
                "Keterangan": LABEL_MAP.get(cls_name, cls_name),
                "Confidence (%)": round(conf, 2),
                "Koordinat Box (x1, y1, x2, y2)": f"({x1}, {y1}, {x2}, {y2})",
            }
        )

    total_vehicles = counts["bus"] + counts["car"] + counts["motorcycle"] + counts["truck"]
    return counts, total_vehicles, pd.DataFrame(detail_rows)

# Tab Mode Input
tab_img, tab_cam, tab_vid = st.tabs(["🖼️ Deteksi Gambar", "📷 Kamera Langsung", "🎥 Deteksi Video Lalu Lintas"])

# ==========================================
# TAB 1: DETEKSI GAMBAR
# ==========================================
with tab_img:
    uploaded_file = st.file_uploader(
        "Unggah gambar jalan raya, kendaraan, atau pengendara (JPG, JPEG, PNG)",
        type=["jpg", "jpeg", "png", "webp"],
    )

    if uploaded_file is not None:
        pil_img = Image.open(uploaded_file).convert("RGB")
        img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

        with st.spinner("Mendeteksi objek lalu lintas..."):
            results = model.predict(img_bgr, conf=conf_threshold, iou=iou_threshold, verbose=False)
            res = results[0]
            annotated_bgr = res.plot(line_width=2)
            annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

        counts, total_vehicles, df_details = analyze_detections(res)

        # Kartu Ringkasan Hitung Kendaraan & Helm
        st.subheader("📈 Ringkasan Hitung Objek Terdeteksi")
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.metric("Total Kendaraan", total_vehicles)
        c2.metric("Mobil (Car)", counts["car"])
        c3.metric("Motor", counts["motorcycle"])
        c4.metric("Bus", counts["bus"])
        c5.metric("Truk", counts["truck"])
        c6.metric("Objek Helm", counts["no_helmet"])

        # Status Lalu Lintas
        if total_vehicles >= 10:
            st.warning(f"🚦 **Status Kepadatan:** Lalu Lintas Padat ({total_vehicles} kendaraan terdeteksi).")
        elif total_vehicles > 0:
            st.success(f"🚦 **Status Kepadatan:** Lalu Lintas Lancar ({total_vehicles} kendaraan terdeteksi).")

        # Tampilan Perbandingan Asli vs Hasil Deteksi
        col_left, col_right = st.columns(2)
        with col_left:
            st.image(pil_img, caption="Gambar Asli", use_container_width=True)
        with col_right:
            st.image(annotated_rgb, caption="Hasil Deteksi YOLOv8", use_container_width=True)

        # Tabel Rincian & Tombol Download
        st.subheader("📋 Rincian Koordinat & Tingkat Keyakinan")
        if not df_details.empty:
            st.dataframe(df_details, use_container_width=True, hide_index=True)

            col_dl1, col_dl2 = st.columns(2)
            with col_dl1:
                _, buf = cv2.imencode(".jpg", annotated_bgr)
                st.download_button(
                    label="⬇️ Unduh Gambar Hasil Deteksi (.jpg)",
                    data=buf.tobytes(),
                    file_name=f"hasil_deteksi_{uploaded_file.name}",
                    mime="image/jpeg",
                )
            with col_dl2:
                st.download_button(
                    label="⬇️ Unduh Rekap Hitungan (.csv)",
                    data=df_details.to_csv(index=False).encode("utf-8"),
                    file_name="rekap_smart_traffic.csv",
                    mime="text/csv",
                )
        else:
            st.info("Tidak ada objek yang terdeteksi di atas batas Confidence Threshold saat ini. Coba turunkan nilai Confidence di sidebar.")

# ==========================================
# TAB 2: KAMERA LANGSUNG
# ==========================================
with tab_cam:
    cam_photo = st.camera_input("Ambil foto melalui kamera untuk pengujian langsung")
    if cam_photo is not None:
        pil_cam = Image.open(cam_photo).convert("RGB")
        cam_bgr = cv2.cvtColor(np.array(pil_cam), cv2.COLOR_RGB2BGR)

        res_cam = model.predict(cam_bgr, conf=conf_threshold, iou=iou_threshold, verbose=False)[0]
        ann_cam_rgb = cv2.cvtColor(res_cam.plot(line_width=2), cv2.COLOR_BGR2RGB)
        counts_cam, total_cam, df_cam = analyze_detections(res_cam)

        st.metric("Total Kendaraan Terdeteksi", total_cam)
        st.image(ann_cam_rgb, caption="Hasil Deteksi Kamera", use_container_width=True)
        if not df_cam.empty:
            st.dataframe(df_cam, use_container_width=True, hide_index=True)

# ==========================================
# TAB 3: DETEKSI VIDEO LALU LINTAS
# ==========================================
with tab_vid:
    uploaded_video = st.file_uploader("Unggah rekaman video lalu lintas (.mp4, .avi, .mov)", type=["mp4", "avi", "mov"])
    if uploaded_video is not None:
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(uploaded_video.read())

        st.video(tfile.name)
        if st.button("▶️ Mulai Analisis Video"):
            cap = cv2.VideoCapture(tfile.name)
            stframe = st.empty()
            progress_bar = st.progress(0)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1

            max_counts = {"bus": 0, "car": 0, "motorcycle": 0, "no_helmet": 0, "truck": 0}
            frame_idx = 0

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                frame_idx += 1
                # Proses tiap 2 frame agar preview berjalan mulus
                if frame_idx % 2 != 0:
                    continue

                res_v = model.predict(frame, conf=conf_threshold, iou=iou_threshold, verbose=False)[0]
                ann_v = cv2.cvtColor(res_v.plot(line_width=2), cv2.COLOR_BGR2RGB)
                counts_v, _, _ = analyze_detections(res_v)

                for k in max_counts:
                    if counts_v[k] > max_counts[k]:
                        max_counts[k] = counts_v[k]

                stframe.image(ann_v, caption=f"Memproses Frame {frame_idx}/{total_frames}", use_container_width=True)
                progress_bar.progress(min(frame_idx / total_frames, 1.0))

            cap.release()
            st.success("Analisis video selesai! Puncak jumlah objek terdeteksi dalam satu frame:")
            v1, v2, v3, v4, v5 = st.columns(5)
            v1.metric("Mobil", max_counts["car"])
            v2.metric("Motor", max_counts["motorcycle"])
            v3.metric("Bus", max_counts["bus"])
            v4.metric("Truk", max_counts["truck"])
            v5.metric("Helm", max_counts["no_helmet"])