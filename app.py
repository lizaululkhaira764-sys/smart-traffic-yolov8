import tempfile
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
from ultralytics import YOLO

st.set_page_config(
    page_title="Smart Traffic System - YOLOv8",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    .stApp {
        background-color: #F8FAFC;
        color: #0F172A;
    }

    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E2E8F0;
    }

    .hero-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 5px solid #1D4ED8;
        border-radius: 12px;
        padding: 24px 28px;
        margin-bottom: 24px;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    }

    .hero-badge {
        display: inline-block;
        background-color: #EFF6FF;
        color: #1D4ED8;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        padding: 4px 10px;
        border-radius: 6px;
        margin-bottom: 10px;
        border: 1px solid #DBEAFE;
    }

    .hero-card h1 {
        margin: 0;
        font-size: 1.65rem;
        font-weight: 700;
        color: #0F172A;
        letter-spacing: -0.02em;
    }

    .hero-card p {
        margin: 8px 0 0 0;
        color: #475569;
        font-size: 0.95rem;
        line-height: 1.5;
    }

    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 16px 18px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
    }

    div[data-testid="stMetric"] label {
        color: #64748B !important;
        font-size: 0.82rem !important;
        font-weight: 600 !important;
    }

    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
        color: #0F172A !important;
        font-size: 1.6rem !important;
        font-weight: 700 !important;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: #FFFFFF;
        padding: 6px;
        border-radius: 10px;
        border: 1px solid #E2E8F0;
        margin-bottom: 16px;
    }

    .stTabs [data-baseweb="tab"] {
        height: 40px;
        border-radius: 7px;
        padding: 0 18px;
        font-weight: 500;
        color: #475569;
    }

    .stTabs [aria-selected="true"] {
        background-color: #1D4ED8 !important;
        color: #FFFFFF !important;
        font-weight: 600;
    }

    .status-banner-ok {
        background-color: #F0FDF4;
        border: 1px solid #BBF7D0;
        border-left: 4px solid #16A34A;
        color: #166534;
        padding: 12px 16px;
        border-radius: 8px;
        font-size: 0.9rem;
        font-weight: 500;
        margin: 14px 0;
    }

    .status-banner-warn {
        background-color: #FFFBEB;
        border: 1px solid #FDE68A;
        border-left: 4px solid #D97706;
        color: #92400E;
        padding: 12px 16px;
        border-radius: 8px;
        font-size: 0.9rem;
        font-weight: 500;
        margin: 14px 0;
    }

    .sidebar-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 14px;
        font-size: 0.85rem;
        color: #334155;
        line-height: 1.6;
    }

    .section-title {
        font-size: 1.05rem;
        font-weight: 600;
        color: #0F172A;
        margin: 18px 0 10px 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model(model_path: str):
    return YOLO(model_path)


MODEL_PATH = Path("models/best.pt")
if not MODEL_PATH.exists():
    MODEL_PATH = Path("best.pt")

st.markdown(
    """
    <div class="hero-card">
        <div class="hero-badge">Computer Vision &bull; Object Detection</div>
        <h1>Smart Traffic System — Deteksi Objek Helm &amp; Hitung Kendaraan</h1>
        <p>Sistem analisis lalu lintas berbasis arsitektur YOLOv8 untuk mendeteksi kelengkapan helm serta menghitung jumlah dan klasifikasi kendaraan secara otomatis.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### Parameter Deteksi")
    conf_threshold = st.slider(
        "Confidence Threshold",
        min_value=0.10,
        max_value=0.95,
        value=0.35,
        step=0.05,
        help="Batas minimum skor keyakinan model untuk menampilkan hasil deteksi.",
    )
    iou_threshold = st.slider(
        "IoU Threshold (NMS)",
        min_value=0.10,
        max_value=0.90,
        value=0.45,
        step=0.05,
        help="Ambang batas tumpang tindih kotak deteksi.",
    )

    st.divider()
    st.markdown("### Spesifikasi Model")
    st.markdown(
        """
        <div class="sidebar-card">
            <strong>Arsitektur:</strong> YOLOv8s (Fine-Tuned)<br>
            <strong>Akurasi Validasi (mAP@50):</strong> 100.0%<br><br>
            <strong>Daftar Kelas Objek:</strong><br>
            &bull; <code>bus</code> — Bus<br>
            &bull; <code>car</code> — Mobil<br>
            &bull; <code>motorcycle</code> — Sepeda Motor<br>
            &bull; <code>no_helmet</code> — Helm / Pelanggaran<br>
            &bull; <code>truck</code> — Truk
        </div>
        """,
        unsafe_allow_html=True,
    )

if not MODEL_PATH.exists():
    st.error("File bobot model `models/best.pt` tidak ditemukan. Pastikan file sudah diunggah ke direktori `models/`.")
    st.stop()

model = load_model(str(MODEL_PATH))

LABEL_MAP = {
    "bus": "Bus",
    "car": "Mobil",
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
                "Label Kelas": cls_name,
                "Kategori": LABEL_MAP.get(cls_name, cls_name),
                "Confidence (%)": round(conf, 2),
                "Koordinat Bounding Box (x1, y1, x2, y2)": f"({x1}, {y1}, {x2}, {y2})",
            }
        )

    total_vehicles = counts["bus"] + counts["car"] + counts["motorcycle"] + counts["truck"]
    return counts, total_vehicles, pd.DataFrame(detail_rows)


tab_img, tab_cam, tab_vid = st.tabs(
    ["Deteksi Gambar", "Kamera Langsung", "Analisis Video"]
)

with tab_img:
    uploaded_file = st.file_uploader(
        "Unggah file gambar lalu lintas atau kendaraan (JPG, JPEG, PNG, WEBP)",
        type=["jpg", "jpeg", "png", "webp"],
    )

    if uploaded_file is not None:
        pil_img = Image.open(uploaded_file).convert("RGB")
        img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

        with st.spinner("Memproses deteksi objek..."):
            results = model.predict(img_bgr, conf=conf_threshold, iou=iou_threshold, verbose=False)
            res = results[0]
            annotated_bgr = res.plot(line_width=2)
            annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

        counts, total_vehicles, df_details = analyze_detections(res)

        st.markdown('<div class="section-title">Ringkasan Hitung Objek</div>', unsafe_allow_html=True)
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.metric("Total Kendaraan", total_vehicles)
        c2.metric("Mobil", counts["car"])
        c3.metric("Sepeda Motor", counts["motorcycle"])
        c4.metric("Bus", counts["bus"])
        c5.metric("Truk", counts["truck"])
        c6.metric("Objek Helm", counts["no_helmet"])

        if total_vehicles >= 10:
            st.markdown(
                f'<div class="status-banner-warn"><strong>Status Kepadatan:</strong> Lalu Lintas Padat ({total_vehicles} kendaraan terdeteksi pada frame).</div>',
                unsafe_allow_html=True,
            )
        elif total_vehicles > 0:
            st.markdown(
                f'<div class="status-banner-ok"><strong>Status Kepadatan:</strong> Lalu Lintas Lancar ({total_vehicles} kendaraan terdeteksi pada frame).</div>',
                unsafe_allow_html=True,
            )

        col_left, col_right = st.columns(2)
        with col_left:
            st.image(pil_img, caption="Citra Asli", use_container_width=True)
        with col_right:
            st.image(annotated_rgb, caption="Hasil Deteksi YOLOv8", use_container_width=True)

        st.markdown('<div class="section-title">Rincian Koordinat dan Tingkat Keyakinan</div>', unsafe_allow_html=True)
        if not df_details.empty:
            st.dataframe(df_details, use_container_width=True, hide_index=True)

            col_dl1, col_dl2 = st.columns(2)
            with col_dl1:
                _, buf = cv2.imencode(".jpg", annotated_bgr)
                st.download_button(
                    label="Unduh Gambar Hasil Deteksi (.jpg)",
                    data=buf.tobytes(),
                    file_name=f"hasil_deteksi_{uploaded_file.name}",
                    mime="image/jpeg",
                )
            with col_dl2:
                st.download_button(
                    label="Unduh Laporan Rekap (.csv)",
                    data=df_details.to_csv(index=False).encode("utf-8"),
                    file_name="rekap_smart_traffic.csv",
                    mime="text/csv",
                )
        else:
            st.info("Tidak ada objek yang terdeteksi di atas batas Confidence Threshold saat ini. Turunkan nilai Confidence di panel kiri untuk memperluas deteksi.")

with tab_cam:
    cam_photo = st.camera_input("Ambil gambar menggunakan kamera perangkat")
    if cam_photo is not None:
        pil_cam = Image.open(cam_photo).convert("RGB")
        cam_bgr = cv2.cvtColor(np.array(pil_cam), cv2.COLOR_RGB2BGR)

        res_cam = model.predict(cam_bgr, conf=conf_threshold, iou=iou_threshold, verbose=False)[0]
        ann_cam_rgb = cv2.cvtColor(res_cam.plot(line_width=2), cv2.COLOR_BGR2RGB)
        counts_cam, total_cam, df_cam = analyze_detections(res_cam)

        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.metric("Total Kendaraan", total_cam)
        c2.metric("Mobil", counts_cam["car"])
        c3.metric("Sepeda Motor", counts_cam["motorcycle"])
        c4.metric("Bus", counts_cam["bus"])
        c5.metric("Truk", counts_cam["truck"])
        c6.metric("Objek Helm", counts_cam["no_helmet"])

        st.image(ann_cam_rgb, caption="Hasil Deteksi Kamera", use_container_width=True)
        if not df_cam.empty:
            st.dataframe(df_cam, use_container_width=True, hide_index=True)

with tab_vid:
    uploaded_video = st.file_uploader(
        "Unggah rekaman video lalu lintas (.mp4, .avi, .mov)",
        type=["mp4", "avi", "mov"],
    )
    if uploaded_video is not None:
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(uploaded_video.read())

        st.video(tfile.name)
        if st.button("Mulai Analisis Video"):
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
                if frame_idx % 2 != 0:
                    continue

                res_v = model.predict(frame, conf=conf_threshold, iou=iou_threshold, verbose=False)[0]
                ann_v = cv2.cvtColor(res_v.plot(line_width=2), cv2.COLOR_BGR2RGB)
                counts_v, _, _ = analyze_detections(res_v)

                for k in max_counts:
                    if counts_v[k] > max_counts[k]:
                        max_counts[k] = counts_v[k]

                stframe.image(ann_v, caption=f"Memproses Frame {frame_idx} dari {total_frames}", use_container_width=True)
                progress_bar.progress(min(frame_idx / total_frames, 1.0))

            cap.release()
            st.markdown(
                '<div class="status-banner-ok"><strong>Analisis Selesai:</strong> Berikut jumlah puncak objek terdeteksi dalam satu frame video.</div>',
                unsafe_allow_html=True,
            )
            v1, v2, v3, v4, v5 = st.columns(5)
            v1.metric("Mobil", max_counts["car"])
            v2.metric("Sepeda Motor", max_counts["motorcycle"])
            v3.metric("Bus", max_counts["bus"])
            v4.metric("Truk", max_counts["truck"])
            v5.metric("Objek Helm", max_counts["no_helmet"])
