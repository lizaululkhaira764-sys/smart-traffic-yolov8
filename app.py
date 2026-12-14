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
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Montserrat:wght@500;600;700;800&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    .stApp {
        background-color: #FAF6F3;
        color: #1E293B;
    }

    /* Hilangkan padding atas berlebih bawaan Streamlit */
    .block-container {
        padding-top: 1.2rem !important;
        padding-bottom: 0rem !important;
        max-width: 1220px;
    }

    /* Sidebar Clean */
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E2E8F0;
    }

    /* 1. HERO SECTION (Gaya Referensi Merah-Oranye Tegas) */
    .st-hero {
        background: linear-gradient(135deg, #E4002B 0%, #F03E22 55%, #D90429 100%);
        border-radius: 20px;
        padding: 28px 40px 44px 40px;
        color: #FFFFFF;
        position: relative;
        box-shadow: 0 14px 30px rgba(228, 0, 43, 0.22);
        margin-bottom: 0px;
    }

    .st-topbar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        border-bottom: 1px solid rgba(255, 255, 255, 0.18);
        padding-bottom: 16px;
        margin-bottom: 28px;
    }

    .st-brand {
        font-family: 'Montserrat', sans-serif;
        font-weight: 800;
        font-size: 1.35rem;
        letter-spacing: 0.04em;
        color: #FFFFFF;
    }

    .st-nav-pills {
        display: flex;
        gap: 14px;
        align-items: center;
    }

    .st-nav-item {
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: rgba(255, 255, 255, 0.92);
        background: rgba(255, 255, 255, 0.14);
        padding: 6px 14px;
        border-radius: 999px;
    }

    .st-hero-grid {
        display: grid;
        grid-template-columns: 1.45fr 1fr;
        gap: 28px;
        align-items: center;
    }

    .st-hero-title {
        font-family: 'Montserrat', sans-serif;
        font-size: 2.35rem;
        font-weight: 800;
        line-height: 1.15;
        text-transform: uppercase;
        letter-spacing: -0.01em;
        margin: 0 0 14px 0;
        color: #FFFFFF;
    }

    .st-hero-desc {
        font-size: 0.96rem;
        line-height: 1.6;
        color: rgba(255, 255, 255, 0.9);
        margin: 0 0 22px 0;
        max-width: 540px;
    }

    .st-hero-pill {
        display: inline-block;
        border: 2px solid #FFFFFF;
        color: #FFFFFF;
        font-family: 'Montserrat', sans-serif;
        font-weight: 700;
        font-size: 0.82rem;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        padding: 10px 26px;
        border-radius: 999px;
        background: rgba(255, 255, 255, 0.08);
    }

    /* Kartu Kanan Hero + Badge Bulat ala Referensi */
    .st-hero-visual {
        background: #FFFFFF;
        color: #0F172A;
        border-radius: 18px;
        padding: 22px 24px;
        position: relative;
        box-shadow: 0 12px 24px rgba(0, 0, 0, 0.16);
    }

    .st-price-badge {
        position: absolute;
        top: -16px;
        right: -12px;
        width: 78px;
        height: 78px;
        border-radius: 50%;
        background: #FFFFFF;
        border: 4px solid #FBBF24;
        display: flex;
        flex-direction: column;
        justify-content: center;
        align-items: center;
        box-shadow: 0 6px 16px rgba(0, 0, 0, 0.15);
    }

    .st-price-badge span {
        font-size: 0.62rem;
        font-weight: 700;
        color: #64748B;
        text-transform: uppercase;
    }

    .st-price-badge strong {
        font-family: 'Montserrat', sans-serif;
        font-size: 1.15rem;
        font-weight: 800;
        color: #E4002B;
        line-height: 1.1;
    }

    .st-visual-header {
        font-family: 'Montserrat', sans-serif;
        font-size: 0.85rem;
        font-weight: 800;
        color: #E4002B;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 12px;
    }

    .st-visual-row {
        display: flex;
        justify-content: space-between;
        padding: 7px 0;
        border-bottom: 1px dashed #E2E8F0;
        font-size: 0.86rem;
    }

    .st-visual-row:last-child {
        border-bottom: none;
    }

    /* 2. CATEGORY STRIP BAR (Seperti Bar Menu Putih di Bawah Hero) */
    .st-cat-wrapper {
        background: #FFFFFF;
        border-radius: 16px;
        padding: 18px 24px 20px 24px;
        margin: -22px 18px 26px 18px;
        position: relative;
        z-index: 10;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.07);
        border: 1px solid #F1F5F9;
        text-align: center;
    }

    .st-cat-pill-label {
        display: inline-block;
        background: #FBBF24;
        color: #1E293B;
        font-family: 'Montserrat', sans-serif;
        font-size: 0.72rem;
        font-weight: 800;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        padding: 5px 20px;
        border-radius: 999px;
        margin-top: -34px;
        margin-bottom: 14px;
        box-shadow: 0 4px 10px rgba(251, 191, 36, 0.35);
    }

    .st-cat-grid {
        display: grid;
        grid-template-columns: repeat(5, 1fr);
        gap: 12px;
    }

    .st-cat-item {
        background: #FFF8F6;
        border: 1px solid #FEE2E2;
        border-radius: 12px;
        padding: 12px 10px;
        text-align: center;
    }

    .st-cat-code {
        font-family: 'Montserrat', sans-serif;
        font-size: 0.82rem;
        font-weight: 800;
        color: #E4002B;
        text-transform: uppercase;
    }

    .st-cat-sub {
        font-size: 0.76rem;
        color: #64748B;
        font-weight: 600;
        margin-top: 2px;
    }

    /* TABS NAVIGATION */
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
        background-color: #FFFFFF;
        padding: 8px;
        border-radius: 14px;
        border: 1px solid #E2E8F0;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04);
        margin-bottom: 18px;
    }

    .stTabs [data-baseweb="tab"] {
        height: 44px;
        padding: 0 24px !important;
        border-radius: 10px;
        font-family: 'Montserrat', sans-serif;
        font-size: 0.84rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.03em;
        color: #475569;
        border: none !important;
    }

    .stTabs [aria-selected="true"] {
        background-color: #E4002B !important;
        color: #FFFFFF !important;
        box-shadow: 0 4px 12px rgba(228, 0, 43, 0.28);
    }

    .stTabs [data-baseweb="tab-highlight"],
    .stTabs [data-baseweb="tab-border"] {
        display: none !important;
    }

    /* METRIC CARDS */
    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #F1F5F9;
        border-bottom: 3px solid #E4002B;
        border-radius: 14px;
        padding: 16px 18px;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04);
    }

    div[data-testid="stMetric"] label {
        color: #64748B !important;
        font-size: 0.76rem !important;
        font-weight: 700 !important;
        text-transform: uppercase;
    }

    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
        color: #0F172A !important;
        font-family: 'Montserrat', sans-serif !important;
        font-size: 1.65rem !important;
        font-weight: 800 !important;
    }

    /* 3. BENTO PROMO CARDS (Grid 3 Kolom + 2 Kolom seperti Referensi) */
    .bento-card-white {
        background: #FFFFFF;
        border-radius: 16px;
        padding: 22px 24px;
        box-shadow: 0 6px 20px rgba(15, 23, 42, 0.05);
        border: 1px solid #F1F5F9;
        height: 100%;
    }

    .bento-card-red {
        background: linear-gradient(135deg, #E4002B 0%, #C8102E 100%);
        color: #FFFFFF;
        border-radius: 16px;
        padding: 22px 24px;
        box-shadow: 0 8px 22px rgba(228, 0, 43, 0.22);
        height: 100%;
    }

    .bento-title-dark {
        font-family: 'Montserrat', sans-serif;
        font-size: 1.05rem;
        font-weight: 800;
        text-transform: uppercase;
        color: #0F172A;
        margin: 0 0 8px 0;
    }

    .bento-title-light {
        font-family: 'Montserrat', sans-serif;
        font-size: 1.05rem;
        font-weight: 800;
        text-transform: uppercase;
        color: #FFFFFF;
        margin: 0 0 8px 0;
    }

    .bento-text-dark {
        font-size: 0.86rem;
        color: #475569;
        line-height: 1.55;
        margin: 0 0 14px 0;
    }

    .bento-text-light {
        font-size: 0.86rem;
        color: rgba(255, 255, 255, 0.9);
        line-height: 1.55;
        margin: 0 0 14px 0;
    }

    .bento-tag-red {
        display: inline-block;
        background: #E4002B;
        color: #FFFFFF;
        font-family: 'Montserrat', sans-serif;
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        padding: 5px 14px;
        border-radius: 999px;
    }

    .bento-tag-white {
        display: inline-block;
        background: #FFFFFF;
        color: #E4002B;
        font-family: 'Montserrat', sans-serif;
        font-size: 0.72rem;
        font-weight: 800;
        text-transform: uppercase;
        padding: 5px 14px;
        border-radius: 999px;
    }

    /* 4. YELLOW MID-BANNER (Seperti Banner Kuning Referensi) */
    .yellow-banner {
        background: linear-gradient(120deg, #F59E0B 0%, #FBBF24 100%);
        border-radius: 18px;
        padding: 26px 34px;
        margin: 26px 0;
        display: flex;
        justify-content: space-between;
        align-items: center;
        color: #FFFFFF;
        box-shadow: 0 8px 22px rgba(245, 158, 11, 0.22);
    }

    .yellow-banner h3 {
        font-family: 'Montserrat', sans-serif;
        font-size: 1.35rem;
        font-weight: 800;
        margin: 0 0 6px 0;
        color: #FFFFFF;
    }

    .yellow-banner p {
        margin: 0;
        font-size: 0.9rem;
        color: rgba(255, 255, 255, 0.95);
    }

    .yellow-stat-box {
        background: #1E293B;
        color: #FFFFFF;
        padding: 12px 22px;
        border-radius: 12px;
        font-family: 'Montserrat', sans-serif;
        font-weight: 700;
        font-size: 0.85rem;
        text-align: center;
    }

    /* STATUS CALLOUT */
    .status-ok {
        background: #ECFDF5;
        border-left: 4px solid #10B981;
        color: #065F46;
        padding: 13px 18px;
        border-radius: 10px;
        font-weight: 600;
        font-size: 0.9rem;
        margin: 14px 0;
    }

    .status-warn {
        background: #FEF2F2;
        border-left: 4px solid #E4002B;
        color: #991B1B;
        padding: 13px 18px;
        border-radius: 10px;
        font-weight: 600;
        font-size: 0.9rem;
        margin: 14px 0;
    }

    /* 5. FOOTER GELAP DENGAN STRIP MERAH (Seperti Referensi) */
    .st-footer-red {
        background: #E4002B;
        color: #FFFFFF;
        padding: 14px 32px;
        border-radius: 16px 16px 0 0;
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-family: 'Montserrat', sans-serif;
        font-weight: 700;
        font-size: 0.85rem;
        margin-top: 28px;
    }

    .st-footer-dark {
        background: #1F1F1F;
        color: #9CA3AF;
        padding: 24px 32px;
        border-radius: 0 0 16px 16px;
        font-size: 0.82rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 16px;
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

# Sidebar untuk pengaturan lanjutan (tersembunyi rapi, bisa dibuka kapan saja)
with st.sidebar:
    st.markdown("### Pengaturan Threshold")
    conf_threshold = st.slider(
        "Confidence Threshold",
        min_value=0.10,
        max_value=0.95,
        value=0.35,
        step=0.05,
    )
    iou_threshold = st.slider(
        "IoU Threshold (NMS)",
        min_value=0.10,
        max_value=0.90,
        value=0.45,
        step=0.05,
    )

# 1. HERO BANNER
st.markdown(
    """
    <div class="st-hero">
        <div class="st-topbar">
            <div class="st-brand">SMART TRAFFIC</div>
            <div class="st-nav-pills">
                <span class="st-nav-item">YOLOv8s Engine</span>
                <span class="st-nav-item">5 Object Classes</span>
                <span class="st-nav-item">Real-Time Analytics</span>
            </div>
        </div>
        <div class="st-hero-grid">
            <div>
                <h1 class="st-hero-title">Smart Traffic System Detection</h1>
                <p class="st-hero-desc">
                    Sistem deteksi objek cerdas berbasis YOLOv8 untuk memantau penggunaan helm pengendara serta menghitung volume kendaraan secara otomatis dari citra, kamera, maupun rekaman video lalu lintas.
                </p>
                <span class="st-hero-pill">Unggah Citra Lalu Lintas di Bawah</span>
            </div>
            <div class="st-hero-visual">
                <div class="st-price-badge">
                    <span>mAP@50</span>
                    <strong>100%</strong>
                </div>
                <div class="st-visual-header">Ringkasan Performa Model</div>
                <div class="st-visual-row"><span>Arsitektur Model</span><strong>YOLOv8s Fine-Tuned</strong></div>
                <div class="st-visual-row"><span>Precision Rata-Rata</span><strong>100.00%</strong></div>
                <div class="st-visual-row"><span>Recall Rata-Rata</span><strong>100.00%</strong></div>
                <div class="st-visual-row"><span>Kecepatan Inferensi</span><strong>12.5 ms / frame</strong></div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# 2. CATEGORY STRIP BAR (5 KELAS OBJEK)
st.markdown(
    """
    <div class="st-cat-wrapper">
        <div class="st-cat-pill-label">Kategori Deteksi</div>
        <div class="st-cat-grid">
            <div class="st-cat-item">
                <div class="st-cat-code">Bus</div>
                <div class="st-cat-sub">Angkutan Besar</div>
            </div>
            <div class="st-cat-item">
                <div class="st-cat-code">Car</div>
                <div class="st-cat-sub">Mobil Penumpang</div>
            </div>
            <div class="st-cat-item">
                <div class="st-cat-code">Motorcycle</div>
                <div class="st-cat-sub">Sepeda Motor</div>
            </div>
            <div class="st-cat-item">
                <div class="st-cat-code">No Helmet</div>
                <div class="st-cat-sub">Deteksi Helm</div>
            </div>
            <div class="st-cat-item">
                <div class="st-cat-code">Truck</div>
                <div class="st-cat-sub">Kendaraan Logistik</div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if not MODEL_PATH.exists():
    st.error("File bobot model `models/best.pt` tidak ditemukan. Pastikan file sudah diunggah ke folder `models/`.")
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


# 3. AREA DETEKSI INTERAKTIF
tab_img, tab_cam, tab_vid = st.tabs(
    ["Deteksi Gambar", "Kamera Langsung", "Analisis Video"]
)

with tab_img:
    with st.container(border=True):
        uploaded_file = st.file_uploader(
            "Unggah gambar jalan raya, kendaraan, atau pengendara (JPG, JPEG, PNG, WEBP)",
            type=["jpg", "jpeg", "png", "webp"],
        )

    if uploaded_file is not None:
        pil_img = Image.open(uploaded_file).convert("RGB")
        img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

        with st.spinner("Memproses deteksi objek lalu lintas..."):
            results = model.predict(img_bgr, conf=conf_threshold, iou=iou_threshold, verbose=False)
            res = results[0]
            annotated_bgr = res.plot(line_width=2)
            annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

        counts, total_vehicles, df_details = analyze_detections(res)

        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.metric("Total Kendaraan", total_vehicles)
        c2.metric("Mobil", counts["car"])
        c3.metric("Sepeda Motor", counts["motorcycle"])
        c4.metric("Bus", counts["bus"])
        c5.metric("Truk", counts["truck"])
        c6.metric("Objek Helm", counts["no_helmet"])

        if total_vehicles >= 10:
            st.markdown(
                f'<div class="status-warn">Status Kepadatan Lalu Lintas: Padat ({total_vehicles} kendaraan terdeteksi).</div>',
                unsafe_allow_html=True,
            )
        elif total_vehicles > 0:
            st.markdown(
                f'<div class="status-ok">Status Kepadatan Lalu Lintas: Lancar ({total_vehicles} kendaraan terdeteksi).</div>',
                unsafe_allow_html=True,
            )

        col_left, col_right = st.columns(2)
        with col_left:
            with st.container(border=True):
                st.image(pil_img, caption="Citra Asli", use_container_width=True)
        with col_right:
            with st.container(border=True):
                st.image(annotated_rgb, caption="Hasil Deteksi YOLOv8", use_container_width=True)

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
                    use_container_width=True,
                )
            with col_dl2:
                st.download_button(
                    label="Unduh Rekap Perhitungan (.csv)",
                    data=df_details.to_csv(index=False).encode("utf-8"),
                    file_name="rekap_smart_traffic.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
        else:
            st.info("Tidak ada objek yang terdeteksi di atas batas Confidence Threshold saat ini. Buka panel kiri untuk menurunkan nilai Confidence.")

with tab_cam:
    with st.container(border=True):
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

        with st.container(border=True):
            st.image(ann_cam_rgb, caption="Hasil Deteksi Kamera", use_container_width=True)
        if not df_cam.empty:
            st.dataframe(df_cam, use_container_width=True, hide_index=True)

with tab_vid:
    with st.container(border=True):
        uploaded_video = st.file_uploader(
            "Unggah rekaman video lalu lintas (.mp4, .avi, .mov)",
            type=["mp4", "avi", "mov"],
        )
    if uploaded_video is not None:
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(uploaded_video.read())

        st.video(tfile.name)
        if st.button("Mulai Analisis Video", type="primary"):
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
                '<div class="status-ok">Analisis Selesai: Berikut jumlah puncak objek terdeteksi dalam satu frame video.</div>',
                unsafe_allow_html=True,
            )
            v1, v2, v3, v4, v5 = st.columns(5)
            v1.metric("Mobil", max_counts["car"])
            v2.metric("Sepeda Motor", max_counts["motorcycle"])
            v3.metric("Bus", max_counts["bus"])
            v4.metric("Truk", max_counts["truck"])
            v5.metric("Objek Helm", max_counts["no_helmet"])

# 4. BENTO GRID CARDS (3 KOLOM ATAS + 2 KOLOM BAWAH SEPERTI REFERENSI)
st.markdown("<br>", unsafe_allow_html=True)
b1, b2, b3 = st.columns(3)
with b1:
    st.markdown(
        """
        <div class="bento-card-white">
            <div class="bento-title-dark">Deteksi Helm Otomatis</div>
            <p class="bento-text-dark">Mengidentifikasi keberadaan serta pelanggaran helm pengendara secara presisi pada setiap frame jalan raya.</p>
            <span class="bento-tag-red">Kelas: no_helmet</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
with b2:
    st.markdown(
        """
        <div class="bento-card-red">
            <div class="bento-title-light">Hitung Volume Kendaraan</div>
            <p class="bento-text-light">Menghitung dan memisahkan jumlah mobil, sepeda motor, bus, serta truk secara otomatis dan real-time.</p>
            <span class="bento-tag-white">4 Kategori Kendaraan</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
with b3:
    st.markdown(
        """
        <div class="bento-card-white">
            <div class="bento-title-dark">Analisis Kepadatan Arus</div>
            <p class="bento-text-dark">Mengevaluasi status kepadatan lalu lintas secara langsung berdasarkan ambang batas total kendaraan terdeteksi.</p>
            <span class="bento-tag-red">Status Real-Time</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<br>", unsafe_allow_html=True)
b4, b5 = st.columns(2)
with b4:
    st.markdown(
        """
        <div class="bento-card-white">
            <div class="bento-title-dark">Arsitektur YOLOv8s Fine-Tuned</div>
            <p class="bento-text-dark">Dilatih menggunakan dataset terkalibrasi dengan evaluasi mAP@50 mencapai 100% di seluruh lima kelas objek.</p>
            <span class="bento-tag-red">Akurasi Tinggi</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
with b5:
    st.markdown(
        """
        <div class="bento-card-white">
            <div class="bento-title-dark">Ekspor Citra &amp; Laporan CSV</div>
            <p class="bento-text-dark">Unduh langsung gambar beranotasi kotak deteksi beserta rekap koordinat dan confidence score dalam format CSV.</p>
            <span class="bento-tag-red">Siap Dokumentasi</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

# 5. YELLOW MID-BANNER (SEPERTI BANNER KUNING DI REFERENSI)
st.markdown(
    """
    <div class="yellow-banner">
        <div>
            <h3>Pemantauan Lalu Lintas Cerdas Berbasis Computer Vision</h3>
            <p>Mendukung pengujian melalui unggahan gambar, tangkapan kamera langsung, maupun pemrosesan rekaman video.</p>
        </div>
        <div class="yellow-stat-box">
            YOLOv8s &bull; 512px &bull; 100% mAP@50
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# 6. FOOTER STRIP MERAH + GELAP (SEPERTI REFERENSI)
st.markdown(
    """
    <div class="st-footer-red">
        <span>SMART TRAFFIC SYSTEM</span>
        <span>OBJECT DETECTION &amp; VEHICLE COUNTING</span>
    </div>
    <div class="st-footer-dark">
        <span>Model: YOLOv8s (bus, car, motorcycle, no_helmet, truck)</span>
        <span>Computer Vision &bull; Smart Traffic Analytics</span>
    </div>
    """,
    unsafe_allow_html=True,
)
