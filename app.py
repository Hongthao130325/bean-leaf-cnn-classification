"""Web Demo Streamlit — Phân loại bệnh trên lá cây đậu (iBean Dataset).

Chạy cục bộ:
    streamlit run app.py
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

# Tắt oneDNN trước khi import TensorFlow để tránh bug chậm 100s/ảnh trên CPU Windows (TF 2.22 + AVX_VNNI)
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import matplotlib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

# ========================== CẤU HÌNH CHUNG ==========================
BASE_DIR = Path(__file__).resolve().parent
OUTPUTS_DIR = BASE_DIR / "outputs"
DEMO_SAMPLES_DIR = BASE_DIR / "demo_samples"
LABEL_MAPPING_PATH = OUTPUTS_DIR / "label_mapping.json"

IMG_SIZE = (224, 224)
LOW_CONFIDENCE_THRESHOLD = 70.0

DEFAULT_CLASS_NAMES = ["angular_leaf_spot", "bean_rust", "healthy"]
DEFAULT_CLASS_LABELS_VI = {
    "angular_leaf_spot": "Bệnh đốm góc lá (Angular Leaf Spot)",
    "bean_rust": "Bệnh gỉ sắt (Bean Rust)",
    "healthy": "Lá khỏe mạnh (Healthy)",
}
SHORT_LABELS_VI = {
    "angular_leaf_spot": "Đốm góc lá",
    "bean_rust": "Gỉ sắt",
    "healthy": "Lá khỏe mạnh",
}
DISEASE_ADVICE_VI = {
    "angular_leaf_spot": (
        "Phát hiện dấu hiệu bệnh đốm góc lá (nấm Pseudocercospora griseola). "
        "Nên tỉa bỏ sớm lá nhiễm nặng, tránh tưới phun lên tán lá vào chiều tối và luân canh cây trồng."
    ),
    "bean_rust": (
        "Phát hiện dấu hiệu bệnh gỉ sắt (nấm Uromyces appendiculatus). "
        "Nên thu gom lá có ổ bào tử nâu gỉ, tăng độ thông thoáng tán cây và theo dõi các cây lân cận."
    ),
    "healthy": (
        "Lá đậu xanh đều, chưa ghi nhận dấu hiệu bệnh lý. "
        "Tiếp tục duy trì chế độ tưới tiêu, dinh dưỡng và kiểm tra định kỳ."
    ),
}

# Thứ tự ưu tiên mô hình (mặc định đặt VGG19-BN From Scratch lên đầu theo yêu cầu nhóm)
MODEL_CATALOG: list[dict[str, str]] = [
    {"filename": "vgg19_scratch.keras", "key": "vgg19", "mode": "scratch", "label": "VGG19-BN — From Scratch (Mặc định)"},
    {"filename": "vgg19_pretrained_ft.keras", "key": "vgg19", "mode": "pretrained", "label": "VGG19 — Pretrained + Fine-tuning 30%"},
    {"filename": "vgg19_pretrained_fe.keras", "key": "vgg19", "mode": "pretrained", "label": "VGG19 — Pretrained (Feature Extraction)"},
    {"filename": "vgg19_noaug_ft.keras", "key": "vgg19", "mode": "noaug", "label": "VGG19 — Pretrained + FT (No-Aug)"},
    {"filename": "resnet50_scratch.keras", "key": "resnet50", "mode": "scratch", "label": "ResNet50 — From Scratch"},
    {"filename": "resnet50_pretrained_ft.keras", "key": "resnet50", "mode": "pretrained", "label": "ResNet50 — Pretrained + Fine-tuning 30%"},
    {"filename": "resnet50_pretrained_fe.keras", "key": "resnet50", "mode": "pretrained", "label": "ResNet50 — Pretrained (Feature Extraction)"},
    {"filename": "resnet50_noaug_ft.keras", "key": "resnet50", "mode": "noaug", "label": "ResNet50 — Pretrained + FT (No-Aug)"},
    {"filename": "mobilenetv2_scratch.keras", "key": "mobilenetv2", "mode": "scratch", "label": "MobileNetV2 — From Scratch"},
    {"filename": "mobilenetv2_pretrained_ft.keras", "key": "mobilenetv2", "mode": "pretrained", "label": "MobileNetV2 — Pretrained + Fine-tuning 30%"},
    {"filename": "mobilenetv2_pretrained_fe.keras", "key": "mobilenetv2", "mode": "pretrained", "label": "MobileNetV2 — Pretrained (Feature Extraction)"},
    {"filename": "densenet121_scratch.keras", "key": "densenet121", "mode": "scratch", "label": "DenseNet121 — From Scratch"},
    {"filename": "densenet121_pretrained_ft.keras", "key": "densenet121", "mode": "pretrained", "label": "DenseNet121 — Pretrained + Fine-tuning 30%"},
    {"filename": "densenet121_pretrained_fe.keras", "key": "densenet121", "mode": "pretrained", "label": "DenseNet121 — Pretrained (Feature Extraction)"},
]

st.set_page_config(
    page_title="Chẩn đoán bệnh lá cây đậu (iBean)",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ========================== GIAO DIỆN CSS NHẸ NHÀNG ==========================
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2rem;
        max-width: 1200px;
    }
    .hero-banner {
        background: linear-gradient(135deg, #1b4332 0%, #2d6a4f 60%, #40916c 100%);
        color: #ffffff;
        padding: 1.25rem 1.6rem;
        border-radius: 14px;
        margin-bottom: 1.1rem;
        box-shadow: 0 4px 14px rgba(27, 67, 50, 0.14);
    }
    .hero-title {
        font-size: 1.55rem;
        font-weight: 700;
        margin: 0 0 0.25rem 0;
        letter-spacing: -0.01em;
    }
    .hero-sub {
        font-size: 0.92rem;
        color: #d8f3dc;
        margin: 0;
    }
    .hero-pills {
        margin-top: 0.7rem;
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
    }
    .hero-pill {
        background: rgba(255, 255, 255, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.26);
        color: #ffffff;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 500;
    }
    .result-card {
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.9rem;
        border-left: 5px solid;
    }
    .result-healthy {
        background: #edf7f0;
        border-color: #2e7d32;
        color: #1b4332;
    }
    .result-disease {
        background: #fff4f2;
        border-color: #c62828;
        color: #7f1d1d;
    }
    .result-kicker {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        opacity: 0.8;
        margin-bottom: 0.2rem;
    }
    .result-title {
        font-size: 1.28rem;
        font-weight: 700;
        margin: 0 0 0.3rem 0;
    }
    .result-meta {
        font-size: 0.9rem;
        margin: 0;
    }
    .prob-row {
        margin-bottom: 0.65rem;
    }
    .prob-header {
        display: flex;
        justify-content: space-between;
        font-size: 0.9rem;
        margin-bottom: 0.22rem;
    }
    .prob-track {
        width: 100%;
        height: 10px;
        background: #e9ecef;
        border-radius: 999px;
        overflow: hidden;
    }
    .prob-fill {
        height: 100%;
        border-radius: 999px;
        transition: width 0.3s ease;
    }
    .advice-box {
        background: #f8faf9;
        border: 1px solid #d8e2dc;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        font-size: 0.9rem;
        line-height: 1.5;
        color: #2b3a32;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ========================== HÀM TIỆN ÍCH ==========================
def load_label_config() -> tuple[list[str], dict[str, str]]:
    if LABEL_MAPPING_PATH.exists():
        data = json.loads(LABEL_MAPPING_PATH.read_text(encoding="utf-8"))
        return (
            data.get("class_names", DEFAULT_CLASS_NAMES),
            data.get("class_labels_vi", DEFAULT_CLASS_LABELS_VI),
        )
    return DEFAULT_CLASS_NAMES, DEFAULT_CLASS_LABELS_VI


CLASS_NAMES, CLASS_LABELS_VI = load_label_config()


def resolve_default_models_dir() -> Path:
    env_dir = os.environ.get("MODELS_DIR")
    candidates = [
        Path(env_dir) if env_dir else None,
        BASE_DIR / "models",
        Path("/content/drive/MyDrive/HocMay_UngDung/models"),
        Path("/content/drive/MyDrive/HocMayVaUngDung_Final/models"),
    ]
    for p in candidates:
        if p is not None and p.exists() and list(p.glob("*.keras")):
            return p
    return BASE_DIR / "models"


def get_preprocess_fn(model_key: str, mode: str):
    """Khớp chính xác 100% với 00_common_pipeline.ipynb."""
    if mode == "scratch":
        return lambda x: x.astype(np.float32) / 255.0

    key = model_key.lower()
    if key == "vgg19":
        return tf.keras.applications.vgg19.preprocess_input
    if key == "resnet50":
        return tf.keras.applications.resnet50.preprocess_input
    if key == "mobilenetv2":
        return tf.keras.applications.mobilenet_v2.preprocess_input
    if key == "densenet121":
        return tf.keras.applications.densenet.preprocess_input
    raise ValueError(f"model_key không hợp lệ: {model_key}")


def preprocess_pil_image(pil_img: Image.Image, model_key: str, mode: str) -> tuple[np.ndarray, np.ndarray]:
    resized = pil_img.convert("RGB").resize(IMG_SIZE, resample=Image.Resampling.BILINEAR)
    raw_arr = np.asarray(resized, dtype=np.float32)
    prep_fn = get_preprocess_fn(model_key, mode)
    batch = np.expand_dims(prep_fn(raw_arr.copy()), axis=0).astype(np.float32)
    return raw_arr.astype(np.uint8), batch


@st.cache_resource(show_spinner="Đang nạp trọng số mô hình (.keras)...")
def load_trained_model(model_path_str: str) -> tf.keras.Model:
    return tf.keras.models.load_model(model_path_str, compile=False)


def compute_gradcam_from_logits(
    model: tf.keras.Model,
    batch_preprocessed: np.ndarray,
    class_idx: int | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Tính Grad-CAM lấy đạo hàm theo lớp 'logits' khớp 07_gradcam_demo.ipynb."""
    img_tensor = tf.convert_to_tensor(batch_preprocessed, dtype=tf.float32)
    if img_tensor.ndim == 3:
        img_tensor = tf.expand_dims(img_tensor, axis=0)

    backbone = next((l for l in model.layers if isinstance(l, tf.keras.Model)), None)
    if backbone is None:
        raise ValueError("Mô hình không có nested backbone theo quy ước nhóm.")

    head_to_logits = []
    after_backbone = False
    for layer in model.layers:
        if layer is backbone:
            after_backbone = True
            continue
        if after_backbone:
            head_to_logits.append(layer)
            if layer.name == "logits":
                break

    if not head_to_logits or head_to_logits[-1].name != "logits":
        raise ValueError("Không tìm thấy lớp 'logits' sau backbone.")

    with tf.GradientTape() as tape:
        conv_outputs = backbone(img_tensor, training=False)
        tape.watch(conv_outputs)
        x = conv_outputs
        for layer in head_to_logits:
            x = layer(x, training=False)
        logits = x
        probs = tf.nn.softmax(logits, axis=-1)[0]
        if class_idx is None:
            class_idx = int(tf.argmax(logits[0]).numpy())
        target_logit = logits[:, class_idx]

    grads = tape.gradient(target_logit, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = tf.reduce_sum(conv_outputs[0] * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0)
    max_val = tf.reduce_max(heatmap)
    if float(max_val) > 0:
        heatmap = heatmap / (max_val + 1e-8)

    return heatmap.numpy(), probs.numpy(), class_idx


def overlay_gradcam(pil_img: Image.Image, heatmap: np.ndarray, alpha: float = 0.42) -> Image.Image:
    base_rgb = pil_img.convert("RGB")
    w, h = base_rgb.size

    hm_uint8 = np.uint8(255 * np.clip(heatmap, 0.0, 1.0))
    hm_resized = np.asarray(
        Image.fromarray(hm_uint8).resize((w, h), resample=Image.Resampling.BILINEAR),
        dtype=np.float32,
    ) / 255.0

    jet_cmap = matplotlib.colormaps["jet"]
    colored_hm = (jet_cmap(hm_resized)[..., :3] * 255.0).astype(np.float32)
    base_arr = np.asarray(base_rgb, dtype=np.float32)

    blended = np.clip((1.0 - alpha) * base_arr + alpha * colored_hm, 0, 255).astype(np.uint8)
    return Image.fromarray(blended)


def get_quick_samples() -> list[dict[str, object]]:
    samples = []
    for cls in CLASS_NAMES:
        p = DEMO_SAMPLES_DIR / f"sample_{cls}.jpg"
        if not p.exists():
            alt_dir = BASE_DIR / "datasets" / "test" / cls
            if alt_dir.exists():
                found = sorted(
                    f for f in alt_dir.iterdir() if f.suffix.lower() in {".jpg", ".jpeg", ".png"}
                )
                if found:
                    p = found[0]
        if p.exists():
            samples.append(
                {
                    "class_name": cls,
                    "short_vi": SHORT_LABELS_VI.get(cls, cls),
                    "label_vi": CLASS_LABELS_VI[cls],
                    "path": p,
                }
            )
    return samples


def list_available_models(models_dir: Path) -> list[dict[str, str]]:
    available = []
    for item in MODEL_CATALOG:
        full_path = models_dir / item["filename"]
        if full_path.exists():
            size_mb = full_path.stat().st_size / (1024 * 1024)
            entry = dict(item)
            entry["path"] = str(full_path)
            entry["size_mb"] = f"{size_mb:.1f} MB"
            entry["display"] = f"{item['label']} ({size_mb:.1f} MB)"
            available.append(entry)
    return available


# ========================== SIDEBAR ==========================
with st.sidebar:
    st.markdown("### 🌿 Cấu hình chẩn đoán")
    default_dir_str = str(resolve_default_models_dir())

    if "models_dir_path" not in st.session_state:
        st.session_state["models_dir_path"] = default_dir_str

    models_dir = Path(st.session_state["models_dir_path"])
    available_models = list_available_models(models_dir)

    if available_models:
        model_options = {m["filename"]: m for m in available_models}
        selected_filename = st.selectbox(
            "Mô hình dự đoán",
            options=list(model_options.keys()),
            index=0,
            format_func=lambda fn: model_options[fn]["display"],
        )
        selected_cfg = model_options[selected_filename]
    else:
        selected_cfg = None

    show_gradcam = st.toggle("Hiển thị bản đồ nhiệt Grad-CAM", value=True)
    gradcam_alpha = st.slider(
        "Độ đậm lớp phủ Grad-CAM",
        min_value=0.20,
        max_value=0.70,
        value=0.42,
        step=0.02,
        disabled=not show_gradcam,
    )

    st.divider()
    with st.expander("⚙️ Nâng cao & Đường dẫn models", expanded=False):
        new_dir = st.text_input(
            "Thư mục chứa file `.keras`",
            value=st.session_state["models_dir_path"],
        )
        if new_dir != st.session_state["models_dir_path"]:
            st.session_state["models_dir_path"] = new_dir
            st.rerun()
        st.caption(
            "Tiền xử lý khớp `00_common_pipeline.ipynb`: ảnh RGB `224×224` (`bilinear`), "
            "`/255.0` cho bản Scratch và `preprocess_input` riêng cho từng bản Pretrained."
        )


# ========================== HERO HEADER ==========================
if selected_cfg is not None:
    prep_desc = "Chia /255.0 (From Scratch)" if selected_cfg["mode"] == "scratch" else f"{selected_cfg['key']}.preprocess_input"
    pills_html = (
        f'<div class="hero-pills">'
        f'<span class="hero-pill">Mô hình: {selected_cfg["label"]}</span>'
        f'<span class="hero-pill">Tiền xử lý: {prep_desc}</span>'
        f'<span class="hero-pill">Grad-CAM: tầng logits</span>'
        f'</div>'
    )
else:
    pills_html = ""

st.markdown(
    f"""
    <div class="hero-banner">
        <div class="hero-title">🌿 Hệ thống Phân loại Bệnh trên Lá Cây Đậu (iBean)</div>
        <div class="hero-sub">
            Đồ án Học máy &amp; Ứng dụng — Nhận diện 3 trạng thái lá đậu kèm giải thích trực quan bằng Grad-CAM
        </div>
        {pills_html}
    </div>
    """,
    unsafe_allow_html=True,
)

if selected_cfg is None:
    st.error(
        f"Chưa tìm thấy tệp `.keras` nào trong `{models_dir}`.\n\n"
        "Hãy tải tệp **`vgg19_scratch.keras`** (hoặc các tệp `*.keras` khác) từ Google Drive "
        "`HocMay_UngDung/models/` đặt vào thư mục `models/` rồi tải lại trang."
    )
    st.stop()


# ========================== TABS CHÍNH ==========================
tab_demo, tab_overview = st.tabs(["🔍 Chẩn đoán ảnh lá đậu", "📊 Kết quả & Biểu đồ nhóm"])

with tab_demo:
    if "quick_sample_path" not in st.session_state:
        st.session_state["quick_sample_path"] = None
    if "quick_sample_caption" not in st.session_state:
        st.session_state["quick_sample_caption"] = ""

    # Khu vực chọn đầu vào gọn gàng trong 1 hàng ngang (2 cột)
    col_up, col_quick = st.columns([1.05, 1.25], gap="large")

    with col_up:
        with st.container(border=True):
            st.markdown("**📤 Tải ảnh từ máy tính**")
            uploaded_file = st.file_uploader(
                "Chọn ảnh lá đậu (.jpg, .jpeg, .png — tự xoay EXIF)",
                type=["jpg", "jpeg", "png"],
                label_visibility="collapsed",
            )
            st.caption("Hỗ trợ `.jpg`, `.jpeg`, `.png` — tự động xoay đúng hướng EXIF & resize `224×224`.")

    with col_quick:
        with st.container(border=True):
            st.markdown("**⚡ Hoặc thử nhanh 3 ảnh mẫu (1 ảnh / lớp)**")
            quick_samples = get_quick_samples()
            if quick_samples:
                q_cols = st.columns(len(quick_samples), gap="small")
                for col, sample in zip(q_cols, quick_samples):
                    with col:
                        st.image(str(sample["path"]), use_container_width=True)
                        if st.button(
                            sample["short_vi"],
                            key=f"btn_{sample['class_name']}",
                            use_container_width=True,
                        ):
                            st.session_state["quick_sample_path"] = str(sample["path"])
                            st.session_state["quick_sample_caption"] = (
                                f"Ảnh mẫu: {sample['label_vi']}"
                            )
            else:
                st.info("Chưa có ảnh trong thư mục `demo_samples/`.")

    pil_image: Image.Image | None = None
    image_caption = ""

    if uploaded_file is not None:
        pil_image = ImageOps.exif_transpose(Image.open(uploaded_file))
        image_caption = f"Ảnh tải lên: {uploaded_file.name}"
    elif st.session_state["quick_sample_path"] is not None:
        pil_image = ImageOps.exif_transpose(Image.open(st.session_state["quick_sample_path"]))
        image_caption = st.session_state["quick_sample_caption"]

    if pil_image is not None:
        with st.spinner(f"Đang chẩn đoán với `{selected_cfg['filename']}`..."):
            model = load_trained_model(selected_cfg["path"])
            t0 = time.perf_counter()
            _, batch = preprocess_pil_image(pil_image, selected_cfg["key"], selected_cfg["mode"])

            gradcam_img = None
            gradcam_error = None
            if show_gradcam:
                try:
                    heatmap, probs, pred_idx = compute_gradcam_from_logits(model, batch)
                    gradcam_img = overlay_gradcam(pil_image, heatmap, alpha=gradcam_alpha)
                except Exception as exc:
                    probs = model.predict(batch, verbose=0)[0]
                    pred_idx = int(np.argmax(probs))
                    gradcam_error = str(exc)
            else:
                probs = model.predict(batch, verbose=0)[0]
                pred_idx = int(np.argmax(probs))
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

        pred_class = CLASS_NAMES[pred_idx]
        pred_label_vi = CLASS_LABELS_VI[pred_class]
        confidence = float(probs[pred_idx]) * 100.0

        col_vis, col_res = st.columns([1.25, 1.0], gap="large")

        with col_vis:
            with st.container(border=True):
                if show_gradcam and gradcam_img is not None:
                    c1, c2 = st.columns(2, gap="medium")
                    with c1:
                        st.markdown("**Ảnh gốc**")
                        st.image(pil_image, caption=image_caption, use_container_width=True)
                    with c2:
                        st.markdown("**Bản đồ nhiệt Grad-CAM**")
                        st.image(
                            gradcam_img,
                            caption="Vùng đỏ = vùng mô hình tập trung mạnh nhất",
                            use_container_width=True,
                        )
                else:
                    st.markdown("**Ảnh đầu vào**")
                    st.image(pil_image, caption=image_caption, use_container_width=True)
                    if gradcam_error:
                        st.warning(f"Không thể tạo Grad-CAM: {gradcam_error}")

        with col_res:
            card_cls = "result-healthy" if pred_class == "healthy" else "result-disease"
            status_icon = "✅" if pred_class == "healthy" else "⚠️"
            st.markdown(
                f"""
                <div class="result-card {card_cls}">
                    <div class="result-kicker">Kết quả chẩn đoán</div>
                    <div class="result-title">{status_icon} {pred_label_vi}</div>
                    <div class="result-meta">
                        Độ tin cậy: <b>{confidence:.2f}%</b> &nbsp;·&nbsp; Thời gian xử lý: <b>{elapsed_ms:.0f} ms</b>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if confidence < LOW_CONFIDENCE_THRESHOLD:
                st.warning(
                    f"Độ tin cậy dưới {LOW_CONFIDENCE_THRESHOLD:.0f}% — ảnh có thể mờ, thiếu sáng "
                    "hoặc không phải lá đậu. Nên chụp lại rõ hơn hoặc kiểm tra thêm."
                )

            with st.container(border=True):
                st.markdown("**Phân bố xác suất 3 lớp**")
                bar_colors = {
                    "angular_leaf_spot": "#d97706",
                    "bean_rust": "#dc2626",
                    "healthy": "#2e7d32",
                }
                for cls, p in zip(CLASS_NAMES, probs):
                    pct = float(p) * 100.0
                    is_top = cls == pred_class
                    weight = "700" if is_top else "400"
                    color = bar_colors.get(cls, "#2d6a4f")
                    st.markdown(
                        f"""
                        <div class="prob-row">
                            <div class="prob-header">
                                <span style="font-weight:{weight};">{CLASS_LABELS_VI[cls]}</span>
                                <span style="font-weight:{weight};">{pct:.2f}%</span>
                            </div>
                            <div class="prob-track">
                                <div class="prob-fill" style="width:{pct:.2f}%; background:{color};"></div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            st.markdown(
                f"""
                <div class="advice-box">
                    <b>💡 Gợi ý xử lý:</b><br/>{DISEASE_ADVICE_VI[pred_class]}
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.info("👆 Bấm chọn một trong **3 ảnh mẫu nhanh** hoặc **tải ảnh lá đậu từ máy tính** để xem kết quả chẩn đoán & Grad-CAM.")

with tab_overview:
    csv_files = sorted(OUTPUTS_DIR.glob("*.csv")) if OUTPUTS_DIR.exists() else []
    if csv_files:
        st.subheader("Bảng số liệu so sánh trên tập Test")
        for csv_path in csv_files:
            st.markdown(f"**`{csv_path.name}`**")
            st.dataframe(pd.read_csv(csv_path), hide_index=True, use_container_width=True)

    st.subheader("Biểu đồ & Hình ảnh tổng quan của nhóm (`outputs/`)")
    gallery = [
        ("eda_class_distribution.png", "Phân bố số lượng ảnh 3 lớp (EDA)"),
        ("augmentation_preview.png", "Minh họa 1 ảnh gốc & 8 ảnh Data Augmentation"),
        ("gradcam_scratch_vs_pretrained.png", "So sánh Grad-CAM: From Scratch vs. Pretrained + FT"),
        ("error_analysis_gradcam.png", "Phân tích các ca dự đoán sai bằng Grad-CAM"),
    ]
    existing = [(OUTPUTS_DIR / fn, cap) for fn, cap in gallery if (OUTPUTS_DIR / fn).exists()]
    if existing:
        for i in range(0, len(existing), 2):
            row_cols = st.columns(2, gap="medium")
            for col, (fpath, cap) in zip(row_cols, existing[i : i + 2]):
                with col:
                    with st.container(border=True):
                        st.image(str(fpath), caption=cap, use_container_width=True)
    else:
        st.info("Chưa có ảnh biểu đồ trong thư mục `outputs/`.")
