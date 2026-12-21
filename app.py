"""Web Demo Streamlit — Phân loại bệnh trên lá cây đậu (iBean Dataset).

Tính năng:
- Mặc định chọn mô hình From Scratch tốt nhất: VGG19-BN (`vgg19_scratch.keras`),
  đồng thời cho phép tùy chọn bất kỳ mô hình `.keras` nào của nhóm trong thư mục `models/`.
- Hỗ trợ tải ảnh từ máy tính (tự động xoay EXIF) hoặc bấm chọn nhanh 3 ảnh mẫu (1 ảnh/lớp).
- Tiền xử lý ảnh khớp 100% với `member_notebooks/00_common_pipeline.ipynb`
  (224x224 bilinear, `/255.0` cho bản Scratch và `preprocess_input` riêng cho từng bản Pretrained).
- Hiển thị song song Ảnh gốc + Bản đồ nhiệt Grad-CAM (đạo hàm theo tầng `logits`),
  tên bệnh, độ tin cậy, phân bố xác suất 3 lớp và gợi ý xử lý.

Chạy cục bộ:
    streamlit run app.py
"""

from __future__ import annotations

import json
import os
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
LOW_CONFIDENCE_THRESHOLD = 70.0  # Ngưỡng cảnh báo độ tin cậy thấp (%)

DEFAULT_CLASS_NAMES = ["angular_leaf_spot", "bean_rust", "healthy"]
DEFAULT_CLASS_LABELS_VI = {
    "angular_leaf_spot": "Bệnh đốm góc lá (Angular Leaf Spot)",
    "bean_rust": "Bệnh gỉ sắt (Bean Rust)",
    "healthy": "Lá khỏe mạnh (Healthy)",
}
DISEASE_ADVICE_VI = {
    "angular_leaf_spot": (
        "Phát hiện dấu hiệu bệnh đốm góc lá (do nấm Pseudocercospora griseola). "
        "Nên tỉa bỏ sớm lá nhiễm nặng, tránh tưới phun lên tán lá vào chiều tối và luân canh cây trồng."
    ),
    "bean_rust": (
        "Phát hiện dấu hiệu bệnh gỉ sắt (do nấm Uromyces appendiculatus). "
        "Nên cách ly/thu gom lá có ổ bào tử màu nâu gỉ, tăng thông thoáng tán cây và theo dõi các cây lân cận."
    ),
    "healthy": (
        "Lá đậu có màu xanh đồng đều, chưa ghi nhận dấu hiệu bệnh lý. "
        "Tiếp tục duy trì chế độ tưới tiêu, dinh dưỡng và kiểm tra định kỳ."
    ),
}

# Thứ tự ưu tiên hiển thị mô hình (mặc định đặt VGG19-BN From Scratch lên đầu theo yêu cầu nhóm)
MODEL_CATALOG: list[dict[str, str]] = [
    {"filename": "vgg19_scratch.keras", "key": "vgg19", "mode": "scratch", "label": "VGG19-BN — From Scratch (Mặc định)"},
    {"filename": "vgg19_pretrained_ft.keras", "key": "vgg19", "mode": "pretrained", "label": "VGG19 — Pretrained + Fine-tuning 30%"},
    {"filename": "vgg19_pretrained_fe.keras", "key": "vgg19", "mode": "pretrained", "label": "VGG19 — Pretrained (Feature Extraction)"},
    {"filename": "vgg19_noaug_ft.keras", "key": "vgg19", "mode": "noaug", "label": "VGG19 — Pretrained + FT (No-Aug Ablation)"},
    {"filename": "resnet50_scratch.keras", "key": "resnet50", "mode": "scratch", "label": "ResNet50 — From Scratch"},
    {"filename": "resnet50_pretrained_ft.keras", "key": "resnet50", "mode": "pretrained", "label": "ResNet50 — Pretrained + Fine-tuning 30%"},
    {"filename": "resnet50_pretrained_fe.keras", "key": "resnet50", "mode": "pretrained", "label": "ResNet50 — Pretrained (Feature Extraction)"},
    {"filename": "resnet50_noaug_ft.keras", "key": "resnet50", "mode": "noaug", "label": "ResNet50 — Pretrained + FT (No-Aug Ablation)"},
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
)


# ========================== HÀM TIỆN ÍCH ==========================
def load_label_config() -> tuple[list[str], dict[str, str]]:
    """Đọc ánh xạ nhãn cứng từ outputs/label_mapping.json để khớp 100% pipeline chung."""
    if LABEL_MAPPING_PATH.exists():
        data = json.loads(LABEL_MAPPING_PATH.read_text(encoding="utf-8"))
        class_names = data.get("class_names", DEFAULT_CLASS_NAMES)
        labels_vi = data.get("class_labels_vi", DEFAULT_CLASS_LABELS_VI)
        return class_names, labels_vi
    return DEFAULT_CLASS_NAMES, DEFAULT_CLASS_LABELS_VI


CLASS_NAMES, CLASS_LABELS_VI = load_label_config()


def resolve_default_models_dir() -> Path:
    """Tự động dò thư mục chứa file .keras (ưu tiên biến môi trường -> models/ cục bộ -> Colab Drive)."""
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
    """Khớp chính xác 100% với hàm get_preprocess_fn() trong 00_common_pipeline.ipynb."""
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
    """
    Tiền xử lý ảnh đầu vào khớp 00_common_pipeline.ipynb:
    - Chuyển RGB, resize 224x224 bằng nội suy bilinear
    - Áp dụng `/255.0` (scratch) hoặc `preprocess_input` tương ứng (pretrained/noaug)
    Trả về: (raw_rgb_224 [224,224,3] uint8, batch_preprocessed [1,224,224,3] float32).
    """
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
    """
    Tính bản đồ nhiệt Grad-CAM lấy đạo hàm theo lớp 'logits' (trước Softmax),
    khớp hoàn toàn kiến trúc nested backbone của nhóm trong 07_gradcam_demo.ipynb.
    """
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
    """Phủ bản đồ nhiệt Grad-CAM (colormap jet) lên ảnh gốc mà không cần OpenCV."""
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
    """Lấy 3 ảnh mẫu nhanh (1 ảnh/lớp) từ demo_samples/ hoặc fallback sang datasets/test/."""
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
                    "label_vi": CLASS_LABELS_VI[cls],
                    "path": p,
                }
            )
    return samples


def list_available_models(models_dir: Path) -> list[dict[str, str]]:
    """Liệt kê các mô hình .keras đang có trong models_dir theo thứ tự ưu tiên."""
    available = []
    for item in MODEL_CATALOG:
        full_path = models_dir / item["filename"]
        if full_path.exists():
            size_mb = full_path.stat().st_size / (1024 * 1024)
            entry = dict(item)
            entry["path"] = str(full_path)
            entry["display"] = f"{item['label']} ({size_mb:.1f} MB)"
            available.append(entry)
    return available


# ========================== GIAO DIỆN STREAMLIT ==========================
st.title("🌿 Web Demo Chẩn đoán Bệnh trên Lá Cây Đậu (iBean)")
st.caption(
    "Đồ án Học máy và Ứng dụng — So sánh 4 kiến trúc CNN (**VGG19-BN, ResNet50, MobileNetV2, DenseNet121**) "
    "giữa **From Scratch** và **Pretrained + Fine-tuning 30%**, kèm giải thích trực quan bằng **Grad-CAM (`logits`)**."
)

# --- Sidebar: cấu hình đường dẫn & chọn mô hình ---
with st.sidebar:
    st.header("⚙️ Cấu hình mô hình")
    default_dir_str = str(resolve_default_models_dir())
    models_dir_input = st.text_input(
        "Thư mục chứa file `.keras`",
        value=default_dir_str,
        help="Đặt các file *.keras tải từ Google Drive HocMay_UngDung/models vào thư mục này.",
    )
    models_dir = Path(models_dir_input)
    available_models = list_available_models(models_dir)

    if available_models:
        model_options = {m["filename"]: m for m in available_models}
        selected_filename = st.selectbox(
            "Chọn mô hình dự đoán",
            options=list(model_options.keys()),
            index=0,  # Mặc định: vgg19_scratch.keras (nếu có)
            format_func=lambda fn: model_options[fn]["display"],
        )
        selected_cfg = model_options[selected_filename]
    else:
        selected_cfg = None

    show_gradcam = st.checkbox("Hiển thị bản đồ nhiệt Grad-CAM (logits)", value=True)
    gradcam_alpha = st.slider("Độ đậm lớp phủ Grad-CAM", min_value=0.20, max_value=0.70, value=0.42, step=0.02)

    st.divider()
    st.markdown(
        "**Quy ước tiền xử lý (`00_common_pipeline.ipynb`):**\n"
        "- Ảnh RGB `224 × 224` (nội suy `bilinear`)\n"
        "- Bản **From Scratch**: chia `/ 255.0`\n"
        "- Bản **Pretrained / No-Aug**: `preprocess_input` riêng từng kiến trúc\n"
        "- Thứ tự nhãn cứng: `0: angular_leaf_spot`, `1: bean_rust`, `2: healthy`"
    )

if selected_cfg is None:
    st.error(
        f"Chưa tìm thấy tệp mô hình `.keras` nào trong `{models_dir}`.\n\n"
        "Hãy tải ít nhất tệp mặc định **`vgg19_scratch.keras`** (hoặc các tệp `*.keras` khác) "
        "từ Google Drive chung `HocMay_UngDung/models/` đặt vào thư mục `models/` rồi tải lại trang."
    )
    st.stop()

# --- Tabs chính ---
tab_demo, tab_overview = st.tabs(["🔍 Chẩn đoán & Grad-CAM", "📊 Hình ảnh tổng quan trong repo"])

with tab_demo:
    # Khởi tạo state cho 3 ảnh mẫu nhanh
    if "quick_sample_path" not in st.session_state:
        st.session_state["quick_sample_path"] = None
    if "quick_sample_caption" not in st.session_state:
        st.session_state["quick_sample_caption"] = ""

    st.subheader("1. Chọn nhanh 3 ảnh mẫu (1 ảnh / lớp)")
    quick_samples = get_quick_samples()
    if quick_samples:
        cols_q = st.columns(len(quick_samples))
        for col, sample in zip(cols_q, quick_samples):
            with col:
                st.image(str(sample["path"]), width="stretch")
                if st.button(
                    f"Thử mẫu: {sample['label_vi']}",
                    key=f"btn_{sample['class_name']}",
                    use_container_width=True,
                ):
                    st.session_state["quick_sample_path"] = str(sample["path"])
                    st.session_state["quick_sample_caption"] = (
                        f"Ảnh mẫu nhanh — {sample['label_vi']} ({Path(sample['path']).name})"
                    )
    else:
        st.info("Chưa có ảnh trong thư mục `demo_samples/`. Bạn vẫn có thể tải ảnh trực tiếp bên dưới.")

    st.subheader("2. Hoặc tải ảnh lá đậu từ máy tính")
    uploaded_file = st.file_uploader(
        "Chọn ảnh định dạng .jpg, .jpeg hoặc .png (tự động xoay đúng hướng EXIF)",
        type=["jpg", "jpeg", "png"],
    )

    pil_image: Image.Image | None = None
    image_caption = ""

    if uploaded_file is not None:
        pil_image = ImageOps.exif_transpose(Image.open(uploaded_file))
        image_caption = f"Ảnh tải lên: {uploaded_file.name}"
    elif st.session_state["quick_sample_path"] is not None:
        pil_image = ImageOps.exif_transpose(Image.open(st.session_state["quick_sample_path"]))
        image_caption = st.session_state["quick_sample_caption"]

    if pil_image is not None:
        st.divider()
        st.subheader(f"3. Kết quả chẩn đoán — {selected_cfg['label']}")

        with st.spinner(f"Đang suy luận & tính Grad-CAM với `{selected_cfg['filename']}`..."):
            model = load_trained_model(selected_cfg["path"])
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

        pred_class = CLASS_NAMES[pred_idx]
        pred_label_vi = CLASS_LABELS_VI[pred_class]
        confidence = float(probs[pred_idx]) * 100.0

        col_vis, col_info = st.columns([1.2, 1.0], gap="large")

        with col_vis:
            if show_gradcam and gradcam_img is not None:
                c_orig, c_cam = st.columns(2)
                with c_orig:
                    st.image(pil_image, caption=image_caption, width="stretch")
                with c_cam:
                    st.image(
                        gradcam_img,
                        caption="Bản đồ nhiệt Grad-CAM (vùng đỏ = vùng mô hình tập trung mạnh nhất)",
                        width="stretch",
                    )
            else:
                st.image(pil_image, caption=image_caption, width="stretch")
                if gradcam_error:
                    st.warning(f"Không thể tạo Grad-CAM cho mô hình này: {gradcam_error}")

        with col_info:
            if pred_class == "healthy":
                st.success(f"### ✅ {pred_label_vi}\nĐộ tin cậy: **{confidence:.2f}%**")
            else:
                st.error(f"### ⚠️ {pred_label_vi}\nĐộ tin cậy: **{confidence:.2f}%**")

            if confidence < LOW_CONFIDENCE_THRESHOLD:
                st.warning(
                    f"Độ tin cậy thấp hơn ngưỡng {LOW_CONFIDENCE_THRESHOLD:.0f}%. "
                    "Ảnh có thể bị mờ, thiếu sáng, nhiễu nền hoặc không phải lá cây đậu — "
                    "nên chụp lại gần lá hơn hoặc kiểm tra chéo với chuyên gia."
                )

            st.markdown("#### Phân bố xác suất 3 lớp")
            prob_rows = [
                {
                    "Lớp (key)": cls,
                    "Tên bệnh": CLASS_LABELS_VI[cls],
                    "Xác suất (%)": round(float(p) * 100.0, 2),
                }
                for cls, p in zip(CLASS_NAMES, probs)
            ]
            prob_df = pd.DataFrame(prob_rows)
            st.bar_chart(prob_df.set_index("Tên bệnh")[["Xác suất (%)"]])
            st.dataframe(prob_df, hide_index=True, use_container_width=True)

            st.markdown("#### Gợi ý xử lý")
            st.info(DISEASE_ADVICE_VI[pred_class])
    else:
        st.info("Hãy bấm chọn một trong **3 ảnh mẫu nhanh** ở trên hoặc **tải ảnh lá đậu từ máy tính** để bắt đầu chẩn đoán.")

with tab_overview:
    st.subheader("Kết quả trực quan đã lưu trong thư mục `outputs/`")
    gallery = [
        ("eda_class_distribution.png", "Phân bố số lượng ảnh 3 lớp (EDA)"),
        ("augmentation_preview.png", "Minh họa 1 ảnh gốc & 8 ảnh Data Augmentation"),
        ("gradcam_scratch_vs_pretrained.png", "So sánh Grad-CAM: From Scratch vs. Pretrained + FT"),
        ("error_analysis_gradcam.png", "Phân tích các ca dự đoán sai bằng Grad-CAM"),
    ]
    shown_any = False
    for fname, caption in gallery:
        fpath = OUTPUTS_DIR / fname
        if fpath.exists():
            st.image(str(fpath), caption=caption, width="stretch")
            shown_any = True
    if not shown_any:
        st.info("Chưa có ảnh biểu đồ trong `outputs/`.")
