"""Ứng dụng Streamlit phân loại bệnh trên lá cây (PlantVillage - 7 lớp)."""

import html

import streamlit as st
from PIL import Image, UnidentifiedImageError

from config import MODEL_ORDER, MODEL_REGISTRY, ROOT_DIR, resolve_weights_path
from inference import load_label_mapping, predict_image
from models_loader import load_trained_model
from ui_styles import get_custom_css


st.set_page_config(
    page_title="Phân loại bệnh lá cây – PlantVillage",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_data
def get_labels():
    """Đọc và cache bảng nhãn từ label_mapping.json."""
    return load_label_mapping()


@st.cache_resource(max_entries=2, show_spinner=False)
def get_cached_model(model_key: str, num_classes: int):
    """Nạp và cache tối đa 2 mô hình trong RAM để tối ưu bộ nhớ."""
    return load_trained_model(model_key, num_classes=num_classes)


def init_session_state() -> None:
    """Khởi tạo các biến trạng thái phiên làm việc."""
    if "selected_model" not in st.session_state:
        st.session_state["selected_model"] = MODEL_ORDER[0]
    if "uploaded_file_sig" not in st.session_state:
        st.session_state["uploaded_file_sig"] = None
    if "classification_result" not in st.session_state:
        st.session_state["classification_result"] = None


def _render_html(raw_html: str) -> None:
    """Hiển thị HTML gọn trên 1 dòng để Markdown không hiểu nhầm thành code block."""
    compact = " ".join(line.strip() for line in raw_html.splitlines() if line.strip())
    st.markdown(compact, unsafe_allow_html=True)


def render_model_selector() -> None:
    """Hiển thị 4 nút để người dùng click chọn 1 trong 4 mô hình."""
    st.markdown('<div class="section-title">1. Chọn mô hình phân loại</div>', unsafe_allow_html=True)
    cols = st.columns(len(MODEL_ORDER))
    current_key = st.session_state["selected_model"]

    for col, model_key in zip(cols, MODEL_ORDER):
        meta = MODEL_REGISTRY[model_key]
        is_selected = model_key == current_key
        btn_type = "primary" if is_selected else "secondary"
        label = f"✓ {meta['name']}" if is_selected else meta["name"]

        with col:
            if st.button(label, key=f"select_{model_key}", type=btn_type, width="stretch"):
                if model_key != current_key:
                    st.session_state["selected_model"] = model_key
                    # Xóa kết quả cũ khi đổi model, chờ người dùng nhấn nút Phân loại
                    st.session_state["classification_result"] = None
                    st.rerun()

    active_key = st.session_state["selected_model"]
    active_meta = MODEL_REGISTRY[active_key]
    weights_path = resolve_weights_path(active_key)
    if weights_path.exists():
        size_mb = weights_path.stat().st_size / (1024**2)
        _render_html(
            f"""
            <div class="model-info-bar">
                <span class="model-badge">{html.escape(active_meta['name'])}</span>
                <strong>{html.escape(active_meta['subtitle'])}</strong> · {size_mb:.1f} MB —
                {html.escape(active_meta['description'])}
            </div>
            """
        )
    else:
        fallback_list = " hoặc ".join(
            f"`{p.relative_to(ROOT_DIR)}`"
            for p in [active_meta["weights_path"], *active_meta.get("fallback_weights_paths", [])]
        )
        st.warning(
            f"Chưa tìm thấy file trọng số cho **{active_meta['name']}**. "
            f"Vui lòng đặt file `.pth` vào {fallback_list}."
        )


def render_results(result: dict) -> None:
    """Hiển thị thẻ kết quả chính và phân bố xác suất của 7 lớp."""
    top = result["top_prediction"]
    status_text = "Khỏe mạnh" if top["is_healthy"] else f"Bệnh: {top['condition']}"

    _render_html(
        f"""
        <div class="result-hero">
            <div class="result-hero-label">Kết quả dự đoán</div>
            <div class="result-hero-title">{html.escape(top['display_name'])}</div>
            <div class="result-meta-row">
                <span class="result-pill">Độ tin cậy: {top['confidence_pct']:.2f}%</span>
                <span class="result-pill">Loài cây: {html.escape(top['plant'])}</span>
                <span class="result-pill">{html.escape(status_text)}</span>
                <span class="result-pill">Model: {html.escape(result['model_name'])} · {result['inference_ms']:.1f} ms</span>
            </div>
        </div>
        """
    )

    items_html = []
    for idx, item in enumerate(result["all_predictions"]):
        is_top = idx == 0
        header_cls = "prob-row-header is-top" if is_top else "prob-row-header"
        fill_cls = "prob-fill-top" if is_top else "prob-fill-other"
        width_pct = max(0.0, min(100.0, item["confidence_pct"]))
        items_html.append(
            f'<div class="prob-item">'
            f'<div class="{header_cls}">'
            f'<span>{html.escape(item["display_name"])}</span>'
            f'<span>{item["confidence_pct"]:.2f}%</span>'
            f'</div>'
            f'<div class="prob-track">'
            f'<div class="{fill_cls}" style="width: {width_pct:.2f}%;"></div>'
            f'</div>'
            f'</div>'
        )

    _render_html(
        f"""
        <div class="prob-card">
            <div class="prob-card-title">Xác suất theo từng lớp (7 lớp)</div>
            {''.join(items_html)}
        </div>
        """
    )


def main() -> None:
    """Hàm chạy chính của ứng dụng Streamlit."""
    st.markdown(get_custom_css(), unsafe_allow_html=True)
    init_session_state()

    label_mapping = get_labels()

    _render_html(
        """
        <div class="app-header">
            <h1>🌿 Phân loại bệnh trên lá cây</h1>
            <p>Tập dữ liệu PlantVillage rút gọn (4 loài cây: Apple, Corn, Grape, Strawberry - 7 lớp)</p>
        </div>
        """
    )

    render_model_selector()

    left_col, right_col = st.columns([1, 1.2], gap="large")
    loaded_image: Image.Image | None = None

    with left_col:
        st.markdown('<div class="section-title">2. Tải ảnh lá cây lên</div>', unsafe_allow_html=True)
        uploaded_file = st.file_uploader(
            "Chọn ảnh định dạng JPG, JPEG hoặc PNG",
            type=["jpg", "jpeg", "png"],
            help="Hỗ trợ ảnh lá cây RGB; ảnh sẽ được tự động đưa về kích thước 224×224 khi phân loại.",
        )

        current_sig = (uploaded_file.name, uploaded_file.size) if uploaded_file is not None else None
        if current_sig != st.session_state["uploaded_file_sig"]:
            st.session_state["uploaded_file_sig"] = current_sig
            st.session_state["classification_result"] = None

        if uploaded_file is not None:
            try:
                loaded_image = Image.open(uploaded_file)
                st.image(
                    loaded_image,
                    caption=f"{uploaded_file.name} ({loaded_image.width}×{loaded_image.height} px)",
                    width="stretch",
                )
            except UnidentifiedImageError:
                st.error("File tải lên không phải ảnh hợp lệ. Vui lòng chọn ảnh khác.")
                loaded_image = None

        selected_key = st.session_state["selected_model"]
        weights_ready = resolve_weights_path(selected_key).exists()
        classify_clicked = st.button(
            "Phân loại",
            type="primary",
            width="stretch",
            disabled=(loaded_image is None or not weights_ready),
        )

        if classify_clicked and loaded_image is not None:
            model_key = st.session_state["selected_model"]
            model_name = MODEL_REGISTRY[model_key]["name"]
            with st.spinner(f"Đang nạp {model_name} và phân loại ảnh..."):
                model, device = get_cached_model(model_key, label_mapping["num_classes"])
                result = predict_image(model, device, loaded_image, label_mapping)
                result["model_name"] = model_name
                st.session_state["classification_result"] = result

    with right_col:
        st.markdown('<div class="section-title">3. Kết quả phân loại</div>', unsafe_allow_html=True)
        result = st.session_state["classification_result"]
        if result is not None:
            render_results(result)
        elif loaded_image is not None:
            active_name = html.escape(MODEL_REGISTRY[st.session_state["selected_model"]]["name"])
            _render_html(
                f"""
                <div class="empty-result-box">
                    Ảnh đã sẵn sàng. Nhấn nút <strong>Phân loại</strong> bên trái để chạy mô hình
                    <strong>{active_name}</strong>.
                </div>
                """
            )
        else:
            _render_html(
                """
                <div class="empty-result-box">
                    Vui lòng tải lên một ảnh lá cây ở cột bên trái, chọn mô hình mong muốn rồi nhấn
                    <strong>Phân loại</strong>.
                </div>
                """
            )


if __name__ == "__main__":
    main()
