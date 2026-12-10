"""CSS tùy chỉnh tối giản theo bảng màu #2B7457, #FFFFFF và #4C956C."""

from config import BACKGROUND_COLOR, PRIMARY_COLOR, SECONDARY_COLOR


def get_custom_css() -> str:
    """Trả về khối CSS để áp dụng bảng màu chủ đạo cho giao diện Streamlit."""
    return f"""
<style>
    /* Nền tổng thể trắng sạch */
    .stApp {{
        background-color: {BACKGROUND_COLOR};
        color: #1B2A22;
    }}

    .block-container {{
        max-width: 1080px;
        padding-top: 2rem;
        padding-bottom: 2.5rem;
    }}

    /* Header chính */
    .app-header {{
        background-color: {PRIMARY_COLOR};
        color: {BACKGROUND_COLOR};
        padding: 1.35rem 1.75rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
    }}
    .app-header h1 {{
        margin: 0;
        font-size: 1.65rem;
        font-weight: 700;
        color: {BACKGROUND_COLOR};
        line-height: 1.3;
    }}
    .app-header p {{
        margin: 0.4rem 0 0 0;
        font-size: 0.95rem;
        color: {BACKGROUND_COLOR};
        opacity: 0.92;
    }}

    /* Tiêu đề từng khu vực */
    .section-title {{
        color: {PRIMARY_COLOR};
        font-size: 1.05rem;
        font-weight: 700;
        margin: 0.5rem 0 0.75rem 0;
        padding-left: 0.6rem;
        border-left: 4px solid {SECONDARY_COLOR};
    }}

    /* Tùy chỉnh nút bấm (chọn model & nút Phân loại) */
    div.stButton > button[kind="primary"] {{
        background-color: {PRIMARY_COLOR};
        color: {BACKGROUND_COLOR};
        border: 1.5px solid {PRIMARY_COLOR};
        border-radius: 10px;
        font-weight: 600;
        padding: 0.65rem 1rem;
        transition: all 0.15s ease;
    }}
    div.stButton > button[kind="primary"]:hover {{
        background-color: {SECONDARY_COLOR};
        border-color: {SECONDARY_COLOR};
        color: {BACKGROUND_COLOR};
    }}
    div.stButton > button[kind="secondary"] {{
        background-color: {BACKGROUND_COLOR};
        color: {PRIMARY_COLOR};
        border: 1.5px solid {SECONDARY_COLOR};
        border-radius: 10px;
        font-weight: 600;
        padding: 0.65rem 1rem;
        transition: all 0.15s ease;
    }}
    div.stButton > button[kind="secondary"]:hover {{
        background-color: {SECONDARY_COLOR};
        color: {BACKGROUND_COLOR};
        border-color: {SECONDARY_COLOR};
    }}
    div.stButton > button:disabled {{
        background-color: #E8F0EC;
        color: #7D9A8B;
        border-color: #C9DDD2;
    }}

    /* Thanh thông tin model đang chọn */
    .model-info-bar {{
        background-color: {BACKGROUND_COLOR};
        border: 1px solid {SECONDARY_COLOR};
        border-radius: 10px;
        padding: 0.75rem 1rem;
        margin-top: 0.5rem;
        margin-bottom: 1.25rem;
        font-size: 0.92rem;
        color: #1B2A22;
    }}
    .model-badge {{
        display: inline-block;
        background-color: {SECONDARY_COLOR};
        color: {BACKGROUND_COLOR};
        font-weight: 600;
        font-size: 0.8rem;
        padding: 0.15rem 0.6rem;
        border-radius: 999px;
        margin-right: 0.5rem;
    }}

    /* Khung chờ kết quả */
    .empty-result-box {{
        background-color: {BACKGROUND_COLOR};
        border: 1.5px dashed {SECONDARY_COLOR};
        border-radius: 12px;
        padding: 2.25rem 1.5rem;
        text-align: center;
        color: {PRIMARY_COLOR};
        font-size: 0.98rem;
    }}

    /* Thẻ kết quả chính */
    .result-hero {{
        background-color: {PRIMARY_COLOR};
        color: {BACKGROUND_COLOR};
        border-radius: 12px;
        padding: 1.25rem 1.4rem;
        margin-bottom: 1rem;
    }}
    .result-hero-label {{
        font-size: 0.82rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        opacity: 0.88;
        margin-bottom: 0.25rem;
    }}
    .result-hero-title {{
        font-size: 1.45rem;
        font-weight: 700;
        margin: 0 0 0.65rem 0;
        color: {BACKGROUND_COLOR};
    }}
    .result-meta-row {{
        display: flex;
        flex-wrap: wrap;
        gap: 0.6rem;
        font-size: 0.88rem;
    }}
    .result-pill {{
        background-color: {SECONDARY_COLOR};
        color: {BACKGROUND_COLOR};
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        font-weight: 600;
    }}

    /* Bảng xác suất 7 lớp */
    .prob-card {{
        background-color: {BACKGROUND_COLOR};
        border: 1px solid {SECONDARY_COLOR};
        border-radius: 12px;
        padding: 1rem 1.2rem;
    }}
    .prob-card-title {{
        color: {PRIMARY_COLOR};
        font-weight: 700;
        font-size: 0.95rem;
        margin-bottom: 0.8rem;
    }}
    .prob-item {{
        margin-bottom: 0.65rem;
    }}
    .prob-item:last-child {{
        margin-bottom: 0;
    }}
    .prob-row-header {{
        display: flex;
        justify-content: space-between;
        font-size: 0.88rem;
        margin-bottom: 0.22rem;
        color: #1B2A22;
    }}
    .prob-row-header.is-top {{
        font-weight: 700;
        color: {PRIMARY_COLOR};
    }}
    .prob-track {{
        width: 100%;
        height: 9px;
        background-color: #EDF4F0;
        border-radius: 999px;
        overflow: hidden;
    }}
    .prob-fill-top {{
        height: 100%;
        background-color: {PRIMARY_COLOR};
        border-radius: 999px;
    }}
    .prob-fill-other {{
        height: 100%;
        background-color: {SECONDARY_COLOR};
        border-radius: 999px;
    }}

    /* Tùy chỉnh nhẹ file uploader */
    [data-testid="stFileUploader"] section {{
        border: 1.5px dashed {SECONDARY_COLOR};
        background-color: {BACKGROUND_COLOR};
        border-radius: 10px;
    }}

    /* Giới hạn kích thước ảnh xem trước tối đa 60% chiều rộng cột */
    [data-testid="stImage"] img {{
        max-width: 60% !important;
        height: auto;
        margin: 0 auto;
        display: block;
        border-radius: 10px;
    }}
    [data-testid="stImageCaption"] {{
        text-align: center;
    }}
</style>
"""
