"""Local Streamlit form for the character CNN classifier."""

from pathlib import Path
import pickle

import streamlit as st

from src.models.predict_cnn import CNNPredictor


CHECKPOINT = Path(__file__).resolve().parents[1] / "results" / "cnn" / "best.pt"


@st.cache_resource
def load_predictor(path: Path, version: tuple[int, int]) -> CNNPredictor:
    return CNNPredictor(path)


st.set_page_config(page_title="Phát hiện SQL Injection", page_icon=None)
st.title("Phát hiện SQL Injection")
st.caption("Mô hình Character-Level CNN")

try:
    checkpoint_info = CHECKPOINT.stat()
except FileNotFoundError:
    st.warning("Chưa có checkpoint CNN. Chạy `python -m src.models.train_cnn` để tạo mô hình.")
    st.stop()

with st.form("classify"):
    payload = st.text_area("Giá trị tham số HTTP", placeholder="Ví dụ: laptop")
    submitted = st.form_submit_button("Phân loại", type="primary")

if submitted:
    if not payload.strip():
        st.warning("Hãy nhập một giá trị trước khi phân loại.")
    else:
        version = (checkpoint_info.st_mtime_ns, checkpoint_info.st_size)
        try:
            model = load_predictor(CHECKPOINT, version)
        except (OSError, EOFError, RuntimeError, pickle.UnpicklingError, KeyError, ValueError):
            st.error("Không đọc được checkpoint CNN. Hãy tạo lại mô hình bằng script huấn luyện.")
            st.stop()
        result = model.predict(payload)
        label_column, score_column = st.columns(2)
        label_column.metric("Nhãn dự đoán", "SQLi" if result["label"] else "Benign")
        score_column.metric("Confidence SQLi", f'{result["sqli_confidence"]:.2%}')
        st.caption("Confidence là điểm softmax của lớp SQLi.")
