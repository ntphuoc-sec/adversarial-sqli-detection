"""Display measured aggregate-corpus baselines separately from the older demo."""
import json
from pathlib import Path

import streamlit as st


RESULTS = Path(__file__).resolve().parents[1]/"outputs/phase4"


def show_table_ii():
    st.subheader("Table II · So sánh mô hình trên 40.000 mẫu test")
    st.caption("Tập tái dựng có 24.000 mẫu benign và 16.000 mẫu SQLi. ANN, LSTM và TextCNN dùng "
               "ba seed 42, 43, 44. CLCNN và Double DQN dùng seed 42 từ giai đoạn 2–3.")
    try:
        data = json.loads((RESULTS/"comparison.json").read_text(encoding="utf-8"))
        st.table([{"Mô hình": r["model"], "Accuracy": f'{r["accuracy"]:.3%}',
                   "Precision": f'{r["precision"]:.3%}', "Recall": f'{r["recall"]:.3%}',
                   "F1 nhóm": f'{r["f1"]:.3%}', "F1 bài báo": f'{r["paper"]["f1"]:.3%}',
                   "Chênh lệch (điểm %)": f'{r["delta_f1_pp"]:+.3f}'} for r in data["summary"]])
        st.caption("Số liệu nhóm là trung bình các lần chạy. CLCNN dùng λ = 0,3 trước hiệu chỉnh BatchNorm. "
                   "Dữ liệu và cấu hình khác bài báo nên không thể dùng bảng này để kết luận vượt tác giả.")
        selection = st.selectbox("Xem chi tiết từng seed", ("ANN", "LSTM", "TextCNN"))
        rows = [r for r in data["runs"] if r["model"] == selection]
        st.table([{"Seed": r["seed"], "Epoch đã chọn": r["epoch"], "F1": f'{r["f1"]:.3%}',
                   "Báo nhầm": r["fp"], "Bỏ sót": r["fn"]} for r in rows])
        st.image(str(RESULTS/"validation.png"))
        with st.expander("Ma trận nhầm lẫn của từng lần chạy"):
            st.image(str(RESULTS/"confusion.png"))
        st.download_button("Tải chỉ số từng lần chạy", (RESULTS/"runs.csv").read_bytes(),
                           file_name="table_ii_runs.csv", mime="text/csv")
    except (OSError, ValueError, TypeError, KeyError):
        st.warning("Chưa có đủ kết quả giai đoạn 4. Các tab khác vẫn sử dụng được.")
