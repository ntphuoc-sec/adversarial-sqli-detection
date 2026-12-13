"""Separate panel for the aggregate-corpus model. Never replace the legacy CNN."""
import json
import pickle
from pathlib import Path

import streamlit as st

from src.models.train_paper import digest
from src.rl.phase3_predict import HybridPredictor


ROOT = Path(__file__).resolve().parents[1]
CNN = ROOT/"outputs/phase12/aggregate/lambda_0.3.pt"
RUN = ROOT/"outputs/phase3"
AGENT = RUN/"best.pt"


@st.cache_resource
def load_hybrid(fingerprints):
    return HybridPredictor(CNN, AGENT)


def show_phase3():
    st.subheader("CLCNN + Double DQN")
    st.caption("Thí nghiệm riêng · Tập tổng hợp 200.000 mẫu · λ = 0,3 · CNN trước hiệu chỉnh BatchNorm")
    try:
        metrics = json.loads((RUN/"metrics.json").read_text())
        checks = json.loads((RUN/"checks.json").read_text())
        hashes = (digest(CNN), digest(AGENT))
        if hashes[1] != metrics["policy_sha256"]:
            st.warning("Policy đã thay đổi từ lần đánh giá. Cần kiểm tra lại trước khi trình diễn.")
            return
        model = load_hybrid(hashes)
        with st.form("phase3_classify"):
            text = st.text_area("Văn bản cần phân loại bằng Double DQN", key="ddqn_text",
                                placeholder="Ví dụ: laptop")
            submit = st.form_submit_button("Chạy CLCNN + Double DQN", type="primary")
        if submit:
            st.session_state.pop("ddqn_result", None)
            if text.strip():
                st.session_state.ddqn_result = (hashes, model.predict(text), len(text))
            else:
                st.warning("Hãy nhập một giá trị để chạy mô hình.")
        result = st.session_state.get("ddqn_result")
        if result and result[0] == hashes:
            _, prediction, length = result
            if length > 200:
                st.warning("CNN chỉ đọc 200 ký tự đầu.")
            label = "SQLi" if prediction["label"] else "Benign"
            st.write(f"**{label}** · Điểm SQLi {prediction['before']:.2%} → "
                     f"{prediction['score']:.2%} · {prediction['elapsed_ms']:.2f} ms")
            if prediction["steps"]:
                st.write("Thao tác RL · " + " → ".join(s["action"] for s in prediction["steps"]))
            else:
                st.caption("Điểm ngoài vùng 40–60%, CNN quyết định trực tiếp.")
        test = metrics["test"]
        st.markdown(f"**Kết quả trên {test['total']:,} mẫu test**")
        rows = [("CNN", test["cnn"]), ("CNN + hai phép chuẩn hóa", test["fixed"]),
                ("CNN + gộp khoảng trắng", checks["pool_only"]), ("CNN + Double DQN", test["ddqn"])]
        st.table([{"Phương pháp": k, "F1": f'{m["f1"]:.3%}', "Recall": f'{m["recall"]:.3%}',
                   "Báo nhầm": m["fp"], "Bỏ sót": m["fn"]} for k, m in rows])
        st.caption(f'{test["gated"]:,} mẫu vào vùng RL, gồm {test["gated_sqli"]} mẫu SQLi. '
                   f'Agent xử lý khác skip trên {checks["changed"]} mẫu. '
                   f'Có {checks["differing_labels"]} nhãn khác luật chỉ gộp khoảng trắng.')
        chart = RUN/"training.png"
        if chart.is_file():
            st.image(str(chart))
    except (OSError, KeyError, ValueError, RuntimeError, TypeError, EOFError, pickle.UnpicklingError):
        st.warning("Không nạp được bộ tệp giai đoạn 3. Các tab còn lại vẫn sử dụng được.")
