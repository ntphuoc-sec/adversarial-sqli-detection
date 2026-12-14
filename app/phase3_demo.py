"""Main classifier for the reconstructed corpus."""
import json
import pickle
from pathlib import Path

import streamlit as st

from src.models.train_paper import digest
from src.rl.phase3_predict import HybridPredictor


ROOT = Path(__file__).resolve().parents[1]
CNN = ROOT/"outputs/phase12/aggregate/lambda_0.3.pt"
RUN = ROOT/"outputs/phase3"
PHASE5 = ROOT/"outputs/phase5"


@st.cache_resource
def load_hybrid(cnn, agent, fingerprints):
    return HybridPredictor(cnn, agent)


def show_phase3():
    st.subheader("CLCNN + Double DQN")
    try:
        cnn, run, chart = CNN, RUN, RUN/"training.png"
        summary_file = PHASE5/"summary.json"
        expected = None
        if summary_file.is_file():
            summary = json.loads(summary_file.read_text(encoding="utf-8"))
            options = {"Giai đoạn 3 · Trước hiệu chỉnh": None}
            options.update({f"Giai đoạn 5 · Sau hiệu chỉnh · Seed {r['seed']}": r
                            for r in summary["rows"]})
            expected = options[st.selectbox("Cặp mô hình", list(options), index=int(len(options)>1),
                                            key="phase5_model",
                                            on_change=lambda: st.session_state.pop("ddqn_result", None))]
        if expected:
            folder = PHASE5/str(expected["seed"])
            cnn, run, chart = folder/"calibrated.pt", folder/"ddqn", PHASE5/"comparison.png"
            stats = summary["statistics"]
            st.caption(f"F1 trung bình ba seed · Trước hiệu chỉnh {stats['raw']['mean']:.3%} · "
                       f"Sau hiệu chỉnh {stats['calibrated']['mean']:.3%} · "
                       f"Thêm Double DQN {stats['ddqn']['mean']:.3%}")
        else:
            st.caption("Tập tổng hợp 200.000 mẫu · λ = 0,3 · CNN trước hiệu chỉnh BatchNorm")
        metrics = json.loads((run/"metrics.json").read_text())
        checks = json.loads((run/"checks.json").read_text())
        agent = run/"best.pt"
        hashes = (digest(cnn), digest(agent))
        if hashes[1] != metrics["policy_sha256"] or (expected and
                hashes != (expected["cnn_sha256"], expected["agent_sha256"])):
            st.warning("Policy đã thay đổi từ lần đánh giá. Cần kiểm tra lại trước khi trình diễn.")
            return
        model = load_hybrid(cnn, agent, hashes)
        st.caption("Điểm SQLi từ 40% đến 60% sẽ chuyển sang Double DQN. Ngoài khoảng này, CLCNN quyết định trực tiếp.")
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
        if expected:
            st.caption(f'So với CNN đã hiệu chỉnh, RL sửa đúng {test["fixed_errors"]} mẫu '
                       f'và làm sai thêm {test["new_errors"]} mẫu.')
        if chart.is_file():
            st.image(str(chart))
    except (OSError, KeyError, ValueError, RuntimeError, TypeError, EOFError, pickle.UnpicklingError):
        st.warning("Không nạp được cặp CLCNN và Double DQN đã chọn. Các tab khác vẫn sử dụng được.")
