"""Local Streamlit form for the character CNN classifier."""

import json
from pathlib import Path
import pickle

import streamlit as st

from src.data.char_dataset import load_split
from src.evaluation.check_normalization import replay_normalization_control
from src.models.predict_cnn import CNNPredictor
from src.rl.environment import UNCERTAINTY_BAND, is_uncertain


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = PROJECT_ROOT / "results" / "cnn" / "best.pt"
RL_EVALUATION = PROJECT_ROOT / "results" / "day5_rl_eval.json"
TEST_SPLIT = PROJECT_ROOT / "data" / "processed" / "test.csv"
LABEL_NAMES = {0: "Benign", 1: "SQLi"}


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

if submitted and not payload.strip():
    st.warning("Hãy nhập một giá trị trước khi phân loại.")

show_examples = st.button("Kiểm tra hai mẫu có nhãn từ tập test")
with st.expander("Nhật ký chuẩn hóa phòng thủ"):
    st.caption("Chạy chuỗi thao tác cố định trên mẫu benign có ngữ cảnh SQLite.")
    show_replay = st.button("Chạy mẫu đối chứng")
    replay_output = st.container()

with st.expander("Nhật ký action agent RL"):
    if not RL_EVALUATION.is_file():
        st.info(
            "Chưa có kết quả đánh giá RL. Tạo tập adversarial và chạy "
            "`python -m src.rl.train_policy` để ghi nhật ký agent."
        )
    else:
        evaluation = json.loads(RL_EVALUATION.read_text(encoding="utf-8"))
        summary = evaluation["summary"]
        sample_count = summary["sample_count"]
        action_counts = summary["action_distribution"]
        action_distribution = ", ".join(
            f"{action} {count}" for action, count in action_counts.items()
        ) or "—"
        comparison_rows = [
            {
                "Phương án": "CNN gốc",
                "Recall SQLi": f'{summary["recall_before"]:.2%}',
                "FPR benign": f'{summary["false_positive_rate_before"]:.2%}',
                "Avg steps": "0",
                "Action distribution": "—",
            },
            {
                "Phương án": "CNN + skip",
                "Recall SQLi": f'{summary["recall_before"]:.2%}',
                "FPR benign": f'{summary["false_positive_rate_before"]:.2%}',
                "Avg steps": "1.000",
                "Action distribution": f"skip {sample_count}",
            },
            {
                "Phương án": "CNN + agent RL",
                "Recall SQLi": f'{summary["recall_after"]:.2%}',
                "FPR benign": f'{summary["false_positive_rate_after"]:.2%}',
                "Avg steps": f'{summary["avg_steps"]:.3f}',
                "Action distribution": action_distribution,
            },
        ]
        st.caption(
            f"So sánh trên {sample_count} episode adversarial; "
            "confidence là điểm softmax SQLi, chưa hiệu chỉnh xác suất."
        )
        st.table(comparison_rows)

        episodes = [
            episode for episode in evaluation["episodes"]
            if episode["transitions"]
        ]
        if not episodes:
            st.info("Không có episode nào phát sinh action RL trong kết quả này.")
        else:
            episode_ids = [episode["id"] for episode in episodes]
            preferred_id = next(
                (episode["id"] for episode in episodes if episode["id"] == "1-017"),
                None,
            )
            if preferred_id is None:
                preferred_id = next(
                    (
                        episode["id"] for episode in episodes
                        if any(step["action"] == "remove_comments" for step in episode["transitions"])
                    ),
                    episode_ids[0],
                )
            selected_id = st.selectbox(
                "Episode có action",
                episode_ids,
                index=episode_ids.index(preferred_id),
            )
            episode = next(item for item in episodes if item["id"] == selected_id)
            transitions = episode["transitions"]
            first_transition = transitions[0]
            last_transition = transitions[-1]

            st.caption(
                f"Nhãn thực: **{LABEL_NAMES[episode['true_label']]}** · "
                f"Kỹ thuật: {', '.join(episode['techniques']) or 'không có'}"
            )
            before_col, after_col = st.columns(2)
            before_col.metric(
                "Dự đoán trước RL",
                LABEL_NAMES[episode["label_before"]],
                f"Confidence SQLi {episode['confidence_before']:.2%}",
            )
            after_col.metric(
                "Dự đoán sau RL",
                LABEL_NAMES[episode["label_after"]],
                f"Confidence SQLi {episode['confidence_after']:.2%}",
            )
            original, normalized = st.columns(2)
            with original:
                st.markdown("**Payload trước agent**")
                st.code(first_transition["payload_before"], language="text")
            with normalized:
                st.markdown("**Payload sau agent**")
                st.code(last_transition["payload_after"], language="text")
            st.table([
                {
                    "Thao tác": step["action"],
                    "Trạng thái": step["status"],
                    "Confidence trước": f'{step["before"]["sqli_confidence"]:.4%}',
                    "Confidence sau": f'{step["after"]["sqli_confidence"]:.4%}',
                    "Reward": f'{step["reward"]:+.6f}',
                }
                for step in transitions
            ])
            st.caption(f"Lý do dừng: `{episode['stop_reason']}`.")

if (submitted and payload.strip()) or show_examples or show_replay:
    version = (checkpoint_info.st_mtime_ns, checkpoint_info.st_size)
    try:
        model = load_predictor(CHECKPOINT, version)
    except (OSError, EOFError, RuntimeError, pickle.UnpicklingError, KeyError, ValueError):
        st.error("Không đọc được checkpoint CNN. Hãy tạo lại mô hình bằng script huấn luyện.")
        st.stop()

    if show_replay:
        transitions = replay_normalization_control(model.predict)
        with replay_output:
            original, normalized = st.columns(2)
            with original:
                st.markdown("**Trước chuẩn hóa**")
                st.code(transitions[0].payload_before, language="text")
            with normalized:
                st.markdown("**Sau chuẩn hóa**")
                st.code(transitions[-1].payload_after, language="text")
            st.table([
                {
                    "Thao tác": step.action,
                    "Trạng thái": step.status,
                    "Confidence trước": f"{step.before.sqli_confidence:.4%}",
                    "Confidence sau": f"{step.after.sqli_confidence:.4%}",
                    "Reward": f"{step.reward:+.6f}",
                }
                for step in transitions
            ])
            st.caption(f"Kết thúc lượt: `{transitions[-1].stop_reason}`.")
    elif show_examples:
        try:
            examples = load_split(TEST_SPLIT).drop_duplicates(subset="label")
        except (OSError, ValueError):
            st.warning("Chưa đọc được tập test. Chạy `python -m src.data.prepare_dataset` để tạo dữ liệu.")
            st.stop()
        if len(examples) != len(LABEL_NAMES):
            st.warning("Tập test cần có cả hai nhãn Benign và SQLi.")
            st.stop()
        rows = []
        for example in examples.sort_values("label").itertuples(index=False):
            result = model.predict(example.payload)
            rows.append({
                "Nhãn thực": LABEL_NAMES[example.label],
                "Nhãn dự đoán": LABEL_NAMES[result["label"]],
                "Confidence SQLi": f'{result["sqli_confidence"]:.2%}',
            })
        st.table(rows)
    else:
        result = model.predict(payload)
        label_column, score_column = st.columns(2)
        label_column.metric("Nhãn dự đoán", LABEL_NAMES[result["label"]])
        score_column.metric("Confidence SQLi", f'{result["sqli_confidence"]:.2%}')
        lower, upper = UNCERTAINTY_BAND
        location = "thuộc" if is_uncertain(result["sqli_confidence"]) else "nằm ngoài"
        st.caption(f"Confidence {location} vùng bất định [{lower:.0%}, {upper:.0%}].")
    st.caption("Confidence là điểm softmax của lớp SQLi.")
