"""Local Streamlit form for the character CNN classifier."""

import hashlib
import json
from pathlib import Path
import pickle
from app.demo_inference import classify, read_policy
from app.live_cases import clear_result

import streamlit as st

from src.data.char_dataset import load_split
from src.evaluation.check_normalization import replay_normalization_control
from src.models.predict_cnn import CNNPredictor
from src.rl.train_policy import _file_md5


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = PROJECT_ROOT / "results" / "cnn" / "best.pt"
RL_EVALUATION = PROJECT_ROOT / "results" / "day5_rl_eval.json"
POLICY = PROJECT_ROOT / "results" / "day5_rl_policy.json"
OFFLINE_POLICY = PROJECT_ROOT / "app/assets/offline_policy.json"
CATALOG_POLICY = PROJECT_ROOT / "app" / "assets" / "catalog_policy.json"
TEST_SPLIT = PROJECT_ROOT / "data" / "processed" / "test.csv"
LABEL_NAMES = {0: "Benign", 1: "SQLi"}


@st.cache_resource
def load_predictor(path: Path, version: tuple[int, int]):
    return CNNPredictor(path), _file_md5(path)


def show_verification():
    path = PROJECT_ROOT / "app/assets/verification.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    for artifact in (CHECKPOINT, OFFLINE_POLICY, PROJECT_ROOT / "results/robust/candidate.pt",
                     *(TEST_SPLIT.with_name(f"{split}.csv") for split in ("train", "val", "test"))):
        relative = artifact.relative_to(PROJECT_ROOT).as_posix()
        if hashlib.sha256(artifact.read_bytes()).hexdigest() != data["sha256"][relative]:
            st.warning(f"{relative} đã thay đổi. Chạy python -m src.evaluation.verify_demo để cập nhật.")
            return
    st.subheader("So sánh năm phương pháp")
    st.caption("Kết quả đã lưu từ verify_demo · CNN + RL sử dụng policy demo. CNN + fixed dùng luật chuẩn hóa cố định trong vùng 40–60%.")
    quality = data["quality"]
    for key, title in (("test", "Test chuẩn"), ("unseen", "Test loại trùng sau mã hóa")):
        group = quality[key]
        st.markdown(f"**{title} · {group['count']:,} mẫu**")
        st.table([{"Phương pháp": name, "Accuracy": f'{m["accuracy"]:.3%}',
                   "Precision": f'{m["precision"]:.3%}', "Recall": f'{m["recall"]:.3%}',
                   "F1": f'{m["f1"]:.3%}', "Bỏ sót": m["fn"], "Báo nhầm": m["fp"]}
                  for name, m in group["methods"].items()])
    st.caption(f'{quality["test"]["gated"]} lượt kích hoạt RL trên test chuẩn. '
               'Tập thứ hai loại những dòng có chuỗi mã hóa trùng với train hoặc validation.')
    controls = quality["controls"]
    st.markdown(f'**Đối chứng · {controls["count"]} mẫu benign**')
    st.table([{"Phương pháp": name, "Báo nhầm": m["fp"], "Tỷ lệ báo nhầm": f'{m["fpr"]:.2%}'}
              for name, m in controls["methods"].items()])
    st.caption("Các mẫu này chỉ đánh giá cảnh báo nhầm, không đo khả năng phát hiện SQLi.")
    st.subheader("Độ trễ suy luận trên CPU")
    st.caption(f'Một luồng, {data["warmup"]} lượt làm nóng. Nhóm kích hoạt RL lặp lại '
               f'{controls["gated"]} mẫu đối chứng. Không tính thời gian tải mô hình, mạng và giao diện.')
    for key, title in (("test", "Test chuẩn"), ("gated_controls", "Đối chứng kích hoạt RL")):
        st.markdown(f"**{title}**")
        st.table([{"Phương pháp": name, "Lượt": m["n"], "Trung bình (ms)": round(m["mean_ms"], 3),
                   "P50 (ms)": round(m["p50_ms"], 3), "P95 (ms)": round(m["p95_ms"], 3)}
                  for name, m in data["latency"][key].items()])
    st.download_button("Tải số liệu JSON", json.dumps(data, indent=2), "verification.json", "application/json")


def show_evaluation():
    if not RL_EVALUATION.is_file():
        chart = PROJECT_ROOT / "docs/images/day5_comparison.png"
        if not chart.is_file():
            st.info("Chưa có nhật ký hoặc biểu đồ Ngày 5 trên máy này.")
            return
        st.image(str(chart))
        st.caption("Kết quả đã ghi nhận trên 300 mẫu Ngày 5. Nhật ký từng bước cần tệp results/day5_rl_eval.json.")
    else:
        evaluation = json.loads(RL_EVALUATION.read_text(encoding="utf-8"))
        if evaluation.get("checkpoint_md5") != digest:
            st.warning("Nhật ký Ngày 5 không khớp checkpoint CNN đang dùng.")
            return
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
            f"Ngày 5 · {sample_count} mẫu từ tập validation của CNN gốc. "
            "Đây là thí nghiệm Q-learning riêng, độc lập với Double DQN. "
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
            if episode["true_label"] == 0:
                original, normalized = st.columns(2)
                with original:
                    st.markdown("**Văn bản trước agent**")
                    st.code(transitions[0]["payload_before"], language="text")
                with normalized:
                    st.markdown("**Văn bản sau agent**")
                    st.code(transitions[-1]["payload_after"], language="text")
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


def show_steps(steps):
    st.table([{
        "Thao tác": step.action,
        "Trạng thái": step.status,
        "Điểm trước": f"{step.before.sqli_confidence:.2%}",
        "Điểm sau": f"{step.after.sqli_confidence:.2%}",
        "Reward": f"{step.reward:+.4f}",
    } for step in steps])
    st.caption("Reward ở đây do môi trường ghi nhận. Khi văn bản thay đổi, reward bằng mức thay đổi điểm SQLi.")


def show_offline_evaluation(data):
    counts = data["gated_by_label"]
    st.caption(f"Policy demo học từ {counts[0]} mẫu Benign và {counts[1]} mẫu SQLi trong vùng 40–60%. "
               "Chỉ lưu nhật ký từng bước cho các lượt kích hoạt RL.")
    rows = []
    episodes = []
    for key, label in (("test", "Test chuẩn"), ("controls", "Đối chứng benign")):
        group = data["evaluation"][key]
        summary = group["summary"]
        rows.append({
            "Tập": label, "Số mẫu": summary["sample_count"],
            "Lượt RL": summary["sample_count"] - summary["bypassed_count"],
            "Tỷ lệ báo nhầm trước": f'{summary["false_positive_rate_before"]:.2%}',
            "Tỷ lệ báo nhầm sau": f'{summary["false_positive_rate_after"]:.2%}',
        })
        episodes.extend(group["episodes"])
    st.table(rows)
    st.caption("Tập đối chứng chỉ gồm mẫu benign nên không đo được Recall SQLi.")
    if episodes:
        selected = st.selectbox("Lượt chạy của policy demo", [e["id"] for e in episodes])
        episode = next(e for e in episodes if e["id"] == selected)
        st.write(f'CNN · {episode["confidence_before"]:.2%} → Sau RL · {episode["confidence_after"]:.2%}')
        st.table([{"Thao tác": s["action"], "Trạng thái": s["status"],
                   "Điểm trước": f'{s["before"]["sqli_confidence"]:.2%}',
                   "Điểm sau": f'{s["after"]["sqli_confidence"]:.2%}',
                   "Reward": f'{s["reward"]:+.4f}'} for s in episode["transitions"]])


def prefill_control(text):
    st.session_state.update(payload=text, sqlite=True, url=False)
    st.session_state.pop("prediction", None)


def show_result(result):
    initial, final = result.initial, result.final
    label, latency, score = st.columns(3)
    label.metric("Dự đoán CNN", LABEL_NAMES[initial.label])
    latency.metric("Thời gian suy luận", f"{result.elapsed_ms:.2f} ms")
    score.metric("Điểm SQLi ban đầu", f"{initial.sqli_confidence:.2%}")
    if result.catalog:
        st.caption("Mẫu danh mục · Nhãn thực Benign · Policy riêng cho đối chứng này")
    if result.reason == "outside_uncertainty_band":
        st.info("Bỏ qua RL vì điểm CNN nằm ngoài vùng 40–60%.")
    elif result.reason == "missing_policy":
        st.warning("Không có policy tương thích. Kết quả cuối dùng dự đoán CNN.")
    else:
        st.write("Đã chạy RL. Thao tác: " + " → ".join(step.action for step in result.steps))
    st.write(f"**Kết quả cuối** · {LABEL_NAMES[final.label]} · Điểm SQLi {final.sqli_confidence:.2%}")
    st.progress(float(final.sqli_confidence))
    if result.steps:
        left, right = st.columns(2)
        left.caption("Đầu vào")
        left.code(result.payload, language="text")
        right.caption("Sau RL")
        right.code(result.steps[-1].payload_after, language="text")
        show_steps(result.steps)
        st.caption(f"Lý do dừng: `{result.reason}` · {len(result.steps)} bước")
    else:
        st.caption("Đầu vào của lần phân loại này")
        st.code(result.payload, language="text")
    st.caption("Điểm SQLi là softmax chưa hiệu chỉnh. Thời gian gồm CNN và các bước RL nếu có, không tính tải mô hình hay dựng giao diện.")


def reset_demo():
    clear_result()
    st.session_state.pop("ddqn_text", None)
    st.session_state.pop("attention_result", None)
    st.session_state.pop("attention_text", None)
    reset_legacy()


def reset_legacy():
    for key in ("payload", "url", "sqlite", "prediction", "examples", "replay", "history"):
        st.session_state.pop(key, None)


st.set_page_config(page_title="Phát hiện SQL Injection", layout="wide")
st.html("""
<style>
[data-testid="stMainBlockContainer"] {padding-top:3.6rem;max-width:1460px}
[data-testid="stTabs"] [role="tab"] p {font-size:0.96rem;font-weight:550}
[data-testid="stMetricValue"] {font-size:1.65rem;font-weight:600}
.demo-heading {display:flex;flex-wrap:wrap;gap:0.5rem 1.3rem;align-items:center;
 border-left:5px solid #109589;padding-left:1rem}
.demo-heading strong {font-size:1.65rem;letter-spacing:-.035em}
.demo-heading span {font-size:.91rem;opacity:.8}
</style>
<div class="demo-heading"><strong>Phát hiện SQL Injection</strong>
<span>CLCNN + Double DQN &nbsp; / &nbsp; Phân loại ngoại tuyến &nbsp; / &nbsp; Không thực thi truy vấn</span></div>
""")

phase3, paths, attention, phase4, legacy, paper, resources = st.tabs(
    ["Double DQN", "Phân nhánh và độ trễ", "Attention × λ", "Table II", "CNN gốc", "Đối chiếu bài báo", "Tài nguyên"])
with resources:
    from app.phase8_demo import show_resources
    show_resources()
with paper:
    from app.paper_demo import show_paper
    show_paper()
with phase3:
    from app.phase3_demo import show_phase3
    show_phase3(reset_demo)
with paths:
    from app.phase8_demo import show_paths
    show_paths()
with attention:
    from app.phase8_demo import show_attention
    show_attention()
with phase4:
    from app.phase4_demo import show_table_ii
    show_table_ii()
with legacy:
    st.caption("Đối chứng lịch sử · CNN và Q-learning Ngày 5 · Dữ liệu riêng")
    live, controls, logs, history, comparison = st.tabs(
        ["Phân loại", "Kiểm tra đối chứng", "Nhật ký RL", "Lịch sử phiên", "So sánh mô hình"])

try:
    info = CHECKPOINT.stat()
    version = (info.st_mtime_ns, info.st_size)
    model, digest = load_predictor(CHECKPOINT, version)
except FileNotFoundError:
    legacy.error("Thiếu checkpoint CNN tại results/cnn/best.pt.")
    st.stop()
except (OSError, EOFError, RuntimeError, pickle.UnpicklingError, KeyError, ValueError, TypeError, IndexError, AttributeError):
    legacy.error("Không đọc được checkpoint CNN. Kiểm tra lại results/cnn/best.pt.")
    st.stop()

if st.session_state.get("model_id") != digest:
    reset_legacy()
    st.session_state.model_id = digest
policy, policy_error = read_policy(POLICY, digest)
offline, offline_error = read_policy(OFFLINE_POLICY, digest, offline=True)
if policy is None:
    policy = offline
catalog, catalog_error = read_policy(CATALOG_POLICY, digest, catalog=True)

with live:
    entry, output = st.columns([2, 3], gap="large")
    with entry:
        st.subheader("Dữ liệu đầu vào")
        with st.form("classify"):
            payload = st.text_area("Giá trị tham số HTTP", placeholder="Ví dụ: laptop", key="payload")
            st.caption("Chỉ chọn ngữ cảnh đã được nguồn dữ liệu xác nhận.")
            url_encoded = st.checkbox("Đầu vào có mã hóa URL", key="url")
            sqlite_text = st.checkbox("Đã xác nhận ngữ cảnh SQLite", key="sqlite")
            submitted = st.form_submit_button("Phân loại", type="primary", width="stretch")
        if policy is None:
            st.caption(f"Nhập tay · Chỉ dùng CNN. {policy_error} {offline_error}")
        elif policy is offline:
            st.caption(f"Nhập tay · Policy demo hoạt động trong vùng 40–60%. {policy_error}")
            try:
                sample = next(e for e in offline["evaluation"]["controls"]["episodes"]
                              if e["true_label"] == 0 and e["label_before"] == 1 and e["label_after"] == 0)
                st.button("Điền mẫu benign để thử RL", on_click=prefill_control,
                          args=(sample["transitions"][0]["payload_before"],))
            except (KeyError, TypeError, IndexError, StopIteration):
                st.caption("Không có mẫu đối chứng phù hợp để điền sẵn.")
        else:
            st.caption("Nhập tay · Policy Ngày 5 sẵn sàng khi điểm CNN nằm trong vùng 40–60%.")
            try:
                day5_data = json.loads((PROJECT_ROOT / "data/adversarial/test.json").read_text(encoding="utf-8"))
                if day5_data["checkpoint_md5"] == digest:
                    sample = next(s for s in day5_data["samples"] if s["id"] == "0-008"
                                  and s["true_label"] == 0 and s["sqlite_text"] and not s["url_encoded"])
                    st.button("Điền mẫu benign Ngày 5", on_click=prefill_control, args=(sample["payload"],))
            except (OSError, ValueError, KeyError, TypeError, StopIteration):
                st.caption("Không có mẫu benign Ngày 5 phù hợp để điền sẵn.")
        st.divider()
        st.markdown("**Trình diễn Q-learning**")
        st.caption("Chạy lại mẫu benign được giữ riêng để đánh giá việc giảm cảnh báo nhầm.")
        show_catalog = st.button("Chạy agent RL trên mẫu danh mục", disabled=catalog is None,
                                 width="stretch")
        if catalog_error:
            st.warning(catalog_error)
        st.button("Xóa phiên CNN gốc", on_click=reset_legacy)

    with output:
        st.subheader("Kết quả gần nhất")
        if submitted and not payload.strip():
            st.session_state.pop("prediction", None)
            st.warning("Hãy nhập một giá trị trước khi phân loại.")
        elif submitted or show_catalog:
            result = classify(model.predict, payload, catalog if show_catalog else policy,
                              catalog=show_catalog, url_encoded=url_encoded, sqlite_text=sqlite_text)
            st.session_state.prediction = result
            row = {
                "Nguồn": "Danh mục" if show_catalog else (
                    "CNN" if not result.steps else "RL demo" if policy is offline else "RL Ngày 5"),
                "CNN": LABEL_NAMES[result.initial.label],
                "Điểm đầu": f"{result.initial.sqli_confidence:.2%}",
                "Bước RL": len(result.steps),
                "Nhãn cuối": LABEL_NAMES[result.final.label],
                "Điểm cuối": f"{result.final.sqli_confidence:.2%}",
                "Thời gian (ms)": round(result.elapsed_ms, 2),
            }
            st.session_state.history = [row] + st.session_state.get("history", [])[:19]
        if "prediction" in st.session_state:
            result = st.session_state.prediction
            if len(result.payload) > model.vocabulary.max_length:
                st.warning(f"Đầu vào dài {len(result.payload)} ký tự. CNN chỉ đọc {model.vocabulary.max_length} ký tự đầu mỗi lần dự đoán.")
            show_result(result)
        elif not submitted:
            st.info("Nhập một giá trị và nhấn Phân loại hoặc chạy mẫu danh mục để xem từng bước RL.")
            st.markdown("**1 · CNN** tính điểm SQLi từ chuỗi ký tự.\n\n"
                        "**2 · RL** có thể chuẩn hóa đầu vào nếu điểm nằm trong vùng 40–60% và có policy tương thích.\n\n"
                        "**3 · Kết quả** hiển thị nhãn cuối, điểm SQLi và thời gian xử lý.")

with controls:
    st.subheader("Hai lớp dữ liệu")
    if st.button("Kiểm tra hai mẫu có nhãn từ tập test"):
        st.session_state.pop("examples", None)
        try:
            examples = load_split(TEST_SPLIT).drop_duplicates(subset="label").sort_values("label")
            if len(examples) != len(LABEL_NAMES):
                st.warning("Tập test cần có cả hai nhãn Benign và SQLi.")
            else:
                rows = []
                for example in examples.itertuples(index=False):
                    prediction = model.predict(example.payload)
                    rows.append({
                        "Nhãn thực": LABEL_NAMES[example.label],
                        "Dự đoán CNN": LABEL_NAMES[prediction["label"]],
                        "Điểm SQLi": f'{prediction["sqli_confidence"]:.2%}',
                        "Đối chiếu": "Đúng" if prediction["label"] == example.label else "Sai",
                    })
                st.session_state.examples = rows
        except (OSError, ValueError):
            st.warning("Không đọc được tập test. Kiểm tra data/processed/test.csv.")
    if "examples" in st.session_state:
        st.table(st.session_state.examples)
    st.subheader("Nhật ký chuẩn hóa phòng thủ")
    st.caption("Chuỗi thao tác cố định trên mẫu benign có ngữ cảnh SQLite, không dùng agent RL.")
    if st.button("Chạy mẫu đối chứng"):
        st.session_state.replay = replay_normalization_control(model.predict)
    if "replay" in st.session_state:
        transitions = st.session_state.replay
        original, normalized = st.columns(2)
        original.caption("Trước chuẩn hóa")
        original.code(transitions[0].payload_before, language="text")
        normalized.caption("Sau chuẩn hóa")
        normalized.code(transitions[-1].payload_after, language="text")
        show_steps(transitions)

with logs:
    st.subheader("Policy demo cho ô nhập tay")
    if offline is not None:
        try:
            show_offline_evaluation(offline)
        except (ValueError, KeyError, TypeError, IndexError, AttributeError):
            st.warning("Không đọc được nhật ký của policy demo.")
    else:
        st.info(offline_error)
    st.subheader("Kết quả Ngày 5")
    st.caption("Kết quả nghiên cứu đã lưu, độc lập với hai policy demo.")
    try:
        show_evaluation()
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError):
        st.warning("Không đọc được nhật ký đánh giá đã lưu. Biểu mẫu phân loại vẫn sẵn sàng.")

with history:
    st.caption("Tối đa 20 lần phân loại gần nhất, mới nhất ở trên. Bảng lịch sử không lưu văn bản đầu vào.")
    if st.session_state.get("history"):
        st.dataframe(st.session_state.history, hide_index=True, width="stretch")
    else:
        st.info("Chưa có lượt phân loại trong phiên này.")

with comparison:
    try:
        show_verification()
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        st.warning("Thiếu hoặc lỗi số liệu so sánh. Chạy python -m src.evaluation.verify_demo để đo lại.")
