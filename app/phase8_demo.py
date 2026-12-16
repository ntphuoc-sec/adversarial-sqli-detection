"""Offline experiment panels. Keep the two evaluation datasets separate."""
import json
import pickle
from pathlib import Path

import streamlit as st
import torch

from src.evaluation.phase7 import load_run
from src.models.paper_cnn import encode
from src.models.train_phase7 import CELLS

OUT = Path(__file__).resolve().parents[1] / "outputs"
ERRORS = (OSError, ValueError, KeyError, TypeError, RuntimeError, EOFError, pickle.UnpicklingError)


def read(path):
    return json.loads(path.read_bytes())


def show_resources():
    st.subheader("Chi phí suy luận của 5 mô hình")
    try:
        file = OUT / "phase8/resources.json"
        report = read(file)
        runs = report["results"]
        st.caption(f'RQ5 · Seed 42 · {len(report["rows"])} mẫu giống nhau theo cùng thứ tự · '
                   f'{report["warmup"]} lượt làm nóng · {report["threads"]} luồng · {report["cpu"]}')
        st.table([{"Mô hình": r["name"], "TB (ms)": f'{r["mean_ms"]:.3f}',
                   "P95 (ms)": f'{r["p95_ms"]:.3f}', "CPU (ms/lượt)": f'{r["cpu_ms"]:.3f}',
                   "RAM (MiB)": f'{r["rss_mib"]:.2f}', "Private (MiB)": f'{r["private_mib"]:.2f}'}
                  for r in runs])
        st.write("**Cách đọc** · Mỗi mô hình chạy trong một tiến trình Windows riêng, gồm Python và PyTorch. "
                 "RAM là bộ nhớ thường trú. Private là bộ nhớ riêng đã cam kết. Hai số này có thể chồng lấn, không cộng lại.")
        st.caption("Lấy mẫu bộ nhớ sau mỗi 16 lượt. CPU cộng thời gian các luồng. Độ trễ gồm tiền xử lý và suy luận, "
                   "không gồm tải mô hình hay giao diện. Checkpoint Table II trước hiệu chỉnh khác seed 42 mặc định "
                   "trong Double DQN. Đây là một lượt đo nội bộ, khác phép đo dịch vụ trong Hình 10 và Table VII.")
        view = st.radio("Xem chuỗi đo", ["Độ trễ (ms)", "RAM (MiB)", "Private (MiB)"], horizontal=True)
        data = {r["name"]: r["timings_ms"] if view.startswith("Độ") else
                [pair[int(view.startswith("Private"))] for pair in r["memory_mib"]] for r in runs}
        st.line_chart(data, x_label="Chỉ số lần đo (từ 0)", y_label=view, height=250)
        st.download_button("Tải số đo và mã kiểm tra checkpoint", file.read_bytes(),
                           file_name="resources.json", mime="application/json")
    except ERRORS:
        st.warning("Chưa đọc được số đo riêng từng mô hình.")


def show_paths():
    st.subheader("Đường đi của 40.000 mẫu test")
    st.caption("Giai đoạn 6 · Dữ liệu tái dựng · Cùng một tập test cho cả ba seed sau hiệu chỉnh")
    try:
        runs = read(OUT/"phase6/summary.json")["runs"]
        st.table([{"Seed": r["seed"], "Trực tiếp": r["direct"], "Vào RL": r["gated"],
                   "Tỷ lệ": f'{r["gate_rate"]:.4%}', "Quyết định": r["decisions"],
                   "Sửa đúng": r["fixed"], "Sai thêm": r["harmed"]} for r in runs])
        st.caption("Một mẫu có thể có hai quyết định. RL chỉ cải thiện độ chính xác ở seed 43.")
        with st.expander("RQ4 · RL thay đổi độ chính xác trên chính các mẫu được chuyển nhánh ra sao?"):
            for r in runs:
                a = r["accuracy"]
                st.write(f'**Seed {r["seed"]}** · {r["gated"]} mẫu vào RL · '
                         f'CLCNN {a["cnn"]["gated"]:.2%} → Double DQN {a["ddqn"]["gated"]:.2%} · '
                         f'Toàn tập {a["cnn"]["full"]:.4%} → {a["ddqn"]["full"]:.4%}')
            st.caption("Cùng mẫu, cùng checkpoint CLCNN đã hiệu chỉnh. Chỉ thay đổi bước quyết định RL.")
        with st.expander("Xem quyết định trên mẫu có nhãn"):
            seed = st.selectbox("Seed nhật ký", [r["seed"] for r in runs])
            log = OUT/f"phase5/{seed}/ddqn/test_episodes.jsonl"
            records = [json.loads(line) for line in log.read_bytes().splitlines()]
            cases = {}
            for row in records:
                start = row["before"] > .5
                end = row["steps"][-1]["score"] > .5
                change = "Giữ nhãn" if start == end else "Sửa đúng" if end == row["label"] else "Sai thêm"
                cases[f'{change} · Dòng {row["row"]}'] = row
            if cases:
                selected = st.selectbox("Mẫu test đã ghi nhận", sorted(cases), key=f"episode_{seed}")
                record = cases[selected]
                label = "SQLi" if record["label"] else "Benign"
                st.write(f'Nhãn thật **{label}** · Điểm ban đầu {record["before"]:.2%}')
                for i, step in enumerate(record["steps"], 1):
                    st.write(f'Bước {i} · {step["action"]} · Điểm SQLi {step["score"]:.2%}')
                st.caption("Đọc từ nhật ký đánh giá đã lưu. Nhãn thật chỉ dùng để đối chiếu.")
            st.image(str(OUT/"phase6/actions.png"))
    except ERRORS:
        st.warning("Không đọc được kết quả hoặc nhật ký giai đoạn 6.")
    st.subheader("Độ trễ trên CPU")
    try:
        report = read(OUT/"phase8/latency.json")
        rows = []
        for run in report["runs"]:
            for key, name in (("direct", "CLCNN trực tiếp"), ("gated", "CLCNN + RL")):
                m = run[key]
                rows.append({"Seed": run["seed"], "Nhánh": name, "Mẫu": m["rows"],
                             "Lượt": m["calls"], "TB (ms)": f'{m["mean_ms"]:.2f}',
                             "P50 (ms)": f'{m["p50_ms"]:.2f}', "P95 (ms)": f'{m["p95_ms"]:.2f}'})
        st.table(rows)
        st.caption(f'{report["cpu"]} · {report["threads"]} luồng · {report["warmup"]} lượt làm nóng '
                   f'· {report["repeats"]} lần/mẫu. Tính từ mã hóa đến trả nhãn, loại trừ tải mô hình và giao diện.')
    except ERRORS:
        st.warning("Thiếu kết quả đo độ trễ giai đoạn 8.")


@st.cache_resource
def load_cell(seed, cell, sha):
    return load_run(OUT/"phase7", dict(seed=seed, cell=cell, sha256=sha))


def show_attention():
    st.subheader("Attention và Confidence Penalty")
    st.write("**Câu hỏi mở rộng** · Bật Attention có làm thay đổi tác động của λ lên tỷ lệ mẫu vào vùng RL?")
    st.caption("Giai đoạn 7 · HttpParamsDataset · 6.032 mẫu test · Chỉ đo vùng RL, không chạy policy")
    try:
        root = OUT/"phase7"
        report = read(root/"summary.json")
        history = read(root/"history.json")
        seed = st.selectbox("Seed thí nghiệm", [42, 43, 44], key="attention_seed",
                            on_change=lambda: st.session_state.pop("attention_result", None))
        cells = {r["cell"]: r for r in report["runs"] if r["seed"] == seed}
        a, b, c, d = (cells[k]["in_band"] for k in "ABCD")
        st.write(f"Cùng tập chia và ngân sách một epoch · Tắt Attention (C − A) **{c-a:+d}** mẫu · "
                 f"Bật Attention (D − B) **{d-b:+d}** mẫu · Tương tác **{100*((d-b)-(c-a))/cells['A']['count']:+.5f}** điểm %")
        st.table([{"Cấu hình": r["cell"], "Attention": "Bật" if CELLS[r["cell"]][0] else "Tắt",
                   "λ": CELLS[r["cell"]][1], "Vùng RL": r["in_band"], "F1": f'{r["f1"]:.4%}',
                   "Recall": f'{r["recall"]:.4%}', "FPR": f'{r["fpr"]:.4%}'}
                  for r in report["runs"] if r["seed"] == seed])
        with st.form("attention_compare"):
            text = st.text_input("Tham số HTTP dùng chung cho A–D", key="attention_text", placeholder="laptop")
            submit = st.form_submit_button("So sánh 4 cấu hình")
        if submit:
            st.session_state.pop("attention_result", None)
            if not text.strip():
                st.warning("Hãy nhập một giá trị để so sánh.")
            else:
                x = torch.tensor([encode(text)])
                checkpoints = {r["cell"]: r["sha256"] for r in history if r["seed"] == seed}
                predictions = []
                for cell in CELLS:
                    model = load_cell(seed, cell, checkpoints[cell])
                    with torch.inference_mode():
                        score = model(x).softmax(1)[0, 1]
                    predictions.append({"Cấu hình": cell, "Điểm SQLi": f"{float(score):.2%}",
                                        "Nhãn": "SQLi" if score > .5 else "Benign",
                                        "Vùng RL": "Có" if .4 <= score <= .6 else "Không"})
                st.session_state.attention_result = predictions
        if st.session_state.get("attention_result"):
            st.caption("Kết quả lần chạy gần nhất · Mỗi mô hình đọc tối đa 200 ký tự đầu.")
            st.table(st.session_state.attention_result)
        st.image(str(root/"interaction.png"))
        st.caption("Chỉ seed 43 có chênh lệch một mẫu. Chưa đủ bằng chứng về tương tác ổn định.")
    except ERRORS:
        st.warning("Không đọc được dữ liệu hoặc checkpoint giai đoạn 7. Kiểm tra thư mục outputs/phase7.")
