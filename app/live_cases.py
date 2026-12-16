"""Run fixed, labeled examples through the same offline inference path as the form."""
import json
import sys
import time
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
NAMES = {
    "fixed": "RL sửa đúng", "harmed": "RL làm sai thêm",
    "unchanged": "Vẫn sai sau RL", "two_steps": "Hai quyết định RL",
    "direct_0": "Trực tiếp · Benign", "direct_1": "Trực tiếp · SQLi",
}
ACTIONS = {"skip": "Giữ nguyên", "case_fold": "Chuẩn hóa hoa/thường",
           "pool_spaces": "Gộp khoảng trắng"}


def examples(seed):
    fixture = json.loads((ROOT / "app/assets/demo_cases.json").read_bytes())[str(seed)]
    runs = json.loads((ROOT / "outputs/phase6/summary.json").read_bytes())["runs"]
    run = next((r for r in runs if r["seed"] == seed), None)
    if not run or run["test_sha256"] != fixture["test_sha256"]:
        raise ValueError("Test split mismatch")
    return fixture["cases"]


def matches_log(pred, case, log):
    for line in log.read_bytes().splitlines():
        row = json.loads(line)
        if row["row"] == case["row"]:
            return (row["label"] == case["label"] and abs(pred["before"] - row["before"]) < 1e-5
                    and len(row["steps"]) == len(pred["steps"])
                    and all(a["action"] == b["action"] and abs(a["score"] - b["score"]) < 1e-5
                            for a, b in zip(row["steps"], pred["steps"])))
    return False


def clear_result():
    for key in ("ddqn_result", "live_case", "demo_cost"):
        st.session_state.pop(key, None)


def choose_case(seed, model, hashes):
    try:
        cases = examples(seed)
        names = {label: k for k, label in NAMES.items() if k in cases}
        left, right = st.columns([3, 2], vertical_alignment="bottom")
        choice = left.selectbox("Mẫu test theo kết quả đã lưu", list(names),
                                key=f"case_{seed}", on_change=clear_result)
        if right.button("Chạy mẫu có nhãn", key="run_case", type="primary", use_container_width=True):
            clear_result()
            case = cases[names[choice]]
            prediction = model.predict_encoded(case["ids"])
            st.session_state.ddqn_result = (hashes, prediction, None)
            st.session_state.live_case = case
    except (OSError, ValueError, TypeError, KeyError, RuntimeError):
        st.warning("Không chạy được mẫu đối chứng. Bạn vẫn có thể nhập văn bản bên dưới.")


def working_set():
    if sys.platform != "win32":
        return None
    import ctypes as c

    class Counters(c.Structure):
        _fields_ = [("size", c.c_ulong), ("faults", c.c_ulong), ("peak", c.c_size_t),
                    ("resident", c.c_size_t), ("other", c.c_size_t * 6)]

    info = Counters()
    info.size = c.sizeof(info)
    if c.windll.psapi.GetProcessMemoryInfo(c.c_void_p(-1), c.byref(info), info.size):
        return info.resident / 2**20
    return None


def measure(model, ids):
    for _ in range(5):
        model.predict_encoded(ids)
    start, cpu = time.perf_counter(), time.process_time()
    for _ in range(50):
        model.predict_encoded(ids)
    wall = time.perf_counter() - start
    return wall * 20, (time.process_time() - cpu) * 20, working_set()


def show_result(pred, length, model, run):
    case = st.session_state.get("live_case")
    if length is not None and length > 200:
        st.warning("CNN chỉ đọc 200 ký tự đầu.")
    origin = f'Mẫu test · Dòng {case["row"]} · Đã mã hóa' if case else "Văn bản nhập · Lần chạy gần nhất"
    label = ("Benign", "SQLi")
    with st.container(border=True):
        st.caption(f'{origin}   ·   {pred["elapsed_ms"]:.2f} ms')
        a, b, c = st.columns(3)
        a.metric("1 · Điểm SQLi ban đầu", f'{pred["before"]:.2%}')
        b.metric("2 · Nhánh xử lý", "Double DQN" if pred["steps"] else "Trực tiếp")
        c.metric("3 · Nhãn cuối", label[pred["label"]])
        st.progress(pred["score"], text=f'Điểm SQLi cuối {pred["score"]:.2%} · Ngưỡng phân loại > 50%')
        previous = pred["before"]
        for i, step in enumerate(pred["steps"], 1):
            st.write(f'**Bước {i} · {ACTIONS[step["action"]]}**   {previous:.2%} → {step["score"]:.2%}')
            previous = step["score"]
        if not pred["steps"]:
            st.caption("Điểm ban đầu ngoài vùng 40–60%. CLCNN quyết định trực tiếp.")
        if case:
            truth = case["label"]
            before, after = int(pred["before"] > .5), pred["label"]
            outcome = ("Sửa đúng" if before != truth else "Giữ đúng") if after == truth else (
                "Sai thêm" if before == truth else "Vẫn sai")
            (st.success if after == truth else st.info)(
                f'Nhãn thật {label[truth]} · {label[before]} → {label[after]} · {outcome}')
            if after != truth:
                st.write("Bỏ sót một mẫu SQLi." if truth else "Báo nhầm một yêu cầu hợp lệ.")
            if before != after:
                st.caption("Điểm đã vượt qua ngưỡng phân lớp 50%. Chiều thay đổi chỉ được đánh giá "
                           "là đúng hay sai sau khi đối chiếu nhãn thật.")
            if pred["steps"]:
                if matches_log(pred, case, run / "test_episodes.jsonl"):
                    st.caption("Điểm và thao tác khớp nhật ký test trong sai số 0,00001.")
                else:
                    st.warning("Kết quả trực tiếp khác nhật ký. Kiểm tra lại trước khi dùng số liệu.")
            with st.expander("Đo CPU và RAM trên mẫu này"):
                st.caption("5 lượt làm nóng, 50 lần suy luận tuần tự từ mã ký tự. CPU cộng thời gian "
                           "các luồng của tiến trình. RAM là bộ nhớ thường trú của cả ứng dụng sau đo, "
                           "bao gồm các mô hình đã tải. Không so trực tiếp với Table VII.")
                if st.button("Đo 50 lượt", key="measure_case"):
                    st.session_state.demo_cost = measure(model, case["ids"])
                if "demo_cost" in st.session_state:
                    wall, cpu, ram = st.session_state.demo_cost
                    st.write(f"Trung bình mỗi lượt · Thời gian thực {wall:.2f} ms · CPU {cpu:.2f} ms")
                    st.write(f"RAM tiến trình {ram:.1f} MiB" if ram is not None else "Không đọc được RAM trên máy này.")
