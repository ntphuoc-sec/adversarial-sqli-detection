"""Map the local evidence to the research questions without conflating datasets."""
import json
from pathlib import Path

import streamlit as st


def show_paper():
    st.subheader("CLCNN và học tăng cường trong phát hiện SQLi")
    st.markdown("[Yu và cộng sự · IEEE TDSC, 2026](https://doi.org/10.1109/TDSC.2026.3669652)"
                " · Tr. 10–17 của PDF · Thực nghiệm ngoại tuyến")
    st.write("Một lần bỏ sót có thể khiến yêu cầu nguy hiểm đi qua bộ lọc. Báo nhầm có thể chặn "
             "người dùng hợp lệ. Vì vậy cần đọc Recall, số bỏ sót và số báo nhầm cùng với F1.")
    st.info("Trên 40.000 mẫu tái dựng, phần lớn mức tăng F1 đến từ hiệu chỉnh BatchNorm. "
            "Ba seed chưa cho thấy lợi ích ổn định khi thêm Double DQN.")
    st.markdown("#### Theo dõi một mẫu qua hệ thống")
    with st.expander("Từ ký tự đến điểm SQLi", expanded=True):
        st.write("Tối đa 200 ký tự → embedding 32 chiều → 5 nhánh tích chập có kernel 1, 3, 5, 7, 9 "
                 "→ Attention theo kênh → đầu phân loại. ASCII in được mang mã 1–95. "
                 "Ký tự ngoài bảng và phần đệm mang mã 0. Điểm softmax chưa hiệu chỉnh xác suất.")
        st.latex(r"p=\mathrm{softmax}(z),\quad L=\mathrm{CrossEntropyLoss}(p,y)+\lambda\,\mathrm{mean}_i\max_c p_{ic}")
        st.caption("Triển khai của nhóm theo mã tham chiếu · CrossEntropyLoss nhận đầu vào đã qua softmax. "
                   "Số hạng thứ hai phạt điểm cực đại cao. Ngưỡng phân lớp SQLi là trên 50%.")
    with st.expander("Trạng thái, hành động và phần thưởng của Double DQN"):
        st.write("Khi điểm thuộc [40%, 60%], đặc trưng 200 × 5 từ CLCNN đi qua spatial attention "
                 "và RNN hai tầng. Agent chọn giữ nguyên, chuẩn hóa hoa/thường hoặc gộp khoảng trắng. "
                 "Mỗi thao tác thay đổi chỉ dùng một lần. Dừng khi giữ nguyên, hết lựa chọn hoặc ra khỏi vùng RL.")
        st.latex(r"r_t=\exp(p_{t+1}(y)-p_t(y))-1")
        st.write("Khi học, điểm của lớp đúng tăng thì phần thưởng dương. Mạng online chọn hành động, "
                 "mạng target đánh giá hành động đó. Khi dự đoán, mô hình không nhận nhãn thật.")
        st.caption("Nhóm giới hạn ba hành động, tối đa hai quyết định và đóng băng CLCNN khi học policy.")
    st.markdown("#### Bằng chứng theo câu hỏi nghiên cứu")
    st.table([
        {"Mục": k, "Bằng chứng trong demo": v, "Giới hạn": limit}
        for k, v, limit in [
            ("Table II", "5 mô hình, F1 nhóm và tác giả", "Dữ liệu tái dựng, thiếu đối chứng WAF"),
            ("RQ1 · Table III", "Chưa có bộ đánh giá tương ứng", "Chưa đo theo từng điều kiện của tác giả"),
            ("RQ2 · Hình 6", "Đối chiếu λ và phân bố điểm bên dưới", "Một seed, trước hiệu chỉnh"),
            ("RQ3 · Table IV, Hình 7–8", "Ba vòng AdvSQLi(R)-style nội bộ", "Backend mutation và quy mô train khác tác giả"),
            ("RQ4 · Table V–VI, Hình 9", "Phân nhánh và độ trễ · 3 seed", "Chỉ có tập tái dựng và 3 hành động"),
            ("RQ5 · Hình 10, Table VII", "Độ trễ theo nhánh và tài nguyên 5 tiến trình riêng", "Chưa đo dịch vụ dưới tải đồng thời"),
        ]])
    with st.expander("Hình 6 · Confidence Penalty trên cùng tập test"):
        st.write("Seed 42 · Khi λ tăng từ 0 lên 0,3, số mẫu trong vùng RL tăng từ 4.871 lên 6.234. "
                 "F1 giảm từ 83,542% xuống 80,870%. Mở rộng vùng bất định chưa đảm bảo tăng F1.")
        for name in ("figure6", "confusion"):
            file = Path(__file__).resolve().parents[1] / f"outputs/phase12/aggregate/{name}.png"
            if file.is_file():
                st.image(str(file))
            else:
                st.warning(f"Thiếu hình {file.name}")
    parity = Path(__file__).resolve().parents[1] / "outputs/paper_parity.json"
    if parity.is_file():
        with st.expander("Paper parity audit", expanded=False):
            audit = json.loads(parity.read_bytes())
            status = audit["status"]
            st.write({
                "Manifest SHA-256": "verified" if status["provenance_verified"] else "mismatch",
                "Architecture dimensions": "verified" if status["architecture_verified"] else "mismatch",
                "Exact paper reproduction": "not claimed",
            })
            st.table([{
                "Split": name,
                "Rows": row["rows"],
                "Benign": row["benign"],
                "SQLi": row["sqli"],
                "SHA-256": row["sha256"][:12] + "...",
            } for name, row in audit["corpus"]["splits"].items()])
            st.caption("Remaining differences are recorded in outputs/paper_parity.json; the public code does not ship generated splits or AdvSQLi/WAF logs.")
    benchmark = Path(__file__).resolve().parents[1] / "outputs/adversarial_benchmark"
    table = benchmark / "table_iii_iv_local.json"
    if table.is_file():
        with st.expander("Table III-IV-style local mutation suites", expanded=True):
            local = json.loads(table.read_bytes())
            st.caption(f"{local['attempts']} attempts x {local['max_mutations']} mutations; "
                       f"{local['source_limit']} hard SQLi validation samples; checkpoint round_02")
            st.table([{
                "Suite": row["suite"],
                "Attacks": row["attacks"],
                "Attack recall before": f"{row['attack_recall_before']:.2%}",
                "Attack recall after": f"{row['attack_recall_after_round_02']:.2%}",
                "Clean F1 before": f"{row['clean_before']['f1']:.2%}",
                "Clean F1 after": f"{row['clean_after_round_02']['f1']:.2%}",
            } for row in local["rows"]])
            for name in ("figure7_attack_suites.png", "figure8_clean_f1.png"):
                if (benchmark / name).is_file():
                    st.image(str(benchmark / name), caption=name)
            st.info("Local benchmark using the same corpus/checkpoints; it does not replace the paper's official AdvSQLi/WAF evaluation.")
    adv = Path(__file__).resolve().parents[1] / "outputs/adversarial_training"
    if (adv / "summary.json").is_file():
        with st.expander("Adversarial Training nhiều vòng · AdvSQLi(R)-style", expanded=True):
            report = json.loads((adv / "summary.json").read_bytes())
            st.caption(f"{report['config']['rounds']} vòng · {report['config']['paper_attempts']} attempts × "
                       f"{report['config']['paper_max_mutations']} mutations · "
                       f"{report['config']['train_count']:,} mẫu sạch mỗi vòng · "
                       "bộ biến đổi offline của nhóm")
            st.table([{"Vòng": 0, "Attack": "—", "Recall attack trước → sau": "—",
                       "Recall clean": f"{report['history'][0]['clean_before']['recall']:.2%}",
                       "F1 clean": f"{report['history'][0]['clean_before']['f1']:.2%}"}] +
                     [{"Vòng": r["round"], "Attack": str(r["attacks"]),
                       "Recall attack trước → sau": f"{r['attack_recall_before']:.2%} → {r['attack_recall_after']:.2%}" if r["attack_recall_before"] is not None else "—",
                       "Recall clean": f"{r['clean_after']['recall']:.2%}",
                       "F1 clean": f"{r['clean_after']['f1']:.2%}"} for r in report["history"]])
            best = max(report["history"], key=lambda row: row["clean_after"]["f1"])
            best_attack = best["attack_recall_after"]
            attack_text = "n/a" if best_attack is None else f"{best_attack:.2%}"
            st.success(f"Recommended demo checkpoint: round_{best['round']:02d}.pt "
                       f"(clean F1 {best['clean_after']['f1']:.2%}; attack recall after "
                       f"{attack_text} when attacks were found).")
            for name in ("figure7_recall.png", "figure8_f1.png"):
                if (adv / name).is_file():
                    st.image(str(adv / name), caption=name)
            st.info("Đây là tái hiện theo giao thức AdvSQLi(R) bằng bộ biến đổi offline của nhóm. "
                    "Chưa phải kết quả chạy implementation AdvSQLi bên ngoài của tác giả.")
    with st.expander("Hình 10 và Table VII · Phạm vi đo hiệu năng"):
        st.write("Tác giả báo cáo thời gian phản hồi trung bình 3,84 ms cho CLCNN và 4,30 ms cho "
                 "CLCNN + RL qua giao diện dịch vụ trên CPU i5-13400. Table VII đo trung bình bộ nhớ "
                 "vật lý và ảo cho từng dịch vụ.")
        st.write("Tab Tài nguyên đo riêng 5 mô hình trên 512 mẫu. Nhóm còn tách các lượt theo nhánh xử lý, đo từ mã hóa đến trả nhãn trên CPU. "
                 "Trong tab Double DQN, chạy một mẫu có nhãn rồi mở mục đo CPU và RAM để xem "
                 "chi phí lặp trên mẫu đã mã hóa. Các phép đo có phạm vi khác nhau.")
    st.caption("Thí nghiệm mở rộng Attention × λ dùng 6.032 mẫu HttpParamsDataset. "
               "CNN gốc là đối chứng lịch sử. Hai phần này có phạm vi riêng với Table II.")
