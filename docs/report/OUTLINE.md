# Khung báo cáo phát hiện SQL Injection

1. **Bài toán và phạm vi**. Mục tiêu phân loại tham số HTTP thành benign hoặc SQLi trong thí nghiệm offline.
2. **Dữ liệu**. Nguồn, ánh xạ nhãn, làm sạch, phân tầng và kiểm tra trùng lặp. Dùng số liệu và nguồn trong [kết quả Ngày 1](../history/DAY1_RESULTS.md).
3. **Phương pháp**. Trình bày TF-IDF ký tự và Logistic Regression. Bổ sung CNN và vai trò chuẩn hóa đầu vào khi trình bày các thí nghiệm tương ứng.
4. **Đánh giá**. Trình bày Accuracy, Precision, Recall, F1 và ma trận nhầm lẫn theo cùng điều kiện thử nghiệm. Ghi rõ lớp dương là SQLi.
5. **Demo**. Trình chiếu dashboard baseline và giải thích một lỗi phân loại qua ma trận nhầm lẫn.
6. **Giới hạn và kết luận**. Nêu giới hạn của chia ngẫu nhiên từ một nguồn dữ liệu. Tách kết luận đã đo khỏi câu hỏi nghiên cứu tiếp theo.
