# Chuẩn hóa đầu vào cho bộ phát hiện SQLi

Các thao tác tạo một bản văn bản để bộ phát hiện phân tích trong thí nghiệm offline. Đầu vào là giá trị `payload` của một bản ghi. Đầu ra gồm văn bản dùng để phân tích, tên thao tác và trạng thái `changed`, `unchanged` hoặc `skipped`.

| Thao tác | Đầu vào phù hợp | Đầu ra |
|---|---|---|
| `normalize_case` | Token nằm trong danh sách từ khóa SQL | Dạng chữ thường của token. Giữ nguyên vùng trích dẫn. |
| `remove_comments` | Đoạn chú thích đã được bộ tách token nhận diện theo phương ngữ SQL đã chọn | Thay đoạn chú thích bằng dấu cách để duy trì ranh giới token. Giữ dấu tương tự chú thích trong chuỗi trích dẫn. |
| `url_decode` | Giá trị có ngữ cảnh URL và mã hóa phần trăm hợp lệ | Văn bản UTF-8 sau một lượt giải mã. Giữ giá trị gốc nếu byte hoặc escape không hợp lệ. |
| `normalize_whitespace` | Khoảng trắng bên ngoài vùng trích dẫn | Gộp khoảng trắng giữa các token thành một dấu cách. Giữ nội dung vùng trích dẫn. |

## Quy tắc xử lý

- Giữ nguyên `payload` gốc và `label` của dataset. Ghi nhận kết quả chuẩn hóa riêng để có thể đối chiếu.
- Dùng dạng chuẩn hóa làm văn bản cho bộ phát hiện offline. Bỏ qua thao tác khi thiếu ngữ cảnh để diễn giải an toàn.
- Kiểm tra riêng trường hợp văn bản thường, vùng trích dẫn, đầu vào mã hóa sai và đầu vào không đổi. Đo cả Recall trên lớp SQLi và tỷ lệ cảnh báo nhầm trên lớp benign trước và sau chuẩn hóa.

## Triển khai Ngày 2

`src.data.normalize_input.normalize_for_detection` trả về `NormalizedSample` với `payload` gốc, `label`, `normalized_payload` và danh sách `steps`. Có thể dùng `dataclasses.asdict` để lưu metadata dưới dạng JSON.

Đặt `url_encoded=True` khi nguồn xác nhận giá trị dùng mã hóa phần trăm. Đặt `sqlite_text=True` khi nguồn xác nhận văn bản theo cú pháp SQLite. Bộ chuẩn hóa giữ dấu cộng khi giải mã, thực hiện một lượt giải mã UTF-8 và giữ nguyên phần nằm trong vùng trích dẫn. Mẫu thiếu ngữ cảnh hoặc sai định dạng có trạng thái `skipped` cho thao tác liên quan.
