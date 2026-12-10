# Chuẩn hóa đầu vào cho bộ phát hiện SQLi

Các thao tác tạo một bản văn bản để bộ phát hiện phân tích trong thí nghiệm offline. Đầu vào là giá trị `payload` của một bản ghi. Đầu ra gồm văn bản dùng để phân tích, tên thao tác và trạng thái `changed`, `unchanged` hoặc `skipped`.

| Thao tác | Đầu vào được xử lý | Ngữ cảnh bắt buộc | Khi nào bỏ qua (`skipped`) | Kết quả khi xử lý |
|---|---|---|---|---|
| `url_decode` | Chuỗi có thể chứa mã hóa phần trăm | Nguồn xác nhận giá trị dùng mã hóa phần trăm (`url_encoded=True`). | Thiếu xác nhận ngữ cảnh, mã `%` sai định dạng hoặc dữ liệu giải mã không hợp lệ theo UTF-8. | Giải mã UTF-8 một lượt và giữ nguyên dấu cộng có sẵn. |
| `remove_comments` | Văn bản có thể chứa chú thích mà bộ tách token SQLite nhận diện | Nguồn xác nhận cú pháp SQLite (`sqlite_text=True`). | Thiếu ngữ cảnh SQLite, lượt giải mã URL bắt buộc bị bỏ qua hoặc bộ tách token gặp vùng trích dẫn hay chú thích khối chưa đóng. | Thay chú thích được nhận diện bằng một dấu cách để giữ ranh giới token. Giữ nội dung trong vùng trích dẫn. |
| `normalize_case` | Văn bản có thể chứa từ khóa SQL thuộc danh sách hỗ trợ | Nguồn xác nhận cú pháp SQLite (`sqlite_text=True`). | Thiếu ngữ cảnh SQLite, lượt giải mã URL bắt buộc bị bỏ qua hoặc bộ tách token gặp vùng trích dẫn hay chú thích khối chưa đóng. | Chuyển từ khóa được nhận diện sang chữ thường. Giữ nội dung trong vùng trích dẫn. |
| `normalize_whitespace` | Văn bản có thể chứa khoảng trắng bên ngoài vùng trích dẫn | Nguồn xác nhận cú pháp SQLite (`sqlite_text=True`). | Thiếu ngữ cảnh SQLite, lượt giải mã URL bắt buộc bị bỏ qua hoặc bộ tách token gặp vùng trích dẫn hay chú thích khối chưa đóng. | Gộp khoảng trắng giữa các token thành một dấu cách và bỏ khoảng trắng đầu/cuối. Giữ nội dung trong vùng trích dẫn. |

## Quy tắc xử lý

- Giữ nguyên `payload` gốc và `label` của dataset. Ghi nhận kết quả chuẩn hóa riêng để có thể đối chiếu.
- Dùng dạng chuẩn hóa làm văn bản cho bộ phát hiện offline. Hai cờ ngữ cảnh mặc định là `False` và cần được xác nhận từ nguồn dữ liệu.
- `changed` nghĩa là văn bản đã đổi. `unchanged` nghĩa là thao tác đã chạy và giữ nguyên văn bản, ví dụ từ khóa đã ở dạng chữ thường. `skipped` nghĩa là thao tác bị bỏ qua vì thiếu điều kiện xử lý và văn bản được giữ nguyên tại bước đó.
- Kiểm tra riêng trường hợp văn bản thường, vùng trích dẫn, đầu vào mã hóa sai và đầu vào không đổi. Đo cả Recall trên lớp SQLi và tỷ lệ cảnh báo nhầm trên lớp benign trước và sau chuẩn hóa.

## Triển khai Ngày 2

`src.data.normalize_input.normalize_for_detection` trả về `NormalizedSample` với `payload` gốc, `label`, `normalized_payload` và danh sách `steps`. Có thể dùng `dataclasses.asdict` để lưu metadata dưới dạng JSON.

`normalize_for_detection` thử giải mã URL trước, sau đó lần lượt thực hiện `remove_comments`, `normalize_case` và `normalize_whitespace`. Khi cả hai cờ ngữ cảnh đều bật và giải mã URL bị bỏ qua do dữ liệu lỗi, cả ba thao tác SQLite cũng nhận `skipped`. Nếu lượt giải mã trả về `unchanged`, các thao tác SQLite vẫn được xét theo ngữ cảnh đã xác nhận.
