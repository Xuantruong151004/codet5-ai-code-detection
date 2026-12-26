# Kiểm chứng thực nghiệm CodeT5-Small

[Trang chính](../README.md) · [Bảng kết quả Chương 3](../KET_QUA_THUC_NGHIEM.md) · [Giao thức](../protocol.py)

## 1. Kiểm tra cách chia dữ liệu

AIGCodeSet được chia theo mã đề. Mỗi đề trong tập chính có một mẫu Python do người viết và một mẫu do Gemini sinh. Tập Codestral giữ nguyên đề và mẫu người viết để khảo sát tác động của việc đổi mô hình sinh.

| Tệp trong `data/splits/` | Số đề | Số mẫu trong báo cáo | Mục đích |
|---|---:|---:|---|
| train.jsonl | 212 | 424 | Học trọng số |
| validation.jsonl | 45 | 90 | Chọn lượt và ngưỡng |
| test_python.jsonl | 45 | 90 | Kiểm thử Gemini |
| test_generator.jsonl | 45 | 90 | Đổi nguồn sinh sang Codestral |

Hai tập Runtime và Wrong đánh giá kịch bản sửa mã theo quy ước nhãn của AIGCodeSet. Droid Python và Droid Java lấy từ DroidCollection, mỗi tập gồm 200 mẫu người viết và 200 mẫu AI. Không gộp các tập này thành một con số chính xác chung.

Sau khi chuẩn bị dữ liệu, kiểm tra số dòng trong PowerShell.

~~~powershell
Get-ChildItem data/splits/*.jsonl | ForEach-Object {
    [PSCustomObject]@{ Tap = $_.Name; SoMau = (Get-Content -LiteralPath $_.FullName | Measure-Object).Count }
}
~~~

[Hàm test_splits](../evaluation.py) chỉ chọn các tệp kiểm thử đã tồn tại. Nếu thiếu hai tập Droid, chạy lại bước chuẩn bị Droid trước khi huấn luyện và chấm điểm.

## 2. Đối chiếu cấu hình

Hai cấu hình dùng cùng trọng số nền Salesforce CodeT5-Small và cùng cách chia dữ liệu. Bộ phát hiện có 35.316.993 tham số. Khi đóng băng, chỉ đầu phân loại cập nhật trọng số.

| Tham số | Giá trị |
|---|---|
| Hạt giống | 42 |
| Số lượt huấn luyện | 2 |
| Kích thước lô huấn luyện / đánh giá | 8 / 16 |
| Độ dài tối đa | 128 đơn vị mã hóa |
| Tốc độ học đầu phân loại | 0,001 |
| Tốc độ học bộ mã hóa khi tinh chỉnh | 0,00005 |
| Ngưỡng xét trên tập xác thực | Từ 0,05 đến 0,95, bước 0,05 |
| Số luồng CPU | 4 |

Đọc `lock.json` để xác định ngưỡng và lịch sử lựa chọn của lần chạy hiện tại. Giữ nguyên ngưỡng khi đánh giá các tập kiểm thử. Sao lưu `ket_qua/` trước khi chạy lại nếu cần so sánh nhiều lần huấn luyện.

## 3. Kiểm tra từng dự đoán

Trong `ket_qua/codet5_frozen/` và `ket_qua/codet5_finetuned/`, tệp `model.safetensors` chứa trọng số, `metrics.json` chứa số liệu và mỗi tệp JSONL lưu kết quả từng mẫu. Sau khi chạy `analyze_results.py`, xem thêm `ket_qua/tong_hop.json`.

Đoạn lệnh sau đọc kết quả đã lưu, không cần huấn luyện lại.

~~~powershell
$dir = "ket_qua/codet5_finetuned"
$lock = Get-Content "$dir/lock.json" -Raw -Encoding UTF8 | ConvertFrom-Json
$lock.threshold
foreach ($tap in "test_python", "test_generator") {
    $rows = Get-Content "$dir/$tap.jsonl" -Encoding UTF8 | ForEach-Object { $_ | ConvertFrom-Json }
    $tap
    $rows | Group-Object label,predicted | Select-Object Name,Count
    $rows | Where-Object problem_id -eq "p03759" | Select-Object generator,label,score_ai,predicted,error
}
~~~

Mỗi cặp trong cột Name lần lượt là nhãn gốc và nhãn dự đoán. Trường hợp 0 → 1 là báo nhầm (FP), còn 1 → 0 là bỏ sót (FN).

## 4. Đọc kết quả theo câu hỏi nghiên cứu

- **RQ1 – Khả năng phát hiện.** Trên Gemini, mô hình tinh chỉnh nhận đúng 38/45 mẫu người viết và 37/45 mẫu AI. Tổng cộng 75/90 mẫu đúng. Macro-F1 là trung bình F1 của hai lớp, đạt 83,33% sau khi làm tròn.
- **RQ2 – Tác động của tinh chỉnh.** So với đóng băng, Macro-F1 tăng trên Gemini và Codestral nhưng giảm trên Runtime. So sánh hai cấu hình trên cùng tập và cùng quy trình chọn ngưỡng.
- **RQ3 – Chi phí.** Tinh chỉnh cần 194,64 giây huấn luyện so với 15,16 giây khi đóng băng. Độ trễ trung vị khi chấm từng mẫu lần lượt là 50,32 và 48,64 ms. Thời gian đo phụ thuộc thiết bị.
- **RQ4 – Khả năng khái quát.** Khi thay Gemini bằng Codestral, số mẫu AI bị bỏ sót tăng từ 8 lên 11. Với Droid Java, độ bao phủ lớp AI bằng 0 ở ngưỡng 0,90 dù Macro-F1 vẫn đạt 33,11%. Vì thế cần xem riêng kết quả từng lớp trước khi dùng trên nguồn mới.

## 5. Khi web không mở hoặc kết quả khác báo cáo

- **Thiếu trọng số.** Chạy cấu hình tinh chỉnh sau khi hoàn tất bước tải nguồn và chia dữ liệu. Chỉ tải CodeT5-Small gốc chưa đủ để phân loại.
- **Trọng số không khớp.** Dùng `model.safetensors` và `lock.json` từ cùng lần chạy. Máy chủ kiểm tra tính toàn vẹn khi nạp mô hình.
- **Cổng 8765 đang được dùng.** Chạy `& $python minh_hoa.py --port 8766` rồi mở [cổng 8766](http://127.0.0.1:8766/).
- **Điểm khác ảnh minh họa.** Kiểm tra ngưỡng, phiên bản nguồn trong [manifest](../data/nguon/manifest.json), cấu hình và mẫu đã chọn. Phần mã sau giới hạn 128 đơn vị không tham gia dự đoán.
