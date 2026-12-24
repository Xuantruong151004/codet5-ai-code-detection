# Kết quả thực nghiệm CodeT5-Small

Các bảng ghi lại số liệu của lần thực nghiệm trong Chương 3. Khi chạy lại, notebook 06 đọc kết quả mới từ thư mục ket_qua.

## Chất lượng phát hiện

Macro-F1 tính theo phần trăm.

| Cấu hình | Xác thực | Gemini | Codestral | Runtime | Wrong | Droid Python | Droid Java |
|---|---:|---:|---:|---:|---:|---:|---:|
| Đóng băng | 71,11 | 74,42 | 66,25 | 54,66 | 54,53 | 41,51 | 37,48 |
| Tinh chỉnh | 85,51 | 83,33 | 79,96 | 50,09 | 55,56 | 39,53 | 33,11 |

## Phân tích lỗi của CodeT5-Small tinh chỉnh

| Tập kiểm thử | Số mẫu | FP | FN |
|---|---:|---:|---:|
| Gemini | 90 | 7 | 8 |
| Codestral | 90 | 7 | 11 |

FP là số mã người viết bị gán nhãn AI. FN là số mẫu mã AI bị bỏ sót.

## Tài nguyên trên CPU

| Cấu hình | Huấn luyện (giây) | RAM đỉnh (MiB) | Độ trễ p50 / p95 (ms) | Tệp mô hình (MB) |
|---|---:|---:|---:|---:|
| Đóng băng | 15,16 | 342 | 48,64 / 66,18 | 141,27 |
| Tinh chỉnh | 194,64 | 1.261 | 50,32 / 67,47 | 141,27 |

Độ trễ được đo trên từng mẫu, với CPU giới hạn bốn luồng.

[Mở notebook tổng hợp để xem bảng và biểu đồ](notebooks/06_Tong_hop_ket_qua.ipynb)
