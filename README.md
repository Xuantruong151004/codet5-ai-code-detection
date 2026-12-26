# Phát hiện mã nguồn AI bằng CodeT5-Small

Cài đặt thực nghiệm và web minh họa cho đồ án **Phát hiện mã nguồn sinh bởi trí tuệ nhân tạo sử dụng mô hình ngôn ngữ nhỏ**.

**Sinh viên** Nguyễn Xuân Trường, MSSV 4551190064, Kỹ thuật phần mềm K45, Trường Đại học Quy Nhơn.<br>
**Giảng viên hướng dẫn** TS. Lê Quang Hùng.

Đồ án so sánh hai cấu hình của cùng một bộ phát hiện. Cấu hình **đóng băng** chỉ huấn luyện đầu phân loại. Cấu hình **tinh chỉnh** cập nhật cả đầu phân loại và bộ mã hóa CodeT5-Small. Cả hai chạy trên CPU. Web sử dụng bản tinh chỉnh và ngưỡng chọn trên tập xác thực.

## Chức năng

- Dán đoạn mã, tải tệp hoặc chọn một trong ba lời giải của đề `p03759`.
- Hiển thị nhãn dự đoán, điểm lớp AI và ngưỡng phân loại.
- Huấn luyện hai cấu hình trên AIGCodeSet và kiểm thử thêm trên DroidCollection.
- Lưu dự đoán từng mẫu, phân tích các trường hợp báo nhầm và bỏ sót, tạo bảng và biểu đồ so sánh.

## Yêu cầu

- **Windows x64 và Python 3.12** cho hướng dẫn PowerShell bên dưới. Máy thực nghiệm dùng Windows 11 Home, AMD Ryzen 5 5600H, RAM 8 GB và giới hạn 4 luồng CPU. Không cần GPU.
- Kết nối Internet để cài thư viện, tải dữ liệu và mô hình nền. Web chạy cục bộ sau khi chuẩn bị đủ tài nguyên.
- Kho lưu mã nguồn và [bảng kết quả của báo cáo](KET_QUA_THUC_NGHIEM.md). **Trọng số đã tinh chỉnh không có sẵn trong bản tải về.** Lần đầu cần huấn luyện trước khi mở web.

## Cài và mở web

Tải ZIP từ GitHub rồi giải nén, hoặc dùng Git trong PowerShell.

~~~powershell
git clone https://github.com/Xuantruong151004/codet5-ai-code-detection.git
cd codet5-ai-code-detection
~~~

Mở PowerShell tại thư mục chứa `run_codet5.py`. Tạo môi trường và cài các phiên bản thư viện trong [requirements-lock.txt](requirements-lock.txt).

~~~powershell
py -3.12 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-lock.txt
~~~

Lần đầu, chạy lần lượt các lệnh sau để tải nguồn, chia dữ liệu và huấn luyện bản dùng cho web. Nếu một bước báo lỗi, xử lý lỗi trước khi chạy bước tiếp theo.

~~~powershell
& $python get_sources.py
& $python prepare_data.py
& $python prepare_droid.py
& $python run_codet5.py codet5_finetuned
~~~

Để mở web lần đầu hoặc mở lại sau này, chạy lệnh sau từ thư mục dự án.

~~~powershell
& .\.venv\Scripts\python.exe minh_hoa.py
~~~

Mở [http://127.0.0.1:8765/](http://127.0.0.1:8765/) và giữ cửa sổ PowerShell mở trong lúc sử dụng. Nhấn **Ctrl+C** để dừng máy chủ.

## Thử một đoạn mã

Chọn **Mẫu Gemini** rồi nhấn **Phân loại**. Tiếp theo, chọn **Mẫu Codestral** và phân loại lại. Hai lời giải cùng giải đề `p03759`, nhưng nằm ở hai phía của ngưỡng trong lần chạy của báo cáo.

| Mẫu ở Bảng 3.18 | Điểm lớp AI | Nhãn dự đoán ở ngưỡng 90% |
|---|---:|---|
| Người viết | 81,40% | Mã do con người viết |
| Gemini | 94,70% | Mã do AI sinh |
| Codestral | 88,35% | Mã do con người viết |

![Hình 3.5 – Mẫu Gemini được nhận diện đúng](docs/gemini.png)

Mẫu Codestral bị bỏ sót vì 88,35% thấp hơn 90%. Web đọc ngưỡng từ `lock.json` của lần huấn luyện đang dùng. Điểm lớp AI chưa được hiệu chuẩn nên không thể hiểu 88,35% là xác suất chắc chắn về tác giả.

<details>
<summary>Xem Hình 3.6 – Trường hợp bỏ sót mẫu Codestral</summary>

![Kết quả phân loại mẫu Codestral](docs/codestral.png)

</details>

## Kết quả thực nghiệm đã công bố trong đồ án

Macro-F1 (%) trên tập xác thực và hai tập kiểm thử chính của AIGCodeSet, theo Chương 3.

| Cấu hình CodeT5-Small | Xác thực | Gemini | Codestral |
|---|---:|---:|---:|
| Đóng băng bộ mã hóa | 71,11 | 74,42 | 66,25 |
| Tinh chỉnh bộ mã hóa | **85,51** | **83,33** | **79,96** |

Mỗi tập kiểm thử chính gồm 45 lời giải người viết và 45 lời giải AI. Hai tập dùng chung 45 lời giải người viết. Khi thay Gemini bằng Codestral, số mẫu AI bị bỏ sót tăng từ 8 lên 11. Bản tinh chỉnh báo nhầm 7 mẫu người viết trên cả hai tập.

| Cấu hình | Thời gian huấn luyện | RAM đỉnh | Độ trễ từng mẫu p50 / p95 |
|---|---:|---:|---:|
| Đóng băng | 15,16 giây | 342 MiB | 48,64 / 66,18 ms |
| Tinh chỉnh | 194,64 giây | 1.261 MiB | 50,32 / 67,47 ms |

Tinh chỉnh cải thiện Macro-F1 trên hai tập chính. Chi phí tăng chủ yếu ở bước huấn luyện. Độ trễ trung vị khi phân loại một mẫu tăng 1,68 ms trên máy thực nghiệm. Tệp trọng số của mỗi cấu hình có dung lượng 141,27 MB.

## Kiểm chứng và tái lập

Sau khi hoàn thành phần **Cài và mở web**, dừng máy chủ rồi chạy thêm cấu hình đóng băng. Hai lệnh cuối tổng hợp kết quả của cả hai cấu hình và tạo biểu đồ.

~~~powershell
$python = ".\.venv\Scripts\python.exe"
& $python run_codet5.py codet5_frozen
& $python analyze_results.py
& $python plot_results.py
~~~

Mở [hướng dẫn kiểm chứng](docs/THUC_NGHIEM.md) để kiểm tra số mẫu, đọc dự đoán từng dòng và đối chiếu bốn câu hỏi nghiên cứu. Các tệp trong `ket_qua/` phản ánh lần chạy trên máy của bạn. Hãy sao lưu thư mục này trước khi huấn luyện lại nếu muốn giữ kết quả cũ.

**Chạy bằng VS Code và Jupyter.** Nếu muốn dùng notebook thay cho dòng lệnh, cài tiện ích Python và Jupyter, đăng ký kernel rồi chọn **Python (CodeT5 mã AI)**.

~~~powershell
& .\.venv\Scripts\python.exe -m ipykernel install --user --name codet5-ma-ai --display-name "Python (CodeT5 mã AI)"
~~~

| Bước | Notebook | Công việc |
|---|---|---|
| 1 | [01 – Xem dữ liệu](notebooks/01_Xem_du_lieu.ipynb) | Tải và kiểm tra dữ liệu cùng mô hình nền. |
| 2 | [02 – Chia dữ liệu](notebooks/02_Chia_du_lieu.ipynb) | Tạo các tập trong data/splits. |
| 3 | [04 – Huấn luyện CodeT5-Small](notebooks/04_Huan_luyen_CodeT5.ipynb) | Huấn luyện hai cấu hình và lưu trọng số vào ket_qua. |
| 4 | [05 – Kiểm thử](notebooks/05_Kiem_thu.ipynb) | Chấm mô hình đã lưu. Mặc định chấm bản tinh chỉnh trên tập Gemini. |
| 5 | [06 – Tổng hợp](notebooks/06_Tong_hop_ket_qua.ipynb) | Tạo bảng và biểu đồ cho hai cấu hình. |
| 6 | [07 – Minh họa web](notebooks/07_Minh_hoa_he_thong.ipynb) | Chạy ô khởi động rồi bấm liên kết trình diễn. |

Notebook [90](notebooks/90_Tien_ich.ipynb) và [91](notebooks/91_Kien_truc_CodeT5.ipynb) chứa thiết lập và kiến trúc dùng chung. Các notebook thực nghiệm tự nạp hai tệp này khi cần.

## Kết quả kiểm thử mở rộng

Macro-F1 (%) khi đổi kịch bản hoặc nguồn dữ liệu.

| Cấu hình | Runtime | Wrong | Droid Python | Droid Java |
|---|---:|---:|---:|---:|
| Đóng băng | 54,66 | 54,53 | 41,51 | 37,48 |
| Tinh chỉnh | 50,09 | 55,56 | 39,53 | 33,11 |

Runtime và Wrong thuộc kịch bản sửa mã của AIGCodeSet. Hai tập DroidCollection mỗi tập có 200 mẫu người viết và 200 mẫu AI. Ở ngưỡng 0,90, bản tinh chỉnh chỉ nhận ra 12/200 mẫu AI trên Python và bỏ sót cả 200 mẫu AI trên Java. Vì vậy, cần xem độ bao phủ của lớp AI cùng với Macro-F1 khi đánh giá trên nguồn mới.

## Cấu trúc

~~~text
codet5-ai-code-detection/
├── data/nguon/manifest.json    Phiên bản và thông tin kiểm tra nguồn
├── notebooks/                 Quy trình thực nghiệm trong VS Code
├── docs/                      Hướng dẫn kiểm chứng và ảnh minh họa
├── protocol.py                Tham số và đường dẫn dùng chung
├── get_sources.py             Tải dữ liệu và CodeT5-Small
├── prepare_data.py            Xử lý và chia AIGCodeSet theo đề
├── prepare_droid.py           Chuẩn bị Droid Python và Droid Java
├── run_codet5.py              Huấn luyện và lưu dự đoán
├── evaluation.py              Chọn ngưỡng và tính độ đo
├── analyze_results.py         Tổng hợp kết quả
├── plot_results.py            Vẽ biểu đồ
├── minh_hoa.py                Máy chủ cục bộ
├── minh_hoa.html              Giao diện phân loại
├── requirements-lock.txt      Phiên bản thư viện
└── KET_QUA_THUC_NGHIEM.md     Số liệu của báo cáo
~~~

Các thư mục `data/splits/`, `models/` và `ket_qua/` được tạo khi chạy.

## Kiểm tra bản công bố

Sau khi cài đặt, kiểm tra thư viện và cú pháp các tệp Python từ thư mục gốc.

~~~powershell
& .\.venv\Scripts\python.exe -m pip check
& .\.venv\Scripts\python.exe -m compileall -q -l .
~~~

Khi tải nguồn, [get_sources.py](get_sources.py) kiểm tra tệp theo [manifest](data/nguon/manifest.json). Khi mở web, [minh_hoa.py](minh_hoa.py) đối chiếu SHA-256 của `model.safetensors` với giá trị trong `lock.json`. Nếu không khớp, hãy dùng lại hai tệp từ cùng một lần huấn luyện.

## Phạm vi và giấy phép

Bộ phát hiện chỉ xét tối đa 128 đơn vị mã hóa đầu tiên, kể cả các đơn vị đặc biệt. Với tệp dài, phần còn lại không tham gia dự đoán. Kết quả chỉ hỗ trợ phân tích và không đủ để kết luận một cá nhân đã sử dụng AI.

Dữ liệu và trọng số nền thuộc các nguồn tương ứng. Xem điều kiện sử dụng tại [AIGCodeSet](https://huggingface.co/datasets/basakdemirok/AIGCodeSet), [DroidCollection](https://huggingface.co/datasets/project-droid/DroidCollection) và [Salesforce CodeT5-Small](https://huggingface.co/Salesforce/codet5-small). Kho hiện chưa có tệp giấy phép riêng cho mã nguồn đồ án.
