# Phát hiện mã nguồn sinh bởi AI với CodeT5-Small

Đồ án phân loại mã nguồn thành hai lớp **người viết** và **AI sinh**. Thực nghiệm so sánh hai cấu hình CodeT5-Small gồm đóng băng bộ mã hóa và tinh chỉnh bộ mã hóa. AIGCodeSet dùng cho huấn luyện, xác thực và kiểm thử. Hai tập con DroidCollection dùng để đánh giá khả năng chuyển nguồn dữ liệu.

[Xem số liệu của lần thực nghiệm trong báo cáo](KET_QUA_THUC_NGHIEM.md)

## Cài môi trường

Dùng Python 3.12 x64. Mở PowerShell tại thư mục dự án và chạy các lệnh sau. Môi trường sử dụng PyTorch bản CPU.

~~~powershell
py -3.12 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-lock.txt
& $python -m ipykernel install --user --name codet5-ma-ai --display-name "Python (CodeT5 mã AI)"
~~~

Quy trình tải nguồn lấy đúng phiên bản trong [manifest](data/nguon/manifest.json) và kiểm tra tệp tải về. Dữ liệu và mô hình nền được lưu tại máy khi chạy. Nguồn dữ liệu và mô hình được công bố tại [AIGCodeSet](https://huggingface.co/datasets/basakdemirok/AIGCodeSet), [DroidCollection](https://huggingface.co/datasets/project-droid/DroidCollection) và [Salesforce CodeT5-Small](https://huggingface.co/Salesforce/codet5-small).

## Chạy bằng VS Code

Mở thư mục dự án trong VS Code, cài tiện ích Python và Jupyter nếu máy chưa có, rồi chọn kernel **Python (CodeT5 mã AI)**. Từ một bản tải mới, chạy theo thứ tự dưới đây.

| Bước | Notebook | Công việc |
|---|---|---|
| 1 | [01 – Xem dữ liệu](notebooks/01_Xem_du_lieu.ipynb) | Tải và kiểm tra dữ liệu cùng mô hình nền. |
| 2 | [02 – Chia dữ liệu](notebooks/02_Chia_du_lieu.ipynb) | Tạo các tập trong data/splits. |
| 3 | [04 – Huấn luyện CodeT5-Small](notebooks/04_Huan_luyen_CodeT5.ipynb) | Huấn luyện hai cấu hình và lưu trọng số vào ket_qua. |
| 4 | [05 – Kiểm thử](notebooks/05_Kiem_thu.ipynb) | Chấm mô hình đã lưu. Mặc định chấm bản tinh chỉnh trên tập Gemini. |
| 5 | [06 – Tổng hợp](notebooks/06_Tong_hop_ket_qua.ipynb) | Tạo bảng và biểu đồ cho hai cấu hình. |
| 6 | [07 – Minh họa web](notebooks/07_Minh_hoa_he_thong.ipynb) | Chạy ô khởi động rồi bấm liên kết trình diễn. |

Notebook [90](notebooks/90_Tien_ich.ipynb) và [91](notebooks/91_Kien_truc_CodeT5.ipynb) chứa thiết lập và kiến trúc dùng chung. Các notebook thực nghiệm tự nạp hai tệp này khi cần.

## Chạy bằng lệnh Python

Dùng các lệnh dưới đây nếu chạy từ PowerShell. Quy trình này cũng tạo các tập trong data/splits và ghi kết quả vào ket_qua.

~~~powershell
& $python get_sources.py
& $python prepare_data.py
& $python prepare_droid.py
& $python run_codet5.py codet5_frozen
& $python run_codet5.py codet5_finetuned
& $python analyze_results.py
& $python plot_results.py
& $python minh_hoa.py
~~~

Sau lệnh cuối, mở [giao diện chạy cục bộ](http://127.0.0.1:8765/). Giao diện dùng mô hình tinh chỉnh để phân loại đoạn mã nhập vào và hiển thị điểm lớp AI theo ngưỡng chọn từ tập xác thực.
