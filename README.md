# FlightDelayML

## Hiện trạng dự án

Repository hiện còn khá bừa bộn: nhóm đang thử nhiều hướng tiền xử lý, kỹ thuật đặc trưng và cải tiến mô hình nên có nhiều notebook, script và thư mục kết quả thử nghiệm chồng lặp. Các số liệu ở những notebook khác nhau có thể thuộc các lần chạy hoặc cấu hình dữ liệu khác nhau; hãy đối chiếu cấu hình và tập kiểm thử trước khi trích dẫn.

Notebook báo cáo và kết quả chạy từ đầu đến cuối nằm trong [result/flight_delay_chuong3_chuong4_hinh_anh.ipynb](result/flight_delay_chuong3_chuong4_hinh_anh.ipynb). Bản nguồn được duy trì tại [KQ/flight_delay_chuong3_chuong4_hinh_anh.ipynb](KQ/flight_delay_chuong3_chuong4_hinh_anh.ipynb). Notebook huấn luyện và so sánh ba mô hình hồi quy:

- **LightGBM**
- **XGBoost**
- **Two-Stage Hurdle**: phân loại xác suất chuyến bay trễ hơn 15 phút, sau đó kết hợp hai bộ hồi quy riêng cho nhóm trễ và đúng giờ.

Ứng dụng nhập thông tin chuyến bay và tự tạo đặc trưng tại [result/flight_delay_app.py](result/flight_delay_app.py). Ứng dụng chọn mô hình có MAE thấp nhất trong ba mô hình trên tập Test rồi hiển thị dự đoán `DepDelay`. Với kết quả hiện tại, Two-Stage Hurdle được chọn (MAE 17,74 phút; LightGBM 17,82; XGBoost 17,81).

## Cấu trúc liên quan

- `KQ/`: dữ liệu đã làm sạch/tạo đặc trưng và các tài liệu, notebook thử nghiệm hiện có.
- `data/raw/`: dữ liệu CSV gốc cần có để chạy lại tiền xử lý nếu chưa có dữ liệu trung gian.
- `result/`: thư mục được notebook tự tạo ở gốc dự án để lưu mô hình, bảng chỉ số, biểu đồ và hình Chương 3–4.
- `src/`, `models/`, `reports/`, `notebooks/`, `tests/`: các thành phần khác của dự án; một số đang phục vụ các thử nghiệm riêng.

Các mô hình và bảng kết quả do notebook tạo:

- `result/model_regression_lgbm.joblib`
- `result/model_regression_xgb.joblib`
- `result/model_regression_hurdle.joblib`
- `result/flight_delay_app.py`
- `result/regression_metrics.csv`
- `result/feature_importance.csv`
- `result/binary_classification_metrics.csv`
- `result/severity_metrics.csv`

## Cách chạy notebook

1. Cài các gói trong `requirements.txt` vào môi trường Python.
2. Mở `KQ/flight_delay_chuong3_chuong4_hinh_anh.ipynb` trong Jupyter hoặc VS Code.
3. Chạy toàn bộ notebook theo thứ tự từ đầu đến cuối. Notebook tự tìm thư mục dự án, tạo `result/` nếu chưa tồn tại, huấn luyện ba mô hình và lưu bản notebook đã chạy cùng các kết quả vào `result/`.
4. Sau khi notebook huấn luyện xong, chạy giao diện demo từ thư mục gốc:

   ```powershell
   .\.venv\Scripts\python.exe result\flight_delay_app.py
   ```

Nếu chưa có `KQ/cleaned_flights.parquet` và `KQ/featured_dataset.parquet`, notebook sẽ cần các file CSV trong `data/raw/` để tạo dữ liệu trung gian trước khi huấn luyện. Huấn luyện toàn bộ dữ liệu có thể tốn thời gian và bộ nhớ; cell kết quả lưu mô hình và chỉ số mới vào `result/`.

Ứng dụng tự tính các đặc trưng lịch, giờ bay, tuyến bay, lịch sử hãng/sân bay/mạng lưới và mã hóa biến phân loại từ thông tin nhập vào cùng dữ liệu lịch sử trong `KQ/cleaned_flights.parquet`. Người dùng có thể nhập thêm thông tin chuyến trước của máy bay; nếu bỏ trống, ứng dụng tra cứu lịch sử theo Tail Number hoặc dùng giá trị dự phòng. `WeatherDelay` trong tập huấn luyện là độ trễ thực tế được ghi nhận sau chuyến bay, không phải dự báo thời tiết; nhập ước lượng forecast vào ứng dụng không loại bỏ nguy cơ rò rỉ này. Kết quả chỉ là demo nghiên cứu, không nên coi là hiệu năng triển khai.
