# HƯỚNG DẪN SỬ DỤNG VÀ TRA CỨU CÁC KẾT QUẢ TRONG THƯ MỤC `KQ/`

Thư mục này chứa toàn bộ sản phẩm hoàn chỉnh của dự án **Mô hình Hồi quy Dự đoán Thời gian Trễ Chuyến bay (Flight Departure Delay Prediction)**, thực hiện theo phương pháp chuẩn mực của BTS và các yêu cầu nghiệp vụ chuyên sâu.

---

## 1. FILE MASTER QUAN TRỌNG NHẤT
* **[`flight_delay_prediction_regression.ipynb`](file:///F:/Projects/Python/FlightDelayML/KQ/flight_delay_prediction_regression.ipynb):**
  - File Jupyter Notebook toàn diện từ A đến Z (30 cells).
  - Đã được **nhúng sẵn toàn bộ kết quả thực thi, bảng HTML và biểu đồ PNG chất lượng cao**.
  - Người đọc / Thầy cô chấm điểm chỉ cần mở file này là thấy ngay toàn bộ báo cáo, code và hình ảnh trực quan mà không cần chạy lại.

---

## 2. BÁO CÁO KHOA HỌC & TÀI LIỆU THUYẾT TRÌNH
* **[`BAO_CAO_DU_DOAN_TRE_CHUYEN_BAY.md`](file:///F:/Projects/Python/FlightDelayML/KQ/BAO_CAO_DU_DOAN_TRE_CHUYEN_BAY.md):**
  - Báo cáo khoa học chi tiết gồm 7 phần, giải thích sâu sắc về:
    - Cơ sở lý thuyết và lý do loại bỏ sự cố An ninh Sân bay (`SecurityDelay > 0`).
    - Vai trò của đặc trưng Dự báo Thời tiết Chuyên gia (`WeatherDelay`).
    - Công thức và ý nghĩa của 39 đặc trưng kỹ thuật (Vòng quay máy bay, Trạng thái sân bay, Lịch trình).
    - Phân tích hiện tượng Data Leakage và thời điểm dự đoán thực tế (1–2 tiếng trước cất cánh).
    - Bảng số liệu chi tiết $R^2$, MAE, RMSE, QWK, ROC-AUC.
* **[`SLIDES_THUYET_TRINH.md`](file:///F:/Projects/Python/FlightDelayML/KQ/SLIDES_THUYET_TRINH.md):**
  - Đề cương 12 slide thuyết trình tóm tắt đầy đủ để bạn copy vào PowerPoint bảo vệ đồ án/báo cáo.

---

## 3. DỮ LIỆU ĐÃ XỬ LÝ (CSV & PARQUET)
* **[`cleaned_flights.csv`](file:///F:/Projects/Python/FlightDelayML/KQ/cleaned_flights.csv) (89.1 MB):**
  - Toàn bộ 1,154,827 chuyến bay sạch sau khi tiền xử lý (12 tháng).
* **[`cleaned_flights_sample_20k.csv`](file:///F:/Projects/Python/FlightDelayML/KQ/cleaned_flights_sample_20k.csv) (1.54 MB):**
  - Mẫu 20,000 dòng sạch để mở nhanh bằng Excel / Google Sheets.
* **[`featured_dataset_sample_20k.csv`](file:///F:/Projects/Python/FlightDelayML/KQ/featured_dataset_sample_20k.csv) (6.82 MB):**
  - Mẫu 20,000 dòng chứa đầy đủ 90 cột đặc trưng kỹ thuật.
* **[`cleaned_flights.parquet`](file:///F:/Projects/Python/FlightDelayML/KQ/cleaned_flights.parquet) & [`featured_dataset.parquet`](file:///F:/Projects/Python/FlightDelayML/KQ/featured_dataset.parquet):**
  - Định dạng nhị phân nén tốc độ cao dùng cho huấn luyện mô hình.

---

## 4. CÁC BẢNG CHỈ SỐ ĐÁNH GIÁ (CSV)
* **[`dataset_summary.csv`](file:///F:/Projects/Python/FlightDelayML/KQ/dataset_summary.csv):** Tổng hợp số dòng trước/sau lọc, số máy bay, số tuyến bay.
* **[`regression_metrics.csv`](file:///F:/Projects/Python/FlightDelayML/KQ/regression_metrics.csv):** Bảng so sánh $R^2$, RMSE, MAE, sai số $\le 15$p, $\le 30$p của 10 cấu hình mô hình.
* **[`feature_importance.csv`](file:///F:/Projects/Python/FlightDelayML/KQ/feature_importance.csv):** Tỷ trọng đóng góp Feature Gain theo từng khối đặc trưng.
* **[`binary_classification_metrics.csv`](file:///F:/Projects/Python/FlightDelayML/KQ/binary_classification_metrics.csv):** Kết quả bài toán phân loại trễ D15 (> 15 phút).
* **[`severity_metrics.csv`](file:///F:/Projects/Python/FlightDelayML/KQ/severity_metrics.csv):** Kết quả phân loại 4 mức độ trễ (Severity Bands).

---

## 5. MÔ HÌNH HỌC MÁY ĐÃ HUẤN LUYỆN
* **[`model_regression_lgbm.joblib`](file:///F:/Projects/Python/FlightDelayML/KQ/model_regression_lgbm.joblib):** Mô hình hồi quy LightGBM tốt nhất ($R^2 = 0.4705$).
* **[`model_regression_xgb.joblib`](file:///F:/Projects/Python/FlightDelayML/KQ/model_regression_xgb.joblib):** Mô hình hồi quy XGBoost ($R^2 = 0.4688$).

---

## 6. HƯỚNG DẪN CHẠY THỬ NGHIỆM DỰ ĐOÁN (DEMO INFERENCE)
Mở PowerShell tại thư mục dự án và chạy lệnh:
```powershell
& ".venv\Scripts\python.exe" "KQ\demo_predict.py"
```
Script sẽ tự động nạp mô hình LightGBM và dự đoán trực tiếp trên các chuyến bay mẫu, in ra bảng so sánh giữa thực tế và dự báo kèm phân loại mức độ trễ.

