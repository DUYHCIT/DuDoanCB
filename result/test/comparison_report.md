# So sánh feature `is_peak` và `is_weekend`

## Kết quả

| Model | Feature count | R² | RMSE (min) | MAE (min) | Within 15min (%) | Within 30min (%) |
|---|---:|---:|---:|---:|---:|---:|
| With is_peak + is_weekend | 82 | 0.470462 | 31.2955 | 17.8205 | 68.05 | 86.00 |
| Without is_peak + is_weekend | 80 | 0.470046 | 31.3077 | 17.8114 | 67.98 | 86.03 |

**Kết luận theo R²:** Bản có đủ hai feature có R² cao hơn 0.000416 (0.0416 điểm phần trăm).

R² càng cao càng tốt trên tập Test. Delta được tính là
`R2_without - R2_with`; delta dương nghĩa là bỏ hai feature có R² cao hơn.
Chênh lệch này là so sánh trên cùng một holdout, không phải kiểm định ý nghĩa
thống kê.

## Thiết kế thí nghiệm

- Dữ liệu: `../../KQ/featured_dataset.parquet`
- Train: 954,159 chuyến, 2025-09-01 đến 2026-06-30
- Test: 200,668 chuyến, 2026-07-01 đến 2026-08-31
- Nhãn: `target_reg_clipped` (DepDelay được clip trong [-30, 180] phút)
- Bản đối chứng: toàn bộ 82 feature của notebook, gồm `is_peak` và
  `is_weekend`.
- Bản mới: bỏ riêng `is_peak` và `is_weekend`, giữ nguyên 80 feature còn lại.
- Thuật toán và tham số LightGBM giống nhau ở hai bản: 500 cây,
  learning_rate=0.05, num_leaves=63, random_state=42.
- Cả hai model được huấn luyện lại từ đầu trong cùng lần chạy và đánh giá trên
  cùng tập Test; phép so sánh chỉ thay đổi việc có/không có hai feature này.

## Giới hạn khi diễn giải

Đây là phép so sánh ablation trên pipeline hiện có, không thay đổi cách tạo
nhãn, cách chia thời gian, các feature khác hay dữ liệu thời tiết. Vì tập
feature còn giữ `WeatherDelay` và một số trường lịch sử, điểm số vẫn có các
giới hạn rò rỉ thông tin đã mô tả trong tài liệu quy trình. Kết quả không tự
động thể hiện chất lượng dự đoán triển khai trước giờ bay.

## Tệp trong thư mục này

- `comparison_metrics.csv`: các chỉ số trên tập Test của hai model.
- `model_with_is_peak_is_weekend.joblib`: model đối chứng 82 feature.
- `model_without_is_peak_is_weekend.joblib`: model mới 80 feature.
- `train_compare_calendar_features.py`: mã chạy lại thí nghiệm.
