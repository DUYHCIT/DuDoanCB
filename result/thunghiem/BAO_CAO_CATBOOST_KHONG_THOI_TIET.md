# CatBoost không dùng thời tiết: kết quả thực nghiệm

## Mục tiêu và cách đọc kết quả

Mục tiêu là dự đoán `DepDelay` tính bằng phút. Nhãn hồi quy dùng cột `target_reg_clipped`, tức độ trễ đã giới hạn ở khoảng `[-30, 180]` phút theo thiết kế của bộ dữ liệu. Đây là giới hạn của nhãn, không phải giới hạn đầu ra sau dự đoán. Biến thời tiết bị loại hoàn toàn khỏi đầu vào. CatBoost thay thế mô hình Hurdle hai giai đoạn trong thí nghiệm mới; LightGBM được huấn luyện lại trên cùng kỳ dữ liệu và cùng thông tin đầu vào khả dụng để làm đối chứng công bằng hơn.

## Thiết kế thực nghiệm

- Dữ liệu: `KQ/featured_dataset.parquet`, 1,154,827 chuyến bay từ 2025-09-01 đến 2026-08-31.
- Huấn luyện và chọn số vòng lặp: các chuyến trước 2026-06-01 (855,373 dòng); validation theo tháng 06/2026 (98,786 dòng).
- Đánh giá cuối: 2026-07-01 đến 2026-08-31 (200,668 dòng), không dùng để chọn mô hình hay số vòng lặp.
- Cùng một nhãn, ranh giới thời gian và nhóm đặc trưng cho hai mô hình. CatBoost nhận `Origin`, `Dest`, `Reporting_Airline` dạng categorical gốc; LightGBM dùng các cột one-hot đã có. Không dùng các biến số lượng chuyến còn lại trong ngày (`tail_legs_today`, `legs_remaining`) vì chúng nhìn trước toàn bộ ngày.
- Sau khi chọn số vòng lặp trên validation, mỗi mô hình được huấn luyện lại bằng toàn bộ dữ liệu đến hết tháng 06 trước khi dự đoán tập kiểm tra.

Đầu vào CatBoost gồm 40 đặc trưng: lịch trình, lịch sử chuyến bay/sân bay/mạng lưới và ba biến phân loại gốc. Các trường nhãn và biến sinh từ kết quả chuyến bay hiện tại không nằm trong danh sách đầu vào.

## Pipeline thực nghiệm

Quy trình được thiết kế theo thứ tự thời gian để tách rõ giai đoạn chọn mô hình và đánh giá cuối. Trước hết, dữ liệu chuyến bay được kiểm tra và xác định nhãn hồi quy `target_reg_clipped`; các biến thời tiết, nhãn/phân lớp và số chuyến tương lai trong ngày được loại khỏi tập đầu vào. CatBoost dùng trực tiếp ba biến phân loại `Origin`, `Dest`, `Reporting_Airline`, không cần chuẩn hóa thang đo như các mô hình tuyến tính.

Tiếp theo, dữ liệu được chia thành tập huấn luyện đến hết tháng 5/2026, validation tháng 6/2026 và holdout tháng 7–8/2026. Validation được dùng để chọn số vòng lặp với tiêu chí MAE và dừng sớm; sau lựa chọn, mô hình được huấn luyện lại trên dữ liệu đến hết tháng 6. Holdout chỉ được dùng ở bước cuối để tính MAE, RMSE, R², tỷ lệ dự đoán trong ngưỡng sai số, đồng thời phân tích theo tháng và theo mức trễ. Các baseline và LightGBM được báo cáo để đặt kết quả CatBoost vào bối cảnh.

![Pipeline thực nghiệm CatBoost theo thời gian](./pipeline_catboost.png)

*Pipeline thực nghiệm CatBoost dự đoán độ trễ khởi hành. Bản vector có thể dùng khi cần phóng to hoặc dàn trang: `pipeline_catboost.svg`.*

Lưu ý: đây là pipeline của **thiết kế thực nghiệm và đánh giá**, không phải một khẳng định rằng toàn bộ bước đã được đóng gói bằng `sklearn.Pipeline`. Dữ liệu lịch sử thiếu timestamp công bố nên mức sẵn có tại thời điểm dự đoán vẫn cần được xác nhận trước khi diễn giải như một hệ thống thời gian thực.

## Kết quả

| Mô hình | Validation MAE | Validation RMSE | Validation R² | Test MAE | Test RMSE | Test R² | Sai số test ±15 phút | Fit tổng (phút) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CatBoost | 16.53 | 29.88 | 0.4614 | 18.26 | 32.08 | 0.4437 | 67.49% | 7.87 |
| LightGBM | 16.59 | 29.90 | 0.4604 | 18.49 | 32.15 | 0.4411 | 66.67% | 0.60 |
| Baseline (trung bình) | — | — | — | 26.50 | 43.57 | -0.0266 | 45.10% | 0.00 |
| Baseline (trung vị) | — | — | — | 23.98 | 47.80 | -0.2352 | 69.54% | 0.00 |

CatBoost có MAE trên tập kiểm tra 0.23 phút thấp hơn LightGBM; chênh lệch này nhỏ, chưa đủ cơ sở để xem là cải thiện có ý nghĩa nghiệp vụ. Đổi lại, thời gian fit CatBoost gấp khoảng 13.1 lần LightGBM trong lần chạy này. So với baseline trung vị, CatBoost giảm MAE 5.72 phút và tăng R² từ -0.2352 lên 0.4437, nhưng tỷ lệ dự đoán trong ±15 phút thấp hơn 2.05 điểm phần trăm. Điều này cho thấy MAE/R² và tỷ lệ gần đúng phản ánh các khía cạnh khác nhau của phân phối sai số.

Số vòng được chọn: CatBoost 1,200, LightGBM 1,009. CatBoost chạm giới hạn 1,200 vòng mà chưa dừng sớm; kết quả ở giới hạn này có thể còn phụ thuộc vào số vòng lặp. LightGBM dừng sớm trên validation. Các chỉ số đầy đủ và thời gian dự đoán nằm trong `catboost_metrics.csv`; tách kết quả tháng 7 và tháng 8 ở `catboost_test_by_month.csv`.

### Mức ổn định theo thời gian

| Tháng kiểm tra | Số chuyến | MAE (phút) | RMSE (phút) | R² |
|---|---:|---:|---:|---:|
| 2026-07 | 101,225 | 18.82 | 32.86 | 0.4318 |
| 2026-08 | 99,443 | 17.70 | 31.25 | 0.4555 |

### Diễn giải đặc trưng

Năm biến có mức độ sử dụng cao nhất theo CatBoost: `turn_slack` (20.1%), `sched_turn_min` (17.7%), `dest_frac_late20` (9.9%), `origin_frac_late20` (6.0%), `prev_arr_delay` (4.9%). Đây là độ quan trọng theo cách mô hình sử dụng biến, không chứng minh quan hệ nhân quả. Bảng đầy đủ nằm ở `catboost_feature_importance.csv`.

### Hành vi sai số

`catboost_error_by_delay_group.csv` phân rã lỗi theo mức trễ thực tế. Đặc biệt, nhóm trễ lớn thường khó dự báo chỉ từ các biến lịch trình và lịch sử; không nên che khuất nhóm này bằng chỉ số trung bình chung. Biểu đồ thực tế-dự đoán và phân phối phần dư được lưu tại `catboost_sai_so.png`.

| Nhóm trễ thực tế | Số chuyến | MAE (phút) | RMSE (phút) | R² |
|---|---:|---:|---:|---:|
| DepDelay <= 0 | 105,587 | 11.43 | 15.44 | -23.6334 |
| 0 < DepDelay <= 15 | 37,090 | 10.24 | 15.83 | -12.7373 |
| 15 < DepDelay <= 60 | 33,359 | 17.07 | 22.29 | -2.0900 |
| DepDelay > 60 | 24,632 | 61.22 | 79.43 | -2.3922 |

Các R² tính riêng trong từng nhóm có thể âm mạnh vì biến thiên nhãn bên trong nhóm nhỏ; nên đọc các R² này như mô tả chẩn đoán, không so sánh chúng trực tiếp với R² toàn tập. Nhóm được xác định từ `DepDelay` gốc; sai số được tính trên nhãn hồi quy đã clip.

## Giới hạn và kết luận

Kết quả cho biết mô hình tổng quát hóa trên hai tháng tương lai trong cùng nguồn dữ liệu; không phải bằng chứng về hiệu năng triển khai thực tế. Dù đã bỏ biến thời tiết và các biến đếm số chuyến tương lai trong ngày, dữ liệu đặc trưng lịch sử được dựng trước khi chia tập. Nguồn không lưu thời điểm công bố của từng quan sát trễ, nên chưa thể khẳng định mọi biến trễ của chuyến trước đã có sẵn tại thời điểm dự đoán. Muốn tuyên bố dự báo thời gian thực cần tái tạo lịch sử theo thời điểm phát hành và kiểm thử trên feed có timestamp.

So sánh CatBoost-LightGBM ở đây trả lời câu hỏi thực dụng: thay Hurdle bằng CatBoost có cải thiện lỗi trên holdout tương lai, khi thời tiết không được sử dụng, hay không. Ở cấu hình hiện tại, CatBoost tốt hơn một chút về chỉ số nhưng chưa tạo lợi thế đủ lớn để biện minh cho thời gian fit cao hơn nếu tốc độ huấn luyện là yêu cầu chính. Chỉ nên chọn CatBoost khi lợi ích nhỏ này được xác nhận trên thêm các kỳ tương lai và phù hợp chi phí vận hành.

## Tệp được tạo

- `flight_delay_catboost_no_weather.ipynb`: notebook thực nghiệm và kết quả.
- `train_catboost_no_weather.py`: mã tái lập huấn luyện và đánh giá.
- `catboost_no_weather.cbm`: mô hình CatBoost đã huấn luyện.
- `catboost_metrics.csv`, `catboost_feature_importance.csv`, `catboost_test_predictions.csv`: chỉ số, độ quan trọng và dự đoán holdout.
- `so_sanh_mo_hinh.png`, `catboost_feature_importance.png`, `catboost_sai_so.png`: hình so sánh và chẩn đoán.
- `pipeline_catboost.png` (300 dpi) và `pipeline_catboost.svg`: sơ đồ pipeline chèn vào báo cáo.

**Thiết lập CatBoost:** depth=8, learning rate=0.05, L2=5, patience=120 vòng, giới hạn 1,200 vòng; vòng tốt nhất trên validation=1,200. CatBoost chạm giới hạn 1,200 vòng mà chưa dừng sớm; kết quả ở giới hạn này có thể còn phụ thuộc vào số vòng lặp. Random seed=42; môi trường sử dụng 8 luồng.
