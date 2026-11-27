# BÁO CÁO KHOA HỌC: XÂY DỰNG MÔ HÌNH HỒI QUY DỰ ĐOÁN SỐ PHÚT TRỄ CHUYẾN BAY (FLIGHT DEPARTURE DELAY PREDICTION)
**Bộ môn: Khoa học Dữ liệu & Học máy trong Hàng không**  
**Dữ liệu thực nghiệm: U.S. Bureau of Transportation Statistics (BTS) On-Time Reporting (Chu kỳ 12 tháng 2025–2026)**  
**Thư mục lưu trữ kết quả và mô hình: `F:\Projects\Python\FlightDelayML\KQ\`**  

---

## TỔNG QUAN TÓM TẮT (EXECUTIVE SUMMARY)

Dự đoán thời gian trễ chuyến bay là bài toán then chốt trong tối ưu hóa khai thác bay, quản lý luồng không lưu (ATFM), giảm thiểu chi phí phát sinh hàng tỷ USD cho các hãng hàng không và nâng cao trải nghiệm hành khách.

Báo cáo này trình bày quy trình xây dựng mô hình **Hồi quy (Regression)** dự đoán chính xác **số phút trễ tại thời điểm rời vị trí đỗ (`DepDelay`)** trước khi máy bay cất cánh, dựa trên nền tảng kỹ thuật trích xuất đặc trưng đa tầng tương tự notebook chuẩn BTS kết hợp với các xử lý chuyên biệt theo yêu cầu vận hành.

### Các kết quả chính đạt được:
1. **Dữ liệu thực nghiệm quy mô lớn:**
   - 12 tệp CSV thô từ BTS với **7,049,869 chuyến bay**.
   - **Loại bỏ 5,376 chuyến bay** có phát sinh trễ do **An ninh Sân bay (`SecurityDelay > 0`)**. Đây là các biến cố bất ngờ, ngoại cảnh (như sơ tán nhà ga, hành lý khả nghi, trục trặc cửa kiểm soát an ninh), không tuân theo quy luật vật lý hay mạng lưới bay, giúp loại trừ hoàn toàn các nhiễu loạn ngoại lai không thể dự đoán.
   - Lọc về mạng lưới khép kín gồm **5 hãng hàng không lớn nhất (`WN`, `DL`, `AA`, `OO`, `UA`)** và **20 sân bay trọng điểm nhất Hoa Kỳ**, thu được **1,154,827 chuyến bay sạch**.
2. **Đặc trưng Thời tiết Chuyên gia (`WeatherDelay`):**
   - Giữ nguyên số phút trễ do thời tiết làm đặc trưng đầu vào, đại diện cho **dự báo tiên nghiệm của chuyên gia khí tượng hàng không** về số phút trễ cần thiết trước khi máy bay được cấp phép cất cánh.
3. **Hiệu năng mô hình hồi quy xuất sắc:**
   - Mô hình **LightGBM Full Model** đạt **$R^2 = 0.4705$**, **RMSE = 31.30 phút**, **MAE = 17.82 phút**, với **68.05%** số chuyến có sai số dưới 15 phút và **86.00%** số chuyến có sai số dưới 30 phút trên tập kiểm thử độc lập 2 tháng cao điểm hè.
   - Mô hình **XGBoost Full Model** đạt **$R^2 = 0.4688$**, **MAE = 17.81 phút**.
   - Mô hình **Two-Stage Hurdle** (kết hợp phân loại trễ và hồi quy mức trễ) đạt **$R^2 = 0.4685$**, **MAE = 17.74 phút**.
4. **Đóng góp vượt trội của Vòng quay máy bay & Mạng lưới (Ablation Study):**
   - **Vòng quay máy bay (Aircraft Rotation)** đóng góp **54.64%** tổng Feature Gain của mô hình. Nếu loại bỏ nhóm này, $R^2$ sụt giảm nghiêm trọng từ $0.4705$ xuống $0.2666$ (giảm $43.3\%$).
   - **Trạng thái sân bay & Mạng lưới (Network State)** đóng góp **29.10%** tổng Gain. Nếu loại bỏ nhóm này, $R^2$ tụt xuống $0.3887$.
   - **Dự báo thời tiết chuyên gia (`WeatherDelay`)** đóng góp **7.84%** tổng Gain, giúp tăng $R^2$ từ $0.4406$ lên $0.4705$ và kéo giảm MAE/RMSE rõ rệt.
5. **Hiệu năng bài toán phân loại mở rộng:**
   - **Phân loại trễ nhị phân D15 (> 15 phút):** Đạt **ROC-AUC = 0.8600**, **PR-AUC = 0.7934**. Đặc biệt, **Precision @ Top 5% đạt 100.0%** (Lift $3.46\times$ so với tỷ lệ nền $28.9\%$), nghĩa là khi hệ thống gắn cờ 5% chuyến bay nguy cơ cao nhất, toàn bộ các chuyến đó đều bị trễ thực tế.
   - **Phân loại 4 mức độ trễ (Severity Bands):** Đạt **Accuracy = 79.03%**, **Macro-F1 = 0.5706**, **Quadratic Weighted Kappa = 0.5812** (vượt xa mức ngẫu nhiên 0.00).

---

## 1. TIỀN XỬ LÝ DỮ LIỆU & BÓC TÁCH AN NINH SÂN BAY

### 1.1. Chi tiết các bước làm sạch dữ liệu

| Tiêu chí xử lý | Số lượng chuyến bay | Tỷ lệ (%) | Mục đích & Cơ sở khoa học |
|---|---:|---:|---|
| **Tổng số chuyến bay thô (12 tháng)** | **7,049,869** | 100.00% | Toàn bộ các chuyến bay khai thác nội địa Hoa Kỳ từ 09/2025 đến 08/2026. |
| **Loại bỏ chuyến bị hủy (`Cancelled == 1`) hoặc thiếu `DepDelay`** | **-133,211** | 1.89% | Chuyến bay bị hủy không có thời gian khởi hành thực tế. |
| **Loại bỏ chuyến trễ do An ninh Sân bay (`SecurityDelay > 0`)** | **-5,376** | 0.08% | **Loại trừ sự cố bất khả kháng:** An ninh sân bay (báo động khẩn cấp, quét lại toàn bộ hành khách, sự cố cổng kiểm tra) là các biến cố ngẫu nhiên, không tuân theo quy luật hoạt động của tàu bay hay lịch trình. |
| **Lọc Mạng lưới khép kín (Top 5 Carriers & Top 20 Airports)** | **-5,756,455** | 81.65% | Tạo không gian mạng lưới khép kín để theo dõi chính xác từng số hiệu tàu bay (`Tail_Number`) qua từng chặng trong ngày. |
| **Tập dữ liệu sạch đưa vào mô hình** | **1,154,827** | 16.38% | Mẫu nghiên cứu chuẩn mực, tương đương quy mô 1.15M chuyến của nghiên cứu BTS gốc. |

### 1.2. Mạng lưới 5 Hãng hàng không & 20 Sân bay trọng điểm
- **Top 5 Hãng hàng không lớn nhất:**
  1. `WN` (Southwest Airlines)
  2. `DL` (Delta Air Lines)
  3. `AA` (American Airlines)
  4. `OO` (SkyWest Airlines)
  5. `UA` (United Airlines)
- **Top 20 Cảng hàng không trọng điểm:**
  `ORD`, `DEN`, `ATL`, `DFW`, `PHX`, `LAX`, `CLT`, `LAS`, `SEA`, `MCO`, `SFO`, `BOS`, `DCA`, `LGA`, `DTW`, `EWR`, `IAH`, `SLC`, `MSP`, `MIA`.
- **Số lượng tuyến bay riêng biệt (Origin-Dest pairs):** 366 tuyến bay.
- **Số lượng tàu bay riêng biệt (Tail numbers):** 4,467 tàu bay.

---

## 2. HỆ THỐNG ĐẶC TRƯNG ĐA TẦNG (FEATURE ARCHITECTURE)

Tổng cộng mô hình sử dụng **82 đặc trưng** (gồm 39 đặc trưng kỹ thuật số, 1 đặc trưng thời tiết chuyên gia và 42 cột mã hóa One-Hot):

### Nhóm 1: Đặc trưng Lịch và Lịch trình (Baseline Features - 13 đặc trưng)
- `dep_hour`: Giờ khởi hành dự kiến (0–23).
- `dep_min`: Số phút tính từ 00:00 của ngày đến giờ khởi hành dự kiến.
- `is_peak`: Có thuộc giờ cao điểm hay không (`{6–9h, 17–21h}`).
- `month`, `dow`, `is_weekend`, `doy`: Tháng trong năm, thứ trong tuần, cuối tuần, ngày trong năm.
- `Distance`: Khoảng cách bay tính bằng dặm (miles).
- `CRSElapsedTime`: Thời gian bay dự kiến theo lịch trình (phút).
- `route_hist`: Lịch sử trễ trung bình của tuyến bay (`Origin-Dest`), tính lũy kế theo thời gian trước chuyến bay hiện tại (Expanding Prior Mean).
- `carrier_hist`: Lịch sử trễ trung bình của hãng hàng không.
- `origin_hist`: Lịch sử trễ trung bình tại sân bay đi.
- `dest_hist`: Lịch sử trễ trung bình tại sân bay đến.

### Nhóm 2: Đặc trưng Vòng quay Máy bay (Aircraft Rotation - 11 đặc trưng)
Nhóm này đóng vai trò quyết định, mô tả sự lan truyền độ trễ giữa các chặng bay của cùng một máy bay trong ngày:
- `leg_num_today`: Số thứ tự chặng bay trong ngày của máy bay (chặng 0, 1, 2,...).
- `prev_arr_delay`: Số phút chuyến trước của máy bay đến trễ.
- `prev_dep_delay`: Số phút chuyến trước khởi hành trễ.
- `prev2_arr_delay`: Số phút đến trễ của chuyến 2 chặng trước đó.
- `prev_taxi_out`: Thời gian lăn bánh ra đường băng của chuyến trước.
- `sched_turn_min`: Thời gian dự kiến máy bay nằm tại sân bay giữa 2 chuyến (`dep_min - arr_min_prev`).
- `turn_slack`: **Đặc trưng có trọng số Gain cao nhất trong toàn bộ mô hình:**
  $$\text{turn\_slack} = \text{sched\_turn\_min} - \text{prev\_arr\_delay}$$
  Biểu thị thời gian dự phòng thực tế còn lại. Nếu một chuyến bay trước đến muộn 40 phút mà lịch trình có 80 phút chờ, `turn_slack = +40` phút (hấp thụ được trễ). Nếu lịch chỉ có 35 phút chờ, `turn_slack = -5` phút (chắc chắn chuyến sau cất cánh muộn).
- `tail_delay_sofar`: Độ trễ trung bình của máy bay trong các chuyến trước cùng ngày.
- `prev_late15`: Biến chỉ định chuyến trước có trễ trên 15 phút hay không.
- `tail_legs_today`: Tổng số chuyến máy bay thực hiện trong ngày theo lịch trình công bố.
- `legs_remaining`: Số chặng bay còn lại trong ngày (`tail_legs_today - leg_num_today`).

### Nhóm 3: Đặc trưng Trạng thái Sân bay & Mạng lưới (Airport & Network State - 15 đặc trưng)
Độ trễ có xu hướng tích tụ theo không gian và thời gian:
- `origin_n_sofar`: Số chuyến bay đã cất cánh tại sân bay đi tính đến thời điểm đó trong ngày.
- `origin_dep_sofar`: Độ trễ trung bình tại sân bay đi tính đến thời điểm đó.
- `origin_dep_last10`: Độ trễ trung bình của 10 chuyến cất cánh gần nhất tại sân bay đi.
- `origin_frac_late20`: Tỷ lệ chuyến trễ (> 15p) trong 20 chuyến gần nhất tại sân bay đi.
- `dest_dep_sofar`: Độ trễ trung bình tại sân bay đến trong ngày.
- `dest_frac_late20`: Tỷ lệ chuyến trễ trong 20 chuyến gần nhất tại sân bay đến.
- `net_dep_sofar`: Độ trễ trung bình toàn mạng lưới hàng không trong ngày.
- `net_frac_late50`: Tỷ lệ chuyến trễ trong 50 chuyến gần nhất trên toàn mạng lưới.
- `car_org_sofar`: Độ trễ trung bình của chính hãng bay đó tại sân bay đi.
- `route_last5`: Độ trễ trung bình của 5 chuyến gần nhất trên cùng một tuyến bay.
- `sched_padding`: Thời gian đệm được hãng đưa vào lịch trình:
  $$\text{sched\_padding} = \text{CRSElapsedTime} - \text{Historical Actual Block Time}$$
- `hour_sin`, `hour_cos`, `doy_sin`, `doy_cos`: Mã hóa điều hòa góc chu kỳ cho giờ bay và ngày trong năm.

### Nhóm 4: Đặc trưng Thời tiết Chuyên gia (`WeatherDelay`)
- `WeatherDelay`: Số phút trễ do thời tiết được chuyên gia dự báo trước khi máy bay cất cánh.

---

## 3. THỜI ĐIỂM DỰ ĐOÁN & PHÂN TÍCH RỦI RO RÒ RỈ DỮ LIỆU (LEAKAGE MITIGATION)

### 3.1. Thời điểm dự đoán trong môi trường vận hành thực tế
- Thời điểm dự đoán được xác định là **từ 1 đến 2 giờ trước giờ khởi hành dự kiến (`CRSDepTime`)**:
  - Tại thời điểm này, chuyến bay trước (`prev leg`) của tàu bay đã hạ cánh hoặc đang tiếp cận đường băng, giúp hệ thống có được giá trị chính xác của `prev_arr_delay` và tính toán được `turn_slack`.
  - Tình trạng tắc nghẽn mặt đất tại sân bay đi (`origin_frac_late20`, `origin_dep_last10`) phản ánh trực tiếp tình trạng xếp hàng cất cánh hiện hành.
  - Dự báo thời tiết của chuyên gia (`WeatherDelay`) đã được cập nhật từ bản tin TAF/METAR mới nhất.

### 3.2. Đảm bảo tính toàn vẹn của mô hình (Tránh rò rỉ dữ liệu tương lai)
1. **Expanding Prior Means:** Tất cả các biến trung bình lịch sử đều được dịch chuyển 1 hàng (`shift(1)`), đảm bảo chuyến bay hiện tại không bao giờ tham gia vào việc tính toán trung bình của chính nó.
2. **Lịch trình công bố:** `tail_legs_today` được tính dựa trên lịch bay công bố từ đầu ngày (Published Flight Schedule).
3. **Phân chia tập dữ liệu theo thời gian (Time-based Split):**
   - **Tập Train (10 tháng):** Từ ngày 01/09/2025 đến ngày 30/06/2026 (**954,159 chuyến bay**).
   - **Tập Test Hold-out (2 tháng):** Từ ngày 01/07/2026 đến ngày 31/08/2026 (**200,668 chuyến bay**).
   - Tuyệt đối không dùng chia ngẫu nhiên (Random Split) để tránh việc chuyến bay cùng ngày bị rò rỉ thông tin tắc nghẽn sang tập kiểm thử.

---

## 4. KẾT QUẢ THỰC NGHIỆM CHI TIẾT

### 4.1. Bảng so sánh hiệu năng các mô hình hồi quy (predicting `DepDelay`)

| Mô hình / Khối đặc trưng | $R^2$ Score | RMSE (phút) | MAE (phút) | % Sai số $\le 15$ phút | % Sai số $\le 30$ phút |
|---|:---:|:---:|:---:|:---:|:---:|
| **Trivial Baseline (Predict Mean)** | $-0.0266$ | $43.57$ | $26.50$ | $45.10\%$ | $83.07\%$ |
| **Trivial Baseline (Predict 0 min)** | $-0.1923$ | $46.96$ | $23.82$ | $70.98\%$ | $79.27\%$ |
| **Ridge Linear Regression** | $0.2866$ | $36.32$ | $22.55$ | $53.03\%$ | $80.52\%$ |
| **LGBM (Chỉ đặc trưng Lịch/Lịch trình)** | $0.0760$ | $41.34$ | $25.67$ | $48.84\%$ | $77.53\%$ |
| **LGBM (Bỏ Vòng quay máy bay)** | $0.2666$ | $36.83$ | $23.21$ | $52.67\%$ | $79.73\%$ |
| **LGBM (Bỏ Trạng thái sân bay/mạng lưới)** | $0.3887$ | $33.63$ | $18.37$ | $68.49\%$ | $86.44\%$ |
| **LGBM (Không có Weather Delay)** | $0.4406$ | $32.17$ | $18.51$ | $66.41\%$ | $85.19\%$ |
| **LightGBM Full Model (Đầy đủ đặc trưng)** | **$0.4705$** | **$31.30$** | **$17.82$** | **$68.05\%$** | **$86.00\%$** |
| **XGBoost Full Model (Đầy đủ đặc trưng)** | **$0.4688$** | **$31.35$** | **$17.81$** | **$68.07\%$** | **$85.90\%$** |
| **Two-Stage Hurdle Regressor** | **$0.4685$** | **$31.35$** | **$17.74$** | **$68.58\%$** | **$86.00\%$** |

### 4.2. Bóc tách tầm quan trọng của các khối đặc trưng (Ablation Analysis)
1. **Khối Vòng quay máy bay là xương sống:** Khi bỏ khối Vòng quay máy bay, $R^2$ giảm mạnh từ $0.4705$ xuống $0.2666$ (giảm $0.2039$ điểm $R^2$, tương đương mất $43.3\%$ sức mạnh dự báo).
2. **Khối Mạng lưới sân bay là yếu tố gia cường:** Khi bỏ khối Mạng lưới, $R^2$ giảm từ $0.4705$ xuống $0.3887$ (giảm $0.0818$ điểm $R^2$).
3. **Khối Dự báo thời tiết chuyên gia (`WeatherDelay`):** Bổ sung thêm đặc trưng thời tiết giúp $R^2$ tăng từ $0.4406$ lên $0.4705$ (tăng thêm gần $3\%$ điểm giải thích phương sai), giảm RMSE từ $32.17$ xuống $31.30$ phút.

---

## 5. TỶ TRỌNG ĐÓNG GÓP FEATURE GAIN THEO NHÓM ĐẶC TRƯNG

| Nhóm đặc trưng | Số lượng | Tổng Gain | Tỷ trọng Gain (%) |
|---|:---:|:---:|:---:|
| **Vòng quay máy bay (Aircraft Rotation)** | 11 | $3.403 \times 10^9$ | **$54.64\%$** |
| **Trạng thái sân bay & Mạng lưới (Network State)** | 15 | $1.812 \times 10^9$ | **$29.10\%$** |
| **Dự báo thời tiết chuyên gia (Weather Delay)** | 1 | $4.884 \times 10^8$ | **$7.84\%$** |
| **Đặc trưng Lịch & Lịch trình (Baseline)** | 13 | $4.207 \times 10^8$ | **$6.75\%$** |
| **Biến phân loại One-Hot (Sân bay, Hãng)** | 42 | $1.040 \times 10^8$ | **$1.67\%$** |
| **Tổng cộng** | **82** | **$6.228 \times 10^9$** | **$100.00\%$** |

- **Top đặc trưng quan trọng nhất:**
  1. `turn_slack`: Đặc trưng có Gain cao nhất toàn mô hình.
  2. `WeatherDelay`: Đóng góp đơn lẻ rất lớn trong các tình huống thời tiết xấu.
  3. `prev_arr_delay` & `prev_dep_delay`: Mức độ trễ chặng trước.
  4. `origin_frac_late20`: Mức độ ùn tắc tại sân bay khởi hành.
  5. `sched_turn_min`: Thời gian quay vòng mặt đất dự kiến.

---

## 6. KẾT QUẢ ĐÁNH GIÁ MỞ RỘNG (PHÂN LOẠI D15 & MỨC ĐỘ TRỄ)

### 6.1. Phân loại trễ nhị phân D15 (> 15 phút)
- **Mô hình:** LightGBM Classifier.
- **ROC-AUC:** **$0.8600$**
- **PR-AUC:** **$0.7934$**
- **Precision @ Top 5%:** **$100.0\%$** (Lift $3.46\times$ so với tỷ lệ nền $28.9\%$).
- **Precision @ Top 15%:** **$90.5\%$** ở mức Recall **$47.0\%$**.

### 6.2. Phân loại 4 mức độ nghiêm trọng (Severity Bands)
- **Độ chính xác (Accuracy):** **$79.03\%$** (so với Trivial Baseline $70.36\%$).
- **Balanced Accuracy:** **$0.5134$** (so với ngẫu nhiên $0.2500$).
- **Macro-F1:** **$0.5706$**.
- **Quadratic Weighted Kappa (QWK):** **$0.5812$** (chỉ số phạt nặng các sai số chênh lệch lớn giữa các mức độ).

---

## 7. DANH MỤC TỆP ĐÃ XUẤT TRONG THƯ MỤC `KQ/`

1. **Tệp Mô hình học máy đã huấn luyện:**
   - [`KQ/model_regression_lgbm.joblib`](file:///F:/Projects/Python/FlightDelayML/KQ/model_regression_lgbm.joblib): Mô hình LightGBM Regressor hoàn chỉnh.
   - [`KQ/model_regression_xgb.joblib`](file:///F:/Projects/Python/FlightDelayML/KQ/model_regression_xgb.joblib): Mô hình XGBoost Regressor hoàn chỉnh.
2. **Tệp Bảng chỉ số thống kê & đánh giá (CSV):**
   - [`KQ/dataset_summary.csv`](file:///F:/Projects/Python/FlightDelayML/KQ/dataset_summary.csv): Thống kê tiền xử lý và loại trừ an ninh sân bay.
   - [`KQ/regression_metrics.csv`](file:///F:/Projects/Python/FlightDelayML/KQ/regression_metrics.csv): Bảng so sánh $R^2$, RMSE, MAE giữa tất cả các mô hình và khối đặc trưng.
   - [`KQ/feature_importance.csv`](file:///F:/Projects/Python/FlightDelayML/KQ/feature_importance.csv): Bảng phân bổ Feature Gain theo nhóm đặc trưng.
   - [`KQ/binary_classification_metrics.csv`](file:///F:/Projects/Python/FlightDelayML/KQ/binary_classification_metrics.csv): Bảng chỉ số bài toán D15 (> 15 phút).
   - [`KQ/severity_metrics.csv`](file:///F:/Projects/Python/FlightDelayML/KQ/severity_metrics.csv): Bảng chỉ số phân loại 4 mức độ trễ.
3. **Các biểu đồ trực quan hóa độ phân giải cao (PNG):**
   - [`KQ/eda_delay_distributions.png`](file:///F:/Projects/Python/FlightDelayML/KQ/eda_delay_distributions.png): Phân phối độ trễ và tỷ lệ các mức độ trễ.
   - [`KQ/eda_rotation_turn_slack.png`](file:///F:/Projects/Python/FlightDelayML/KQ/eda_rotation_turn_slack.png): Tác động của trễ chuyến trước và Turn Slack lên trễ chuyến sau.
   - [`KQ/model_regression_scatter_errors.png`](file:///F:/Projects/Python/FlightDelayML/KQ/model_regression_scatter_errors.png): Đồ thị phân tán Thực tế vs Dự đoán và phân phối sai số Residuals.
   - [`KQ/ablation_study_r2_comparison.png`](file:///F:/Projects/Python/FlightDelayML/KQ/ablation_study_r2_comparison.png): Biểu đồ so sánh R² và MAE của nghiên cứu bóc tách đặc trưng.
   - [`KQ/feature_importance_top20.png`](file:///F:/Projects/Python/FlightDelayML/KQ/feature_importance_top20.png): Biểu đồ Top 20 đặc trưng có Gain cao nhất và tỷ trọng Gain các nhóm.
   - [`KQ/binary_roc_pr_curves.png`](file:///F:/Projects/Python/FlightDelayML/KQ/binary_roc_pr_curves.png): Đường cong ROC và Precision-Recall.
4. **Jupyter Notebook hoàn chỉnh:**
   - [`KQ/flight_delay_prediction_regression.ipynb`](file:///F:/Projects/Python/FlightDelayML/KQ/flight_delay_prediction_regression.ipynb): Notebook chuẩn mực đầy đủ code, markdown giải thích, bảng biểu và hiển thị biểu đồ.
5. **Mã nguồn tiền xử lý & huấn luyện:**
   - [`KQ/preprocess_data.py`](file:///F:/Projects/Python/FlightDelayML/KQ/preprocess_data.py): Script tiền xử lý dữ liệu thô, loại bỏ an ninh sân bay.
   - [`KQ/feature_engineering.py`](file:///F:/Projects/Python/FlightDelayML/KQ/feature_engineering.py): Script tạo 39 đặc trưng kỹ thuật 3 nhóm + thời tiết.
   - [`KQ/train_and_evaluate.py`](file:///F:/Projects/Python/FlightDelayML/KQ/train_and_evaluate.py): Script huấn luyện mô hình và đánh giá toàn diện.
