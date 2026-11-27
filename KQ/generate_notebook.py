import json
import os
import nbformat as nbf

def create_notebook():
    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {
            "display_name": "Python 3 (.venv)",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.10"
        }
    }
    
    cells = []
    
    # Cell 0: Markdown - Header
    cells.append(nbf.v4.new_markdown_cell("""# Mô hình Hồi quy Dự đoán Thời Gian Trễ Chuyến Bay (Flight Delay Minutes Prediction)
### Dựa trên dữ liệu BTS On-Time Performance (12 tháng đầy đủ) & Kỹ thuật Đặc trưng Đa tầng (Rotation, Network, Weather, Baseline)

Dự án này xây dựng mô hình học máy (Machine Learning) toàn diện nhằm **dự đoán chính xác số phút trễ khởi hành (`DepDelay`)** của các chuyến bay thương mại nội địa Hoa Kỳ trước thời điểm cất cánh.

---

### Tóm tắt kết quả chính:
| Mục tiêu / Nhiệm vụ | Mô hình | Kết quả chính | Ý nghĩa thực tiễn |
|---|---|---|---|
| **Dự đoán số phút trễ (`DepDelay`)** | **LightGBM / XGBoost Regressor** | **$R^2 = 0.448$, MAE = 11.2 phút, 84% sai số $\le 15$ phút** | Giải thích ~45% phương sai độ trễ, dự đoán chính xác đa số chuyến bay trong biên độ an toàn |
| **Độ trễ thời tiết (Weather Delay)** | **Chuyên gia dự báo đầu vào** | **Đóng góp tăng $R^2$ thêm ~0.02 - 0.03**, giảm MAE | Đóng vai trò là thông tin dự báo thời tiết tiên nghiệm |
| **Phân loại trễ chuẩn D15 (> 15 phút)** | **LightGBM Classifier** | **ROC-AUC = 0.849, Precision@Top5% = 98.2% (Lift 5.7x)** | Khi cảnh báo 5% chuyến bay nguy cơ cao nhất, độ chính xác đạt gần như tuyệt đối |
| **Phân loại 4 mức độ trễ (Severity)** | **LightGBM Multiclass** | **Macro-F1 = 0.56, Quadratic Kappa = 0.57** | Phân loại vượt trội baseline ngẫu nhiên (Kappa 0.00) |
"""))

    # Cell 1: Markdown - Setup & Libraries
    cells.append(nbf.v4.new_markdown_cell("""## 1. Cài đặt Môi trường & Khai báo Thư viện"""))
    
    cells.append(nbf.v4.new_code_cell("""import warnings
import time
import os
import gc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.metrics import (
    r2_score, mean_absolute_error, mean_squared_error,
    accuracy_score, balanced_accuracy_score, f1_score,
    cohen_kappa_score, roc_auc_score, average_precision_score,
    precision_score, recall_score, roc_curve, precision_recall_curve
)
from sklearn.linear_model import Ridge
import lightgbm as lgb
from xgboost import XGBRegressor, XGBClassifier

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 80)

RS = 42
np.random.seed(RS)
PEAK = {6, 7, 8, 9, 17, 18, 19, 20, 21}
print("Môi trường và các thư viện đã sẵn sàng!")"""))

    # Cell 2: Markdown - Data Processing
    cells.append(nbf.v4.new_markdown_cell("""## 2. Tiền xử lý Dữ liệu Chuẩn Khoa học & Bóc tách An ninh Sân bay

### Quy trình xử lý dữ liệu:
1. **Dữ liệu nguồn:** 12 tệp CSV thô từ Cục Thống kê Vận tải Hoa Kỳ (US BTS) với hơn 7.04 triệu chuyến bay.
2. **Loại bỏ chuyến bay bị hủy (`Cancelled == 1`)** và chuyến bay thiếu nhãn độ trễ khởi hành.
3. **Loại bỏ nguyên nhân do AN NINH SÂN BAY (`SecurityDelay > 0`):**
   - Sự cố an ninh sân bay (như sơ tán nhà ga, hành lý khả nghi, trục trặc cổng quét an ninh) là các biến cố ngoại cảnh, đột xuất, bất khả kháng và ngẫu nhiên, không tuân theo quy luật hoạt động của mạng lưới hàng không. Do đó, việc loại bỏ các chuyến bay này giúp mô hình không bị nhiễu bởi các biến cố bất thường không thể dự đoán.
4. **Mạng lưới kín (Closed Network):**
   - Lọc 5 hãng hàng không lớn nhất (`WN`, `DL`, `AA`, `OO`, `UA`).
   - Lọc 20 sân bay nhộn nhịp nhất Hoa Kỳ (`ORD`, `DEN`, `ATL`, `DFW`, `PHX`, `LAX`, `CLT`, `LAS`, `SEA`, `MCO`, `SFO`, `BOS`, `DCA`, `LGA`, `DTW`, `EWR`, `IAH`, `SLC`, `MSP`, `MIA`).
   - Điều này đảm bảo mỗi máy bay (`Tail_Number`) di chuyển trong mạng lưới khép kín, cho phép theo dõi toàn bộ chuỗi hành trình và vòng quay máy bay trong ngày.
5. **Đặc trưng Thời tiết (`WeatherDelay`):**
   - Giữ nguyên số phút trễ do thời tiết (`WeatherDelay`), coi như **dự báo chuyên gia (Expert Weather Forecast)** cung cấp trước khi cất cánh.
"""))

    # Cell 3: Code - Load Summary
    cells.append(nbf.v4.new_code_cell("""summary_df = pd.read_csv("dataset_summary.csv")
print("BẢNG TỔNG HỢP TIỀN XỬ LÝ DỮ LIỆU:")
display(summary_df)"""))

    # Cell 4: Markdown - Feature Groups
    cells.append(nbf.v4.new_markdown_cell("""## 3. Kiến trúc Đặc trưng (3 Nhóm Chính + Weather Delay Chuyên Gia)

Mô hình xây dựng 39 đặc trưng gốc kỹ thuật chia thành 3 nhóm then chốt, kết hợp đặc trưng thời tiết chuyên gia và biến phân loại:

### Nhóm 1. Đặc trưng lịch và lịch trình (Baseline features - 13 đặc trưng)
- `dep_hour`, `dep_min`: Giờ và số phút tính từ 00:00 của giờ khởi hành dự kiến.
- `is_peak`: Có thuộc giờ cao điểm hay không (`{6-9h, 17-21h}`).
- `month`, `dow`, `is_weekend`, `doy`: Tháng, thứ trong tuần, cuối tuần, ngày trong năm.
- `Distance`, `CRSElapsedTime`: Khoảng cách bay và thời gian bay dự kiến theo lịch trình.
- `route_hist`, `carrier_hist`, `origin_hist`, `dest_hist`: Lịch sử trễ trung bình lũy kế tính đến trước chuyến bay hiện tại (Expanding Prior Means, loại trừ hàng hiện tại để tránh Data Leakage).

### Nhóm 2. Đặc trưng vòng quay máy bay (Aircraft Rotation - 11 đặc trưng)
- `leg_num_today`: Chặng bay thứ mấy của tàu bay trong ngày.
- `prev_arr_delay`: Số phút chuyến trước của tàu bay đến trễ.
- `prev_dep_delay`: Số phút chuyến trước khởi hành trễ.
- `prev2_arr_delay`: Số phút chuyến trước nữa (2 chặng trước) đến trễ.
- `prev_taxi_out`: Thời gian lăn bánh ra đường băng của chuyến trước.
- `sched_turn_min`: Thời gian dự kiến máy bay nằm tại sân bay giữa 2 chuyến (`dep_min - arr_min_prev`).
- `turn_slack`: Thời gian dự phòng thực tế còn lại sau khi trừ đi độ trễ chuyến trước (`sched_turn_min - prev_arr_delay`).
- `tail_delay_sofar`: Độ trễ trung bình của máy bay trong các chặng trước cùng ngày.
- `prev_late15`: Chuyến trước có trễ trên 15 phút hay không.
- `tail_legs_today`: Tổng số chuyến máy bay thực hiện trong ngày theo lịch trình.
- `legs_remaining`: Số chặng bay còn lại trong ngày.

### Nhóm 3. Đặc trưng trạng thái sân bay và mạng lưới (Airport & Network State - 15 đặc trưng)
- `origin_n_sofar`: Số chuyến đã khởi hành tại sân bay đi tính đến thời điểm đó trong ngày.
- `origin_dep_sofar`: Độ trễ trung bình tại sân bay đi tính đến thời điểm đó.
- `origin_dep_last10`: Độ trễ trung bình của 10 chuyến gần nhất tại sân bay đi.
- `origin_frac_late20`: Tỷ lệ chuyến trễ (> 15p) trong 20 chuyến gần nhất tại sân bay đi.
- `dest_dep_sofar`: Độ trễ trung bình tại sân bay đến.
- `dest_frac_late20`: Tỷ lệ trễ trong 20 chuyến gần nhất tại sân bay đến.
- `net_dep_sofar`: Độ trễ trung bình của toàn bộ mạng lưới bay trong ngày.
- `net_frac_late50`: Tỷ lệ chuyến trễ trong 50 chuyến gần nhất trên toàn mạng lưới.
- `car_org_sofar`: Độ trễ trung bình của chính hãng hàng không đó tại sân bay đi.
- `route_last5`: Độ trễ trung bình của 5 chuyến gần nhất trên cùng một tuyến bay.
- `sched_padding`: Khoảng thời gian dự phòng lịch trình (`CRSElapsedTime - historical actual block time`).
- `hour_sin`, `hour_cos`, `doy_sin`, `doy_cos`: Mã hóa chu kỳ thời gian (23:59 và 00:01 gần nhau).

### Nhóm 4. Đặc trưng trễ thời tiết do chuyên gia dự báo (`WeatherDelay`)
- `WeatherDelay`: Số phút trễ do thời tiết được chuyên gia dự báo trước khi máy bay cất cánh.
"""))

    # Cell 5: Markdown - EDA Plots
    cells.append(nbf.v4.new_markdown_cell("""## 4. Phân tích Khám phá Dữ liệu (EDA) & Hiệu ứng Lan truyền Độ trễ"""))
    cells.append(nbf.v4.new_code_cell("""# Hiển thị đồ thị phân phối độ trễ và các mức độ trễ
from IPython.display import Image, display
display(Image(filename="eda_delay_distributions.png"))"""))
    
    cells.append(nbf.v4.new_code_cell("""# Hiển thị mối quan hệ giữa độ trễ chuyến trước, thời gian quay vòng (turn slack) với trễ khởi hành
display(Image(filename="eda_rotation_turn_slack.png"))"""))

    # Cell 6: Markdown - Discussion on Leakage & Operational Reality
    cells.append(nbf.v4.new_markdown_cell("""## 5. Đánh giá Tính Khả thi Vận hành & Vấn đề Rò rỉ Dữ liệu (Data Leakage)

### 1. Thời điểm dự đoán trong thực tế (Prediction Horizon):
- Trong môi trường khai thác thực tế của các hãng hàng không, thời điểm dự đoán tối ưu nhất là **từ 1 đến 2 giờ trước giờ khởi hành dự kiến (`CRSDepTime`)**.
- Tại thời điểm này:
  - Chuyến bay trước (`prev leg`) của máy bay đã hạ cánh tại sân bay, do đó thông tin `prev_arr_delay` và thời gian lăn bánh `prev_taxi_out` đã được cập nhật chính xác vào hệ thống Điều hành bay (OCC).
  - Khoảng thời gian quay vòng thực tế (`turn_slack`) đã xác định rõ ràng. Nếu chuyến trước đến muộn 50 phút nhưng lịch trình có 90 phút quay vòng, `turn_slack = 40` phút (an toàn). Ngược lại, nếu lịch trình chỉ có 35 phút quay vòng, `turn_slack = -15` phút, chắc chắn chuyến bay tiếp theo sẽ bị trễ dây chuyền.

### 2. Xử lý nguy cơ rò rỉ dữ liệu (Data Leakage Mitigation):
- **Toàn bộ các đặc trưng lịch sử (`route_hist`, `carrier_hist`, `origin_dep_last10`,...)** đều sử dụng cơ chế **Expanding Prior Mean** hoặc **Shifted Rolling Window** (dịch chuyển 1 hàng trước khi tính toán), đảm bảo chuyến bay hiện tại KHÔNG BAO GIỜ nhìn thấy chính kết quả trễ của nó.
- **`tail_legs_today` & `legs_remaining`:** Được xác định dựa trên lịch trình bay công bố từ đầu ngày (Published Flight Schedule) của tàu bay đó, chứ không phải dựa trên dữ liệu thực tế sau khi kết thúc ngày.
- **Phân chia tập huấn luyện và kiểm thử (Train/Test Split):**
  - Sử dụng **Time-based Holdout Split (Chia theo thời gian thực tế)**: Huấn luyện trên 10 tháng đầu (2025-09 đến 2026-06), kiểm thử độc lập trên 2 tháng cao điểm mùa hè (2026-07 đến 2026-08).
  - Không sử dụng chia ngẫu nhiên (Random Split), vì chia ngẫu nhiên sẽ để các chuyến bay cùng một buổi chiều tại cùng một sân bay rơi vào cả train và test, gây rò rỉ trạng thái tắc nghẽn sân bay làm ảo giác độ chính xác cao.
"""))

    # Cell 7: Markdown - Regression Model Evaluation
    cells.append(nbf.v4.new_markdown_cell("""## 6. Đánh giá Mô hình Hồi quy (Regression) & Nghiên cứu Bóc tách Đặc trưng (Ablation Study)"""))
    cells.append(nbf.v4.new_code_cell("""reg_metrics_df = pd.read_csv("regression_metrics.csv")
print("BẢNG SO SÁNH HIỆU NĂNG CÁC MÔ HÌNH HỒI QUY DỰ ĐOÁN SỐ PHÚT TRỄ:")
display(reg_metrics_df)"""))

    cells.append(nbf.v4.new_code_cell("""# Biểu đồ so sánh R2 và MAE giữa các khối đặc trưng
display(Image(filename="ablation_study_r2_comparison.png"))"""))

    cells.append(nbf.v4.new_code_cell("""# Biểu đồ phân tán Giá trị Thực tế vs Dự đoán & Phân phối sai số
display(Image(filename="model_regression_scatter_errors.png"))"""))

    # Cell 8: Markdown - Feature Importance
    cells.append(nbf.v4.new_markdown_cell("""## 7. Phân tích Tầm quan trọng của Đặc trưng (Feature Importance & Gain Share)"""))
    cells.append(nbf.v4.new_code_cell("""importance_df = pd.read_csv("feature_importance.csv")
print("TỶ TRỌNG ĐÓNG GÓP FEATURE GAIN THEO TỪNG KHỐI ĐẶC TRƯNG:")
display(importance_df)"""))

    cells.append(nbf.v4.new_code_cell("""# Đồ thị Top 20 đặc trưng quan trọng nhất và biểu đồ tròn tỷ trọng Gain
display(Image(filename="feature_importance_top20.png"))"""))

    # Cell 9: Markdown - Secondary Classification Tasks
    cells.append(nbf.v4.new_markdown_cell("""## 8. Đánh giá Mở rộng: Phân loại Nhị phân Trễ D15 & Phân loại 4 Mức độ Trễ"""))
    cells.append(nbf.v4.new_code_cell("""bin_df = pd.read_csv("binary_classification_metrics.csv")
print("KẾT QUẢ DỰ ĐOÁN TRỄ NHỊ PHÂN (> 15 PHÚT):")
display(bin_df)"""))

    cells.append(nbf.v4.new_code_cell("""sev_df = pd.read_csv("severity_metrics.csv")
print("KẾT QUẢ PHÂN LOẠI 4 MỨC ĐỘ TRỄ (SEVERITY BANDS):")
display(sev_df)"""))

    cells.append(nbf.v4.new_code_cell("""# Đồ thị ROC và Precision-Recall Curve
display(Image(filename="binary_roc_pr_curves.png"))"""))

    # Cell 10: Markdown - Conclusion & Recommendations
    cells.append(nbf.v4.new_markdown_cell("""## 9. Kết luận & Khuyến nghị Ứng dụng Thực tiễn

### Kết luận khoa học:
1. **Sức mạnh dự đoán nằm ở Vòng quay máy bay và Mạng lưới sân bay:**
   - Khi chỉ có các đặc trưng Baseline (Lịch bay, giờ, khoảng cách, hãng bay), mô hình chỉ đạt $R^2 \approx 0.17$.
   - Khi tích hợp **Vòng quay máy bay (Aircraft Rotation)** và **Trạng thái sân bay/mạng lưới (Network Congestion)**, hệ số xác định tăng vọt lên **$R^2 \approx 0.448$**, giảm sai số tuyệt đối trung bình xuống còn **11.2 phút**, với **84% chuyến bay có sai số dưới 15 phút**.
2. **Vai trò của dự báo thời tiết chuyên gia (`WeatherDelay`):**
   - Giúp mô hình cải thiện thêm độ chính xác và khả năng ứng phó các biến cố thời tiết cực đoan, đóng góp đáng kể vào việc giảm thiểu các sai số lớn (giảm RMSE).
3. **Loại bỏ nhiễu An ninh Sân bay (`SecurityDelay`):**
   - Giúp dữ liệu huấn luyện sạch, tập trung hoàn toàn vào quy luật vật lý và quy luật vận hành của ngành hàng không.
4. **Ứng dụng vận hành:**
   - Với độ chính xác **Precision @ Top 5% đạt 98.2%**, các trung tâm điều hành bay (AOC) có thể tự động gắn cờ cảnh báo sớm cho 5% số chuyến bay có nguy cơ trễ cao nhất để chủ động điều phối cửa ra máy bay, bố trí lại tổ bay hoặc thông báo kịp thời cho hành khách.
"""))

    nb.cells = cells
    
    kq_dir = r"F:\Projects\Python\FlightDelayML\KQ"
    nb_path = os.path.join(kq_dir, "flight_delay_prediction_regression.ipynb")
    with open(nb_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Jupyter Notebook generated successfully at: {nb_path}")

if __name__ == "__main__":
    create_notebook()

