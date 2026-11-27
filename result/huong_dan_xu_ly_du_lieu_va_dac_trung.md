# Hướng dẫn xử lý dữ liệu và tạo đặc trưng

Tài liệu này khớp với code trong notebook [`KQ/flight_delay_chuong3_chuong4_hinh_anh.ipynb`](../KQ/flight_delay_chuong3_chuong4_hinh_anh.ipynb), nhất là cell 4 (làm sạch), cell 7 (tạo đặc trưng), cell 14 (chọn đầu vào/nhãn) và cell 16 (huấn luyện). Khi phần diễn giải cũ trong notebook khác với code, tài liệu ưu tiên cách code thực sự chạy. Không giải thích phần vẽ biểu đồ.

## 1. Luồng dữ liệu tổng quát

```text
12 tệp CSV chuyến bay BTS
    ↓ chọn cột, đổi tên, lọc và sắp thứ tự
KQ/cleaned_flights.parquet
    ↓ tạo đặc trưng lịch, vòng quay máy bay, trạng thái mạng lưới
KQ/featured_dataset.parquet
    ↓ chọn 82 đầu vào, tạo nhãn và chia theo ngày
Train (trước 01/07/2026) | Test (từ 01/07/2026)
```

### Logic hoạt động, hiểu đơn giản

Mỗi dòng trong tập cuối là **một chuyến bay**. Notebook lấy thông tin lịch trình của chuyến đó, biến đổi thời gian và mã sân bay/hãng thành dạng máy học đọc được, rồi bổ sung bối cảnh từ các dòng trước: lịch sử của tuyến, máy bay, sân bay và mạng lưới trong ngày. Mô hình nhận các thông tin này để học `target_reg_clipped`, tức số phút trễ khởi hành đã giới hạn ngưỡng.

Có thể hình dung quá trình tạo một dòng như sau:

1. **Thông tin của chính chuyến:** giờ bay dự kiến, ngày, tuyến, hãng, thời lượng và khoảng cách.
2. **Đổi cách biểu diễn:** HHMM thành phút; ngày thành tháng/thứ; hãng và sân bay thành các cột 0/1.
3. **Bổ sung bối cảnh:** trung bình trễ trước đây và trạng thái gần đây của máy bay, sân bay, hãng hoặc tuyến.
4. **Tạo đáp án để học:** độ trễ thực tế được lưu riêng làm nhãn; nó không phải là một trong 82 đầu vào hồi quy.

Các từ “trước đó” bên dưới có nghĩa là đứng trước trong bảng đã sắp theo ngày và giờ khởi hành dự kiến. Điều này mô tả đúng phép tính trong notebook, nhưng không tự động bảo đảm thông tin đó đã được biết ở thời điểm dự báo thực tế; xem các lưu ý ở cuối tài liệu.

Notebook đọc CSV trong `data/raw/` khi chưa có `KQ/cleaned_flights.parquet`. Nếu Parquet đã tồn tại, notebook dùng lại tệp đó; tương tự, notebook dùng lại `KQ/featured_dataset.parquet` nếu đã có. Vì vậy, sửa bước tạo dữ liệu nhưng giữ nguyên các Parquet cũ sẽ không tự động tạo lại chúng.

### Cách notebook đang chạy với dữ liệu hiện có

Trong workspace hiện tại, cả hai Parquet đã tồn tại. Do đó, khi chạy notebook ở trạng thái này, cell 4 và cell 7 đi theo nhánh **đọc cache**, không tính lại các trường từ CSV. `KQ/cleaned_flights.parquet` hiện có 1.154.827 dòng và 14 cột; `Cancelled` và `SecurityDelay` không còn trong tệp vì chúng đã được dùng để lọc. Ngược lại, nếu chạy nhánh dựng mới ngay trong cell 4, code giữ hai cột này trong DataFrame sau khi lọc; chúng vẫn không được chọn làm đầu vào mô hình.

Đã kiểm tra `KQ/featured_dataset.parquet`: nó có **1.154.827 dòng, 90 cột**; 82 cột được chọn vào `ALL_FEATS`, 8 cột còn lại là `FlightDate`, `DepDelay`, `target_reg_clipped`, `is_late15`, `severity`, `Origin`, `Dest`, `Reporting_Airline`.

Có một khác biệt quan trọng giữa cache đang dùng và nhánh tính mới trong cell 7:

| Trường hợp | Giá trị thiếu của `prev_taxi_out` |
|---|---|
| Cache hiện có, được notebook nạp khi chạy | **18 phút** ở cả 593.504 dòng không có chặng trước. Đây là trung vị của `TaxiOut` đã dịch chặng trước; cách điền này cũng có trong script riêng `KQ/feature_engineering.py`. |
| Tính lại theo đúng code tạo đặc trưng viết bên trong cell 7 của notebook | **16 phút**, vì cell đó gọi `.fillna(16.0)`. |

Nói cách khác, tài liệu mô tả công thức của **cell 7**, đồng thời nêu riêng các chỗ cache thực tế khác với công thức đó. Nếu muốn cache khớp hoàn toàn với cell 7, cần tạo lại `featured_dataset.parquet`; chỉ chạy lại notebook trong khi tệp này còn tồn tại sẽ tiếp tục nạp giá trị 18 phút. Nhánh tính mới của cell 7 còn giữ các cột gốc/trung gian trong DataFrame trước khi ghi, nên số cột lưu ra có thể khác 90; dù vậy, ma trận `ALL_FEATS` vẫn được chọn theo danh sách tên cột.

## 2. Dữ liệu gốc được đọc

Notebook chỉ đọc các trường dưới đây từ dữ liệu chuyến bay BTS; những cột CSV khác không được dùng trong bước này. `CRS` trong tên trường có nghĩa là thời gian theo lịch trình công bố, không phải giờ thực tế.

| Trường trong CSV | Tên sau khi đổi | Ý nghĩa |
|---|---|---|
| `FL_DATE` | `FlightDate` | Ngày chuyến bay. |
| `OP_UNIQUE_CARRIER` | `Reporting_Airline` | Mã hãng khai thác chuyến bay. |
| `TAIL_NUM` | `Tail_Number` | Số đăng ký/nhận dạng máy bay; dùng để nối các chặng cùng máy bay. |
| `ORIGIN` | `Origin` | Mã sân bay khởi hành. |
| `DEST` | `Dest` | Mã sân bay đến. |
| `DISTANCE` | `Distance` | Khoảng cách tuyến bay, tính bằng dặm. |
| `CRS_DEP_TIME` | `CRSDepTime` | Giờ khởi hành dự kiến, thường ở dạng HHMM. |
| `DEP_DELAY` | `DepDelay` | Số phút khởi hành trễ; số dương là trễ, số âm thường là khởi hành sớm. Đây là nhãn chính của bài toán hồi quy. |
| `TAXI_OUT` | `TaxiOut` | Thời gian lăn bánh từ vị trí đỗ đến lúc cất cánh, tính bằng phút. |
| `CRS_ARR_TIME` | `CRSArrTime` | Giờ đến dự kiến theo lịch, dạng HHMM. |
| `ARR_DELAY` | `ArrDelay` | Số phút đến trễ thực tế. Được dùng để mô tả chặng trước của cùng máy bay. |
| `CANCELLED` | `Cancelled` | Cờ cho biết chuyến bay bị hủy hay không. |
| `CRS_ELAPSED_TIME` | `CRSElapsedTime` | Thời lượng chuyến bay dự kiến theo lịch, tính bằng phút. |
| `ACTUAL_ELAPSED_TIME` | `ActualElapsedTime` | Thời lượng bay thực tế, tính bằng phút. Dùng để tính thời gian thực tế trung bình trước đây trên tuyến. |
| `WEATHER_DELAY` | `WeatherDelay` | Số phút trễ được BTS quy cho thời tiết sau khi chuyến bay diễn ra. Không đồng nghĩa với dự báo thời tiết. |
| `SECURITY_DELAY` | `SecurityDelay` | Số phút trễ được BTS quy cho an ninh. Dùng để loại các chuyến thuộc nhóm này rồi bỏ khỏi dữ liệu mô hình. |

## 3. Notebook làm sạch dữ liệu như thế nào?

Các quy tắc được áp dụng theo thứ tự:

1. **Bỏ chuyến bị hủy hoặc không có nhãn:** bỏ dòng nếu `Cancelled == 1` hoặc `DepDelay` bị thiếu. Chuyến bị hủy không có độ trễ khởi hành thực tế để học.
2. **Bỏ sự cố an ninh:** xem `SecurityDelay` thiếu là 0; nếu `SecurityDelay > 0`, bỏ chuyến. Đây là lựa chọn phạm vi của notebook để tập trung vào các yếu tố khai thác có thể quan sát, không phải kết luận rằng sự cố an ninh không quan trọng.
3. **Giới hạn phạm vi hãng và sân bay:** chỉ giữ hãng `WN`, `DL`, `AA`, `OO`, `UA` và chuyến có cả `Origin` lẫn `Dest` thuộc danh sách 20 sân bay trong notebook. Một đầu tuyến ngoài danh sách cũng đủ để loại chuyến. Mô hình do đó nghiên cứu mạng lưới khép kín này, không đại diện tự động cho mọi hãng/sân bay.
4. **Điền `WeatherDelay`:** giá trị thiếu được thay bằng `0.0`. Điều này khiến giá trị thiếu và “BTS ghi nhận không có trễ do thời tiết” không còn phân biệt được.
5. **Chuẩn hóa ngày và thứ tự:** đổi `FlightDate` sang kiểu ngày, ghép các tệp lại rồi sắp theo `FlightDate` và `CRSDepTime` tăng dần. Thứ tự này là căn cứ để tính các giá trị “trước đó”.

Theo `KQ/dataset_summary.csv`, dữ liệu 12 tháng có **7.049.869** dòng ban đầu. Sau các bộ lọc còn **1.154.827** chuyến, từ **01/09/2025 đến 31/08/2026**, gồm 5 hãng và 20 sân bay. Các con số này mô tả đúng bản dữ liệu tóm tắt hiện có; nếu chạy lại với CSV khác, số lượng có thể thay đổi.

Kết quả bước này là `KQ/cleaned_flights.parquet`. Tệp này vẫn chứa các trường chuyến bay gốc cần cho bước tạo đặc trưng; đây chưa phải ma trận 82 cột đưa vào mô hình.

## 4. Quy ước chung khi tạo đặc trưng

- Thời gian HHMM được đổi thành số phút từ nửa đêm bằng công thức `(HHMM // 100) * 60 + (HHMM % 100)`. Ví dụ `07:30` thành `450`.
- `route` là chuỗi ghép `Origin-Dest`, ví dụ `JFK-LAX`. Nó dùng để nhóm lịch sử; không nằm trực tiếp trong danh sách đầu vào 82 cột.
- Hàm `prior_mean` tính trung bình của **các dòng đứng trước dòng hiện tại trong nhóm**, theo thứ tự đã sắp xếp. Về ý tưởng: tổng lũy kế trừ giá trị hiện tại, chia cho số dòng trước đó. Nếu chưa có dòng lịch sử, một số đặc trưng dùng trung bình toàn cục `DepDelay` làm giá trị thay thế.
- Các cửa sổ “10 chuyến gần nhất”, “20 chuyến gần nhất” và tương tự dùng `shift(1)` trước khi tính trung bình/tỷ lệ, nên không đưa chính dòng đang tạo đặc trưng vào cửa sổ của nó.
- Notebook tạo 39 đặc trưng số theo ba nhóm, thêm `WeatherDelay` và 42 cột one-hot: **13 + 11 + 15 + 1 + 42 = 82 đầu vào**. Nếu chưa có tệp mẫu, notebook còn lưu 20.000 dòng đầu tiên sau khi sắp xếp vào `KQ/featured_dataset_sample_20k.csv`; đây chỉ là bản xem nhanh, không phải toàn bộ dữ liệu huấn luyện.

### Cột gốc và cột notebook tự tạo

Trong 82 đầu vào:

- **Lấy trực tiếp từ CSV:** `Distance`, `CRSElapsedTime`, `WeatherDelay` (nhưng `WeatherDelay` là thông tin ghi nhận sau chuyến bay, không phải forecast).
- **Tạo bằng cách mã hóa cột gốc:** 42 cột one-hot từ `Origin`, `Dest`, `Reporting_Airline`.
- **Tính mới:** 37 cột còn lại. Chúng gồm 7 cột lịch/thời gian (`dep_hour`, `dep_min`, `is_peak`, `month`, `dow`, `is_weekend`, `doy`), 4 trung bình lịch sử (`route_hist`, `carrier_hist`, `origin_hist`, `dest_hist`), toàn bộ 11 cột vòng quay máy bay và toàn bộ 15 cột trạng thái sân bay/mạng lưới.

Các trường gốc như `Tail_Number`, `CRSDepTime`, `CRSArrTime`, `DepDelay`, `ArrDelay`, `TaxiOut` và `ActualElapsedTime` có thể được dùng làm **nguyên liệu tính toán**, nhưng không được đưa trực tiếp vào danh sách `ALL_FEATS`. Chẳng hạn, `Tail_Number` giúp tìm chuyến trước cùng máy bay; bản thân số đăng ký máy bay không phải đầu vào của mô hình. `DepDelay` và `ArrDelay` thực tế được dùng trong các phép tính lịch sử/chặng trước, nhưng độ trễ của chính dòng đang được dự đoán chỉ dùng làm nhãn.

Với cache hiện tại, `featured_dataset.parquet` gồm 82 cột đầu vào cộng 8 cột ngày/nhãn/mã phân loại được nêu ở trên. Các trường như `Tail_Number`, `CRSDepTime`, `CRSArrTime`, `TaxiOut` và `ActualElapsedTime` không còn trong cache sau khi tạo đặc trưng; chúng là nguyên liệu trung gian trong dữ liệu sạch. Chỉ các cột có tên trong `ALL_FEATS` mới đi vào ma trận `X_tr`/`X_te`.

### Công thức tổng quát của các cột tự tạo

Gọi chuyến hiện tại là dòng `i`, sau khi sắp theo `FlightDate`, `CRSDepTime`. Gọi `G(i)` là nhóm liên quan đến chuyến đó (ví dụ cùng tuyến hoặc cùng sân bay).

- **Đổi HHMM sang phút:** `dep_min = (CRSDepTime // 100) * 60 + (CRSDepTime % 100)`. Sau đó `dep_hour = clip(dep_min // 60, 0, 23)`.
- **Lịch sử trung bình:** `prior_mean(G, i) = tổng DepDelay của các dòng j < i cùng nhóm G / số dòng j < i cùng nhóm G`. Nếu chưa có dòng trước, notebook điền trung bình `DepDelay` toàn cục `GMEAN`; với lịch sử của máy bay trong ngày, giá trị mặc định là 0.
- **Tỷ lệ trễ:** trước tiên tạo `late_j = 1` nếu `DepDelay_j > 15`, ngược lại là 0. Tỷ lệ trễ của cửa sổ là trung bình các giá trị `late_j` trong số tối đa k dòng trước gần nhất.
- **Trung bình cửa sổ:** tương tự, lấy trung bình `DepDelay` của tối đa k dòng trước gần nhất. Mã dùng `shift(1)` nên dòng hiện tại bị loại khỏi cửa sổ.
- **Mã hóa one-hot:** với một cột phân loại, tạo cột 0/1 cho từng mã, bỏ một mã tham chiếu (`drop_first=True`). Ví dụ cột `Origin_LAX = 1` nghĩa là sân bay đi là LAX.
- **Mã hóa chu kỳ:** dùng sin/cos để hai thời điểm sát nhau qua ranh giới chu kỳ cũng có giá trị gần nhau, ví dụ 23:59 và 00:01.

Ví dụ cho vòng quay: nếu giờ đến lịch của chặng trước là 08:10 (`490` phút), giờ đi lịch của chặng hiện tại là 09:00 (`540` phút), thì `sched_turn_min = 540 - 490 = 50`. Nếu chặng trước đến muộn 25 phút thì `turn_slack = 50 - 25 = 25` phút. Đây là phần đệm lịch còn lại theo công thức của notebook; nó không có nghĩa là máy bay chắc chắn cất cánh đúng giờ.

## 5. Ý nghĩa 82 đặc trưng đầu vào

### Nhóm A — Lịch trình và lịch sử tổng quát (13)

| Đặc trưng | Được tạo như thế nào / ý nghĩa |
|---|---|
| `dep_hour` | Giờ khởi hành dự kiến, lấy từ `CRSDepTime` sau khi đổi sang phút; giới hạn trong khoảng 0–23. |
| `dep_min` | Số phút từ nửa đêm đến giờ khởi hành dự kiến. Giúp mô hình phân biệt các khung giờ trong ngày. |
| `is_peak` | Bằng 1 nếu giờ dự kiến thuộc 06–09 hoặc 17–21; ngược lại bằng 0. Đại diện giờ cao điểm được quy định trong notebook. |
| `month` | Tháng của `FlightDate`, từ 1 đến 12; nắm bắt mùa vụ. |
| `dow` | Thứ trong tuần theo quy ước Python: Thứ Hai = 0, ..., Chủ Nhật = 6. |
| `is_weekend` | Bằng 1 nếu `dow` là Thứ Bảy hoặc Chủ Nhật; ngược lại bằng 0. |
| `doy` | Ngày thứ bao nhiêu trong năm, từ 1 đến 365/366. |
| `Distance` | Khoảng cách tuyến, lấy từ dữ liệu gốc, đơn vị dặm. |
| `CRSElapsedTime` | Thời lượng dự kiến theo lịch, đơn vị phút. |
| `route_hist` | Trung bình `DepDelay` của các dòng trước đó trên cùng tuyến `Origin-Dest`; nếu chưa có lịch sử thì điền trung bình toàn cục. |
| `carrier_hist` | Trung bình `DepDelay` của các dòng trước đó cùng hãng `Reporting_Airline`; cùng cách tính và giá trị thay thế như `route_hist`. |
| `origin_hist` | Trung bình `DepDelay` trước đó của các chuyến có cùng sân bay đi `Origin`. |
| `dest_hist` | Trung bình `DepDelay` trước đó của các chuyến có cùng sân bay đến `Dest`. |

### Nhóm B — Vòng quay máy bay và lan truyền trễ (11)

Nhóm này gom các dòng theo `Tail_Number` và `FlightDate`. “Chuyến trước” ở đây là dòng trước trong thứ tự dữ liệu, tức thứ tự lịch khởi hành; không phải một bộ theo dõi thời gian thực độc lập.

| Đặc trưng | Được tạo như thế nào / ý nghĩa |
|---|---|
| `leg_num_today` | Số thứ tự dòng của máy bay trong ngày, bắt đầu từ 0. Chỉ tính các dòng còn lại sau bộ lọc. |
| `prev_arr_delay` | `ArrDelay` của dòng trước cùng máy bay trong ngày; nếu không có thì điền 0. Cho biết máy bay có thể đang mang trễ từ chặng trước sang hay không. |
| `prev_dep_delay` | `DepDelay` của dòng trước cùng máy bay trong ngày; nếu không có thì điền 0. |
| `prev2_arr_delay` | `ArrDelay` của dòng trước đó hai chặng cùng máy bay; nếu không có thì điền 0. |
| `prev_taxi_out` | `TaxiOut` của chặng trước. Cell 7 của notebook điền 16 phút nếu không có chặng trước; cache hiện tại điền 18 phút (xem mục “Cách notebook đang chạy với dữ liệu hiện có”). Có thể phản ánh tình trạng mặt đất ở chặng trước. |
| `sched_turn_min` | Thời gian dự kiến giữa giờ đến lịch của chặng trước và giờ đi lịch của chặng hiện tại: `dep_min - arr_min_trước`. Chỉ giữ hiệu số từ 0 đến 600 phút; trường hợp ngoài khoảng hoặc thiếu dùng 240 phút. |
| `turn_slack` | `sched_turn_min - prev_arr_delay`. Giá trị thấp/âm nghĩa là trễ của chặng trước đã tiêu hao phần lớn hoặc vượt thời gian quay vòng dự kiến; đây là chỉ báo rủi ro lan truyền trễ. |
| `tail_delay_sofar` | Trung bình `DepDelay` của các chặng trước cùng máy bay trong ngày; nếu chưa có thì điền 0. |
| `prev_late15` | Bằng 1 nếu `prev_dep_delay > 15` phút, còn lại bằng 0. Ngưỡng là **lớn hơn** 15, không phải lớn hơn hoặc bằng. |
| `tail_legs_today` | Tổng số dòng/chặng được gán cho `Tail_Number` đó trong ngày sau các bộ lọc. |
| `legs_remaining` | Tính đúng theo mã là `tail_legs_today - leg_num_today`. Vì `leg_num_today` bắt đầu từ 0, giá trị này bao gồm chặng hiện tại; không nên hiểu là số chặng *sau khi* chặng hiện tại kết thúc. |

### Nhóm C — Tình trạng sân bay, hãng và mạng lưới trong ngày (15)

Các trường “sofar” và tỷ lệ trễ được tính trên những dòng đứng trước theo thứ tự toàn bảng đã sắp bằng giờ khởi hành dự kiến. Với tỷ lệ trễ, một dòng được xem là trễ khi `DepDelay > 15`.

| Đặc trưng | Được tạo như thế nào / ý nghĩa |
|---|---|
| `origin_n_sofar` | Số dòng trước đó cùng `Origin` và ngày bay. Gần đúng quy mô hoạt động đã xuất hiện trước trong bảng của sân bay đi. |
| `origin_dep_sofar` | Trung bình `DepDelay` của các dòng trước cùng sân bay đi và ngày; nếu chưa có thì dùng trung bình toàn cục. |
| `origin_dep_last10` | Trung bình `DepDelay` tối đa 10 dòng trước gần nhất cùng sân bay đi và ngày; nếu chưa có lịch sử thì dùng trung bình toàn cục. |
| `origin_frac_late20` | Tỷ lệ trễ `>15` trong tối đa 20 dòng trước gần nhất cùng sân bay đi và ngày; nếu chưa có lịch sử thì điền 0,2. |
| `dest_dep_sofar` | Trung bình `DepDelay` của các dòng trước cùng sân bay đến và ngày; nếu chưa có thì dùng trung bình toàn cục. |
| `dest_frac_late20` | Tỷ lệ trễ `>15` trong tối đa 20 dòng trước cùng sân bay đến và ngày; nếu chưa có thì điền 0,2. |
| `net_dep_sofar` | Trung bình `DepDelay` của các dòng trước đó trong toàn mạng lưới cùng ngày; nếu chưa có thì dùng trung bình toàn cục. |
| `net_frac_late50` | Tỷ lệ trễ `>15` trong tối đa 50 dòng trước gần nhất của toàn mạng lưới trong ngày; nếu chưa có thì điền 0,2. |
| `car_org_sofar` | Trung bình `DepDelay` trước đó của cùng hãng tại cùng sân bay đi trong cùng ngày; nếu chưa có thì dùng trung bình toàn cục. |
| `route_last5` | Trung bình `DepDelay` tối đa 5 dòng trước gần nhất cùng tuyến và ngày; nếu chưa có thì dùng trung bình toàn cục. |
| `sched_padding` | `CRSElapsedTime` trừ trung bình `ActualElapsedTime` trước đó trên cùng tuyến. So sánh thời lượng lịch với thời lượng thực tế lịch sử; nếu chưa có tuyến lịch sử thì dùng trung vị `CRSElapsedTime` làm phần lịch sử thay thế. |
| `hour_sin` | `sin(2π × dep_min / 1440)`. Mã hóa giờ theo vòng tròn để cuối ngày gần đầu ngày. |
| `hour_cos` | `cos(2π × dep_min / 1440)`. Dùng cùng `hour_sin` để biểu diễn đầy đủ chu kỳ 24 giờ. |
| `doy_sin` | `sin(2π × doy / 365.25)`. Mã hóa vị trí trong chu kỳ năm. |
| `doy_cos` | `cos(2π × doy / 365.25)`. Dùng cùng `doy_sin` để biểu diễn chu kỳ năm. |

### Nhóm D — Thời tiết và mã hóa biến phân loại (43)

| Đặc trưng | Được tạo như thế nào / ý nghĩa |
|---|---|
| `WeatherDelay` | Lấy từ `WEATHER_DELAY` của BTS; giá trị thiếu đổi thành 0. Dù tên gợi ý thời tiết, trong dữ liệu này nó là số phút được ghi nhận là trễ do thời tiết sau chuyến bay, không phải dự báo có sẵn trước chuyến bay. |
| `Origin_<mã sân bay>` | 19 cột 0/1 mã hóa sân bay đi. `pd.get_dummies(..., drop_first=True)` bỏ một mã làm nhóm tham chiếu. |
| `Dest_<mã sân bay>` | 19 cột 0/1 mã hóa sân bay đến; cũng bỏ một mã làm nhóm tham chiếu. |
| `Reporting_Airline_<mã hãng>` | 4 cột 0/1 mã hóa hãng khai thác; cũng bỏ một hãng làm nhóm tham chiếu. |

Vì dữ liệu đã giới hạn ở 20 sân bay và 5 hãng, số cột one-hot là `19 + 19 + 4 = 42`. Trong cache hiện tại, `ATL` là mã tham chiếu cho `Origin` và `Dest`, còn `AA` là mã tham chiếu cho `Reporting_Airline`, do `drop_first=True`. Ví dụ, nếu cột `Origin_LAX` bằng 1 thì sân bay đi là LAX; nếu tất cả các cột one-hot của nhóm sân bay đi bằng 0 thì đó là mã tham chiếu `ATL`.

## 6. Nhãn mà mô hình học

Cache `featured_dataset.parquet` hiện tại có 90 cột: 82 đầu vào cộng 8 cột phụ trợ đã liệt kê ở mục 1. Trong đó `Origin`, `Dest` và `Reporting_Airline` được giữ dưới dạng mã để đọc/đối chiếu; ma trận mô hình dùng các cột one-hot của chúng. Các trường gốc `Tail_Number`, `CRSDepTime`, `CRSArrTime`, `TaxiOut` và `ActualElapsedTime` không nằm trong cache này. Notebook không đưa cột ngày, nhãn hoặc mã phân loại dạng chữ vào mô hình; `ALL_FEATS` chỉ chọn 82 đầu vào.

| Tên nhãn | Cách tạo | Dùng để làm gì |
|---|---|---|
| `DepDelay` | Độ trễ khởi hành gốc, tính bằng phút. | Giữ lại để xem/đối chiếu kết quả thực tế. |
| `target_reg_clipped` | `DepDelay` được giới hạn trong `[-30, 180]`. | Nhãn hồi quy của LightGBM, XGBoost và hai bộ hồi quy trong Hurdle. Giá trị sớm hơn -30 được đặt thành -30; trễ lớn hơn 180 được đặt thành 180. |
| `is_late15` | 1 nếu `DepDelay > 15`, ngược lại 0. | Nhãn phân loại trễ/không trễ, đồng thời là giai đoạn phân loại của Two-Stage Hurdle. |
| `severity` | `np.digitize(DepDelay, [15, 45, 120])`. | Nhãn 4 mức: `<15`, `15 đến <45`, `45 đến <120`, và `≥120` phút (mã 0–3). Lưu ý ranh giới đúng 15 phút thuộc mã 1, còn `is_late15` tại đúng 15 vẫn bằng 0. |

Ma trận dữ liệu được chia theo thời gian, không xáo trộn ngẫu nhiên:

- **Train:** trước `01/07/2026`, 954.159 chuyến (10 tháng đầu).
- **Test:** từ `01/07/2026` trở đi, 200.668 chuyến (tháng 7–8/2026).

Trong hồi quy, LightGBM và XGBoost nhận ma trận 82 cột để dự đoán `target_reg_clipped`. Two-Stage Hurdle cũng nhận 82 cột nhưng làm hai bước: bộ phân loại ước tính xác suất `DepDelay > 15`; hai bộ hồi quy riêng ước tính độ trễ của nhóm trễ và nhóm không trễ; dự đoán cuối là trung bình có trọng số theo xác suất đó. `severity` là nhãn của một bài toán phân loại nhiều mức riêng, không phải đầu vào hồi quy.

## 7. Điều quan trọng khi diễn giải kết quả

1. **`WeatherDelay` có nguy cơ rò rỉ mục tiêu.** Mã đọc `WEATHER_DELAY` từ báo cáo sau chuyến bay và dùng nó làm đầu vào; nó không nạp METAR/TAF hay một dự báo thời tiết độc lập. Tại thời điểm dự báo trước khởi hành, số phút BTS ghi nhận này chưa biết. Vì vậy, điểm số của mô hình dùng đủ đặc trưng có thể cao hơn khả năng dự báo thực tế.
2. **“Trước đó” được xác định theo giờ dự kiến trong bảng, không theo thời điểm dữ liệu thực sự được quan sát.** `shift(1)` loại dòng hiện tại, nhưng một chuyến có giờ dự kiến sớm hơn có thể vẫn chưa khởi hành/đến khi cần dự đoán chuyến kế tiếp. Các đặc trưng dựa trên `DepDelay`/`ArrDelay` của cùng ngày chỉ dùng được trong vận hành nếu thông tin chuyến trước đã thực sự được ghi nhận.
3. **Các cửa sổ lịch sử được tạo trước khi chia Train/Test.** Chúng lấy kết quả các dòng trước trong toàn bộ bảng đã sắp xếp. Do đó, một dòng Test về sau có thể dùng kết quả thực tế của chuyến Test đứng trước trong ngày. Đây là thông tin hợp lệ chỉ khi chuyến trước đã hoàn thành và được quan sát tại thời điểm dự đoán; cách chia theo ngày tự nó không bảo đảm điều kiện này.
4. **Giá trị thiếu bị thay bằng các hằng số/giá trị thống kê**, ví dụ 0, 0,2, 16 (khi cell 7 tính mới) hoặc 18 (cache hiện tại) và 240. Đây là cách giữ lại dòng để mô hình chạy, nhưng giá trị thay thế không nhất thiết mô tả đúng tình trạng thực tế của chuyến bay. Riêng `GMEAN` được tính từ toàn bộ dữ liệu, bao gồm cả giai đoạn Test; nó có thể đưa một lượng nhỏ thông tin của giai đoạn sau vào các dòng cần giá trị thay thế.
5. **Nhãn hồi quy bị cắt ngưỡng.** Mô hình học `target_reg_clipped`, không phải giá trị `DepDelay` không giới hạn. Vì vậy, mô hình được tối ưu cho nhãn đã cắt; đặc biệt các chuyến trễ trên 180 phút không được phân biệt mức trễ lớn hơn trong nhãn huấn luyện.

Tóm lại, các trường lịch trình mô tả chuyến đang xét; nhóm vòng quay mô tả lịch sử máy bay; nhóm mạng lưới mô tả mức trễ gần đây của sân bay/hãng/tuyến; one-hot nhận diện hãng và sân bay. Các nhóm lịch sử chỉ có ý nghĩa dự báo trước giờ bay nếu chúng được tính từ thông tin đã thật sự có tại mốc dự báo. Rủi ro lớn nhất cần xử lý trước khi xem điểm số là `WeatherDelay` và việc dùng kết quả các chuyến trước trong cùng ngày mà không kiểm tra thời điểm chúng đã được quan sát.
