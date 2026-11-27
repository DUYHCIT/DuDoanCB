# Nhóm 1. Đặc trưng lịch và lịch trình bay (Baseline Features)

| **STT** | **Tên trường** | **Kiểu dữ liệu** | **Đơn vị** | **Mô tả** | **Nhóm** |
| --- | --- | --- | --- | --- | --- |
| 1 | `dep_hour` | int8 | giờ | Giờ khởi hành dự kiến, nhận giá trị từ 0 đến 23. | Đặc trưng |
| 2 | `dep_min` | int16 | phút | Số phút tính từ 00:00 đến thời điểm khởi hành dự kiến. | Đặc trưng |
| 3 | `is_peak` | int8 | - | Biến nhị phân xác định chuyến bay có thuộc khung giờ cao điểm (6–9 giờ hoặc 17–21 giờ) hay không. | Đặc trưng |
| 4 | `month` | int8 | - | Tháng diễn ra chuyến bay, nhận giá trị từ 1 đến 12. | Đặc trưng |
| 5 | `dow` | int8 | - | Thứ trong tuần, quy ước từ 0 (Thứ Hai) đến 6 (Chủ Nhật). | Đặc trưng |
| 6 | `is_weekend` | int8 | - | Biến nhị phân xác định chuyến bay diễn ra vào cuối tuần hay ngày thường. | Đặc trưng |
| 7 | `doy` | int16 | ngày | Ngày thứ bao nhiêu trong năm, nhận giá trị từ 1 đến 366. | Đặc trưng |
| 8 | `Distance` | float32 | dặm | Khoảng cách giữa sân bay khởi hành và sân bay đến theo dữ liệu lịch trình. | Đặc trưng |
| 9 | `CRSElapsedTime` | float32 | phút | Thời gian bay dự kiến theo lịch trình của chuyến bay. | Đặc trưng |
| 10 | `route_hist` | float32 | phút | Độ trễ đến trung bình lịch sử của các chuyến bay trên cùng tuyến, tính từ những chuyến đã có kết quả trước thời điểm dự đoán. | Đặc trưng |
| 11 | `carrier_hist` | float32 | phút | Độ trễ đến trung bình lịch sử của hãng hàng không, tính lũy kế từ các chuyến bay trước đó. | Đặc trưng |
| 12 | `origin_hist` | float32 | phút | Độ trễ đến trung bình lịch sử của các chuyến bay xuất phát từ sân bay tương ứng. | Đặc trưng |
| 13 | `dest_hist` | float32 | phút | Độ trễ đến trung bình lịch sử của các chuyến bay có cùng sân bay đến. | Đặc trưng |

## Nhóm 2. Đặc trưng vòng quay máy bay (Aircraft Rotation)

| **STT** | **Tên trường** | **Kiểu dữ liệu** | **Đơn vị** | **Mô tả** | **Nhóm** |
| --- | --- | --- | --- | --- | --- |
| 14 | `leg_num_today` | int16 | chặng | Thứ tự chặng bay của tàu bay trong ngày, chặng đầu tiên được đánh số 0. | Đặc trưng |
| 15 | `prev_arr_delay` | float32 | phút | Độ trễ đến thực tế của chuyến bay gần nhất trước đó do cùng tàu bay thực hiện. | Đặc trưng |
| 16 | `prev_dep_delay` | float32 | phút | Độ trễ khởi hành thực tế của chuyến bay trước đó do cùng tàu bay thực hiện. | Đặc trưng |
| 17 | `prev2_arr_delay` | float32 | phút | Độ trễ đến thực tế của chuyến bay cách hai chặng trước đó của cùng tàu bay. | Đặc trưng |
| 18 | `prev_taxi_out` | float32 | phút | Thời gian lăn bánh từ vị trí đỗ ra đường băng của chuyến bay trước đó. | Đặc trưng |
| 19 | `sched_turn_min` | float32 | phút | Khoảng thời gian dự kiến giữa giờ đến theo lịch của chuyến trước và giờ khởi hành theo lịch của chuyến hiện tại. | Đặc trưng |
| 20 | `turn_slack` | float32 | phút | Thời gian dự phòng còn lại giữa chuyến bay hiện tại và thời điểm máy bay thực tế đến từ chuyến trước. | Đặc trưng |
| 21 | `tail_delay_sofar` | float32 | phút | Độ trễ đến trung bình tích lũy của các chặng bay trước đó do cùng tàu bay thực hiện trong ngày. | Đặc trưng |
| 22 | `prev_late15` | int8 | - | Biến nhị phân xác định chuyến bay trước đó có đến trễ trên 15 phút hay không. | Đặc trưng |
| 23 | `tail_legs_today` | int16 | chặng | Tổng số chặng bay được lên lịch cho tàu bay trong ngày. | Đặc trưng |
| 24 | `legs_remaining` | int16 | chặng | Số chặng bay còn lại trong ngày của tàu bay, tính theo lịch trình. | Đặc trưng |

## Nhóm 3. Đặc trưng trạng thái sân bay và toàn mạng lưới (Airport \& Network State)

| **STT** | **Tên trường** | **Kiểu dữ liệu** | **Đơn vị** | **Mô tả** | **Nhóm** |
| --- | --- | --- | --- | --- | --- |
| 25 | `origin_n_sofar` | int16 | chuyến | Tổng số chuyến bay đã khởi hành tại sân bay đi trước thời điểm dự đoán trong ngày. | Đặc trưng |
| 26 | `origin_dep_sofar` | float32 | phút | Độ trễ khởi hành trung bình của các chuyến bay trước đó tại sân bay đi trong ngày. | Đặc trưng |
| 27 | `origin_dep_last10` | float32 | phút | Độ trễ khởi hành trung bình của 10 chuyến bay gần nhất tại sân bay đi. | Đặc trưng |
| 28 | `origin_frac_late20` | float32 | tỷ lệ | Tỷ lệ các chuyến bay đến trễ trên 15 phút trong 20 chuyến gần nhất tại sân bay đi. | Đặc trưng |
| 29 | `dest_dep_sofar` | float32 | phút | Độ trễ khởi hành trung bình của các chuyến bay trước đó tại sân bay đến trong ngày. | Đặc trưng |
| 30 | `dest_frac_late20` | float32 | tỷ lệ | Tỷ lệ các chuyến bay đến trễ trên 15 phút trong 20 chuyến gần nhất tại sân bay đến. | Đặc trưng |
| 31 | `net_dep_sofar` | float32 | phút | Độ trễ khởi hành trung bình của toàn bộ mạng lưới chuyến bay trước thời điểm dự đoán trong ngày. | Đặc trưng |
| 32 | `net_frac_late50` | float32 | tỷ lệ | Tỷ lệ các chuyến bay đến trễ trên 15 phút trong 50 chuyến gần nhất trên toàn mạng lưới. | Đặc trưng |
| 33 | `car_org_sofar` | float32 | phút | Độ trễ khởi hành trung bình của hãng hàng không tương ứng tại sân bay đi trong ngày. | Đặc trưng |
| 34 | `route_last5` | float32 | phút | Độ trễ đến trung bình của 5 chuyến bay gần nhất trên cùng tuyến bay. | Đặc trưng |
| 35 | `sched_padding` | float32 | phút | Khoảng thời gian dự phòng trong lịch trình so với thời gian bay tham chiếu của tuyến bay. | Đặc trưng |
| 36 | `hour_sin` | float32 | - | Thành phần sin mã hóa chu kỳ 24 giờ trong ngày từ giờ khởi hành dự kiến. | Đặc trưng |
| 37 | `hour_cos` | float32 | - | Thành phần cos mã hóa chu kỳ 24 giờ trong ngày từ giờ khởi hành dự kiến. | Đặc trưng |
| 38 | `doy_sin` | float32 | - | Thành phần sin mã hóa chu kỳ 365 ngày trong năm từ ngày khởi hành. | Đặc trưng |
| 39 | `doy_cos` | float32 | - | Thành phần cos mã hóa chu kỳ 365 ngày trong năm từ ngày khởi hành. | Đặc trưng |
