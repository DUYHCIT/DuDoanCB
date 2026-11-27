# Lịch sử app lấy ở đâu và dùng như thế nào?

Tài liệu này trả lời cụ thể ba câu hỏi:

1. File lịch sử được tạo và lưu ở đâu, lúc nào?
2. Khi dự đoán, app lấy chuyến nào làm “chuyến trước”?
3. Nếu không có lịch sử thì các feature được điền thế nào?

## Trả lời ngắn gọn

- **Nguồn lịch sử:** các chuyến BTS đã được làm sạch và lưu trong
  [`KQ/cleaned_flights.parquet`](../KQ/cleaned_flights.parquet). App không gọi
  API hãng bay, không theo dõi chuyến bay trực tiếp và không tự biết máy bay
  nào đang hoạt động.
- **Khi tạo file:** notebook tạo file này ở bước tiền xử lý nếu file chưa tồn
  tại. Nếu file đã tồn tại, notebook đọc lại cache thay vì tự cập nhật. App
  chỉ đọc file, không ghi thêm lịch sử sau mỗi lần dự đoán.
- **Khi dự đoán:** bạn nhập Tail number. App lọc những dòng trong file có cùng
  Tail number và ngày bay **nhỏ hơn ngày dự đoán**, rồi lấy dòng mới nhất theo
  ngày và giờ khởi hành dự kiến. Đây là chuyến gần nhất **có trong file và
  khớp điều kiện**, không đảm bảo là chuyến bay thực sự liền trước ngoài đời.
- **Nếu không tìm thấy:** app dùng giá trị nhập tay nếu có; nếu không, dùng
  các giá trị mặc định như trễ trước = 0 phút, `TaxiOut` trước = 16 phút.

## 1. File lịch sử hình thành từ đâu?

Luồng tạo file theo code trong
[`flight_delay_chuong3_chuong4_hinh_anh.ipynb`](./flight_delay_chuong3_chuong4_hinh_anh.ipynb):

```mermaid
flowchart TD
    A["12 CSV BTS trong data/raw/"] --> B{"KQ/cleaned_flights.parquet<br/>đã tồn tại?"}
    B -- "Chưa" --> C["Đọc các cột chuyến bay cần thiết"]
    C --> D["Lọc chuyến hủy / thiếu DepDelay"]
    D --> E["Loại SecurityDelay > 0"]
    E --> F["Giữ 5 hãng và chuyến có cả 2 sân bay<br/>trong mạng lưới 20 sân bay"]
    F --> G["Điền WeatherDelay thiếu = 0<br/>đổi kiểu ngày, sắp ngày + giờ"]
    G --> H["Ghi KQ/cleaned_flights.parquet"]
    B -- "Đã có" --> I["Đọc file Parquet hiện tại<br/>không tự làm mới từ CSV"]
    H --> J["Notebook đọc dữ liệu sạch"]
    I --> J
    J --> K["Notebook tạo feature<br/>và huấn luyện"]
    J --> L["App đọc file khi khởi động<br/>không ghi lại kết quả dự đoán"]
```

`cleaned_flights.parquet` là **bảng nhiều chuyến bay đã lọc**, mỗi dòng là một
chuyến. Nó không phải một dòng “lịch sử tóm tắt” duy nhất, cũng không phải
nhật ký app tự tích lũy.

Theo [`KQ/dataset_summary.csv`](../KQ/dataset_summary.csv), file hiện tại có
1.154.827 chuyến đã lọc, từ 01/09/2025 đến 31/08/2026. Dữ liệu đến từ 12 CSV
BTS, sau khi bỏ chuyến hủy/thiếu nhãn, chuyến có trễ an ninh, và chuyến ngoài
phạm vi 5 hãng/20 sân bay. File trên máy hiện có thời gian sửa cuối
11/11/2026 21:52; đó là thời điểm file được ghi/sửa trên máy, **không phải**
ngày cuối cùng của dữ liệu. Ngày bay cuối cùng trong nội dung vẫn là
31/08/2026.

Notebook kiểm tra xem file Parquet đã có chưa. Vì vậy, thêm CSV mới vào
`data/raw/` không có nghĩa app sẽ tự thấy dữ liệu mới: nếu Parquet cũ vẫn còn,
notebook sẽ đọc cache đó. File cần được tạo lại có chủ đích bằng pipeline làm
sạch khi muốn cập nhật lịch sử.

## 2. App đọc lịch sử vào lúc nào?

Trong [`flight_delay_app.py`](./flight_delay_app.py):

1. Khi khởi động, `main()` gọi `FlightFeatureBuilder.from_parquet()`.
2. Hàm này đọc `KQ/cleaned_flights.parquet` và nạp các cột cần tra cứu như
   `FlightDate`, `Tail_Number`, `ArrDelay`, `DepDelay`, `TaxiOut`,
   `CRSDepTime`, sân bay và hãng.
3. Bộ dựng feature sắp toàn bộ các dòng đã đọc theo `FlightDate` rồi
   `CRSDepTime`.
4. Khi bấm **Dự đoán**, app dùng Tail number/ngày dự đoán để lọc phần lịch sử
   phù hợp, tạo một dòng feature và đưa dòng đó vào model.

App **không** thêm chuyến vừa dự đoán vào Parquet. Nếu muốn dự đoán sau đó dùng
một chuyến vừa diễn ra làm lịch sử, chuyến thực tế ấy phải có trong dữ liệu BTS
được tiền xử lý và trong file Parquet mới nhất.

## 3. “Chuyến trước” app chọn chính xác là chuyến nào?

Giả sử ngày dự đoán người dùng nhập là ngày `D`. App trước tiên tạo tập:

```text
prior = các dòng trong cleaned_flights.parquet có FlightDate < D
```

Điều kiện là **nhỏ hơn ngày**, không phải “giờ khởi hành trước chuyến hiện tại
cùng ngày”. Tiếp theo, nếu có Tail number, app giữ các dòng `prior` có
`Tail_Number` khớp. Do dữ liệu đã sắp ngày/giờ, dòng cuối trong nhóm này được
dùng làm bản ghi gần nhất có sẵn.

Từ dòng gần nhất đó, nếu người dùng không nhập đè:

| Feature | Giá trị app lấy |
|---|---|
| `prev_arr_delay` | `ArrDelay` của dòng gần nhất cùng Tail number. |
| `prev_dep_delay` | `DepDelay` của dòng gần nhất cùng Tail number. |
| `prev_taxi_out` | `TaxiOut` của dòng gần nhất cùng Tail number. |
| `prev2_arr_delay` | `ArrDelay` của dòng đứng ngay trước dòng gần nhất trong các bản ghi Tail number tìm được. |

Đây là các giá trị lấy từ **bản ghi lịch sử khớp điều kiện**, không phải app
biết chắc bản ghi đó là chặng liền trước theo lịch khai thác thực tế. Có ba lý
do có thể không phải chặng liền trước thật:

1. App loại toàn bộ chuyến cùng ngày dự đoán vì dùng `FlightDate < D`.
2. File chỉ chứa dữ liệu đến ngày 31/08/2026; nếu dự đoán ngày sau đó, chuyến
   gần nhất trong file có thể đã cũ nhiều tháng.
3. File đã lọc mạng lưới và chuyến hủy/thiếu nhãn/an ninh; một chặng thực tế
   bị loại sẽ không thể được app tìm thấy.

**Vì vậy:** `prev_arr_delay` trong app không phải lúc nào cũng là trễ đến của
chặng liền trước theo thời gian thực.

## 4. Nhập tay có tác dụng gì?

Các ô “Trễ đến chuyến trước”, “Trễ đi chuyến trước”, “Trễ đến chuyến trước đó
hai chặng” và `TaxiOut` chuyến trước cho phép người dùng cung cấp thông tin
thực tế mới hơn file. Nếu ô có số, code dùng số nhập đó thay cho giá trị tra
được trong lịch sử.

Ví dụ:

- File có chuyến gần nhất của Tail `N123AB` với `ArrDelay = 32`.
- Ngày dự đoán nằm sau ngày của bản ghi đó.
- Nếu để trống ô trễ đến, app đặt `prev_arr_delay = 32`.
- Nếu nhập `10`, app đặt `prev_arr_delay = 10`; giá trị 32 trong file bị bỏ qua
  cho feature này.
- Nếu `scheduled_turn_minutes = 45`, app tính
  `turn_slack = 45 - prev_arr_delay`: để trống là `13`, nhập 10 là `35`.

Ô nhập tay chỉ ghi đè feature tương ứng; nó không sửa `cleaned_flights.parquet`.

## 5. Nếu không có lịch sử thì sao?

### 5.1. Không tìm được chuyến cùng Tail number

Nếu Tail number để trống, không khớp, hoặc không có bản ghi trước ngày dự
đoán, app xử lý như sau:

| Feature | Giá trị khi không có bản ghi phù hợp và không nhập tay |
|---|---:|
| `prev_arr_delay` | 0 |
| `prev_dep_delay` | 0 |
| `prev2_arr_delay` | 0 |
| `prev_taxi_out` | 16 phút |
| `tail_delay_sofar` | 0 |
| `prev_late15` | 0, vì `prev_dep_delay` mặc định là 0 |
| `sched_turn_min` | 240 phút, trừ khi người dùng nhập giá trị khác |
| `turn_slack` | `sched_turn_min - prev_arr_delay`; mặc định là `240 - 0 = 240` |

Người dùng vẫn có thể điền các ô trễ chuyến trước dù Tail number không có
trong file. Khi đó các feature được nhập vẫn được dùng; những feature cần tổng
hợp lịch sử riêng của Tail number như `tail_delay_sofar` vẫn không có lịch sử
và dùng mặc định 0.

### 5.2. Không có lịch sử cho tuyến/sân bay/toàn mạng lưới

Các feature thống kê khác không nhất thiết cần Tail number:

- `route_hist`, `route_last5`: dùng các chuyến cũ cùng chiều `Origin-Dest`.
- `carrier_hist`: dùng các chuyến cũ cùng hãng.
- `origin_hist`, `origin_dep_sofar`, `origin_dep_last10`,
  `origin_frac_late20`: dùng các chuyến cũ có cùng sân bay đi.
- `dest_hist`, `dest_dep_sofar`, `dest_frac_late20`: dùng các chuyến cũ có
  cùng sân bay đến.
- `car_org_sofar`: dùng các chuyến cũ cùng hãng và sân bay đi.
- `net_dep_sofar`, `net_frac_late50`: dùng các chuyến cũ trong toàn mạng lưới.
- `sched_padding`: so sánh thời lượng lịch của chuyến với `ActualElapsedTime`
  lịch sử cùng tuyến.

Các trung bình thiếu dữ liệu thường được điền bằng trung bình `DepDelay` toàn
cục của Parquet (hiện xấp xỉ 15,68 phút); các tỷ lệ trễ thiếu lịch sử thường
được điền 0,2; `origin_n_sofar` được app đặt bằng 0. Nếu tuyến chưa có
`ActualElapsedTime`, `sched_padding` bằng 0 theo phép tính hiện tại.

## 6. Lịch sử dùng khi train khác lịch sử app dùng khi dự đoán

Đây là điểm dễ nhầm nhất:

### Khi tạo dữ liệu Train/Test

Notebook tạo feature trên bảng sạch đã sắp xếp. Với máy bay, code nhóm theo
`Tail_Number` **và `FlightDate`**, rồi dùng `shift(1)` để lấy dòng trước trong
cùng nhóm. Vì vậy `prev_arr_delay` khi train là `ArrDelay` của dòng trước cùng
máy bay **trong cùng ngày**, theo thứ tự các dòng còn lại trong dữ liệu.

### Khi người dùng chạy app

App lọc `FlightDate < ngày dự đoán`, nên không thấy các dòng cùng ngày dự
đoán. Nếu không nhập thủ công trễ chuyến trước, app dùng bản ghi Tail number
mới nhất ở các ngày trước có trong Parquet.

| Trường hợp | Nguồn của `prev_arr_delay` |
|---|---|
| Train/Test | Dòng trước cùng Tail number và cùng ngày trong bảng đã lọc/sắp xếp. |
| App có nhập trễ đến chuyến trước | Số phút người dùng nhập. |
| App không nhập, có lịch sử Tail number | `ArrDelay` từ dòng Tail number mới nhất có ngày trước ngày dự đoán. |
| App không nhập, không có lịch sử Tail number | 0 phút. |

Ngoài `prev_arr_delay`, nhiều feature khác là **thống kê từ nhiều chuyến
trước**, không phải của riêng một chuyến kề trước. Ví dụ `route_hist` lấy trung
bình lịch sử tuyến; `route_last5` lấy tối đa 5 chuyến gần nhất của tuyến;
`origin_frac_late20` lấy tỷ lệ trễ trong tối đa 20 chuyến sân bay đi. Với app,
các dòng thống kê đó cũng chỉ đến từ những ngày trước ngày dự đoán.

Do cách tạo `prev_*` khi train và app không giống hệt nhau, không nên hiểu
điểm Test như bảo đảm hiệu quả của app thời gian thực. Ngoài ra, app tính
`global_delay_mean` từ toàn bộ file; nếu dự đoán một ngày nằm giữa khoảng ngày
của file, giá trị dự phòng này có thể chứa thông tin từ các ngày sau ngày đó.

## 7. Sơ đồ nhớ nhanh

```text
BTS CSV
  ↓ lọc và lưu khi chạy tiền xử lý (nếu chưa có cache)
KQ/cleaned_flights.parquet  ← app đọc lúc khởi động; app không tự ghi thêm
  ↓
Người dùng nhập ngày + Tail number
  ↓
Lọc FlightDate < ngày dự đoán
  ↓
Tìm Tail number khớp → lấy bản ghi gần nhất trong file
  ├─ ô trễ nhập tay có số? dùng số nhập
  ├─ không nhập nhưng tìm thấy bản ghi? lấy ArrDelay/DepDelay/TaxiOut
  └─ không có bản ghi? dùng giá trị mặc định
  ↓
Tạo feature (trễ trước, turn_slack, thống kê tuyến/sân bay...)
  ↓
Đưa vector feature vào model → dự đoán
```

**Kết luận:** lịch sử của app là bản dữ liệu BTS đã lọc và lưu trên đĩa; nó
không tự cập nhật sau mỗi dự đoán. Khi không có Tail number hoặc bản ghi phù
hợp, app không thể biết chuyến trước thật sự là chuyến nào và sẽ dùng số nhập
tay hoặc các giá trị mặc định.
