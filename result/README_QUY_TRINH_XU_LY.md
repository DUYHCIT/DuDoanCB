# Quy trinh xu ly du lieu va huan luyen mo hinh

Tai lieu nay mo ta pipeline du doan so phut tre khoi hanh bang du lieu BTS
trong `data/raw/`. Muc tieu la chi su dung cac du lieu, lich su hoac dau
hieu co the biet truoc gio khoi hanh du kien. Ket qua duoc luu trong
`result/`.

## 1. Nguon du lieu

Nguon dau vao la cac file CSV BTS trong `data/raw/`, thuong gom cac cot:

- Ngay bay va gio khoi hanh/toi du kien.
- Ma hang, may bay, san bay di va san bay den.
- Khoang cach va thoi luong bay theo lich.
- Do tre khoi hanh, do tre den, thoi gian taxi va cot huong chinh.

Tieu de code va ten cot duoc doi sang ten tieng Anh ngan gon de de xu ly.
`DepDelay` la nhan du doan: so phut tre khoi hanh.

## 2. Lam sach du lieu

1. Loai cac dong co nguyen nhan cham tre duoc ghi nhan sau chuyen bay; cot dung de loc chi doc tam thoi va khong duoc luu lam dac trung.
2. Bo chuyen bay bi huy hoac khong co `DepDelay`.
3. Bo cac chuyen co ma canh bao an ninh.
4. Gioi han trong 5 hang `WN`, `DL`, `AA`, `OO`, `UA` va 20 san bay nghien cuu.
5. Sap xep theo ngay va gio khoi hanh du kien.

Sau loc, du lieu song o trong `cleaned_flights.parquet`. Tuy nhien, data nay
khong co du lieu hoan thanh sau bay duoc dung lam dau vao cua mo hinh.

## 3. Nhom dac trung

Moi dong la mot chuyen bay. Dac trung khong duoc tao tu so lieu cua chinh
chuyen bay hien tai neu so lieu chi tro thanh biet sau khi bay.

### 3.1. Nhom lich va lich trinh — 13 dac trung

| Dac trung | Cach tinh / y nghia |
|---|---|
| `dep_min` | Gio khoi hanh du kien doi sang phut trong ngay. |
| `dep_hour` | Gio khoi hanh tu 0 den 23. |
| `is_peak` | Cot co gio cao diem theo gio du kien. |
| `month`, `dow`, `is_weekend`, `doy` | Thang, thu trong tuan, cuoi tuan va ngay trong nam. |
| `Distance` | Khoang cach du kien cua tuyen, don vi mile. |
| `CRSElapsedTime` | Thoi luong bay theo lich cong bo. |
| `route_hist` | Trung binh tre khoi hanh cua cac chuyen truoc cung tuyen. |
| `carrier_hist` | Trung binh tre khoi hanh cua cac chuyen truoc cung hang. |
| `origin_hist` | Trung binh tre khoi hanh cua cac chuyen truoc cung san bay di. |
| `dest_hist` | Trung binh tre khoi hanh cua cac chuyen truoc cung san bay den. |

### 3.2. Nhom vong quay may bay — 9 dac trung

| Dac trung | Cach tinh / y nghia |
|---|---|
| `leg_num_today` | Thu tu chang cua may bay trong ngay. |
| `prev_arr_delay` | Do tre den cua chang truoc cung so hieu may bay. |
| `prev_dep_delay` | Do tre khoi hanh cua chang truoc cung may bay. |
| `prev2_arr_delay` | Do tre den cua chang thu hai truoc. |
| `prev_taxi_out` | Thoi gian taxi ra duong bang cua chang truoc. |
| `sched_turn_min` | Gio khoi hanh hien tai tru gio den lich cua chang truoc. |
| `turn_slack` | Thoi gian quay vong lich tru do tre den cua chang truoc. |
| `tail_delay_sofar` | Trung binh tre khoi hanh cua cac chang truoc cung may bay trong ngay. |
| `prev_late15` | Co nha nhi 1 neu chang truoc tre tren 15 phut. |

Gia tri cua chang truoc chi lay bang `shift(1)` hoac `shift(2)`. Voi may bay
chua co lich su, cac gia tri du phong duoc ghi ro thay vi xem chuyen hien tai
nhu thong tin da co san.

### 3.3. Nhom trang thai san bay va mang luoi — 14 dac trung

| Dac trung | Cach tinh / y nghia |
|---|---|
| `origin_n_sofar` | So chuyen da cang tai san bay di trong ngay theo du lieu hien co. |
| `origin_dep_sofar` | Trung binh tre khoi hanh cua san bay di den thoi diem quan sat. |
| `origin_dep_last10` | Trung binh 10 chuyen gan nhat tai san bay di. |
| `origin_frac_late20` | Ty le cac chuyen gan nhat tre tren 15 phut tai san bay di. |
| `dest_dep_sofar` | Trung binh tre khoi hanh cua cac chuyen truoc tai san bay den. |
| `dest_frac_late20` | Ty le tre tren 15 phut trong 20 chuyen gan nhat tai san bay den. |
| `net_dep_sofar` | Trung binh tre khoi hanh cua mang luoi den thoi diem quan sat. |
| `net_frac_late50` | Ty le tre tren 15 phut trong 50 chuyen gan nhat tren mang luoi. |
| `car_org_sofar` | Trung binh tre cua cung hang tai cung san bay di. |
| `route_last5` | Trung binh tre cua 5 chuyen gan nhat tren cung tuyen. |
| `hour_sin`, `hour_cos` | Ma hoa chu ky gio trong ngay bang sin/cos. |
| `doy_sin`, `doy_cos` | Ma hoa ngay trong nam bang sin/cos. |

Cac tham so lich su duoc tao theo thu tu ngay va gio khoi hanh du kien.
Khi chua co lich su, cac gia tri trung binh dung GMEAN va ty le dung 0.2.

### 3.4. Ma hoa phan loai — 42 dac trung

Mot trong cac dieu kien tham chieu duoc loai bang `drop_first=True`:

- 19 cot san bay di.
- 19 cot san bay den.
- 4 cot hang bay.

Tong so dac trung mo hinh:

```text
13 lich/lịch trinh
+ 9 vong quay may bay
+ 14 trang thai san bay/mang luoi
+ 42 bien one-hot
= 78
```

Thuc te cot trung tinh va mot so cột trong Parquet co the khac ten khi notebook
duoc chay. Ma tran dau vao cuoi cung chi lay cac ten trong danh sach
`ALL_FEATS`, loai bo nhan, cot ham va cac bien dat sau.

## 4. Ma tran tuong quan

Ma tran tuong quan Pearson trong qua trinh tien xu ly chi chon cac bien co san
truoc khoi hanh:

- `DepDelay`: nhan muc tieu, dung de doc tuong quan.
- `CRSDepTime`: gio khoi hanh du kien.
- `CRSArrTime`: gio den du kien.
- `CRSElapsedTime`: thoi luong lich.
- `Distance`: khoang cach tuyen.

Khong dua cac cot sau chuyến bay, cot nguyên nhan duoc ghi sau, cot huy,
cot an ninh va cot du lieu thuc te den vao ma tran.

Ma tran chi mo ta moi tuong quan tuyen tinh. He so gan 1 hoac -1 khong tien
donh quan he nhan qua va khong tu dong chung minh dac trung nen duoc bo.

## 5. Chia du lieu

Moc chia thoi gian la `2026-07-01`:

- Train: tu 2025-09-01 den 2026-06-30.
- Test: tu 2026-07-01 den 2026-08-31.

Khong xao tron ngau nhien. Cach chia nay giam nguy co mot giai doan cua cung
ngay bay xuat hien dong thoi tren ca Train va Test.

## 6. Nhãn va mo hinh

| Nhãn | Cach tao | Bài toan |
|---|---|---|
| `target_reg_clipped` | `clip(DepDelay, -30, 180)` | Hoi quy phut tre |
| `is_late15` | 1 neu `DepDelay > 15` | Phan loai nhị phan |
| `severity` | Nhan 0/1/2/3 theo cac moc 15, 45, 120 | Phan loai 4 muc |

Mo hinh duoc chay:

- Ridge tuyên tinh.
- LightGBM.
- XGBoost.
- Two-stage Hurdle gom bo phan loai va hai lop hoi quy.

Toan bo mo hinh duoc danh gia tren holdout theo thoi gian. Ket qua cu, ket qua
cho thoi diem sau bay va ket qua co tap hop du lieu khac khong duoc gop vao
bang moi.

## 7. Diem can kiem tra

Du lieu lich su phai duoc tao theo thoi diem biet thong tin. Tham so chung
GMEAN, rolling feature va prior mean phai duoc tinh trong rang gio hop le:

- Khong dung nhan hoac cot chi co sau bay.
- Khong dung toan bo ngay hien tai de tao cua so lich su.
- Khong dung cac bien dem so chang con lai cua toan bo ngay neu ma thong tin
  nay khong co san truoc khởi hanh.
- Danh gia khac phan loai phai tren cung holdout va cung pham vi dac trung.

## 8. Cau truc file ket qua

| Tep | Vai tro |
|---|---|
| `flight_delay.ipynb` | Pipeline notebook, phan tich va hinh. |
| `cleaned_flights.parquet` | Du lieu BTS da loc. |
| `featured_dataset.parquet` | Du lieu sau tao dac trung va nhan. |
| `model_*.joblib` | Mo hinh da huan luyen. |
| `regression_metrics.csv` | Hieu nang hoi quy. |
| `feature_importance.csv` | Gain theo nhom dac trung. |
| `correlation_matrix_processed.csv` | Ma tran tuong quan. |
| `correlation_matrix_processed.png` | Heatmap tuong quan. |
| `correlation_with_depdelay.csv` | Danh sach tuong quan voi nhan. |

## 9. Thu nghiem va giao dien

Giao dien chi can cac thong tin co the nhap truoc khoi hanh: ngay, hang,
san bay, gio du kien, khoang cach va thong tin chang truoc duoc nguoi dung
xac nhan. Giao dien phai xay dung cung danh sach dac trung nhu mo hinh va
khong tao cac cot thai sau bay.
