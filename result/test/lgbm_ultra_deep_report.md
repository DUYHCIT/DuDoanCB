# LightGBM siêu sâu

## Cấu hình

- Cây tối đa: **30000**
- `num_leaves`: **2550** (gấp 10)
- `max_depth`: **160** (gấp 10)
- Learning rate: 0.03
- Early stopping: 150 vòng không cải thiện trên validation
- Số đặc trưng: 82

## Validation

- R²: **0.489317**
- MAE: **16.2814 phút**
- RMSE: **29.2131 phút**

## Test

- Số cây dừng sớm: **126**
- R²: **0.467050**
- MAE: **17.8640 phút**
- RMSE: **31.3961 phút**
- Sai số ≤15 phút: **68.17%**
- Sai số ≤30 phút: **85.93%**
- Thời gian: 1.45 phút

Tập Test không tham gia tuning hoặc early stopping.
