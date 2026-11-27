# LightGBM sâu nhiều cây

## Cấu hình

- Cây tối đa: 3000
- Learning rate: 0.03
- `num_leaves`: 255
- `max_depth`: 16
- Early stopping: 150 vòng validation không cải thiện
- Số đặc trưng: 82

## Kết quả tập Test

- Số cây dừng sớm: **690**
- R²: **0.475759**
- RMSE: **31.1385 phút**
- MAE: **17.7017 phút**
- Sai số ≤15 phút: **68.38%**
- Sai số ≤30 phút: **86.03%**
- Thời gian: 0.94 phút

Tập Test không tham gia tuning hoặc early stopping.
