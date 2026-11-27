# So sánh tuning LightGBM

## Kết quả

| Model | R² | RMSE (phút) | MAE (phút) | ≤15 phút | ≤30 phút |
|---|---:|---:|---:|---:|---:|
| Baseline 500 | 0.492974 | 29.1083 | 16.0595 | 72.03% | 88.13% |
| Tuned 1500 | 0.494742 | 29.0575 | 15.9933 | 72.26% | 88.15% |

## Đánh giá cuối trên Test

- Cấu hình được chọn: **Tuned 1500** theo MAE thấp nhất trên validation.
- R²: **0.472332**
- RMSE: **31.2401 phút**
- MAE: **17.7135 phút**
- Sai số ≤15 phút: **68.38%**
- Sai số ≤30 phút: **86.11%**
- Train: 954,159; Validation: 95,415; Test: 200,668
- Thời gian chạy: 0.71 phút

Tập Test được giữ riêng và không dùng để chọn siêu tham số.
