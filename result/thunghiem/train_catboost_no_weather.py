from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor, early_stopping, log_evaluation
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "KQ" / "featured_dataset.parquet"
OUTPUT_DIR = Path(__file__).resolve().parent
SEED = 42
TRAIN_END = pd.Timestamp("2026-06-01")
TEST_START = pd.Timestamp("2026-07-01")
MAX_ITERATIONS = 1200
THREADS = min(8, os.cpu_count() or 1)

BASE_FEATURES = [
    "dep_hour",
    "dep_min",
    "is_peak",
    "month",
    "dow",
    "is_weekend",
    "doy",
    "Distance",
    "CRSElapsedTime",
    "route_hist",
    "carrier_hist",
    "origin_hist",
    "dest_hist",
]
ROTATION_FEATURES = [
    "leg_num_today",
    "prev_arr_delay",
    "prev_dep_delay",
    "prev2_arr_delay",
    "prev_taxi_out",
    "sched_turn_min",
    "turn_slack",
    "tail_delay_sofar",
    "prev_late15",
]
NETWORK_FEATURES = [
    "origin_n_sofar",
    "origin_dep_sofar",
    "origin_dep_last10",
    "origin_frac_late20",
    "dest_dep_sofar",
    "dest_frac_late20",
    "net_dep_sofar",
    "net_frac_late50",
    "car_org_sofar",
    "route_last5",
    "sched_padding",
    "hour_sin",
    "hour_cos",
    "doy_sin",
    "doy_cos",
]
CATEGORICAL_FEATURES = ["Origin", "Dest", "Reporting_Airline"]
TARGET = "target_reg_clipped"


def regression_metrics(y_true: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    absolute_error = np.abs(y_true - prediction)
    return {
        "MAE_min": float(mean_absolute_error(y_true, prediction)),
        "RMSE_min": float(np.sqrt(mean_squared_error(y_true, prediction))),
        "R2": float(r2_score(y_true, prediction)),
        "MedianAE_min": float(np.median(absolute_error)),
        "Within_15min_pct": float(np.mean(absolute_error <= 15) * 100),
        "Within_30min_pct": float(np.mean(absolute_error <= 30) * 100),
    }


def make_catboost_frame(frame: pd.DataFrame) -> pd.DataFrame:
    numeric = BASE_FEATURES + ROTATION_FEATURES + NETWORK_FEATURES
    result = frame.loc[:, numeric + CATEGORICAL_FEATURES].copy()
    result[numeric] = result[numeric].astype(np.float32)
    for column in CATEGORICAL_FEATURES:
        result[column] = (
            result[column]
            .astype("object")
            .where(result[column].notna(), "__MISSING__")
            .astype(str)
        )
    return result


def score_row(
    model_name: str,
    split_name: str,
    y_true: np.ndarray,
    prediction: np.ndarray,
    fit_seconds: float,
    prediction_seconds: float,
    best_iteration: int,
    feature_count: int,
) -> dict[str, Any]:
    return {
        "Model": model_name,
        "Split": split_name,
        "Rows": int(len(y_true)),
        **regression_metrics(y_true, prediction),
        "Fit_seconds": float(fit_seconds),
        "Predict_seconds": float(prediction_seconds),
        "Best_iteration": int(best_iteration),
        "Feature_count": int(feature_count),
    }


def add_baseline_scores(
    rows: list[dict[str, Any]],
    split_name: str,
    y_true: np.ndarray,
    baseline_values: dict[str, float],
) -> None:
    for name, value in baseline_values.items():
        prediction = np.full(len(y_true), value, dtype=np.float32)
        rows.append(
            score_row(
                name,
                split_name,
                y_true,
                prediction,
                0.0,
                0.0,
                0,
                0,
            )
        )


def save_figures(
    metrics: pd.DataFrame, importance: pd.DataFrame, predictions: pd.DataFrame
) -> None:
    test_metrics = metrics.loc[metrics["Split"].eq("test")].set_index("Model")
    selected = test_metrics.loc[
        ["LightGBM (không dùng thời tiết)", "CatBoost (không dùng thời tiết)"]
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    colors = ["#718096", "#168c83"]
    for ax, metric, title in zip(
        axes,
        ["MAE_min", "RMSE_min"],
        ["Sai số tuyệt đối trung bình", "Sai số RMSE"],
    ):
        bars = ax.bar(
            ["LightGBM", "CatBoost"], selected[metric].to_numpy(), color=colors
        )
        ax.bar_label(bars, fmt="%.2f")
        ax.set_ylabel("Phút")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("So sánh trên cùng tập kiểm tra theo thời gian")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "so_sanh_mo_hinh.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    top = importance.head(15).sort_values("Importance_pct")
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top["Feature"], top["Importance_pct"], color="#168c83")
    ax.set_xlabel("Mức độ sử dụng tương đối (%)")
    ax.set_title("15 đặc trưng CatBoost sử dụng nhiều nhất")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "catboost_feature_importance.png", dpi=180)
    plt.close(fig)

    residual = predictions["Actual_min"] - predictions["Predicted_min"]
    plot_sample = predictions.sample(
        n=min(20000, len(predictions)), random_state=SEED
    )
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].scatter(
        plot_sample["Actual_min"],
        plot_sample["Predicted_min"],
        s=5,
        alpha=0.2,
        color="#168c83",
    )
    axes[0].plot([-30, 180], [-30, 180], "--", color="#c53030", linewidth=1)
    axes[0].set(xlabel="Thực tế (phút)", ylabel="Dự đoán (phút)", title="Thực tế và dự đoán")
    axes[1].hist(residual, bins=70, color="#718096", edgecolor="white")
    axes[1].axvline(0, color="#c53030", linestyle="--", linewidth=1)
    axes[1].set(xlabel="Phần dư: thực tế - dự đoán (phút)", ylabel="Số chuyến", title="Phân phối phần dư")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "catboost_sai_so.png", dpi=180)
    plt.close(fig)


def write_report(
    df: pd.DataFrame,
    split_counts: dict[str, int],
    metrics: pd.DataFrame,
    importance: pd.DataFrame,
    monthly: pd.DataFrame,
    error_groups: pd.DataFrame,
    cat_best_iteration: int,
    lgb_best_iteration: int,
) -> None:
    test = metrics.loc[metrics["Split"].eq("test")].set_index("Model")
    validation = metrics.loc[metrics["Split"].eq("validation")].set_index("Model")
    cat_test = test.loc["CatBoost (không dùng thời tiết)"]
    lgb_test = test.loc["LightGBM (không dùng thời tiết)"]
    cat_val = validation.loc["CatBoost (không dùng thời tiết)"]
    lgb_val = validation.loc["LightGBM (không dùng thời tiết)"]
    baseline_names = ["Baseline (trung bình)", "Baseline (trung vị)"]
    baseline_rows = [
        (
            name,
            test.loc[name, "MAE_min"],
            test.loc[name, "RMSE_min"],
            test.loc[name, "R2"],
            test.loc[name, "Within_15min_pct"],
        )
        for name in baseline_names
    ]
    top_features = ", ".join(
        f"`{row.Feature}` ({row.Importance_pct:.1f}%)"
        for row in importance.head(5).itertuples()
    )
    improvement = lgb_test["MAE_min"] - cat_test["MAE_min"]
    direction = "thấp hơn" if improvement >= 0 else "cao hơn"
    cat_fit_minutes = cat_test["Fit_seconds"] / 60
    lgb_fit_minutes = lgb_test["Fit_seconds"] / 60
    fit_time_ratio = cat_test["Fit_seconds"] / max(lgb_test["Fit_seconds"], 1e-9)
    median_baseline = test.loc["Baseline (trung vị)"]
    median_mae_gain = median_baseline["MAE_min"] - cat_test["MAE_min"]
    within15_delta = (
        cat_test["Within_15min_pct"] - median_baseline["Within_15min_pct"]
    )
    early_stopping_note = (
        f"CatBoost chạm giới hạn {MAX_ITERATIONS:,} vòng mà chưa dừng sớm; "
        "kết quả ở giới hạn này có thể còn phụ thuộc vào số vòng lặp."
        if cat_best_iteration >= MAX_ITERATIONS
        else f"CatBoost dừng sớm ở vòng {cat_best_iteration:,}."
    )
    baseline_table = "\n".join(
        f"| {name} | — | — | — | {mae:.2f} | {rmse:.2f} | {r2:.4f} | {within15:.2f}% | 0.00 |"
        for name, mae, rmse, r2, within15 in baseline_rows
    )
    monthly_table = "\n".join(
        f"| {row.Month} | {row.Rows:,} | {row.MAE_min:.2f} | {row.RMSE_min:.2f} | {row.R2:.4f} |"
        for row in monthly.itertuples()
    )
    error_table = "\n".join(
        f"| {row.Actual_delay_group} | {row.Rows:,} | {row.MAE_min:.2f} | {row.RMSE_min:.2f} | {row.R2:.4f} |"
        for row in error_groups.itertuples()
    )

    report = f"""# CatBoost không dùng thời tiết: kết quả thực nghiệm

## Mục tiêu và cách đọc kết quả

Mục tiêu là dự đoán `DepDelay` tính bằng phút. Nhãn hồi quy dùng cột `target_reg_clipped`, tức độ trễ đã giới hạn ở khoảng `[-30, 180]` phút theo thiết kế của bộ dữ liệu. Đây là giới hạn của nhãn, không phải giới hạn đầu ra sau dự đoán. Biến thời tiết bị loại hoàn toàn khỏi đầu vào. CatBoost thay thế mô hình Hurdle hai giai đoạn trong thí nghiệm mới; LightGBM được huấn luyện lại trên cùng kỳ dữ liệu và cùng thông tin đầu vào khả dụng để làm đối chứng công bằng hơn.

## Thiết kế thực nghiệm

- Dữ liệu: `KQ/featured_dataset.parquet`, {len(df):,} chuyến bay từ {df["FlightDate"].min().date()} đến {df["FlightDate"].max().date()}.
- Huấn luyện và chọn số vòng lặp: các chuyến trước 2026-06-01 ({split_counts["train"]:,} dòng); validation theo tháng 06/2026 ({split_counts["validation"]:,} dòng).
- Đánh giá cuối: 2026-07-01 đến 2026-08-31 ({split_counts["test"]:,} dòng), không dùng để chọn mô hình hay số vòng lặp.
- Cùng một nhãn, ranh giới thời gian và nhóm đặc trưng cho hai mô hình. CatBoost nhận `Origin`, `Dest`, `Reporting_Airline` dạng categorical gốc; LightGBM dùng các cột one-hot đã có. Không dùng các biến số lượng chuyến còn lại trong ngày (`tail_legs_today`, `legs_remaining`) vì chúng nhìn trước toàn bộ ngày.
- Sau khi chọn số vòng lặp trên validation, mỗi mô hình được huấn luyện lại bằng toàn bộ dữ liệu đến hết tháng 06 trước khi dự đoán tập kiểm tra.

Đầu vào CatBoost gồm {len(BASE_FEATURES) + len(ROTATION_FEATURES) + len(NETWORK_FEATURES) + len(CATEGORICAL_FEATURES)} đặc trưng: lịch trình, lịch sử chuyến bay/sân bay/mạng lưới và ba biến phân loại gốc. Các trường nhãn và biến sinh từ kết quả chuyến bay hiện tại không nằm trong danh sách đầu vào.

## Kết quả

| Mô hình | Validation MAE | Validation RMSE | Validation R² | Test MAE | Test RMSE | Test R² | Sai số test ±15 phút | Fit tổng (phút) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CatBoost | {cat_val["MAE_min"]:.2f} | {cat_val["RMSE_min"]:.2f} | {cat_val["R2"]:.4f} | {cat_test["MAE_min"]:.2f} | {cat_test["RMSE_min"]:.2f} | {cat_test["R2"]:.4f} | {cat_test["Within_15min_pct"]:.2f}% | {cat_fit_minutes:.2f} |
| LightGBM | {lgb_val["MAE_min"]:.2f} | {lgb_val["RMSE_min"]:.2f} | {lgb_val["R2"]:.4f} | {lgb_test["MAE_min"]:.2f} | {lgb_test["RMSE_min"]:.2f} | {lgb_test["R2"]:.4f} | {lgb_test["Within_15min_pct"]:.2f}% | {lgb_fit_minutes:.2f} |
{baseline_table}

CatBoost có MAE trên tập kiểm tra {abs(improvement):.2f} phút {direction} LightGBM; chênh lệch này nhỏ, chưa đủ cơ sở để xem là cải thiện có ý nghĩa nghiệp vụ. Đổi lại, thời gian fit CatBoost gấp khoảng {fit_time_ratio:.1f} lần LightGBM trong lần chạy này. So với baseline trung vị, CatBoost giảm MAE {median_mae_gain:.2f} phút và tăng R² từ {median_baseline["R2"]:.4f} lên {cat_test["R2"]:.4f}, nhưng tỷ lệ dự đoán trong ±15 phút thấp hơn {abs(within15_delta):.2f} điểm phần trăm. Điều này cho thấy MAE/R² và tỷ lệ gần đúng phản ánh các khía cạnh khác nhau của phân phối sai số.

Số vòng được chọn: CatBoost {cat_best_iteration:,}, LightGBM {lgb_best_iteration:,}. {early_stopping_note} LightGBM dừng sớm trên validation. Các chỉ số đầy đủ và thời gian dự đoán nằm trong `catboost_metrics.csv`; tách kết quả tháng 7 và tháng 8 ở `catboost_test_by_month.csv`.

### Mức ổn định theo thời gian

| Tháng kiểm tra | Số chuyến | MAE (phút) | RMSE (phút) | R² |
|---|---:|---:|---:|---:|
{monthly_table}

### Diễn giải đặc trưng

Năm biến có mức độ sử dụng cao nhất theo CatBoost: {top_features}. Đây là độ quan trọng theo cách mô hình sử dụng biến, không chứng minh quan hệ nhân quả. Bảng đầy đủ nằm ở `catboost_feature_importance.csv`.

### Hành vi sai số

`catboost_error_by_delay_group.csv` phân rã lỗi theo mức trễ thực tế. Đặc biệt, nhóm trễ lớn thường khó dự báo chỉ từ các biến lịch trình và lịch sử; không nên che khuất nhóm này bằng chỉ số trung bình chung. Biểu đồ thực tế-dự đoán và phân phối phần dư được lưu tại `catboost_sai_so.png`.

| Nhóm trễ thực tế | Số chuyến | MAE (phút) | RMSE (phút) | R² |
|---|---:|---:|---:|---:|
{error_table}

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

**Thiết lập CatBoost:** depth=8, learning rate=0.05, L2=5, patience=120 vòng, giới hạn {MAX_ITERATIONS:,} vòng; vòng tốt nhất trên validation={cat_best_iteration:,}. {early_stopping_note} Random seed={SEED}; môi trường sử dụng {THREADS} luồng.
"""
    (OUTPUT_DIR / "BAO_CAO_CATBOOST_KHONG_THOI_TIET.md").write_text(
        report, encoding="utf-8"
    )


def run_experiment() -> dict[str, Any]:
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Required feature dataset was not found: {DATA_PATH}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    frame = pd.read_parquet(DATA_PATH)
    required = (
        BASE_FEATURES
        + ROTATION_FEATURES
        + NETWORK_FEATURES
        + CATEGORICAL_FEATURES
        + [TARGET, "FlightDate", "DepDelay"]
    )
    missing = sorted(set(required).difference(frame.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    frame["FlightDate"] = pd.to_datetime(frame["FlightDate"], errors="raise")
    if frame[TARGET].isna().any() or not np.isfinite(frame[TARGET]).all():
        raise ValueError("The selected regression target contains missing/non-finite values.")

    train_mask = frame["FlightDate"] < TRAIN_END
    validation_mask = (frame["FlightDate"] >= TRAIN_END) & (
        frame["FlightDate"] < TEST_START
    )
    test_mask = frame["FlightDate"] >= TEST_START
    split_counts = {
        "train": int(train_mask.sum()),
        "validation": int(validation_mask.sum()),
        "test": int(test_mask.sum()),
    }
    if min(split_counts.values()) == 0:
        raise ValueError(f"A temporal split is empty: {split_counts}")

    fit = frame.loc[train_mask]
    validation = frame.loc[validation_mask]
    train_validation = frame.loc[train_mask | validation_mask]
    test = frame.loc[test_mask]
    y_fit = fit[TARGET].to_numpy(dtype=np.float32)
    y_validation = validation[TARGET].to_numpy(dtype=np.float32)
    y_train_validation = train_validation[TARGET].to_numpy(dtype=np.float32)
    y_test = test[TARGET].to_numpy(dtype=np.float32)
    x_cat_fit = make_catboost_frame(fit)
    x_cat_validation = make_catboost_frame(validation)
    x_cat_train_validation = make_catboost_frame(train_validation)
    x_cat_test = make_catboost_frame(test)
    cat_feature_indices = [
        x_cat_fit.columns.get_loc(column) for column in CATEGORICAL_FEATURES
    ]
    one_hot_features = [
        column
        for column in frame.columns
        if column.startswith(("Origin_", "Dest_", "Reporting_Airline_"))
    ]
    lgb_features = BASE_FEATURES + ROTATION_FEATURES + NETWORK_FEATURES + one_hot_features
    x_lgb_fit = fit.loc[:, lgb_features].astype(np.float32)
    x_lgb_validation = validation.loc[:, lgb_features].astype(np.float32)
    x_lgb_train_validation = train_validation.loc[:, lgb_features].astype(np.float32)
    x_lgb_test = test.loc[:, lgb_features].astype(np.float32)
    scores: list[dict[str, Any]] = []

    for split_name, y_true, training_target in [
        ("validation", y_validation, y_fit),
        ("test", y_test, y_train_validation),
    ]:
        add_baseline_scores(
            scores,
            split_name,
            y_true,
            {
                "Baseline (trung bình)": float(np.mean(training_target)),
                "Baseline (trung vị)": float(np.median(training_target)),
            },
        )

    cat_params = {
        "iterations": MAX_ITERATIONS,
        "depth": 8,
        "learning_rate": 0.05,
        "loss_function": "RMSE",
        "eval_metric": "MAE",
        "l2_leaf_reg": 5.0,
        "random_seed": SEED,
        "thread_count": THREADS,
        "allow_writing_files": False,
        "verbose": 100,
    }
    started = time.perf_counter()
    cat_selector = CatBoostRegressor(**cat_params)
    cat_selector.fit(
        x_cat_fit,
        y_fit,
        cat_features=cat_feature_indices,
        eval_set=(x_cat_validation, y_validation),
        early_stopping_rounds=120,
        use_best_model=True,
    )
    cat_selection_fit_seconds = time.perf_counter() - started
    cat_best_iteration = max(1, int(cat_selector.best_iteration_) + 1)
    started = time.perf_counter()
    cat_validation_prediction = cat_selector.predict(x_cat_validation)
    validation_predict_seconds = time.perf_counter() - started
    scores.append(
        score_row(
            "CatBoost (không dùng thời tiết)",
            "validation",
            y_validation,
            cat_validation_prediction,
            cat_selection_fit_seconds,
            validation_predict_seconds,
            cat_best_iteration,
            x_cat_fit.shape[1],
        )
    )
    cat_final = CatBoostRegressor(**{**cat_params, "iterations": cat_best_iteration})
    started = time.perf_counter()
    cat_final.fit(
        x_cat_train_validation,
        y_train_validation,
        cat_features=cat_feature_indices,
    )
    cat_refit_seconds = time.perf_counter() - started
    cat_fit_seconds = cat_selection_fit_seconds + cat_refit_seconds
    started = time.perf_counter()
    cat_test_prediction = cat_final.predict(x_cat_test).astype(np.float32)
    cat_predict_seconds = time.perf_counter() - started
    scores[-1]["Fit_seconds"] = float(cat_fit_seconds)
    scores.append(
        score_row(
            "CatBoost (không dùng thời tiết)",
            "test",
            y_test,
            cat_test_prediction,
            cat_fit_seconds,
            cat_predict_seconds,
            cat_best_iteration,
            x_cat_fit.shape[1],
        )
    )
    cat_final.save_model(str(OUTPUT_DIR / "catboost_no_weather.cbm"))
    cat_importance = pd.DataFrame(
        {
            "Feature": x_cat_fit.columns,
            "Importance": cat_final.get_feature_importance(),
        }
    ).sort_values("Importance", ascending=False)
    cat_importance["Importance_pct"] = (
        cat_importance["Importance"] / cat_importance["Importance"].sum() * 100
    )
    cat_importance.to_csv(
        OUTPUT_DIR / "catboost_feature_importance.csv",
        index=False,
        encoding="utf-8-sig",
    )

    lgb_params = {
        "objective": "regression",
        "n_estimators": MAX_ITERATIONS,
        "learning_rate": 0.05,
        "num_leaves": 63,
        "subsample": 0.85,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "random_state": SEED,
        "n_jobs": THREADS,
        "verbosity": -1,
    }
    started = time.perf_counter()
    lgb_selector = LGBMRegressor(**lgb_params)
    lgb_selector.fit(
        x_lgb_fit,
        y_fit,
        eval_set=[(x_lgb_validation, y_validation)],
        eval_metric="l1",
        callbacks=[early_stopping(120, verbose=False), log_evaluation(100)],
    )
    lgb_selection_fit_seconds = time.perf_counter() - started
    lgb_best_iteration = max(1, int(lgb_selector.best_iteration_ or MAX_ITERATIONS))
    started = time.perf_counter()
    lgb_validation_prediction = lgb_selector.predict(
        x_lgb_validation, num_iteration=lgb_best_iteration
    ).astype(np.float32)
    lgb_validation_predict_seconds = time.perf_counter() - started
    scores.append(
        score_row(
            "LightGBM (không dùng thời tiết)",
            "validation",
            y_validation,
            lgb_validation_prediction,
            lgb_selection_fit_seconds,
            lgb_validation_predict_seconds,
            lgb_best_iteration,
            len(lgb_features),
        )
    )
    lgb_final = LGBMRegressor(**{**lgb_params, "n_estimators": lgb_best_iteration})
    started = time.perf_counter()
    lgb_final.fit(x_lgb_train_validation, y_train_validation)
    lgb_refit_seconds = time.perf_counter() - started
    lgb_fit_seconds = lgb_selection_fit_seconds + lgb_refit_seconds
    started = time.perf_counter()
    lgb_test_prediction = lgb_final.predict(x_lgb_test).astype(np.float32)
    lgb_predict_seconds = time.perf_counter() - started
    scores.append(
        score_row(
            "LightGBM (không dùng thời tiết)",
            "test",
            y_test,
            lgb_test_prediction,
            lgb_fit_seconds,
            lgb_predict_seconds,
            lgb_best_iteration,
            len(lgb_features),
        )
    )

    metrics = pd.DataFrame(scores)
    metrics.to_csv(
        OUTPUT_DIR / "catboost_metrics.csv", index=False, encoding="utf-8-sig"
    )
    predictions = pd.DataFrame(
        {
            "FlightDate": test["FlightDate"].dt.strftime("%Y-%m-%d").to_numpy(),
            "Actual_min": y_test,
            "Predicted_min": cat_test_prediction,
            "AbsoluteError_min": np.abs(y_test - cat_test_prediction),
            "LightGBM_Predicted_min": lgb_test_prediction,
        }
    )
    predictions.to_csv(
        OUTPUT_DIR / "catboost_test_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    monthly_rows = []
    for month, rows in predictions.groupby(predictions["FlightDate"].str[:7]):
        monthly_rows.append(
            {"Month": month, "Rows": len(rows), **regression_metrics(
                rows["Actual_min"].to_numpy(), rows["Predicted_min"].to_numpy()
            )}
        )
    monthly = pd.DataFrame(monthly_rows)
    monthly.to_csv(
        OUTPUT_DIR / "catboost_test_by_month.csv", index=False, encoding="utf-8-sig"
    )

    error_group = pd.cut(
        test["DepDelay"].to_numpy(),
        bins=[-np.inf, 0, 15, 60, np.inf],
        labels=["DepDelay <= 0", "0 < DepDelay <= 15", "15 < DepDelay <= 60", "DepDelay > 60"],
        right=True,
    )
    error_rows = []
    for label, indices in pd.Series(error_group).groupby(error_group, observed=False).groups.items():
        indices = np.asarray(list(indices), dtype=int)
        if len(indices):
            error_rows.append(
                {
                    "Actual_delay_group": str(label),
                    "Rows": len(indices),
                    **regression_metrics(y_test[indices], cat_test_prediction[indices]),
                }
            )
    error_groups = pd.DataFrame(error_rows)
    error_groups.to_csv(
        OUTPUT_DIR / "catboost_error_by_delay_group.csv",
        index=False,
        encoding="utf-8-sig",
    )

    save_figures(metrics, cat_importance, predictions)
    write_report(
        frame,
        split_counts,
        metrics,
        cat_importance,
        monthly,
        error_groups,
        cat_best_iteration,
        lgb_best_iteration,
    )
    (OUTPUT_DIR / "experiment_config.json").write_text(
        json.dumps(
            {
                "dataset": str(DATA_PATH.relative_to(ROOT)),
                "target": TARGET,
                "train_end_exclusive": TRAIN_END.strftime("%Y-%m-%d"),
                "test_start": TEST_START.strftime("%Y-%m-%d"),
                "split_rows": split_counts,
                "features": BASE_FEATURES
                + ROTATION_FEATURES
                + NETWORK_FEATURES
                + CATEGORICAL_FEATURES,
                "excluded_features": [
                    "WeatherDelay",
                    "tail_legs_today",
                    "legs_remaining",
                    "DepDelay",
                    "target_reg_clipped",
                    "is_late15",
                    "severity",
                ],
                "seed": SEED,
                "threads": THREADS,
                "catboost_parameters": {
                    "depth": 8,
                    "learning_rate": 0.05,
                    "l2_leaf_reg": 5.0,
                    "max_iterations": MAX_ITERATIONS,
                    "best_iteration": cat_best_iteration,
                },
                "lightgbm_best_iteration": lgb_best_iteration,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    console_summary = metrics.to_string(
        index=False, float_format=lambda value: f"{value:.4f}"
    )
    print(console_summary.encode("ascii", "backslashreplace").decode("ascii"))
    print(f"\nWrote experiment artifacts to {OUTPUT_DIR}")
    return {
        "metrics": metrics,
        "feature_importance": cat_importance,
        "monthly": monthly,
        "error_groups": error_groups,
        "split_counts": split_counts,
    }


if __name__ == "__main__":
    run_experiment()
