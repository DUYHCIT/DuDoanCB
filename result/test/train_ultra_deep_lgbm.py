from __future__ import annotations

import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "KQ" / "featured_dataset.parquet"
OUTPUT_DIR = Path(__file__).resolve().parent
SPLIT_DATE = np.datetime64("2026-07-01")
SEED = 42


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    errors = np.abs(y_true - y_pred)
    return {
        "R2": float(r2_score(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "Within_15min_pct": float(np.mean(errors <= 15) * 100),
        "Within_30min_pct": float(np.mean(errors <= 30) * 100),
    }


def main() -> None:
    started = time.time()
    df = pd.read_parquet(DATA_PATH)

    features = [
        "dep_hour", "dep_min", "is_peak", "month", "dow", "is_weekend", "doy",
        "Distance", "CRSElapsedTime", "route_hist", "carrier_hist", "origin_hist",
        "dest_hist", "leg_num_today", "prev_arr_delay", "prev_dep_delay",
        "prev2_arr_delay", "prev_taxi_out", "sched_turn_min", "turn_slack",
        "tail_delay_sofar", "prev_late15", "tail_legs_today", "legs_remaining",
        "origin_n_sofar", "origin_dep_sofar", "origin_dep_last10",
        "origin_frac_late20", "dest_dep_sofar", "dest_frac_late20",
        "net_dep_sofar", "net_frac_late50", "car_org_sofar", "route_last5",
        "sched_padding", "hour_sin", "hour_cos", "doy_sin", "doy_cos",
        "WeatherDelay",
    ]
    features += [
        column for column in df.columns
        if column.startswith(("Origin_", "Dest_", "Reporting_Airline_"))
    ]

    train_df = df.loc[df["FlightDate"].to_numpy() < SPLIT_DATE].copy()
    test_df = df.loc[df["FlightDate"].to_numpy() >= SPLIT_DATE].copy()
    train_df["_sort_date"] = pd.to_datetime(train_df["FlightDate"])
    train_df = train_df.sort_values("_sort_date").reset_index(drop=True)

    validation_rows = int(len(train_df) * 0.10)
    fit_df = train_df.iloc[:-validation_rows].copy()
    valid_df = train_df.iloc[-validation_rows:].copy()

    X_fit = fit_df[features].astype(np.float32)
    y_fit = fit_df["target_reg_clipped"].to_numpy(dtype=np.float32)
    X_valid = valid_df[features].astype(np.float32)
    y_valid = valid_df["target_reg_clipped"].to_numpy(dtype=np.float32)
    X_train = train_df[features].astype(np.float32)
    y_train = train_df["target_reg_clipped"].to_numpy(dtype=np.float32)
    X_test = test_df[features].astype(np.float32)
    y_test = test_df["target_reg_clipped"].to_numpy(dtype=np.float64)

    params = {
        "objective": "regression",
        "metric": "l1",
        "learning_rate": 0.03,
        "num_leaves": 2550,
        "max_depth": 160,
        "min_child_samples": 20,
        "subsample": 0.90,
        "subsample_freq": 1,
        "colsample_bytree": 0.85,
        "reg_alpha": 0.10,
        "reg_lambda": 1.0,
        "random_state": SEED,
        "n_jobs": -1,
        "verbosity": -1,
    }

    model = lgb.LGBMRegressor(n_estimators=30000, **params)
    model.fit(
        X_fit,
        y_fit,
        eval_set=[(X_valid, y_valid)],
        eval_metric="l1",
        callbacks=[
            lgb.early_stopping(stopping_rounds=150, verbose=False),
            lgb.log_evaluation(period=500),
        ],
    )

    best_iteration = int(model.best_iteration_ or model.n_estimators)
    valid_pred = model.predict(X_valid, num_iteration=best_iteration)
    valid_metrics = evaluate(y_valid, valid_pred)

    print(
        f"Early stopping at {best_iteration} trees; "
        f"validation MAE={valid_metrics['MAE']:.4f}",
        flush=True,
    )

    final_model = lgb.LGBMRegressor(n_estimators=best_iteration, **params)
    final_model.fit(X_train, y_train)
    test_pred = final_model.predict(X_test)
    test_metrics = evaluate(y_test, test_pred)

    result_row = {
        "Model": "LightGBM Ultra Deep 30000",
        "n_estimators_requested": 30000,
        "best_iteration": best_iteration,
        "num_leaves": 2550,
        "max_depth": 160,
        "learning_rate": 0.03,
        "Feature_count": len(features),
        "Train_rows": len(train_df),
        "Validation_rows": len(valid_df),
        "Test_rows": len(test_df),
        "elapsed_seconds": round(time.time() - started, 2),
        **test_metrics,
    }
    pd.DataFrame([result_row]).to_csv(
        OUTPUT_DIR / "lgbm_ultra_deep_test_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    valid_row = {"Model": "Validation", "best_iteration": best_iteration, **valid_metrics}
    pd.DataFrame([valid_row]).to_csv(
        OUTPUT_DIR / "lgbm_ultra_deep_validation_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    joblib.dump(final_model, OUTPUT_DIR / "lgbm_ultra_deep.joblib")

    report = (
        "# LightGBM siêu sâu\n\n"
        "## Cấu hình\n\n"
        "- Cây tối đa: **30000**\n"
        "- `num_leaves`: **2550** (gấp 10)\n"
        "- `max_depth`: **160** (gấp 10)\n"
        "- Learning rate: 0.03\n"
        "- Early stopping: 150 vòng không cải thiện trên validation\n"
        "- Số đặc trưng: 82\n\n"
        "## Validation\n\n"
        f"- R²: **{valid_metrics['R2']:.6f}**\n"
        f"- MAE: **{valid_metrics['MAE']:.4f} phút**\n"
        f"- RMSE: **{valid_metrics['RMSE']:.4f} phút**\n\n"
        "## Test\n\n"
        f"- Số cây dừng sớm: **{best_iteration}**\n"
        f"- R²: **{test_metrics['R2']:.6f}**\n"
        f"- MAE: **{test_metrics['MAE']:.4f} phút**\n"
        f"- RMSE: **{test_metrics['RMSE']:.4f} phút**\n"
        f"- Sai số ≤15 phút: **{test_metrics['Within_15min_pct']:.2f}%**\n"
        f"- Sai số ≤30 phút: **{test_metrics['Within_30min_pct']:.2f}%**\n"
        f"- Thời gian: {(time.time() - started) / 60:.2f} phút\n\n"
        "Tập Test không tham gia tuning hoặc early stopping.\n"
    )
    (OUTPUT_DIR / "lgbm_ultra_deep_report.md").write_text(report, encoding="utf-8")

    print(
        f"Ultra-deep test R2={test_metrics['R2']:.6f} "
        f"MAE={test_metrics['MAE']:.4f} RMSE={test_metrics['RMSE']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
