import os
import sys
import time
import gc
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    r2_score, mean_absolute_error, mean_squared_error,
    accuracy_score, balanced_accuracy_score, f1_score,
    cohen_kappa_score, roc_auc_score, average_precision_score,
    precision_score, recall_score, roc_curve, precision_recall_curve
)
from sklearn.linear_model import Ridge
import lightgbm as lgb
from xgboost import XGBRegressor, XGBClassifier

sns.set_theme(style="whitegrid")
RS = 42
np.random.seed(RS)

def tick(msg, t0):
    print(f"[{time.time()-t0:6.1f}s] {msg}", flush=True)

def main():
    t0 = time.time()
    tick("Starting model training and comprehensive evaluation...", t0)
    
    kq_dir = r"F:\Projects\Python\FlightDelayML\KQ"
    data_path = os.path.join(kq_dir, "featured_dataset.parquet")
    
    if not os.path.exists(data_path):
        print(f"Error: {data_path} not found.")
        return
        
    tick(f"Loading featured dataset from {data_path}...", t0)
    df = pd.read_parquet(data_path)
    tick(f"Loaded {len(df):,} rows, {df.shape[1]} columns.", t0)
    
    # 1. Generate EDA Figures
    tick("Generating EDA Figures...", t0)
    
    # Figure 1: EDA Delay Distributions
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    d = df["DepDelay"]
    CUTS = [15, 45, 120]
    BANDS = ["<=15 min (Đúng giờ)", "15-45 min (Trễ nhẹ)", "45-120 min (Trễ vừa)", ">120 min (Trễ nặng)"]
    
    ax[0].hist(d.clip(-30, 180), bins=70, color="#4c72b0", edgecolor="none")
    for c in CUTS:
        ax[0].axvline(c, color="crimson", ls="--", lw=1.2)
    ax[0].set_title("Phân phối số phút trễ DepDelay (clip [-30, 180])", fontsize=11, fontweight="bold")
    ax[0].set_xlabel("Số phút trễ (phút)")
    ax[0].set_ylabel("Số lượng chuyến bay")
    
    share = df["severity"].value_counts(normalize=True).sort_index()
    bars = ax[1].bar(range(4), share.values, color=["#4c72b0", "#dd8452", "#c44e52", "#8172b3"])
    ax[1].set_xticks(range(4))
    ax[1].set_xticklabels(BANDS, rotation=20, ha="right", fontsize=9)
    ax[1].set_title("Tỷ lệ các mức độ trễ (Severity Bands)", fontsize=11, fontweight="bold")
    for i, v in enumerate(share.values):
        ax[1].text(i, v + 0.015, f"{v:.1%}", ha="center", fontsize=9, fontweight="bold")
        
    srt = np.sort(d.values)
    ax[2].plot(srt, np.linspace(0, 1, len(srt)), color="#2b5c8f", lw=2)
    ax[2].set_xlim(-30, 180)
    ax[2].set_title("Phân phối tích lũy (CDF) của số phút trễ", fontsize=11, fontweight="bold")
    ax[2].set_xlabel("Số phút trễ (phút)")
    ax[2].set_ylabel("Xác suất tích lũy")
    for c in CUTS:
        ax[2].axvline(c, color="crimson", ls="--", lw=1.2)
        
    plt.tight_layout()
    fig1_path = os.path.join(kq_dir, "eda_delay_distributions.png")
    plt.savefig(fig1_path, dpi=200)
    plt.close()
    tick(f"Saved {fig1_path}", t0)
    
    # Figure 2: EDA Rotation & Turn Slack
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    bins = [-1e9, -15, -5, 5, 15, 30, 60, 120, 1e9]
    lbl = ["<-15", "-15..-5", "-5..5", "5..15", "15..30", "30..60", "60..120", ">120"]
    b = pd.cut(df["prev_arr_delay"], bins=bins, labels=lbl)
    grp = df.groupby(b, observed=True).agg(
        late_rate=("is_late15", "mean"),
        mean_delay=("DepDelay", "mean"),
        n=("DepDelay", "size")
    )
    
    overall_rate = float((df["DepDelay"] > 15).mean())
    ax[0].bar(grp.index.astype(str), grp["late_rate"], color="#4c72b0")
    ax[0].axhline(overall_rate, ls="--", c="crimson", label=f"Tỷ lệ chung: {overall_rate:.1%}")
    ax[0].set_title("Tỷ lệ trễ > 15p theo độ trễ chuyến trước", fontsize=11, fontweight="bold")
    ax[0].set_xlabel("Độ trễ đến của chuyến trước (phút)")
    ax[0].set_ylabel("Tỷ lệ trễ > 15 phút")
    ax[0].legend()
    ax[0].tick_params(axis="x", rotation=45)
    
    ax[1].bar(grp.index.astype(str), grp["mean_delay"], color="#dd8452")
    ax[1].set_title("Độ trễ trung bình theo độ trễ chuyến trước", fontsize=11, fontweight="bold")
    ax[1].set_xlabel("Độ trễ đến của chuyến trước (phút)")
    ax[1].set_ylabel("Số phút trễ trung bình")
    ax[1].tick_params(axis="x", rotation=45)
    
    sl_bins = [-1e9, -60, -30, -10, 10, 30, 60, 120, 1e9]
    sl = pd.cut(df["turn_slack"], bins=sl_bins)
    g2 = df.groupby(sl, observed=True)["is_late15"].mean()
    ax[2].bar(range(len(g2)), g2.values, color="#c44e52")
    ax[2].set_xticks(range(len(g2)))
    ax[2].set_xticklabels([str(i) for i in g2.index], rotation=45, fontsize=7)
    ax[2].set_title("Tỷ lệ trễ theo thời gian dự phòng (Turn Slack)", fontsize=11, fontweight="bold")
    ax[2].set_xlabel("Turn Slack = Thời gian chờ - Trễ chuyến trước (phút)")
    ax[2].set_ylabel("Tỷ lệ trễ > 15 phút")
    
    plt.tight_layout()
    fig2_path = os.path.join(kq_dir, "eda_rotation_turn_slack.png")
    plt.savefig(fig2_path, dpi=200)
    plt.close()
    tick(f"Saved {fig2_path}", t0)
    
    # 2. Prepare Feature Blocks
    BASE_FEATS = [
        "dep_hour", "dep_min", "is_peak", "month", "dow", "is_weekend", "doy",
        "Distance", "CRSElapsedTime", "route_hist", "carrier_hist", "origin_hist", "dest_hist"
    ]
    ROTATION = [
        "leg_num_today", "prev_arr_delay", "prev_dep_delay", "prev2_arr_delay", "prev_taxi_out",
        "sched_turn_min", "turn_slack", "tail_delay_sofar", "prev_late15",
        "tail_legs_today", "legs_remaining"
    ]
    NETWORK = [
        "origin_n_sofar", "origin_dep_sofar", "origin_dep_last10", "origin_frac_late20",
        "dest_dep_sofar", "dest_frac_late20", "net_dep_sofar", "net_frac_late50",
        "car_org_sofar", "route_last5", "sched_padding", "hour_sin", "hour_cos", "doy_sin", "doy_cos"
    ]
    WEATHER = ["WeatherDelay"]
    
    cat_cols = [c for c in df.columns if c.startswith(("Origin_", "Dest_", "Reporting_Airline_"))]
    ALL_FEATS = BASE_FEATS + ROTATION + NETWORK + WEATHER + cat_cols
    
    print(f"\nFeature counts: Baseline={len(BASE_FEATS)}, Rotation={len(ROTATION)}, Network={len(NETWORK)}, Weather={len(WEATHER)}, Categorical One-Hot={len(cat_cols)}")
    print(f"Total features for Full Model: {len(ALL_FEATS)}")
    
    # Time-based split: Train (2025-09-01 to 2026-06-30), Test (2026-07-01 to 2026-08-31)
    split_date = np.datetime64("2026-07-01")
    tr_mask = df["FlightDate"].values < split_date
    te_mask = df["FlightDate"].values >= split_date
    
    print(f"\nTrain set: {tr_mask.sum():,} flights ({df.loc[tr_mask, 'FlightDate'].min().date()} to {df.loc[tr_mask, 'FlightDate'].max().date()})")
    print(f"Test hold-out: {te_mask.sum():,} flights ({df.loc[te_mask, 'FlightDate'].min().date()} to {df.loc[te_mask, 'FlightDate'].max().date()})")
    
    X_tr = df.loc[tr_mask, ALL_FEATS].astype(np.float32)
    X_te = df.loc[te_mask, ALL_FEATS].astype(np.float32)
    
    y_min_tr = df.loc[tr_mask, "target_reg_clipped"].values
    y_min_te = df.loc[te_mask, "target_reg_clipped"].values
    y_raw_te = df.loc[te_mask, "DepDelay"].values
    
    y_bin_tr = df.loc[tr_mask, "is_late15"].values
    y_bin_te = df.loc[te_mask, "is_late15"].values
    
    y_sev_tr = df.loc[tr_mask, "severity"].values
    y_sev_te = df.loc[te_mask, "severity"].values
    
    # 3. Model Training & Feature Ablation Study
    reg_results = []
    
    def eval_reg(name, y_pred, store=None):
        err = np.abs(y_min_te - y_pred)
        r2 = r2_score(y_min_te, y_pred)
        rmse = float(np.sqrt(mean_squared_error(y_min_te, y_pred)))
        mae = float(mean_absolute_error(y_min_te, y_pred))
        w15 = float((err <= 15).mean())
        w30 = float((err <= 30).mean())
        
        row = {
            "Model / Feature Set": name,
            "R2": round(r2, 4),
            "RMSE (min)": round(rmse, 2),
            "MAE (min)": round(mae, 2),
            "Within 15min (%)": round(w15 * 100, 2),
            "Within 30min (%)": round(w30 * 100, 2)
        }
        if store is not None:
            store.append(row)
        print(f"  {name:<35s} | R2={r2:.4f} | RMSE={rmse:.2f} | MAE={mae:.2f} | Within 15m={w15:.1%}")
        return row
        
    print("\n--- 3.1 BASELINES ---")
    mean_val = float(y_min_tr.mean())
    eval_reg("Trivial Baseline (Predict Mean)", np.full_like(y_min_te, mean_val), reg_results)
    eval_reg("Trivial Baseline (Predict 0 min)", np.zeros_like(y_min_te), reg_results)
    
    print("\n--- 3.2 LINEAR MODEL (RIDGE) ---")
    ridge = Ridge(alpha=100.0)
    ridge.fit(X_tr, y_min_tr)
    p_ridge = ridge.predict(X_te)
    eval_reg("Ridge Linear Regression", p_ridge, reg_results)
    del ridge; gc.collect()
    
    print("\n--- 3.3 ABLATION STUDY (LIGHTGBM REGRESSOR) ---")
    # Define feature subsets
    NO_WEATHER = [c for c in ALL_FEATS if c not in WEATHER]
    NO_ROTATION = [c for c in ALL_FEATS if c not in ROTATION]
    NO_NETWORK = [c for c in ALL_FEATS if c not in NETWORK]
    BASELINE_ONLY = BASE_FEATS + cat_cols
    
    lgb_params = {
        "objective": "regression",
        "metric": "rmse",
        "n_estimators": 500,
        "learning_rate": 0.05,
        "num_leaves": 63,
        "subsample": 0.85,
        "colsample_bytree": 0.8,
        "random_state": RS,
        "n_jobs": 6,
        "verbose": -1
    }
    
    tick("Fitting LGBM: Baseline Features Only...", t0)
    m_base = lgb.LGBMRegressor(**lgb_params).fit(X_tr[BASELINE_ONLY], y_min_tr)
    eval_reg("LGBM (Chỉ đặc trưng Lịch/Lịch trình)", m_base.predict(X_te[BASELINE_ONLY]), reg_results)
    del m_base; gc.collect()
    
    tick("Fitting LGBM: No Rotation Block...", t0)
    m_norot = lgb.LGBMRegressor(**lgb_params).fit(X_tr[NO_ROTATION], y_min_tr)
    eval_reg("LGBM (Bỏ Vòng quay máy bay)", m_norot.predict(X_te[NO_ROTATION]), reg_results)
    del m_norot; gc.collect()
    
    tick("Fitting LGBM: No Network Block...", t0)
    m_nonet = lgb.LGBMRegressor(**lgb_params).fit(X_tr[NO_NETWORK], y_min_tr)
    eval_reg("LGBM (Bỏ Trạng thái sân bay/mạng lưới)", m_nonet.predict(X_te[NO_NETWORK]), reg_results)
    del m_nonet; gc.collect()
    
    tick("Fitting LGBM: Without Weather Delay...", t0)
    m_noweather = lgb.LGBMRegressor(**lgb_params).fit(X_tr[NO_WEATHER], y_min_tr)
    p_noweather = m_noweather.predict(X_te[NO_WEATHER])
    eval_reg("LGBM (Không có Weather Delay)", p_noweather, reg_results)
    del m_noweather; gc.collect()
    
    tick("Fitting LGBM: Full Model (có Weather Delay chuyên gia)...", t0)
    m_full_lgb = lgb.LGBMRegressor(**lgb_params).fit(X_tr, y_min_tr)
    p_full_lgb = m_full_lgb.predict(X_te)
    eval_reg("LightGBM Full Model (Đầy đủ đặc trưng)", p_full_lgb, reg_results)
    
    # Save LightGBM model
    joblib.dump(m_full_lgb, os.path.join(kq_dir, "model_regression_lgbm.joblib"))
    
    print("\n--- 3.4 XGBOOST REGRESSOR (FULL MODEL) ---")
    xgb_params = {
        "n_estimators": 500,
        "learning_rate": 0.05,
        "max_depth": 7,
        "subsample": 0.85,
        "colsample_bytree": 0.8,
        "min_child_weight": 5,
        "random_state": RS,
        "n_jobs": 6,
        "tree_method": "hist"
    }
    tick("Fitting XGBoost Full Model...", t0)
    m_xgb = XGBRegressor(**xgb_params).fit(X_tr, y_min_tr)
    p_xgb = m_xgb.predict(X_te)
    eval_reg("XGBoost Full Model (Đầy đủ đặc trưng)", p_xgb, reg_results)
    joblib.dump(m_xgb, os.path.join(kq_dir, "model_regression_xgb.joblib"))
    
    print("\n--- 3.5 TWO-STAGE HURDLE REGRESSOR ---")
    tick("Fitting Stage 1 Classifier: P(delay > 15)...", t0)
    clf_hurdle = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=63,
        random_state=RS,
        n_jobs=6,
        verbose=-1
    ).fit(X_tr, y_bin_tr)
    p_late_prob = clf_hurdle.predict_proba(X_te)[:, 1]
    
    tick("Fitting Stage 2 Regressors: E[min | late] & E[min | on time]...", t0)
    late_tr_idx = y_bin_tr == 1
    ontime_tr_idx = y_bin_tr == 0
    
    r_late = lgb.LGBMRegressor(**{**lgb_params, "n_estimators": 350}).fit(X_tr[late_tr_idx], y_min_tr[late_tr_idx])
    pred_late = r_late.predict(X_te)
    
    r_ontime = lgb.LGBMRegressor(**{**lgb_params, "n_estimators": 350}).fit(X_tr[ontime_tr_idx], y_min_tr[ontime_tr_idx])
    pred_ontime = r_ontime.predict(X_te)
    
    p_hurdle = p_late_prob * pred_late + (1.0 - p_late_prob) * pred_ontime
    eval_reg("Two-Stage Hurdle Regressor (Phân loại + Hồi quy)", p_hurdle, reg_results)
    
    del clf_hurdle, r_late, r_ontime; gc.collect()
    
    # Save regression results table
    df_reg_metrics = pd.DataFrame(reg_results)
    df_reg_metrics.to_csv(os.path.join(kq_dir, "regression_metrics.csv"), index=False, encoding="utf-8-sig")
    print("\nBẢNG TỔNG HỢP ĐÁNH GIÁ MÔ HÌNH HỒI QUY:")
    print(df_reg_metrics.to_string(index=False))
    
    # 4. Feature Importance Analysis
    tick("Computing Feature Importance...", t0)
    gain = pd.Series(m_full_lgb.booster_.feature_importance(importance_type="gain"), index=ALL_FEATS)
    total_gain = gain.sum()
    
    rot_gain = gain[ROTATION].sum()
    net_gain = gain[NETWORK].sum()
    weather_gain = gain[WEATHER].sum()
    base_gain = gain[BASE_FEATS].sum()
    cat_gain = gain[cat_cols].sum()
    
    importance_summary = [
        {"Nhóm đặc trưng": "Vòng quay máy bay (Aircraft Rotation)", "Số lượng": len(ROTATION), "Tổng Gain": rot_gain, "Tỷ trọng Gain (%)": round(rot_gain/total_gain*100, 2)},
        {"Nhóm đặc trưng": "Trạng thái sân bay & mạng lưới (Airport & Network State)", "Số lượng": len(NETWORK), "Tổng Gain": net_gain, "Tỷ trọng Gain (%)": round(net_gain/total_gain*100, 2)},
        {"Nhóm đặc trưng": "Dự báo thời tiết chuyên gia (Weather Delay)", "Số lượng": len(WEATHER), "Tổng Gain": weather_gain, "Tỷ trọng Gain (%)": round(weather_gain/total_gain*100, 2)},
        {"Nhóm đặc trưng": "Đặc trưng Lịch & Lịch trình (Baseline)", "Số lượng": len(BASE_FEATS), "Tổng Gain": base_gain, "Tỷ trọng Gain (%)": round(base_gain/total_gain*100, 2)},
        {"Nhóm đặc trưng": "Biến phân loại One-Hot (Sân bay, Hãng)", "Số lượng": len(cat_cols), "Tổng Gain": cat_gain, "Tỷ trọng Gain (%)": round(cat_gain/total_gain*100, 2)},
    ]
    df_importance = pd.DataFrame(importance_summary)
    df_importance.to_csv(os.path.join(kq_dir, "feature_importance.csv"), index=False, encoding="utf-8-sig")
    print("\nTỶ TRỌNG ĐÓNG GÓP THEO NHÓM ĐẶC TRƯNG:")
    print(df_importance.to_string(index=False))
    
    # Figure 3: Top 20 Features & Share of Gain
    fig, ax = plt.subplots(1, 2, figsize=(15, 6))
    top20 = gain.sort_values(ascending=False).head(20).iloc[::-1]
    
    colors = []
    for f in top20.index:
        if f in ROTATION:
            colors.append("#c44e52") # Red
        elif f in NETWORK:
            colors.append("#55a868") # Green
        elif f in WEATHER:
            colors.append("#00a8cc") # Cyan/Blue for Weather
        else:
            colors.append("#4c72b0") # Blue for Baseline/Cat
            
    ax[0].barh(top20.index, top20.values, color=colors)
    ax[0].set_title("Top 20 đặc trưng có Gain cao nhất\n(Đỏ=Vòng quay, Xanh lá=Mạng lưới, Xanh lơ=Thời tiết, Lam=Lịch)", fontsize=11, fontweight="bold")
    ax[0].set_xlabel("Feature Gain (Tầm quan trọng)")
    
    pie_labels = [row["Nhóm đặc trưng"].split("(")[0].strip() for row in importance_summary]
    pie_values = [row["Tỷ trọng Gain (%)"] for row in importance_summary]
    ax[1].pie(pie_values, labels=pie_labels, autopct="%1.1f%%", startangle=140,
              colors=["#c44e52", "#55a868", "#00a8cc", "#4c72b0", "#8172b3"])
    ax[1].set_title("Tỷ trọng đóng góp Feature Gain theo nhóm", fontsize=11, fontweight="bold")
    
    plt.tight_layout()
    fig3_path = os.path.join(kq_dir, "feature_importance_top20.png")
    plt.savefig(fig3_path, dpi=200)
    plt.close()
    tick(f"Saved {fig3_path}", t0)
    
    # Figure 4: Model Regression Scatter & Error Residuals
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    sample_idx = np.random.choice(len(y_min_te), size=min(25000, len(y_min_te)), replace=False)
    
    ax[0].scatter(y_min_te[sample_idx], p_full_lgb[sample_idx], s=3, alpha=0.1, color="#4c72b0")
    ax[0].plot([-30, 180], [-30, 180], "k--", lw=1.2)
    ax[0].set_xlim(-30, 180)
    ax[0].set_ylim(-30, 180)
    ax[0].set_title("Giá trị thực tế vs Dự đoán (phút)", fontsize=11, fontweight="bold")
    ax[0].set_xlabel("Thực tế DepDelay (phút)")
    ax[0].set_ylabel("Dự đoán Model (phút)")
    
    residuals = p_full_lgb - y_min_te
    ax[1].hist(np.clip(residuals, -60, 60), bins=60, color="#dd8452", edgecolor="none")
    ax[1].axvline(0, color="black", ls="--", lw=1)
    ax[1].set_title("Phân phối sai số Residual (Dự đoán - Thực tế)", fontsize=11, fontweight="bold")
    ax[1].set_xlabel("Sai số (phút)")
    ax[1].set_ylabel("Số lượng")
    
    # Bar chart of R2 across models
    df_plot_r2 = df_reg_metrics[~df_reg_metrics["Model / Feature Set"].str.contains("Trivial")].set_index("Model / Feature Set")
    ax[2].barh(df_plot_r2.index, df_plot_r2["R2"], color="#55a868")
    ax[2].set_title("Hệ số xác định R² giữa các mô hình và khối đặc trưng", fontsize=11, fontweight="bold")
    ax[2].set_xlabel("R² Score (Càng cao càng tốt)")
    for i, v in enumerate(df_plot_r2["R2"]):
        ax[2].text(v + 0.01, i, f"{v:.4f}", va="center", fontsize=8.5, fontweight="bold")
        
    plt.tight_layout()
    fig4_path = os.path.join(kq_dir, "model_regression_scatter_errors.png")
    plt.savefig(fig4_path, dpi=200)
    plt.close()
    tick(f"Saved {fig4_path}", t0)
    
    # Figure 5: Ablation Study Comparison (R2 & MAE)
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    ablation_items = [
        "LightGBM Full Model (Đầy đủ đặc trưng)",
        "LGBM (Không có Weather Delay)",
        "LGBM (Bỏ Trạng thái sân bay/mạng lưới)",
        "LGBM (Bỏ Vòng quay máy bay)",
        "LGBM (Chỉ đặc trưng Lịch/Lịch trình)"
    ]
    sub_df = df_reg_metrics[df_reg_metrics["Model / Feature Set"].isin(ablation_items)].copy()
    sub_df["Display"] = sub_df["Model / Feature Set"].apply(lambda s: s.replace("LGBM (", "").replace("LightGBM ", "").replace(")", ""))
    
    ax[0].barh(sub_df["Display"], sub_df["R2"], color=["#2ca02c", "#1f77b4", "#ff7f0e", "#d62728", "#7f7f7f"])
    ax[0].set_title("Ảnh hưởng khi loại bỏ từng nhóm đặc trưng lên R²", fontsize=11, fontweight="bold")
    ax[0].set_xlabel("R²")
    for i, v in enumerate(sub_df["R2"]):
        ax[0].text(v + 0.008, i, f"{v:.4f}", va="center", fontsize=9, fontweight="bold")
        
    ax[1].barh(sub_df["Display"], sub_df["MAE (min)"], color=["#2ca02c", "#1f77b4", "#ff7f0e", "#d62728", "#7f7f7f"])
    ax[1].set_title("Sai số tuyệt đối trung bình (MAE) khi loại bỏ từng nhóm", fontsize=11, fontweight="bold")
    ax[1].set_xlabel("MAE (phút - càng nhỏ càng tốt)")
    for i, v in enumerate(sub_df["MAE (min)"]):
        ax[1].text(v + 0.1, i, f"{v:.2f}m", va="center", fontsize=9, fontweight="bold")
        
    plt.tight_layout()
    fig5_path = os.path.join(kq_dir, "ablation_study_r2_comparison.png")
    plt.savefig(fig5_path, dpi=200)
    plt.close()
    tick(f"Saved {fig5_path}", t0)
    
    # 5. Secondary Tasks: Binary D15 & Severity Classification
    tick("Evaluating Secondary Tasks (Binary D15 and 4-Class Severity)...", t0)
    
    # Binary Classification D15
    clf_bin = lgb.LGBMClassifier(objective="binary", n_estimators=400, learning_rate=0.05, num_leaves=63, random_state=RS, n_jobs=6, verbose=-1).fit(X_tr, y_bin_tr)
    p_bin = clf_bin.predict_proba(X_te)[:, 1]
    
    base_rate = float(y_bin_te.mean())
    rank = pd.Series(p_bin).rank(method="first", ascending=False).values
    def prec_at(frac):
        k = int(frac * len(p_bin))
        flagged = (rank <= k).astype(int)
        return float(precision_score(y_bin_te, flagged, zero_division=0)), float(recall_score(y_bin_te, flagged))
        
    p5, r5 = prec_at(0.05)
    p15, r15 = prec_at(0.15)
    roc_auc = float(roc_auc_score(y_bin_te, p_bin))
    pr_auc = float(average_precision_score(y_bin_te, p_bin))
    
    bin_summary = [{
        "Task": "Binary Delay Prediction (> 15 phút)",
        "Model": "LightGBM Classifier",
        "ROC-AUC": round(roc_auc, 4),
        "PR-AUC": round(pr_auc, 4),
        "Precision @ Top 5%": round(p5, 3),
        "Lift @ Top 5%": round(p5 / base_rate, 2),
        "Precision @ Top 15%": round(p15, 3),
        "Recall @ Top 15%": round(r15, 3),
        "Base Rate": round(base_rate, 3)
    }]
    pd.DataFrame(bin_summary).to_csv(os.path.join(kq_dir, "binary_classification_metrics.csv"), index=False, encoding="utf-8-sig")
    
    # Severity Classification
    clf_sev = lgb.LGBMClassifier(objective="multiclass", num_class=4, n_estimators=400, learning_rate=0.05, num_leaves=63, random_state=RS, n_jobs=6, verbose=-1).fit(X_tr, y_sev_tr)
    pred_sev = clf_sev.predict(X_te)
    
    sev_summary = [{
        "Task": "Severity 4-Band Classification",
        "Model": "LightGBM Multiclass",
        "Accuracy": round(float(accuracy_score(y_sev_te, pred_sev)), 4),
        "Balanced Accuracy": round(float(balanced_accuracy_score(y_sev_te, pred_sev)), 4),
        "Macro F1": round(float(f1_score(y_sev_te, pred_sev, average="macro")), 4),
        "Quadratic Weighted Kappa (QWK)": round(float(cohen_kappa_score(y_sev_te, pred_sev, weights="quadratic")), 4),
        "Trivial Baseline Acc": round(float((y_sev_te == 0).mean()), 4)
    }]
    pd.DataFrame(sev_summary).to_csv(os.path.join(kq_dir, "severity_metrics.csv"), index=False, encoding="utf-8-sig")
    
    # Figure 6: ROC & PR Curves
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    fpr, tpr, _ = roc_curve(y_bin_te, p_bin)
    ax[0].plot(fpr, tpr, color="#2ca02c", lw=2, label=f"Full Model (AUC = {roc_auc:.3f})")
    ax[0].plot([0, 1], [0, 1], "k--", lw=1)
    ax[0].set_title("Đường cong ROC (Binary D15 Delay)", fontsize=11, fontweight="bold")
    ax[0].set_xlabel("False Positive Rate")
    ax[0].set_ylabel("True Positive Rate")
    ax[0].legend()
    
    prec, rec, _ = precision_recall_curve(y_bin_te, p_bin)
    ax[1].plot(rec, prec, color="#1f77b4", lw=2, label=f"PR Curve (PR-AUC = {pr_auc:.3f})")
    ax[1].axhline(base_rate, ls="--", color="crimson", label=f"Base Rate = {base_rate:.3f}")
    ax[1].set_title("Đường cong Precision-Recall", fontsize=11, fontweight="bold")
    ax[1].set_xlabel("Recall")
    ax[1].set_ylabel("Precision")
    ax[1].legend()
    
    plt.tight_layout()
    fig6_path = os.path.join(kq_dir, "binary_roc_pr_curves.png")
    plt.savefig(fig6_path, dpi=200)
    plt.close()
    tick(f"Saved {fig6_path}", t0)
    
    tick("All models trained, evaluated, and artifacts exported to KQ/!", t0)

if __name__ == "__main__":
    main()

