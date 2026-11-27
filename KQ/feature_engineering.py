import os
import sys
import time
import pandas as pd
import numpy as np

def tick(msg, t0):
    print(f"[{time.time()-t0:6.1f}s] {msg}", flush=True)

def hhmm_to_min(s):
    s = s.fillna(0).astype(int)
    return (s // 100) * 60 + (s % 100)

def prior_mean(frame, keys, val):
    # expanding mean over prior rows in each group, current row excluded
    g = frame.groupby(keys, sort=False, observed=True)[val]
    return ((g.cumsum() - frame[val]) / g.cumcount().where(lambda c: c > 0)).astype(np.float32)

def main():
    t0 = time.time()
    tick("Starting feature engineering...", t0)
    
    kq_dir = r"F:\Projects\Python\FlightDelayML\KQ"
    parquet_path = os.path.join(kq_dir, "cleaned_flights.parquet")
    
    if not os.path.exists(parquet_path):
        print(f"File {parquet_path} does not exist yet. Please wait for preprocessing to complete.")
        return
        
    tick(f"Loading cleaned dataset from {parquet_path}...", t0)
    df = pd.read_parquet(parquet_path)
    tick(f"Loaded {len(df):,} rows.", t0)
    
    PEAK = {6, 7, 8, 9, 17, 18, 19, 20, 21}
    GMEAN = float(df["DepDelay"].mean())
    print(f"Global mean departure delay: {GMEAN:.2f} minutes")
    
    # ==========================================
    # NHÓM 1: BASELINE FEATURES (13 đặc trưng)
    # ==========================================
    tick("Computing Group 1: Baseline features...", t0)
    df["dep_min"] = hhmm_to_min(df["CRSDepTime"])
    df["arr_min"] = hhmm_to_min(df["CRSArrTime"])
    df["dep_hour"] = (df["dep_min"] // 60).clip(0, 23).astype("int8")
    df["is_peak"] = df["dep_hour"].isin(PEAK).astype("int8")
    df["month"] = df["FlightDate"].dt.month.astype("int8")
    df["dow"] = df["FlightDate"].dt.dayofweek.astype("int8")
    df["is_weekend"] = (df["dow"] >= 5).astype("int8")
    df["doy"] = df["FlightDate"].dt.dayofyear.astype("int16")
    df["route"] = df["Origin"].astype(str) + "-" + df["Dest"].astype(str)
    
    for col, key in [("route_hist", "route"), 
                     ("carrier_hist", "Reporting_Airline"),
                     ("origin_hist", "Origin"), 
                     ("dest_hist", "Dest")]:
        df[col] = prior_mean(df, key, "DepDelay").fillna(GMEAN)
        
    BASE_FEATS = [
        "dep_hour", "dep_min", "is_peak", "month", "dow", "is_weekend", "doy",
        "Distance", "CRSElapsedTime", "route_hist", "carrier_hist", "origin_hist", "dest_hist"
    ]
    tick(f"Group 1 baseline features completed ({len(BASE_FEATS)} features).", t0)
    
    # ==========================================
    # NHÓM 2: AIRCRAFT ROTATION (11 đặc trưng)
    # ==========================================
    tick("Computing Group 2: Aircraft rotation features...", t0)
    TG = ["Tail_Number", "FlightDate"]
    g = df.groupby(TG, sort=False, observed=True)
    
    df["leg_num_today"] = g.cumcount().astype("int16")
    df["prev_arr_delay"] = g["ArrDelay"].shift(1)
    df["prev_dep_delay"] = g["DepDelay"].shift(1)
    df["prev2_arr_delay"] = g["ArrDelay"].shift(2)
    df["prev_taxi_out"] = g["TaxiOut"].shift(1)
    df["sched_turn_min"] = (df["dep_min"] - g["arr_min"].shift(1)).where(lambda s: s.between(0, 600))
    df["tail_delay_sofar"] = prior_mean(df, TG, "DepDelay")
    df["prev_late15"] = (df["prev_dep_delay"] > 15).astype(np.float32)
    df["tail_legs_today"] = g["Tail_Number"].transform("size").astype("int16")
    df["legs_remaining"] = (df["tail_legs_today"] - df["leg_num_today"]).astype("int16")
    
    for c in ["prev_arr_delay", "prev_dep_delay", "prev2_arr_delay", "tail_delay_sofar", "prev_late15"]:
        df[c] = df[c].fillna(0.0).astype(np.float32)
        
    median_taxi = float(df["prev_taxi_out"].median()) if df["prev_taxi_out"].notna().any() else 16.0
    df["prev_taxi_out"] = df["prev_taxi_out"].fillna(median_taxi).astype(np.float32)
    df["sched_turn_min"] = df["sched_turn_min"].fillna(240.0).astype(np.float32)
    df["turn_slack"] = (df["sched_turn_min"] - df["prev_arr_delay"]).astype(np.float32)
    
    ROTATION = [
        "leg_num_today", "prev_arr_delay", "prev_dep_delay", "prev2_arr_delay", "prev_taxi_out",
        "sched_turn_min", "turn_slack", "tail_delay_sofar", "prev_late15",
        "tail_legs_today", "legs_remaining"
    ]
    tick(f"Group 2 rotation features completed ({len(ROTATION)} features).", t0)
    
    # ==========================================
    # NHÓM 3: AIRPORT & NETWORK STATE (15 đặc trưng)
    # ==========================================
    tick("Computing Group 3: Airport & network state features...", t0)
    AG = ["Origin", "FlightDate"]
    DG = ["Dest", "FlightDate"]
    NG = ["FlightDate"]
    CG = ["Reporting_Airline", "Origin", "FlightDate"]
    
    df["_late"] = (df["DepDelay"] > 15).astype(np.float32)
    
    # Origin congestion
    df["origin_n_sofar"] = df.groupby(AG, sort=False, observed=True).cumcount().astype("int16")
    df["origin_dep_sofar"] = prior_mean(df, AG, "DepDelay").fillna(GMEAN)
    df["origin_dep_last10"] = df.groupby(AG, sort=False, observed=True)["DepDelay"].transform(
        lambda s: s.shift(1).rolling(10, min_periods=1).mean()).fillna(GMEAN).astype(np.float32)
    df["origin_frac_late20"] = df.groupby(AG, sort=False, observed=True)["_late"].transform(
        lambda s: s.shift(1).rolling(20, min_periods=1).mean()).fillna(0.2).astype(np.float32)
        
    # Destination congestion
    df["dest_dep_sofar"] = prior_mean(df, DG, "DepDelay").fillna(GMEAN)
    df["dest_frac_late20"] = df.groupby(DG, sort=False, observed=True)["_late"].transform(
        lambda s: s.shift(1).rolling(20, min_periods=1).mean()).fillna(0.2).astype(np.float32)
        
    # Network wide congestion
    df["net_dep_sofar"] = prior_mean(df, NG, "DepDelay").fillna(GMEAN)
    df["net_frac_late50"] = df.groupby(NG, sort=False, observed=True)["_late"].transform(
        lambda s: s.shift(1).rolling(50, min_periods=1).mean()).fillna(0.2).astype(np.float32)
        
    # Carrier at Origin & Route last 5
    df["car_org_sofar"] = prior_mean(df, CG, "DepDelay").fillna(GMEAN)
    df["route_last5"] = df.groupby(["route", "FlightDate"], sort=False, observed=True)["DepDelay"].transform(
        lambda s: s.shift(1).rolling(5, min_periods=1).mean()).fillna(GMEAN).astype(np.float32)
        
    # Schedule padding & cyclic encodings
    hist_block = prior_mean(df, "route", "ActualElapsedTime").fillna(df["CRSElapsedTime"].median())
    df["sched_padding"] = (df["CRSElapsedTime"] - hist_block).astype(np.float32)
    df["hour_sin"] = np.sin(2 * np.pi * df["dep_min"] / 1440).astype(np.float32)
    df["hour_cos"] = np.cos(2 * np.pi * df["dep_min"] / 1440).astype(np.float32)
    df["doy_sin"] = np.sin(2 * np.pi * df["doy"] / 365.25).astype(np.float32)
    df["doy_cos"] = np.cos(2 * np.pi * df["doy"] / 365.25).astype(np.float32)
    df.drop(columns=["_late"], inplace=True)
    
    NETWORK = [
        "origin_n_sofar", "origin_dep_sofar", "origin_dep_last10", "origin_frac_late20",
        "dest_dep_sofar", "dest_frac_late20", "net_dep_sofar", "net_frac_late50",
        "car_org_sofar", "route_last5", "sched_padding", "hour_sin", "hour_cos", "doy_sin", "doy_cos"
    ]
    tick(f"Group 3 network features completed ({len(NETWORK)} features).", t0)
    
    # ==========================================
    # NHÓM 4: CHUYÊN GIA DỰ BÁO THỜI TIẾT (WeatherDelay)
    # ==========================================
    WEATHER = ["WeatherDelay"]
    print(f"WeatherDelay stats: min={df['WeatherDelay'].min():.1f}, max={df['WeatherDelay'].max():.1f}, mean={df['WeatherDelay'].mean():.2f}")
    
    # One-hot encodings of Categoricals
    tick("Generating one-hot encoding for Origin, Dest, Reporting_Airline...", t0)
    cat_df = pd.get_dummies(df[["Origin", "Dest", "Reporting_Airline"]], drop_first=True, dtype="int8")
    
    # Targets & Severity
    CUTS = [15, 45, 120]
    df["severity"] = np.digitize(df["DepDelay"].values, CUTS).astype("int8")
    df["is_late15"] = (df["DepDelay"] > 15).astype("int8")
    df["target_reg_clipped"] = df["DepDelay"].clip(-30, 180).astype(np.float32)
    
    # Save engineered feature dataset
    featured_path = os.path.join(kq_dir, "featured_dataset.parquet")
    tick(f"Saving featured dataset to {featured_path}...", t0)
    
    final_cols = BASE_FEATS + ROTATION + NETWORK + WEATHER + [
        "FlightDate", "DepDelay", "target_reg_clipped", "is_late15", "severity", "Origin", "Dest", "Reporting_Airline"
    ]
    
    full_export = pd.concat([df[final_cols], cat_df], axis=1)
    full_export.to_parquet(featured_path, index=False, engine='pyarrow', compression='snappy')
    
    tick(f"Feature engineering finished! Output columns: {full_export.shape[1]}, Rows: {full_export.shape[0]:,}", t0)

if __name__ == "__main__":
    main()

