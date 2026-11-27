import os
import joblib
import pandas as pd
import numpy as np

def main():
    kq_dir = r"F:\Projects\Python\FlightDelayML\KQ"
    model_path = os.path.join(kq_dir, "model_regression_lgbm.joblib")
    data_sample_path = os.path.join(kq_dir, "featured_dataset_sample_20k.csv")
    
    if not os.path.exists(model_path):
        print(f"Error: {model_path} not found.")
        return
        
    print(f"Loading trained LightGBM model from: {model_path}...")
    model = joblib.load(model_path)
    
    print(f"Loading sample flights from: {data_sample_path}...")
    df = pd.read_csv(data_sample_path, nrows=10)
    
    # Feature columns used by the model
    feature_names = model.feature_name_
    print(f"Model uses {len(feature_names)} features.")
    
    X = df[feature_names].astype(np.float32)
    predictions = model.predict(X)
    
    print("\n" + "="*85)
    print("DEMO DỰ ĐOÁN THỜI GIAN TRỄ TRÊN 10 CHUYẾN BAY MẪU:")
    print("="*85)
    
    BANDS = ["<=15p (Đúng giờ)", "15-45p (Trễ nhẹ)", "45-120p (Trễ vừa)", ">120p (Trễ nặng)"]
    
    results = []
    for i in range(len(df)):
        pred_min = float(predictions[i])
        actual_min = float(df.loc[i, "DepDelay"])
        weather_min = float(df.loc[i, "WeatherDelay"])
        turn_slack = float(df.loc[i, "turn_slack"])
        origin = df.loc[i, "Origin"]
        dest = df.loc[i, "Dest"]
        carrier = df.loc[i, "Reporting_Airline"]
        flight_date = str(df.loc[i, "FlightDate"])[:10]
        
        # Determine severity band
        if pred_min <= 15:
            band = BANDS[0]
        elif pred_min <= 45:
            band = BANDS[1]
        elif pred_min <= 120:
            band = BANDS[2]
        else:
            band = BANDS[3]
            
        results.append({
            "Ngày bay": flight_date,
            "Hãng": carrier,
            "Tuyến": f"{origin}->{dest}",
            "Trễ TT (phút)": f"{actual_min:+.1f}",
            "Dự báo TT (phút)": f"{pred_min:+.1f}",
            "Sai số (phút)": f"{abs(pred_min - actual_min):.1f}",
            "Dự báo Thời tiết": f"{weather_min:.0f}m",
            "Turn Slack": f"{turn_slack:.0f}m",
            "Mức độ dự báo": band
        })
        
    df_res = pd.DataFrame(results)
    print(df_res.to_string(index=False))
    print("="*85)
    print("Demo hoàn tất! Bạn có thể sử dụng script này để nạp dữ liệu chuyến bay mới và dự đoán.")

if __name__ == "__main__":
    main()

