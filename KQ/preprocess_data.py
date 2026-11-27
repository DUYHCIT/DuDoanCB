import glob
import os
import sys
import time
import pandas as pd
import numpy as np

def tick(msg, t0):
    print(f"[{time.time()-t0:6.1f}s] {msg}", flush=True)

def main():
    t0 = time.time()
    tick("Starting BTS raw data preprocessing...", t0)
    
    raw_dir = r"F:\Projects\Python\FlightDelayML\data\raw"
    kq_dir = r"F:\Projects\Python\FlightDelayML\KQ"
    os.makedirs(kq_dir, exist_ok=True)
    
    csv_files = sorted(glob.glob(os.path.join(raw_dir, "*.csv")))
    print(f"Found {len(csv_files)} raw CSV files.")
    
    TOP5_CARRIERS = {'WN', 'DL', 'AA', 'OO', 'UA'}
    TOP20_AIRPORTS = {
        'ORD', 'DEN', 'ATL', 'DFW', 'PHX', 'LAX', 'CLT', 'LAS', 'SEA', 'MCO',
        'SFO', 'BOS', 'DCA', 'LGA', 'DTW', 'EWR', 'IAH', 'SLC', 'MSP', 'MIA'
    }
    
    col_map = {
        'FL_DATE': 'FlightDate',
        'OP_UNIQUE_CARRIER': 'Reporting_Airline',
        'TAIL_NUM': 'Tail_Number',
        'ORIGIN': 'Origin',
        'DEST': 'Dest',
        'DISTANCE': 'Distance',
        'CRS_DEP_TIME': 'CRSDepTime',
        'DEP_DELAY': 'DepDelay',
        'TAXI_OUT': 'TaxiOut',
        'CRS_ARR_TIME': 'CRSArrTime',
        'ARR_DELAY': 'ArrDelay',
        'CANCELLED': 'Cancelled',
        'CRS_ELAPSED_TIME': 'CRSElapsedTime',
        'ACTUAL_ELAPSED_TIME': 'ActualElapsedTime',
        'WEATHER_DELAY': 'WeatherDelay',
        'SECURITY_DELAY': 'SecurityDelay'
    }
    
    total_raw_rows = 0
    total_cancelled = 0
    total_security_dropped = 0
    total_non_target_carrier_airport = 0
    
    dfs = []
    
    for idx, f in enumerate(csv_files, 1):
        f_name = os.path.basename(f)
        tick(f"Loading file {idx}/{len(csv_files)}: {f_name}", t0)
        
        df_chunk = pd.read_csv(f, usecols=list(col_map.keys()), low_memory=False)
        total_raw_rows += len(df_chunk)
        
        df_chunk = df_chunk.rename(columns=col_map)
        
        # 1. Drop cancelled flights and flights without departure delay
        cancelled_mask = (df_chunk['Cancelled'] == 1) | df_chunk['DepDelay'].isna()
        total_cancelled += cancelled_mask.sum()
        df_chunk = df_chunk[~cancelled_mask]
        
        # 2. Loại bỏ các chuyến bay bị trễ do an ninh sân bay (SECURITY_DELAY > 0)
        # Vì an ninh sân bay (sơ tán nhà ga, kiểm tra an ninh đột xuất, vi phạm an ninh) là sự cố bất ngờ, không dự đoán được.
        sec_delay = df_chunk['SecurityDelay'].fillna(0)
        security_mask = sec_delay > 0
        total_security_dropped += security_mask.sum()
        df_chunk = df_chunk[~security_mask]
        
        # 3. Lọc 5 hãng hàng không lớn nhất và 20 sân bay bận rộn nhất (closed network)
        carrier_mask = df_chunk['Reporting_Airline'].isin(TOP5_CARRIERS)
        airport_mask = df_chunk['Origin'].isin(TOP20_AIRPORTS) & df_chunk['Dest'].isin(TOP20_AIRPORTS)
        valid_net_mask = carrier_mask & airport_mask
        total_non_target_carrier_airport += (~valid_net_mask).sum()
        df_chunk = df_chunk[valid_net_mask]
        
        # 4. Xử lý WeatherDelay: giữ nguyên làm đặc trưng đầu vào (chuyên gia dự đoán delay do thời tiết)
        df_chunk['WeatherDelay'] = df_chunk['WeatherDelay'].fillna(0.0).astype(np.float32)
        
        # 5. Xử lý kiểu dữ liệu tối ưu bộ nhớ
        df_chunk['FlightDate'] = pd.to_datetime(df_chunk['FlightDate'], format='mixed')
        df_chunk['Reporting_Airline'] = df_chunk['Reporting_Airline'].astype('category')
        df_chunk['Origin'] = df_chunk['Origin'].astype('category')
        df_chunk['Dest'] = df_chunk['Dest'].astype('category')
        df_chunk['Tail_Number'] = df_chunk['Tail_Number'].astype('category')
        
        for num_col in ['Distance', 'CRSDepTime', 'CRSArrTime', 'DepDelay', 'TaxiOut', 
                        'ArrDelay', 'CRSElapsedTime', 'ActualElapsedTime']:
            df_chunk[num_col] = df_chunk[num_col].astype(np.float32)
            
        df_chunk = df_chunk.drop(columns=['Cancelled', 'SecurityDelay'])
        dfs.append(df_chunk)
        
    tick("Concatenating monthly files...", t0)
    full_df = pd.concat(dfs, ignore_index=True)
    del dfs
    
    tick("Sorting chronologically by FlightDate and CRSDepTime...", t0)
    full_df = full_df.sort_values(['FlightDate', 'CRSDepTime']).reset_index(drop=True)
    
    # Save statistics summary
    summary_data = {
        "Metric": [
            "Total Raw Flights Across 12 Months",
            "Cancelled or Missing DepDelay Flights Dropped",
            "Security Delay (Unpredictable Anomaly) Flights Dropped",
            "Outside Top 5 Carriers / Top 20 Closed Airport Network Dropped",
            "Final Cleaned Flights for Modeling",
            "Date Range Start",
            "Date Range End",
            "Distinct Aircraft (Tail Numbers)",
            "Distinct Routes (Origin-Dest Pairs)",
            "Number of Carriers",
            "Number of Airports"
        ],
        "Value": [
            f"{total_raw_rows:,}",
            f"{total_cancelled:,}",
            f"{total_security_dropped:,}",
            f"{total_non_target_carrier_airport:,}",
            f"{len(full_df):,}",
            str(full_df['FlightDate'].min().date()),
            str(full_df['FlightDate'].max().date()),
            f"{full_df['Tail_Number'].nunique():,}",
            f"{full_df.groupby(['Origin','Dest'], observed=True).ngroups:,}",
            f"{full_df['Reporting_Airline'].nunique()}",
            f"{full_df['Origin'].nunique()}"
        ]
    }
    df_summary = pd.DataFrame(summary_data)
    summary_path = os.path.join(kq_dir, "dataset_summary.csv")
    df_summary.to_csv(summary_path, index=False, encoding='utf-8-sig')
    print("\nDataset Cleaning Summary:")
    print(df_summary.to_string(index=False))
    
    # Save cleaned dataframe to parquet
    parquet_path = os.path.join(kq_dir, "cleaned_flights.parquet")
    tick(f"Saving cleaned dataset to {parquet_path}...", t0)
    full_df.to_parquet(parquet_path, index=False, engine='pyarrow', compression='snappy')
    
    tick(f"Preprocessing completed successfully! Output file size: {os.path.getsize(parquet_path)/(1024*1024):.1f} MB", t0)

if __name__ == "__main__":
    main()

