from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Any

import joblib
import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
RESULT_DIR = Path(__file__).resolve().parent
HISTORY_PATH = RESULT_DIR / "cleaned_flights.parquet"
METRICS_PATH = RESULT_DIR / "regression_metrics.csv"

MODEL_FILES = {
    "LightGBM Full Model (Đầy đủ đặc trưng)": "model_regression_lgbm.joblib",
    "XGBoost Full Model (Đầy đủ đặc trưng)": "model_regression_xgb.joblib",
    "Two-Stage Hurdle Regressor (Phân loại + Hồi quy)": "model_regression_hurdle.joblib",
}

HISTORY_COLUMNS = [
    "FlightDate",
    "Reporting_Airline",
    "Tail_Number",
    "Origin",
    "Dest",
    "CRSDepTime",
    "DepDelay",
    "TaxiOut",
    "CRSArrTime",
    "ArrDelay",
    "ActualElapsedTime",
]


@dataclass(frozen=True)
class FlightInput:
    flight_date: date
    carrier: str
    origin: str
    destination: str
    departure_time: str
    arrival_time: str
    distance: float
    tail_number: str = ""
    previous_arrival_delay: float | None = None
    previous_departure_delay: float | None = None
    previous2_arrival_delay: float | None = None
    previous_taxi_out: float | None = None
    scheduled_turn_minutes: float | None = None
    legs_flown_today: int = 0


def _minutes_after_midnight(value: str, label: str) -> int:
    try:
        parsed = datetime.strptime(value.strip(), "%H:%M")
    except ValueError as error:
        raise ValueError(f"{label} phải theo định dạng HH:MM.") from error
    return parsed.hour * 60 + parsed.minute


def _history_mean(frame: pd.DataFrame, column: str, fallback: float) -> float:
    values = pd.to_numeric(frame[column], errors="coerce").dropna()
    return float(values.mean()) if not values.empty else fallback


class FlightFeatureBuilder:
    def __init__(self, history: pd.DataFrame) -> None:
        missing = sorted(set(HISTORY_COLUMNS) - set(history.columns))
        if missing:
            raise ValueError(f"Dữ liệu lịch sử thiếu cột: {', '.join(missing)}")
        self.history = history[HISTORY_COLUMNS].copy()
        self.history["FlightDate"] = pd.to_datetime(
            self.history["FlightDate"], errors="coerce"
        )
        self.history["route"] = (
            self.history["Origin"].astype(str)
            + "-"
            + self.history["Dest"].astype(str)
        )
        self.history["CRSDepTime"] = pd.to_numeric(
            self.history["CRSDepTime"], errors="coerce"
        )
        self.known_carriers = set(
            self.history["Reporting_Airline"].dropna().astype(str).str.upper()
        )
        self.known_airports = set(
            pd.concat([self.history["Origin"], self.history["Dest"]])
            .dropna()
            .astype(str)
            .str.upper()
        )
        self.history = self.history.sort_values(
            ["FlightDate", "CRSDepTime"], kind="stable"
        ).reset_index(drop=True)
        self.global_delay_mean = _history_mean(
            self.history, "DepDelay", fallback=0.0
        )

    @classmethod
    def from_parquet(cls, path: Path = HISTORY_PATH) -> FlightFeatureBuilder:
        if not path.is_file():
            raise FileNotFoundError(
                f"Không tìm thấy dữ liệu lịch sử {path}. "
                "Hãy chạy notebook để tạo KQ/cleaned_flights.parquet."
            )
        history = pd.read_parquet(path, columns=HISTORY_COLUMNS)
        return cls(history)

    def build(
        self, flight: FlightInput, feature_names: list[str]
    ) -> tuple[pd.DataFrame, list[str]]:
        carrier = flight.carrier.strip().upper()
        origin = flight.origin.strip().upper()
        destination = flight.destination.strip().upper()
        if not carrier or not origin or not destination:
            raise ValueError("Hãng bay, sân bay đi và sân bay đến là bắt buộc.")
        if origin == destination:
            raise ValueError("Sân bay đi và sân bay đến không được trùng nhau.")
        if not np.isfinite(flight.distance) or flight.distance <= 0:
            raise ValueError("Khoảng cách phải là số dương.")
        if flight.legs_flown_today < 0:
            raise ValueError("Số chuyến trong ngày không hợp lệ.")

        departure_minute = _minutes_after_midnight(
            flight.departure_time, "Giờ khởi hành"
        )
        arrival_minute = _minutes_after_midnight(flight.arrival_time, "Giờ đến")
        elapsed_minutes = (arrival_minute - departure_minute) % 1440
        if elapsed_minutes == 0:
            raise ValueError("Giờ đến phải khác giờ khởi hành.")

        flight_timestamp = pd.Timestamp(flight.flight_date)
        prior = self.history.loc[self.history["FlightDate"] < flight_timestamp]
        route = f"{origin}-{destination}"
        route_history = prior.loc[prior["route"].eq(route)]
        carrier_history = prior.loc[prior["Reporting_Airline"].eq(carrier)]
        origin_history = prior.loc[prior["Origin"].eq(origin)]
        destination_history = prior.loc[prior["Dest"].eq(destination)]
        carrier_origin_history = prior.loc[
            prior["Reporting_Airline"].eq(carrier)
            & prior["Origin"].eq(origin)
        ]

        row = {name: 0.0 for name in feature_names}
        flight_day = flight.flight_date
        day_of_year = flight_day.timetuple().tm_yday
        row.update(
            {
                "dep_hour": departure_minute // 60,
                "dep_min": departure_minute,
                "is_peak": int((departure_minute // 60) in {6, 7, 8, 9, 17, 18, 19, 20, 21}),
                "month": flight_day.month,
                "dow": flight_day.weekday(),
                "is_weekend": int(flight_day.weekday() >= 5),
                "doy": day_of_year,
                "Distance": flight.distance,
                "CRSElapsedTime": elapsed_minutes,
                "route_hist": _history_mean(
                    route_history, "DepDelay", self.global_delay_mean
                ),
                "carrier_hist": _history_mean(
                    carrier_history, "DepDelay", self.global_delay_mean
                ),
                "origin_hist": _history_mean(
                    origin_history, "DepDelay", self.global_delay_mean
                ),
                "dest_hist": _history_mean(
                    destination_history, "DepDelay", self.global_delay_mean
                ),
                "origin_n_sofar": 0,
                "origin_dep_sofar": _history_mean(
                    origin_history, "DepDelay", self.global_delay_mean
                ),
                "origin_dep_last10": _history_mean(
                    origin_history.tail(10), "DepDelay", self.global_delay_mean
                ),
                "origin_frac_late20": _history_mean(
                    origin_history.tail(20).assign(
                        _late=(origin_history.tail(20)["DepDelay"] > 15).astype(float)
                    ),
                    "_late",
                    0.2,
                ),
                "dest_dep_sofar": _history_mean(
                    destination_history, "DepDelay", self.global_delay_mean
                ),
                "dest_frac_late20": _history_mean(
                    destination_history.tail(20).assign(
                        _late=(
                            destination_history.tail(20)["DepDelay"] > 15
                        ).astype(float)
                    ),
                    "_late",
                    0.2,
                ),
                "net_dep_sofar": _history_mean(
                    prior, "DepDelay", self.global_delay_mean
                ),
                "net_frac_late50": _history_mean(
                    prior.tail(50).assign(
                        _late=(prior.tail(50)["DepDelay"] > 15).astype(float)
                    ),
                    "_late",
                    0.2,
                ),
                "car_org_sofar": _history_mean(
                    carrier_origin_history, "DepDelay", self.global_delay_mean
                ),
                "route_last5": _history_mean(
                    route_history.tail(5), "DepDelay", self.global_delay_mean
                ),
                "hour_sin": np.sin(2 * np.pi * departure_minute / 1440),
                "hour_cos": np.cos(2 * np.pi * departure_minute / 1440),
                "doy_sin": np.sin(2 * np.pi * day_of_year / 365.25),
                "doy_cos": np.cos(2 * np.pi * day_of_year / 365.25),
                "leg_num_today": flight.legs_flown_today,
            }
        )

        tail_history = prior.iloc[0:0].copy()
        tail_number = flight.tail_number.strip().upper()
        if tail_number:
            tail_history = prior.loc[
                prior["Tail_Number"].fillna("").astype(str).str.upper().eq(tail_number)
            ]
        latest_tail_flight = tail_history.iloc[-1] if not tail_history.empty else None
        previous_arrival_delay = flight.previous_arrival_delay
        if previous_arrival_delay is None:
            previous_arrival_delay = (
                float(latest_tail_flight["ArrDelay"])
                if latest_tail_flight is not None
                and pd.notna(latest_tail_flight["ArrDelay"])
                else 0.0
            )
        previous_departure_delay = flight.previous_departure_delay
        if previous_departure_delay is None:
            previous_departure_delay = (
                float(latest_tail_flight["DepDelay"])
                if latest_tail_flight is not None
                and pd.notna(latest_tail_flight["DepDelay"])
                else 0.0
            )
        previous2_arrival_delay = flight.previous2_arrival_delay
        if previous2_arrival_delay is None:
            previous2_arrival_delay = (
                float(tail_history.iloc[-2]["ArrDelay"])
                if len(tail_history) > 1
                and pd.notna(tail_history.iloc[-2]["ArrDelay"])
                else 0.0
            )
        previous_taxi_out = flight.previous_taxi_out
        if previous_taxi_out is None:
            previous_taxi_out = (
                float(latest_tail_flight["TaxiOut"])
                if latest_tail_flight is not None
                and pd.notna(latest_tail_flight["TaxiOut"])
                else 16.0
            )
        scheduled_turn = (
            flight.scheduled_turn_minutes
            if flight.scheduled_turn_minutes is not None
            else 240.0
        )
        row.update(
            {
                "prev_arr_delay": previous_arrival_delay,
                "prev_dep_delay": previous_departure_delay,
                "prev2_arr_delay": previous2_arrival_delay,
                "prev_taxi_out": previous_taxi_out,
                "sched_turn_min": scheduled_turn,
                "turn_slack": scheduled_turn - previous_arrival_delay,
                "tail_delay_sofar": _history_mean(
                    tail_history, "DepDelay", 0.0
                ),
                "prev_late15": float(previous_departure_delay > 15),
            }
        )

        for column, value in (
            (f"Origin_{origin}", 1.0),
            (f"Dest_{destination}", 1.0),
            (f"Reporting_Airline_{carrier}", 1.0),
        ):
            if column in row:
                row[column] = value

        unknown = []
        if origin not in self.known_airports:
            unknown.append(origin)
        if destination not in self.known_airports:
            unknown.append(destination)
        if carrier not in self.known_carriers:
            unknown.append(carrier)
        feature_frame = pd.DataFrame(
            [{name: row.get(name, 0.0) for name in feature_names}],
            columns=feature_names,
        ).astype(np.float32)
        return feature_frame, unknown


def load_best_model(
    metrics_path: Path = METRICS_PATH, model_dir: Path = RESULT_DIR
) -> tuple[str, float, Any, list[str]]:
    if not metrics_path.is_file():
        raise FileNotFoundError(
            f"Chưa có {metrics_path}. Chạy notebook từ đầu để huấn luyện mô hình."
        )
    metrics = pd.read_csv(metrics_path, encoding="utf-8-sig")
    candidates = metrics.loc[
        metrics["Model / Feature Set"].isin(MODEL_FILES)
    ].copy()
    if candidates.empty:
        raise ValueError("Bảng regression_metrics.csv chưa có đủ ba mô hình chính.")
    candidates["MAE (min)"] = pd.to_numeric(
        candidates["MAE (min)"], errors="coerce"
    )
    candidates = candidates.dropna(subset=["MAE (min)"])
    if candidates.empty:
        raise ValueError("Không có MAE hợp lệ để chọn mô hình tốt nhất.")
    best = candidates.loc[candidates["MAE (min)"].idxmin()]
    model_name = str(best["Model / Feature Set"])
    model_path = model_dir / MODEL_FILES[model_name]
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Thiếu mô hình {model_path}. Hãy chạy lại cell huấn luyện trong notebook."
        )
    model = joblib.load(model_path)
    if model_name.startswith("Two-Stage"):
        feature_names = list(model["feature_names"])
    elif hasattr(model, "feature_name_"):
        feature_names = list(model.feature_name_)
    else:
        feature_names = list(model.get_booster().feature_names or [])
    if not feature_names:
        raise ValueError(f"Không đọc được danh sách đặc trưng của {model_name}.")
    return model_name, float(best["MAE (min)"]), model, feature_names


def predict_flight(
    flight: FlightInput,
    model_name: str,
    model: Any,
    feature_names: list[str],
    feature_builder: FlightFeatureBuilder,
) -> tuple[float, float | None, list[str]]:
    features, unknown = feature_builder.build(flight, feature_names)
    if model_name.startswith("Two-Stage"):
        probability_late = float(model["classifier"].predict_proba(features)[0, 1])
        late_prediction = float(model["late_regressor"].predict(features)[0])
        on_time_prediction = float(model["on_time_regressor"].predict(features)[0])
        prediction = (
            probability_late * late_prediction
            + (1.0 - probability_late) * on_time_prediction
        )
        return prediction, probability_late, unknown
    prediction = float(model.predict(features)[0])
    return prediction, None, unknown


class FlightDelayApp:
    def __init__(
        self,
        root: tk.Tk,
        model_name: str,
        test_mae: float,
        model: Any,
        feature_names: list[str],
        feature_builder: FlightFeatureBuilder,
    ) -> None:
        self.root = root
        self.model_name = model_name
        self.test_mae = test_mae
        self.model = model
        self.feature_names = feature_names
        self.feature_builder = feature_builder
        root.title("Dự đoán trễ khởi hành — FlightDelayML")
        root.geometry("850x760")
        root.minsize(760, 680)

        frame = ttk.Frame(root, padding=16)
        frame.pack(fill="both", expand=True)
        frame.columnconfigure(1, weight=1)
        ttk.Label(
            frame,
            text=(
                f"Mô hình tự chọn theo MAE thấp nhất trên tập Test: {model_name} "
                f"(MAE {test_mae:.2f} phút)."
            ),
            wraplength=800,
            foreground="#174a2b",
        ).grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 8))
        ttk.Label(
            frame,
            text=(
                "Ứng dụng sử dụng các đặc trưng lịch trình, vòng quay máy bay "
                "và trạng thái mạng lưới có thể biết trước chuyến bay."
            ),
            wraplength=800,
            foreground="#174a2b",
        ).grid(row=1, column=0, columnspan=2, sticky="w", pady=(0, 12))

        carriers = sorted(
            feature_builder.history["Reporting_Airline"].dropna().unique().tolist()
        )
        airports = sorted(
            set(feature_builder.history["Origin"].dropna().unique())
            | set(feature_builder.history["Dest"].dropna().unique())
        )
        fields: list[tuple[str, str, str, list[str] | None]] = [
            ("Ngày bay (YYYY-MM-DD)", "flight_date", date.today().isoformat(), None),
            ("Hãng (mã BTS)", "carrier", carriers[0] if carriers else "", carriers),
            ("Sân bay đi (IATA)", "origin", airports[0] if airports else "", airports),
            ("Sân bay đến (IATA)", "destination", airports[-1] if airports else "", airports),
            ("Giờ khởi hành dự kiến (HH:MM)", "departure_time", "07:00", None),
            ("Giờ đến dự kiến (HH:MM)", "arrival_time", "10:00", None),
            ("Khoảng cách (mile)", "distance", "1000", None),
            ("Tail number (không bắt buộc)", "tail_number", "", None),
            ("Trễ đến của chuyến trước (phút, tùy chọn)", "previous_arrival_delay", "", None),
            ("Trễ đi của chuyến trước (phút, tùy chọn)", "previous_departure_delay", "", None),
            ("Trễ đến của chuyến thứ hai trước (phút)", "previous2_arrival_delay", "", None),
            ("TaxiOut chuyến trước (phút)", "previous_taxi_out", "", None),
            ("Thời gian quay vòng dự kiến (phút)", "scheduled_turn_minutes", "240", None),
            ("Số chặng đã bay hôm nay", "legs_flown_today", "0", None),
        ]
        self.entries: dict[str, ttk.Entry | ttk.Combobox] = {}
        for row_index, (label, key, initial, choices) in enumerate(fields, start=2):
            ttk.Label(frame, text=label).grid(
                row=row_index, column=0, sticky="w", padx=(0, 12), pady=3
            )
            if choices is not None:
                entry = ttk.Combobox(frame, values=choices)
                entry.set(initial)
            else:
                entry = ttk.Entry(frame)
                entry.insert(0, initial)
            entry.grid(row=row_index, column=1, sticky="ew", pady=3)
            self.entries[key] = entry

        button_row = len(fields) + 2
        ttk.Button(frame, text="Dự đoán", command=self.predict).grid(
            row=button_row, column=0, columnspan=2, sticky="ew", pady=(12, 8)
        )
        self.output = tk.Text(frame, height=7, wrap="word", state="disabled")
        self.output.grid(
            row=button_row + 1, column=0, columnspan=2, sticky="nsew"
        )
        frame.rowconfigure(button_row + 1, weight=1)

    def _value(self, name: str) -> str:
        return self.entries[name].get().strip()

    def _optional_float(self, name: str) -> float | None:
        value = self._value(name)
        return float(value) if value else None

    def _read_flight(self) -> FlightInput:
        try:
            flight_date = datetime.strptime(
                self._value("flight_date"), "%Y-%m-%d"
            ).date()
            distance = float(self._value("distance"))
            legs_flown = int(self._value("legs_flown_today") or "0")
            turn = self._optional_float("scheduled_turn_minutes")
        except ValueError as error:
            raise ValueError("Ngày, khoảng cách và số chặng phải hợp lệ.") from error
        return FlightInput(
            flight_date=flight_date,
            carrier=self._value("carrier"),
            origin=self._value("origin"),
            destination=self._value("destination"),
            departure_time=self._value("departure_time"),
            arrival_time=self._value("arrival_time"),
            distance=distance,
            tail_number=self._value("tail_number"),
            previous_arrival_delay=self._optional_float(
                "previous_arrival_delay"
            ),
            previous_departure_delay=self._optional_float(
                "previous_departure_delay"
            ),
            previous2_arrival_delay=self._optional_float(
                "previous2_arrival_delay"
            ),
            previous_taxi_out=self._optional_float("previous_taxi_out"),
            scheduled_turn_minutes=turn,
            legs_flown_today=legs_flown,
        )

    def predict(self) -> None:
        try:
            flight = self._read_flight()
            prediction, probability_late, unknown = predict_flight(
                flight,
                self.model_name,
                self.model,
                self.feature_names,
                self.feature_builder,
            )
        except (KeyError, TypeError, ValueError, OSError) as error:
            messagebox.showerror("Không thể dự đoán", str(error))
            return

        band = (
            "Đúng giờ / trễ không quá 15 phút"
            if prediction <= 15
            else "Trễ nhẹ (15–45 phút)"
            if prediction <= 45
            else "Trễ vừa (45–120 phút)"
            if prediction <= 120
            else "Trễ nặng (>120 phút)"
        )
        result = (
            f"Dự đoán DepDelay: {prediction:+.1f} phút\n"
            f"Nhóm độ trễ: {band}\n"
            f"Đặc trưng tự tạo: {len(self.feature_names)}; "
            "lịch sử chỉ dùng các chuyến có ngày bay trước ngày dự đoán."
        )
        if probability_late is not None:
            result += (
                f"\nXác suất trễ >15 phút (Stage 1): "
                f"{probability_late:.1%}."
            )
        if unknown:
            result += (
                "\nKhông có mã trong tập one-hot huấn luyện: "
                + ", ".join(unknown)
                + ". Mã này được mã hóa thành toàn 0."
            )
        self.output.configure(state="normal")
        self.output.delete("1.0", "end")
        self.output.insert("1.0", result)
        self.output.configure(state="disabled")


def main() -> None:
    model_name, test_mae, model, feature_names = load_best_model()
    feature_builder = FlightFeatureBuilder.from_parquet()
    root = tk.Tk()
    FlightDelayApp(
        root,
        model_name,
        test_mae,
        model,
        feature_names,
        feature_builder,
    )
    root.mainloop()


if __name__ == "__main__":
    main()
