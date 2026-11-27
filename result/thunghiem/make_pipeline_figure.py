from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = Path(__file__).resolve().parent


def main() -> None:
    config_path = OUTPUT_DIR / "experiment_config.json"
    metrics_path = OUTPUT_DIR / "catboost_metrics.csv"
    if not config_path.is_file() or not metrics_path.is_file():
        raise FileNotFoundError(
            "Run train_catboost_no_weather.py before generating the pipeline figure."
        )

    config = json.loads(config_path.read_text(encoding="utf-8"))
    metrics = pd.read_csv(metrics_path)
    test = metrics.loc[metrics["Split"].eq("test")].set_index("Model")
    cat = test.loc["CatBoost (không dùng thời tiết)"]
    rows = config["split_rows"]
    best_iteration = config["catboost_parameters"]["best_iteration"]

    navy = "#17324D"
    teal = "#087E78"
    pale = "#F3F7FA"
    body = "#31445A"
    muted = "#65788A"
    gold = "#D49B31"
    fig, ax = plt.subplots(figsize=(16, 9))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")

    ax.text(
        0.5,
        8.55,
        "PIPELINE THỰC NGHIỆM",
        fontsize=11,
        fontweight="bold",
        color=teal,
        va="center",
    )
    ax.text(
        0.5,
        8.08,
        "CatBoost dự đoán độ trễ khởi hành",
        fontsize=22,
        fontweight="bold",
        color=navy,
        va="center",
    )
    ax.text(
        0.5,
        7.69,
        "Đánh giá theo thời gian • không dùng thông tin thời tiết • holdout cuối độc lập",
        fontsize=11,
        color=muted,
        va="center",
    )

    box_width = 3.25
    box_height = 2.25
    top_y = 5.05
    bottom_y = 2.25
    top_x = [0.45, 4.4, 8.35, 12.3]
    bottom_x = [1.25, 6.35, 11.45]

    stages = [
        (
            1,
            top_x[0],
            top_y,
            "DỮ LIỆU & NHÃN",
            [
                "BTS, 09/2025–08/2026",
                "1,154,827 chuyến bay",
                "Nhãn: DepDelay (phút)",
                "Giới hạn nhãn: [-30, 180]",
            ],
        ),
        (
            2,
            top_x[1],
            top_y,
            "ĐẶC TRƯNG",
            [
                "40 đầu vào; categorical gốc",
                "WeatherDelay bị loại",
                "Bỏ đếm chuyến tương lai",
                "Không đưa nhãn vào X",
            ],
        ),
        (
            3,
            top_x[2],
            top_y,
            "CHIA THEO THỜI GIAN",
            [
                f"Train đến 05/2026: {rows['train']:,}",
                f"Validation 06/2026: {rows['validation']:,}",
                f"Test 07–08/2026: {rows['test']:,}",
                "Test giữ kín khi chọn mô hình",
            ],
        ),
        (
            4,
            top_x[3],
            top_y,
            "CHỌN MÔ HÌNH",
            [
                "CatBoostRegressor",
                "Depth 8 • learning rate 0.05",
                "RMSE loss; MAE trên validation",
                f"Vòng tốt nhất: {best_iteration:,}",
            ],
        ),
        (
            5,
            bottom_x[2],
            bottom_y,
            "HUẤN LUYỆN CUỐI",
            [
                "Chọn số vòng từ validation",
                "Fit lại đến hết 06/2026",
                "Dùng toàn bộ dữ liệu trước test",
                "Seed cố định: 42",
            ],
        ),
        (
            6,
            bottom_x[1],
            bottom_y,
            "ĐÁNH GIÁ HOLDOUT",
            [
                f"MAE: {cat['MAE_min']:.2f} phút",
                f"RMSE: {cat['RMSE_min']:.2f} phút",
                f"R²: {cat['R2']:.4f}",
                "So sánh baseline & LightGBM",
            ],
        ),
        (
            7,
            bottom_x[0],
            bottom_y,
            "PHÂN TÍCH & BÁO CÁO",
            [
                "Kết quả theo từng tháng",
                "Sai số theo nhóm trễ",
                "Feature importance",
                "Nêu rõ giới hạn dữ liệu",
            ],
        ),
    ]

    for number, x, y, title, lines in stages:
        card = FancyBboxPatch(
            (x, y),
            box_width,
            box_height,
            boxstyle="round,pad=0.025,rounding_size=0.12",
            linewidth=1.25,
            edgecolor="#D5E0E8",
            facecolor=pale,
            zorder=2,
        )
        ax.add_patch(card)
        ax.add_patch(
            FancyBboxPatch(
                (x, y + box_height - 0.12),
                box_width,
                0.12,
                boxstyle="round,pad=0.02,rounding_size=0.08",
                linewidth=0,
                facecolor=teal if number not in (3, 6) else gold,
                zorder=3,
            )
        )
        ax.text(
            x + 0.23,
            y + box_height - 0.43,
            f"{number:02d}",
            fontsize=11,
            fontweight="bold",
            color=teal if number not in (3, 6) else gold,
            va="center",
        )
        ax.text(
            x + 0.69,
            y + box_height - 0.43,
            title,
            fontsize=10.4,
            fontweight="bold",
            color=navy,
            va="center",
        )
        ax.text(
            x + 0.24,
            y + box_height - 0.79,
            "\n".join(f"•  {line}" for line in lines),
            fontsize=9.15,
            color=body,
            va="top",
            linespacing=1.48,
        )

    arrow_style = dict(
        arrowstyle="-|>",
        mutation_scale=15,
        linewidth=1.7,
        color=teal,
        zorder=1,
    )
    for index in range(3):
        ax.add_patch(
            FancyArrowPatch(
                (top_x[index] + box_width + 0.06, top_y + box_height / 2),
                (top_x[index + 1] - 0.1, top_y + box_height / 2),
                **arrow_style,
            )
        )
    ax.add_patch(
        FancyArrowPatch(
            (top_x[3] + box_width / 2, top_y - 0.08),
            (bottom_x[2] + box_width / 2, bottom_y + box_height + 0.08),
            connectionstyle="arc3,rad=-0.08",
            **arrow_style,
        )
    )
    for right_x, left_x in [
        (bottom_x[2], bottom_x[1]),
        (bottom_x[1], bottom_x[0]),
    ]:
        ax.add_patch(
            FancyArrowPatch(
                (right_x - 0.08, bottom_y + box_height / 2),
                (left_x + box_width + 0.08, bottom_y + box_height / 2),
                **arrow_style,
            )
        )

    note = (
        "LƯU Ý DIỄN GIẢI  |  Đặc trưng lịch sử được dựng trước khi chia tập; "
        "timestamp phát hành không có để xác nhận\n"
        "mọi biến lịch sử đã sẵn có tại thời điểm dự báo. Kết quả là holdout nghiên cứu, "
        "chưa phải kiểm định thời gian thực."
    )
    ax.text(
        0.55,
        1.37,
        note,
        fontsize=8.8,
        color=body,
        va="center",
        linespacing=1.35,
        bbox={
            "boxstyle": "round,pad=0.65,rounding_size=0.12",
            "facecolor": "#FFF8E9",
            "edgecolor": "#E9D7AC",
        },
    )
    ax.text(
        15.45,
        0.44,
        "Nguồn: thực nghiệm CatBoost, seed=42",
        fontsize=8.5,
        color=muted,
        ha="right",
        va="center",
    )

    fig.savefig(
        OUTPUT_DIR / "pipeline_catboost.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    fig.savefig(
        OUTPUT_DIR / "pipeline_catboost.svg",
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)
    print(f"Saved pipeline figure to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
