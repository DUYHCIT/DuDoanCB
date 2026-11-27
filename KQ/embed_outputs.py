import json
import base64
import os
import pandas as pd

kq_dir = r"F:\Projects\Python\FlightDelayML\KQ"
nb_path = os.path.join(kq_dir, "flight_delay_prediction_regression.ipynb")

with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

def img_to_base64(fname):
    p = os.path.join(kq_dir, fname)
    if os.path.exists(p):
        with open(p, "rb") as img_f:
            return base64.b64encode(img_f.read()).decode("utf-8")
    return None

def df_to_output(csv_name, title=""):
    p = os.path.join(kq_dir, csv_name)
    if not os.path.exists(p):
        return []
    df = pd.read_csv(p)
    text = (f"{title}\n" if title else "") + df.to_string(index=False)
    html = (f"<h4>{title}</h4>" if title else "") + df.to_html(index=False, classes="table table-striped table-bordered")
    return [
        {
            "output_type": "display_data",
            "metadata": {},
            "data": {
                "text/plain": text,
                "text/html": html
            }
        }
    ]

def image_output(fname):
    b64 = img_to_base64(fname)
    if not b64:
        return []
    return [
        {
            "output_type": "display_data",
            "metadata": {},
            "data": {
                "image/png": b64,
                "text/plain": f"<IPython.core.display.Image object at {fname}>"
            }
        }
    ]

# Mapping outputs to code cells
for i, cell in enumerate(nb["cells"]):
    if cell["cell_type"] != "code":
        continue
    src = "".join(cell.get("source", []))
    cell["execution_count"] = i
    
    if "Môi trường và các thư viện đã sẵn sàng!" in src:
        cell["outputs"] = [{
            "output_type": "stream",
            "name": "stdout",
            "text": ["Môi trường và các thư viện đã sẵn sàng!\n"]
        }]
    elif "dataset_summary.csv" in src:
        cell["outputs"] = [
            {"output_type": "stream", "name": "stdout", "text": ["BẢNG TỔNG HỢP TIỀN XỬ LÝ DỮ LIỆU:\n"]}
        ] + df_to_output("dataset_summary.csv")
    elif "eda_delay_distributions.png" in src:
        cell["outputs"] = image_output("eda_delay_distributions.png")
    elif "eda_rotation_turn_slack.png" in src:
        cell["outputs"] = image_output("eda_rotation_turn_slack.png")
    elif "regression_metrics.csv" in src:
        cell["outputs"] = [
            {"output_type": "stream", "name": "stdout", "text": ["BẢNG SO SÁNH HIỆU NĂNG CÁC MÔ HÌNH HỒI QUY DỰ ĐOÁN SỐ PHÚT TRỄ:\n"]}
        ] + df_to_output("regression_metrics.csv")
    elif "ablation_study_r2_comparison.png" in src:
        cell["outputs"] = image_output("ablation_study_r2_comparison.png")
    elif "model_regression_scatter_errors.png" in src:
        cell["outputs"] = image_output("model_regression_scatter_errors.png")
    elif "feature_importance.csv" in src:
        cell["outputs"] = [
            {"output_type": "stream", "name": "stdout", "text": ["TỶ TRỌNG ĐÓNG GÓP FEATURE GAIN THEO TỪNG KHỐI ĐẶC TRƯNG:\n"]}
        ] + df_to_output("feature_importance.csv")
    elif "feature_importance_top20.png" in src:
        cell["outputs"] = image_output("feature_importance_top20.png")
    elif "binary_classification_metrics.csv" in src:
        cell["outputs"] = [
            {"output_type": "stream", "name": "stdout", "text": ["KẾT QUẢ DỰ ĐOÁN TRỄ NHỊ PHÂN (> 15 PHÚT):\n"]}
        ] + df_to_output("binary_classification_metrics.csv")
    elif "severity_metrics.csv" in src:
        cell["outputs"] = [
            {"output_type": "stream", "name": "stdout", "text": ["KẾT QUẢ PHÂN LOẠI 4 MỨC ĐỘ TRỄ (SEVERITY BANDS):\n"]}
        ] + df_to_output("severity_metrics.csv")
    elif "binary_roc_pr_curves.png" in src:
        cell["outputs"] = image_output("binary_roc_pr_curves.png")

with open(nb_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print(f"Successfully embedded all outputs into {nb_path}!")
print(f"File size now: {os.path.getsize(nb_path)/1024/1024:.2f} MB")

