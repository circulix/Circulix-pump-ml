# src/predict.py
import argparse
import pandas as pd
import joblib
from pathlib import Path

FEATURE_COLS = [
    "ambient_temp_C","viscosity_cP","vapor_pressure_kPa","suction_static_head_m",
    "head_loss_m","NPSHa_m","NPSHr_m","cavitation_margin_m","flow_m3h","head_m",
    "vibration_rms_g","pressure_fluct_kPa","leakage_ml_min","motor_current_A"
]

def main(model_name, model_dir, input_csv, output_csv):
    model_path = Path(model_dir) / ( "rf_cold_cp.pkl" if model_name == "rf" else "svm_cold_cp.pkl" )
    model = joblib.load(model_path)

    df = pd.read_csv(input_csv)
    # ??? ???????? ???? ? ?? ???? ?????
    X = df[FEATURE_COLS].values
    y_pred = model.predict(X)

    df_out = df.copy()
    df_out["pred_label"] = y_pred
    df_out.to_csv(output_csv, index=False)
    print(f"? Saved predictions to {Path(output_csv).resolve()}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Cold-climate pump fault inference")
    ap.add_argument("--model", choices=["rf","svm"], default="rf")
    ap.add_argument("--model_dir", default="models", help="Folder containing saved model .pkl files")
    ap.add_argument("--input_csv", required=True, help="CSV with required feature columns")
    ap.add_argument("--output_csv", default="predictions.csv")
    args = ap.parse_args()
    main(args.model, args.model_dir, args.input_csv, args.output_csv)
