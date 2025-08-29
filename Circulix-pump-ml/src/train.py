# src/train.py
import argparse
import os
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
import joblib

FEATURE_COLS = [
    "ambient_temp_C","viscosity_cP","vapor_pressure_kPa","suction_static_head_m",
    "head_loss_m","NPSHa_m","NPSHr_m","cavitation_margin_m","flow_m3h","head_m",
    "vibration_rms_g","pressure_fluct_kPa","leakage_ml_min","motor_current_A"
]

def main(data_path, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    models_dir = out_dir / "models"
    reports_dir = out_dir / "reports"
    models_dir.mkdir(exist_ok=True, parents=True)
    reports_dir.mkdir(exist_ok=True, parents=True)

    df = pd.read_csv(data_path)
    X = df[FEATURE_COLS].values
    y = df["fault_label"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=13, stratify=y
    )

    # Random Forest
    rf = RandomForestClassifier(n_estimators=200, random_state=13, n_jobs=-1)
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)

    # SVM (?? StandardScaler ???? Pipeline)
    svm = Pipeline([("scaler", StandardScaler()),
                    ("svc", SVC(kernel="rbf", probability=False, random_state=13))])
    svm.fit(X_train, y_train)
    svm_pred = svm.predict(X_test)

    # Metrics
    def save_results(name, y_true, y_pred):
        acc = accuracy_score(y_true, y_pred)
        f1m = f1_score(y_true, y_pred, average="macro")
        rep = classification_report(y_true, y_pred, output_dict=True)
        cm = confusion_matrix(y_true, y_pred, labels=sorted(df["fault_label"].unique()))

        pd.DataFrame(rep).transpose().to_csv(reports_dir / f"{name}_classification_report.csv")
        pd.DataFrame(cm, index=sorted(df["fault_label"].unique()),
                        columns=sorted(df["fault_label"].unique())).to_csv(reports_dir / f"{name}_confusion_matrix.csv")
        return acc, f1m

    rf_acc, rf_f1 = save_results("rf", y_test, rf_pred)
    svm_acc, svm_f1 = save_results("svm", y_test, svm_pred)

    overview = pd.DataFrame({
        "Model": ["RandomForest", "SVM (RBF)"],
        "Test_Acc": [rf_acc, svm_acc],
        "Test_F1_Macro": [rf_f1, svm_f1]
    }).round(4)
    overview.to_csv(reports_dir / "results_overview.csv", index=False)

    # Save models
    joblib.dump(rf, models_dir / "rf_cold_cp.pkl")
    joblib.dump(svm, models_dir / "svm_cold_cp.pkl")

    print("? Training completed.")
    print(overview.to_string(index=False))
    print(f"Models saved to: {models_dir.resolve()}")
    print(f"Reports saved to: {reports_dir.resolve()}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Path to CSV dataset")
    ap.add_argument("--out_dir", default=".", help="Output root (will create models/ and reports/ inside)")
    args = ap.parse_args()
    main(args.data, args.out_dir)
