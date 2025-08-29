# Cold-Climate Pump Fault Diagnosis

This project provides a machine learning framework for **fault diagnosis in centrifugal pumps** operating under **cold-climate conditions**.  
Synthetic data were generated using **physics-informed models** (NPSH, viscosity, cavitation, etc.) and used to train **Random Forest** and **SVM** classifiers.

## Folder Structure
```
cold-pump-ml/
?? src/          # Python scripts (data generation, training, prediction)
?? models/       # Pre-trained models (RF, SVM)
?? data/         # Synthetic or real datasets
?? reports/      # Results, plots, and descriptive statistics
?? tests/        # Unit tests for reproducibility
?? README.md     # Project documentation
?? requirements.txt  # Dependencies
```

## Installation
```bash
pip install -r requirements.txt
```

## Run Predictions on Sample Data
```bash
python src/predict.py --model rf --input_csv models/sample_input.csv --output_csv preds.csv
```

## Retrain Models with Synthetic Data
```bash
python src/train.py --data data/synthetic_cold_cp_5faults.csv --out_dir models/
```

## Run Tests
```bash
pytest -q
```

---

### Data Information
- **Synthetic Data**: Generated using physics-informed equations and API/ISO standards.
- **Real Data**: If available, the same pipeline can be applied for real-world fault diagnosis.