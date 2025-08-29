# src/data_generation.py
import argparse
import numpy as np
import pandas as pd

FEATURE_ORDER = [
    "ambient_temp_C","viscosity_cP","vapor_pressure_kPa","suction_static_head_m",
    "head_loss_m","NPSHa_m","NPSHr_m","cavitation_margin_m","flow_m3h","head_m",
    "vibration_rms_g","pressure_fluct_kPa","leakage_ml_min","motor_current_A","fault_label"
]

def viscosity_cP(T_C):
    return 1.2 * np.exp(0.06 * (10.0 - T_C))

def vapor_pressure_kPa(T_C):
    return 0.611 * np.exp(0.0699 * T_C)

def head_loss_m(mu_cP, Q_m3h, Q0=120.0):
    mu_ref = viscosity_cP(10.0)
    base = 1.5
    f_mu = mu_cP / mu_ref
    f_q = (Q_m3h / Q0)**2
    return np.clip(base * f_mu * f_q + np.random.normal(0.0, 0.15, size=len(Q_m3h)), 0.3, 6.0)

def npsha_m(Pa_kPa, Pv_kPa, Z_m, hf_m):
    rho = 1000.0; g = 9.81
    return ((Pa_kPa - Pv_kPa) * 1000.0) / (rho * g) + Z_m - hf_m

def npshr_m(mu_cP, Q_m3h, base=3.7, Q0=120.0):
    mu_ref = viscosity_cP(10.0)
    return base + 0.25*(mu_cP/mu_ref - 1.0) + 0.2*(Q_m3h/Q0 - 1.0)

def make_data(n_rows=1000, seed=2025):
    rng = np.random.default_rng(seed)
    classes = ["normal","bearing_fault","misalignment","bent_shaft","cavitation"]
    y = rng.choice(classes, size=n_rows, p=[0.28,0.18,0.2,0.14,0.2])

    T = rng.uniform(-20.0, 10.0, size=n_rows)
    mu = viscosity_cP(T)
    Pv = vapor_pressure_kPa(T)
    Pa = rng.normal(101.3, 0.8, size=n_rows)
    Z  = np.clip(rng.normal(5.0, 1.5, size=n_rows), 2.0, 8.0)

    Q = np.full(n_rows, 120.0) - 8.0*(mu/viscosity_cP(10.0)-1.0) + rng.normal(0.0, 2.0, size=n_rows)
    Q = np.clip(Q, 60.0, 160.0)
    H = np.full(n_rows, 40.0)

    hf = head_loss_m(mu, Q)
    NPSHa = npsha_m(Pa, Pv, Z, hf)
    NPSHr = npshr_m(mu, Q)
    cav_margin = NPSHa - NPSHr

    vib = np.clip(rng.normal(0.08, 0.02, size=n_rows), 0.02, 0.8)
    pfl = np.clip(rng.normal(1.0, 0.25, size=n_rows), 0.2, 8.0)
    leak = np.clip(np.abs(rng.normal(0.2, 0.1, size=n_rows)), 0.0, 5.0)

    # fault effects
    idx = (y=="bearing_fault"); vib[idx] += rng.normal(0.12, 0.03, size=idx.sum()) + 0.01*(mu[idx]/mu.mean())
    idx = (y=="misalignment");   vib[idx] += rng.normal(0.10, 0.025, size=idx.sum())
    idx = (y=="bent_shaft");     vib[idx] += rng.normal(0.09, 0.025, size=idx.sum()); Q[idx] -= np.abs(rng.normal(2.0, 1.0, size=idx.sum()))
    idx = (y=="cavitation")
    pfl[idx] += rng.normal(2.5, 0.5, size=idx.sum())
    vib[idx] += rng.normal(0.10, 0.03, size=idx.sum())
    leak[idx] += np.abs(rng.normal(0.6, 0.25, size=idx.sum()))
    Q[idx] -= np.abs(rng.normal(6.0, 2.0, size=idx.sum()))

    # recompute NPSH after adjustments
    hf = head_loss_m(mu, Q)
    NPSHa = npsha_m(Pa, Pv, Z, hf)
    NPSHr = npshr_m(mu, Q)
    cav_margin = NPSHa - NPSHr

    # motor current (????)
    P_hyd_kW = 1000*9.81*(Q/3600.0)*H / 1000.0
    eta_pump, eta_motor, PF = 0.75, 0.92, 0.85
    V_line = 400.0
    P_in_kW = P_hyd_kW/eta_pump
    denom = (3**0.5) * V_line * PF * eta_motor / 1000.0
    Im = P_in_kW / denom
    Im += 0.4*(mu/mu.mean()-1.0)
    Im[(y=="misalignment")] += rng.normal(2.5, 0.8, size=(y=="misalignment").sum())
    Im[(y=="cavitation")]   += rng.normal(1.2, 0.5, size=(y=="cavitation").sum())
    Im = np.clip(Im, 20.0, 65.0)

    df = pd.DataFrame({
        "ambient_temp_C": T.round(2),
        "viscosity_cP": mu.round(3),
        "vapor_pressure_kPa": Pv.round(3),
        "suction_static_head_m": Z.round(2),
        "head_loss_m": hf.round(3),
        "NPSHa_m": NPSHa.round(3),
        "NPSHr_m": NPSHr.round(3),
        "cavitation_margin_m": cav_margin.round(3),
        "flow_m3h": Q.round(2),
        "head_m": H.round(2),
        "vibration_rms_g": vib.round(4),
        "pressure_fluct_kPa": pfl.round(3),
        "leakage_ml_min": leak.round(3),
        "motor_current_A": Im.round(3),
        "fault_label": y
    })
    return df[FEATURE_ORDER]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=2000)
    ap.add_argument("--out", default="data/synthetic_cold_cp_5faults.csv")
    args = ap.parse_args()

    df = make_data(args.rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"? Saved synthetic data to {Path(args.out).resolve()}")
