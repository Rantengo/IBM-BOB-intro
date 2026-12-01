"""
train_model.py
Trains two models per tourist spot:
  1. RandomForestClassifier  → weather condition
  2. RandomForestRegressor   → temperature, humidity, rainfall, wind
Run: python train_model.py
"""

import os

# Ensure paths are relative to this script's directory
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, mean_absolute_error

DATA_PATH  = "data/malaysia_weather.csv"
MODEL_DIR  = "models"

# ── Cyclic encoding helpers ──────────────────────────────────────────────────
def sin_cos(value, period):
    return np.sin(2 * np.pi * value / period), np.cos(2 * np.pi * value / period)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return feature matrix X from raw dataframe."""
    month_sin, month_cos = sin_cos(df["month"], 12)
    doy_sin,   doy_cos   = sin_cos(df["day_of_year"], 365)

    X = pd.DataFrame({
        "month_sin":      month_sin,
        "month_cos":      month_cos,
        "doy_sin":        doy_sin,
        "doy_cos":        doy_cos,
        "humidity_pct":   df["humidity_pct"],
        "wind_speed_kmh": df["wind_speed_kmh"],
        "cloud_cover_pct":df["cloud_cover_pct"],
        "rainfall_mm":    df["rainfall_mm"],
    })
    return X


def train_spot(spot_name: str, spot_df: pd.DataFrame, le: LabelEncoder):
    spot_df = spot_df.copy()
    X = build_features(spot_df)
    y_cls = le.transform(spot_df["condition"])
    y_temp  = spot_df["temperature_c"].values
    y_hum   = spot_df["humidity_pct"].values
    y_rain  = spot_df["rainfall_mm"].values
    y_wind  = spot_df["wind_speed_kmh"].values

    # --- condition classifier ---
    X_tr, X_te, y_tr, y_te = train_test_split(X, y_cls, test_size=0.2, random_state=42)
    clf = RandomForestClassifier(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1)
    clf.fit(X_tr, y_tr)
    acc = accuracy_score(y_te, clf.predict(X_te))

    # --- multi-output regression for weather params ---
    y_reg = np.column_stack([y_temp, y_hum, y_rain, y_wind])
    Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(X, y_reg, test_size=0.2, random_state=42)
    reg = RandomForestRegressor(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1)
    reg.fit(Xr_tr, yr_tr)
    mae = mean_absolute_error(yr_te, reg.predict(Xr_te), multioutput="raw_values")

    return clf, reg, acc, mae


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {len(df):,} rows from {DATA_PATH}")

    le = LabelEncoder()
    le.fit(df["condition"])
    joblib.dump(le, os.path.join(MODEL_DIR, "label_encoder.pkl"))
    print(f"Conditions: {list(le.classes_)}")

    spots = df["spot"].unique()
    summary = []

    for spot in spots:
        spot_df = df[df["spot"] == spot]
        clf, reg, acc, mae = train_spot(spot, spot_df, le)

        safe = spot.replace("/", "-").replace(" ", "_").replace("(", "").replace(")", "")
        joblib.dump(clf, os.path.join(MODEL_DIR, f"{safe}_clf.pkl"))
        joblib.dump(reg, os.path.join(MODEL_DIR, f"{safe}_reg.pkl"))

        summary.append({
            "spot": spot,
            "condition_accuracy": round(acc, 3),
            "mae_temp":  round(mae[0], 2),
            "mae_hum":   round(mae[1], 2),
            "mae_rain":  round(mae[2], 2),
            "mae_wind":  round(mae[3], 2),
        })
        print(f"  OK {spot:45s}  acc={acc:.3f}  mae_temp={mae[0]:.2f}C")

    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(os.path.join(MODEL_DIR, "training_summary.csv"), index=False)
    print(f"\nAll models saved to '{MODEL_DIR}/'")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
